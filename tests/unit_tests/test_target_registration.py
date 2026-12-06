from functools import partial

import pytest
import torch
from optuna.trial import FixedTrial
from torch import nn

from elasticai.explorer import (
    Explorer,
    FormatSpec,
    KnowledgeRepository,
    OperationSpec,
    SearchSpaceValidationError,
    TargetCapabilities,
    cli,
    load_checkpoint,
)
from elasticai.explorer.hw_nas.hw_nas import sample_and_create_model
from elasticai.explorer.hw_nas.search_space.layer_builder import LAYER_REGISTRY, LayerBuilder
from elasticai.explorer.knowledge_repository import (
    PROJECT_TARGET_FILE,
    HWPlatform,
)
from tests.fixture_target.generator import FixtureGenerator
from tests.search_helpers import search_one
from tests.unit_tests.tensor_assertions import assert_tensor_close


class _Offset(nn.Module):
    def __init__(self, value: int):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return inputs + self.value


class _OffsetBuilder(LayerBuilder):
    offset = 1

    def build_layer(self, input_shape, search_parameters):
        return _Offset(self.offset), input_shape

    def get_last_layer(self, input_shape, search_parameters, output_shape):
        assert input_shape == output_shape
        return self.build_layer(input_shape, search_parameters)


class _OtherOffsetBuilder(_OffsetBuilder):
    offset = 2


def _offset_platform(target_id="offset-test", builder=_OffsetBuilder):
    return HWPlatform(
        id=target_id,
        info="Target for testing scoped search-space operations",
        model_generator=FixtureGenerator,
        capabilities_factory=partial(
            TargetCapabilities, target_id=target_id, operations={"target_offset": OperationSpec(builder)}
        ),
    )


def test_legacy_platform_requires_explicit_registration():
    repository = KnowledgeRepository()
    assert "pico" not in repository.available_target_ids()
    with pytest.raises(ValueError, match="pico"):
        repository.load_target("pico")

    platform = HWPlatform("pico", "Registered Pico", FixtureGenerator)
    repository.register_hw_platform(platform)
    assert "pico" in repository.available_target_ids()
    assert repository.load_target("pico") is platform


def _offset_space():
    return {
        "input": 3,
        "output": 3,
        "sequence": [{"block": "output", "op_candidates": "target_offset"}],
    }


def _target_space():
    return {
        "input": 3,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": "test_linear", "test_linear": {"width": 4}},
            {"block": "activation", "op_candidates": "relu"},
            {"block": "output", "op_candidates": "test_linear"},
        ],
    }


@pytest.mark.usefixtures("study_storage")
def test_programmatic_target_selection_scopes_operation_builders(tmp_path):
    repository = KnowledgeRepository()
    first = _offset_platform()
    second = _offset_platform("other-offset-test", _OtherOffsetBuilder)
    repository.register_hw_platform(first)
    repository.register_hw_platform(second)
    explorer = Explorer(repository)
    explorer.search_space_cfg = _offset_space()
    inputs = torch.zeros(1, 3)

    explorer.choose_target_hw(first.id, export_only=True)
    explorer.experiment_dir = tmp_path / "first"
    first_result = search_one(explorer)

    explorer.choose_target_hw(second.id, export_only=True)
    explorer.experiment_dir = tmp_path / "second"
    second_result = search_one(explorer)

    assert_tensor_close(first_result.model(inputs), torch.ones_like(inputs))
    assert_tensor_close(second_result.model(inputs), torch.full_like(inputs, 2))
    assert_tensor_close(first_result.build_model()(inputs), torch.ones_like(inputs))
    assert "target_offset" not in LAYER_REGISTRY


def test_saved_project_selection_activates_installed_target_builders(tmp_path, test_target):
    assert cli.main(["targets", "use", test_target, "--project-dir", str(tmp_path)]) == 0
    assert (tmp_path / PROJECT_TARGET_FILE).read_text().strip() == test_target

    explorer = Explorer(KnowledgeRepository())
    assert explorer.choose_project_target(tmp_path).id == test_target
    model = sample_and_create_model(
        FixedTrial({}), _target_space(), capabilities=explorer.target_capabilities
    )
    assert model(torch.zeros(1, 3)).shape == (1, 2)


@pytest.mark.usefixtures("study_storage")
def test_checkpoint_restores_selected_target_after_switch(tmp_path, test_target):
    repository = KnowledgeRepository()
    repository.register_hw_platform(HWPlatform("empty-test", "Empty test target", FixtureGenerator))
    explorer = Explorer(repository)
    explorer.choose_target_hw(test_target, export_only=True)
    explorer.search_space_cfg = _target_space()
    explorer.experiment_dir = tmp_path
    result = search_one(explorer, save_checkpoints=True)
    path = result.artifacts.checkpoint_path
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["target_capabilities"] == explorer.target_capabilities.provenance()
    assert checkpoint["target_capabilities"]["target_id"] == test_target

    explorer.choose_target_hw("empty-test", export_only=True)
    assert explorer.target_capabilities is None
    assert [type(layer) for layer in result.build_model()] == [type(layer) for layer in result.model]
    inputs = torch.tensor([[0.5, 0.125, -0.75]])
    assert_tensor_close(load_checkpoint(path)(inputs), result.model(inputs))


def test_search_rejects_unsupported_dict_before_storage(tmp_path, stub_explorer):
    explorer = stub_explorer
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = _target_space()
    explorer.search_space_cfg["sequence"][0]["op_candidates"] = ["test_linear", "conv2d"]

    with pytest.raises(SearchSpaceValidationError, match=r"test-target.*op_candidates\[1\].*conv2d"):
        search_one(explorer)
    assert not explorer.experiment_dir.exists()


def test_target_format_choices_and_adapters_are_scoped():
    class PrecisionBuilder(_OffsetBuilder):
        def __init__(self, offset):
            self.offset = offset

    capabilities = TargetCapabilities(
        target_id="precision-test",
        operations={"offset": OperationSpec(PrecisionBuilder, uses_format=True)},
        formats=FormatSpec(
            choices={"low": 1, "high": 3},
            default="low",
            network_key="precision",
            layer_key="layer_precision",
            adapter=lambda source, destination: _Offset(destination - source),
        ),
    )
    space = {
        "input": 2,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": "offset"},
            {"block": "output", "op_candidates": "offset"},
        ],
    }

    def sample(params, **options):
        return sample_and_create_model(
            FixedTrial(params), {**space, **options}, capabilities=capabilities
        )

    assert [layer.value for layer in sample({})] == [1, 1]
    assert [layer.value for layer in sample({}, precision="high")] == [3, 3]
    independent = sample(
        {"block_hidden/l0/format": "low", "block_output/l0/format": "high"},
        layer_precision=["low", "high"],
    )
    assert independent[1].value == 2
    assert (independent[0].value, independent[2].value) == (1, 3)


def test_target_can_supply_a_parameter_count_resource_estimator(test_target):
    from elasticai.explorer.hw_nas.estimators import ParamEstimator

    repository = KnowledgeRepository()
    repository.register_hw_platform(
        HWPlatform("cpu-test", "CPU test target", FixtureGenerator, resource_estimator=ParamEstimator)
    )
    estimator = repository.load_target("cpu-test").resource_estimator()
    assert estimator.estimate(nn.Linear(3, 2)) == 8
    assert repository.load_target(test_target).resource_estimator is None
