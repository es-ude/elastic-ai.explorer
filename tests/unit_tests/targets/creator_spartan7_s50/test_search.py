import json

import pytest
import torch
from optuna.trial import FixedTrial

from elasticai.explorer import Explorer, KnowledgeRepository, cli, load_checkpoint
from elasticai.explorer.hw_nas.hw_nas import sample_and_create_model
from elasticai.explorer.hw_nas.search_space.layer_builder import LAYER_REGISTRY
from tests.search_helpers import search_one
from tests.unit_tests.tensor_assertions import assert_tensor_close


def _creator_space():
    return {
        "input": 3,
        "output": 2,
        "creator_fixed_point": "8.4",
        "sequence": [
            {"block": "hidden", "op_candidates": "creator_linear", "creator_linear": {"width": 4}},
            {"block": "activation", "op_candidates": "relu"},
            {"block": "output", "op_candidates": "creator_linear"},
        ],
    }


@pytest.mark.usefixtures("study_storage")
def test_creator_checkpoint_restores_target_after_switch(tmp_path, test_target):
    pytest.importorskip("elasticai.creator")
    explorer = Explorer(KnowledgeRepository())
    explorer.choose_target_hw("creator-spartan7-s50", export_only=True)
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = _creator_space()
    result = search_one(explorer, save_checkpoints=True)
    assert any(type(layer) is torch.nn.ReLU for layer in result.model.modules())
    checkpoint_path = result.artifacts.checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["target_capabilities"] == explorer.target_capabilities.provenance()
    assert checkpoint["target_capabilities"]["target_id"] == "creator-spartan7-s50"
    assert checkpoint["target_capabilities"]["revision"]

    explorer.search_space_cfg = None
    explorer.choose_target_hw(test_target, export_only=True)
    assert explorer.target_capabilities.target_id == test_target
    fresh = result.build_model()
    reconstructed = load_checkpoint(checkpoint_path)
    assert [type(layer) for layer in fresh] == [type(layer) for layer in result.model]
    inputs = torch.tensor([[0.5, 0.125, -0.75]])
    assert_tensor_close(reconstructed(inputs), result.model(inputs))


@pytest.mark.usefixtures("study_storage")
def test_native_linear_search_and_export(tmp_path):
    pytest.importorskip("elasticai.creator")
    explorer = Explorer(KnowledgeRepository())
    explorer.choose_target_hw("creator-spartan7-s50", export_only=True)
    explorer.experiment_dir = tmp_path / "study"
    space = _creator_space()
    space["creator_fixed_point"] = "10.5"
    space["sequence"][0] = {
        "block": "hidden",
        "op_candidates": "linear",
        "linear": {"width": 4, "bias": False},
    }
    space["sequence"][-1] = {"block": "output", "op_candidates": "linear"}
    explorer.search_space_cfg = space
    result = search_one(explorer, save_checkpoints=True)
    for model in (result.model, result.build_model(), load_checkpoint(result.artifacts.checkpoint_path)):
        dense = [layer for layer in model if type(layer) is torch.nn.Linear]
        assert [(layer.in_features, layer.out_features) for layer in dense] == [(3, 4), (4, 2)]
        assert dense[0].bias is None and dense[1].bias is not None
        assert all(layer.fixed_point_format == (10, 5) for layer in dense)
    bundle = explorer.generator.generate(result.model, tmp_path / "export", torch.zeros(3))
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert (manifest["total_bits"], manifest["fractional_bits"]) == (10, 5)


def test_loading_creator_does_not_register_operations_for_untargeted_search():
    pytest.importorskip("elasticai.creator")
    KnowledgeRepository().load_target_capabilities("creator-spartan7-s50")
    assert "creator_linear" not in LAYER_REGISTRY
    with pytest.raises(ValueError, match="Unknown operation 'creator_linear'.*Select a target"):
        sample_and_create_model(FixedTrial({}), _creator_space())


def test_show_creator_operation_uses_its_format_restrictions(capsys):
    pytest.importorskip("elasticai.creator")
    assert (
        cli.main(["targets", "show", "creator-spartan7-s50", "--operation", "creator_lstm_network"]) == 0
    )
    output = capsys.readouterr().out
    assert "only block" in output and "creator_layer_formats" in output
    assert "'8.4'" in output and "'3.1'" not in output


@pytest.mark.parametrize("operation", ["creator_buffered_identity", "creator_bufferless_identity"])
def test_search_samples_registered_identity(operation):
    pytest.importorskip("elasticai.creator")
    from elasticai.creator.nn import BufferedIdentity, BufferlessIdentity

    choices = {
        "creator_buffered_identity": BufferedIdentity,
        "creator_bufferless_identity": BufferlessIdentity,
    }
    space = _creator_space()
    space["sequence"][1] = {"block": "identity", "op_candidates": list(choices)}
    capabilities = KnowledgeRepository().load_target_capabilities("creator-spartan7-s50")
    model = sample_and_create_model(
        FixedTrial({"block_identity/l0/operation": operation}), space, capabilities=capabilities
    )
    (identity,) = [layer for layer in model.modules() if isinstance(layer, choices[operation])]
    inputs = torch.tensor([[-1.0, -0.5, 0.25, 1.0]])
    assert_tensor_close(identity(inputs), inputs, rtol=0, atol=0)
