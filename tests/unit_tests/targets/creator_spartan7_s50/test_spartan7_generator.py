import json

import pytest
import torch
from optuna.trial import FixedTrial
from torch import nn
from torch.utils.data import TensorDataset

from elasticai.explorer import Explorer, KnowledgeRepository
from elasticai.explorer.hw_nas.hw_nas import sample_and_create_model
from elasticai.explorer.hw_nas.search_space.layer_adapter import ToLinearAdapter
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.targets.creator_spartan7_s50 import spartan7_s50_platform
from elasticai.explorer.targets.creator_spartan7_s50.spartan7 import CreatorSpartan7S50Generator
from elasticai.explorer.training.data import DatasetSpecification
from tests.unit_tests.tensor_assertions import assert_tensor_close


@pytest.fixture
def capabilities():
    pytest.importorskip("elasticai.creator")
    return KnowledgeRepository().load_target_capabilities("creator-spartan7-s50")


def test_spartan7_exports_explorer_mlp(tmp_path):
    pytest.importorskip("elasticai.creator")
    model = sample_and_create_model(
        FixedTrial({}),
        {
            "input": [8],
            "output": 2,
            "sequence": [
                {
                    "block": "hidden",
                    "op_candidates": "linear",
                    "linear": {"width": 4, "activation": "relu"},
                },
                {"block": "output", "op_candidates": "linear"},
            ],
        },
    )
    with torch.no_grad():
        next(layer for layer in model.modules() if isinstance(layer, nn.Linear)).weight.fill_(0.5)
    repository = KnowledgeRepository()
    repository.register_hw_platform(spartan7_s50_platform())
    explorer = Explorer(repository)
    explorer.experiment_dir = tmp_path
    explorer.choose_target_hw("creator-spartan7-s50")
    dataset = DatasetSpecification(TensorDataset(torch.zeros(1, 8), torch.zeros(1)))
    bundle = explorer.generate_for_hw_platform(model, "mlp", dataset)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["part"] == "xc7s50csga324-1"
    assert (manifest["input_features"], manifest["output_features"]) == (8, 2)
    assert manifest["vhdl_sources"][-1] == "rtl/network.vhd"
    assert all((bundle / source).is_file() for source in manifest["vhdl_sources"])
    assert manifest["vhdl_sources"].index("rtl/linear_0/linear_0_rom.vhd") < manifest[
        "vhdl_sources"
    ].index("rtl/linear_0/linear_0.vhd")
    weight_rom = next((bundle / "rtl").rglob("linear_0_rom.vhd"))
    assert '"00001000"' in weight_rom.read_text()  # 0.5 in signed Q4.4
    assert "-part xc7s50csga324-1" in (bundle / "synthesize.tcl").read_text()
    with pytest.raises(RuntimeError, match="supports export only"):
        explorer.run_measurement(Metric.LATENCY, "mlp")


def test_spartan7_rejects_unsupported_operators_without_writing(tmp_path):
    pytest.importorskip("elasticai.creator")
    model = nn.Sequential(nn.Linear(8, 4), nn.Tanh(), nn.Linear(4, 2))
    bundle = tmp_path / "model"
    with pytest.raises(ValueError, match="only Linear and ReLU"):
        CreatorSpartan7S50Generator().generate(model, bundle, torch.zeros(8))
    assert not bundle.exists()


def test_native_creator_export_uses_training_quantization(tmp_path, capabilities):
    pytest.importorskip("elasticai.creator")
    from elasticai.creator.nn.fixed_point import ReLU

    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import Spartan7Linear

    model = sample_and_create_model(
        FixedTrial({"block_hidden/l0/creator_linear/width": 4}),
        {
            "input": 8,
            "output": 2,
            "sequence": [
                {
                    "block": "hidden",
                    "op_candidates": "creator_linear",
                    "creator_linear": {"width": [4, 8]},
                },
                {"block": "activation", "op_candidates": "creator_relu"},
                {
                    "block": "output",
                    "op_candidates": "creator_linear",
                    "creator_linear": {"width": [4, 8]},
                },
            ],
        },
        capabilities=capabilities,
    )
    layers = [layer for layer in model if not isinstance(layer, ToLinearAdapter)]
    assert [type(layer) for layer in layers] == [Spartan7Linear, ReLU, Spartan7Linear]
    with torch.no_grad():
        layers[0].weight.fill_(0.6)
    sample = torch.zeros(8)
    assert model(sample.unsqueeze(0)).shape == (1, 2)

    bundle = CreatorSpartan7S50Generator().generate(model, tmp_path / "native", sample)
    weight_rom = next((bundle / "rtl").rglob("spartan7linear_0_rom.vhd")).read_text()
    assert '"00001010"' in weight_rom  # Creator rounds 0.6 to 10/16.
    assert torch.all(layers[0].weight == 0.6)


def test_spartan7_linear_adds_bias_before_rounding():
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import Spartan7Linear

    layer = Spartan7Linear(2, 2, 8, 4)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-0.5, 0.0], [0.5, 0.0]]))
        layer.bias.copy_(torch.tensor([1 / 16, -1 / 16]))
    # Each dot product contributes half a quantum in the opposite direction
    # from its bias. Ties round up after bias is added.
    output = layer(torch.tensor([[1 / 16, 0.0]]))
    assert_tensor_close(output, torch.tensor([[1 / 16, 0.0]]), rtol=0, atol=0)
    output.sum().backward()
    assert_tensor_close(layer.bias.grad, torch.ones_like(layer.bias))


@pytest.mark.parametrize(("format_name", "bits", "fractional"), [("6.3", 6, 3), ("8.4", 8, 4)])
@pytest.mark.parametrize(
    ("op", "entity"),
    [
        ("creator_relu", "relu"),
        ("creator_hard_tanh", "spartan7hardtanh"),
        ("creator_hard_sigmoid", "spartan7hardsigmoid"),
        ("creator_lut_sigmoid", "spartan7lookupsigmoid"),
        ("creator_lut_tanh", "spartan7lookuptanh"),
        ("creator_lut_silu", "spartan7lookupsilu"),
    ],
)
def test_spartan7_export_reconstructs_shared_format_and_activation(
    tmp_path, format_name, bits, fractional, op, entity, capabilities
):
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import (
        Spartan7HardTanh,
        Spartan7Linear,
    )

    space = {
        "input": 8,
        "output": 2,
        "creator_fixed_point": ["6.3", "8.4"],
        "sequence": [
            {"block": "hidden", "op_candidates": "creator_linear", "creator_linear": {"width": 4}},
            {"block": "activation", "op_candidates": [op]},
            {"block": "output", "op_candidates": "creator_linear"},
        ],
    }
    fixed = FixedTrial({"creator_fixed_point": format_name, "block_activation/l0/operation": op})
    model = sample_and_create_model(fixed, space, capabilities=capabilities)
    layers = [layer for layer in model if not isinstance(layer, ToLinearAdapter)]
    assert len([layer for layer in model if isinstance(layer, Spartan7Linear)]) == 2
    assert all(
        (layer._config.total_bits, layer._config.frac_bits) == (bits, fractional)
        for layer in (layers[0], layers[2])
    )
    assert isinstance(layers[1], Spartan7HardTanh) == (op == "creator_hard_tanh")
    bundle = CreatorSpartan7S50Generator().generate(model, tmp_path / "model", torch.zeros(8))
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert (manifest["total_bits"], manifest["fractional_bits"]) == (bits, fractional)
    assert any(source.endswith(f"/{entity}_0.vhd") for source in manifest["vhdl_sources"])
    if op == "creator_hard_tanh":
        assert_tensor_close(
            layers[1](torch.tensor([-2.0, 0.5, 2.0])), torch.tensor([-1.0, 0.5, 1.0])
        )


def test_hard_sigmoid_matches_quantized_slope_and_thresholds():
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_activations import Spartan7HardSigmoid

    activation = Spartan7HardSigmoid(8, 4)
    inputs = torch.tensor([-3.0, -9 / 16, 0.0, 9 / 16, 3.0], requires_grad=True)
    output = activation(inputs)
    expected = torch.tensor([0.0, 7 / 16, 0.5, 9 / 16, 1.0])
    assert_tensor_close(output, expected, rtol=0, atol=0)
    output.sum().backward()
    assert torch.all(inputs.grad[1:4] > 0)


def test_spartan7_repeated_hidden_layers_use_independent_formats(tmp_path, capabilities):
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import Spartan7Requantize

    space = {
        "input": 8,
        "output": 2,
        "creator_layer_formats": ["6.3", "8.4", "10.5", "12.6"],
        "sequence": [
            {
                "block": "hidden",
                "op_candidates": "mixed_test_dense_activation",
                "type_repeat": {"type": "repeat_params", "depth": 2},
            },
            {"block": "output", "op_candidates": "creator_linear"},
        ],
        "composites": {
            "mixed_test_dense_activation": {
                "sequence": [
                    {
                        "block": "dense",
                        "op_candidates": "creator_linear",
                        "creator_linear": {"width": 4},
                    },
                    {"block": "activation", "op_candidates": "creator_relu"},
                ]
            }
        },
    }
    trial = FixedTrial(
        {
            "block_hidden/l0/dense/l0/fixed_point": "12.6",
            "block_hidden/l0/activation/l0/fixed_point": "6.3",
            "block_hidden/l1/dense/l0/fixed_point": "10.5",
            "block_hidden/l1/activation/l0/fixed_point": "10.5",
            "block_output/l0/fixed_point": "8.4",
        }
    )
    model = sample_and_create_model(trial, space, capabilities=capabilities)
    converters = [layer for layer in model if isinstance(layer, Spartan7Requantize)]
    assert [(layer.input_format, layer.output_format) for layer in converters] == [
        ((12, 6), (6, 3)),
        ((6, 3), (10, 5)),
        ((10, 5), (8, 4)),
    ]
    assert_tensor_close(
        converters[0](torch.tensor([-5.0, -15 / 64, 15 / 64, 5.0])),
        torch.tensor([-4.0, -1 / 8, 1 / 8, 31 / 8]),
        rtol=0,
        atol=0,
    )
    bundle = CreatorSpartan7S50Generator().generate(model, tmp_path / "model", torch.zeros(8))
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert (manifest["total_bits"], manifest["fractional_bits"]) == (12, 6)
    assert (manifest["output_total_bits"], manifest["output_fractional_bits"]) == (8, 4)
    assert sum("spartan7requantize" in name for name in manifest["vhdl_sources"]) == 3
