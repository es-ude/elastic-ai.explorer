import json
import shutil

import pytest
import torch
from torch import nn

from elasticai.explorer.targets.creator_spartan7_s50.spartan7 import CreatorSpartan7S50Generator
from elasticai.explorer.targets.creator_spartan7_s50.spartan7_synthesis import synthesize_spartan7


@pytest.mark.parametrize(
    "affine",
    [
        True,
        pytest.param(False, marks=pytest.mark.spartan7_extended),
        pytest.param(None, marks=pytest.mark.spartan7_extended),
    ],
)
def test_creator_convolution_rtl_matches_reference(tmp_path, affine):
    pytest.importorskip("elasticai.creator")
    ghdl, yosys = shutil.which("ghdl"), shutil.which("yosys")
    if not ghdl or not yosys:
        pytest.skip("This test requires GHDL and Yosys.")
    from elasticai.explorer.hw_nas.search_space.layer_adapter import ToLinearAdapter
    from elasticai.explorer.targets.creator_spartan7_s50.creator_dense import (
        CreatorBufferedIdentityLayer,
        CreatorBufferlessIdentityLayer,
    )
    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import (
        Spartan7Linear,
        Spartan7Requantize,
    )
    from elasticai.explorer.targets.creator_spartan7_s50.creator_sequences import (
        CreatorBatchNormedConv1dLayer,
        CreatorConv1dLayer,
    )

    torch.manual_seed(211)
    params = {"out_channels": 4, "kernel_size": 3, "bias": False}
    if affine is None:
        conv, shape = CreatorConv1dLayer().build_layer([2, 6], params)
        identity_builder = CreatorBufferlessIdentityLayer
    else:
        conv, shape = CreatorBatchNormedConv1dLayer().build_layer(
            [2, 6], {**params, "bn_affine": affine, "bn_eps": 0.125}
        )
        with torch.no_grad():
            conv.batch_norm.running_mean.copy_(torch.tensor([0.25, -0.5, 0.125, 0.75]))
            conv.batch_norm.running_var.copy_(torch.tensor([0.25, 0.5, 1.25, 0.75]))
            if affine:
                conv.batch_norm.weight.copy_(torch.tensor([0.5, -1.25, 1.5, 0.625]))
                conv.batch_norm.bias.copy_(torch.tensor([0.125, -0.25, 0.375, -0.5]))
        identity_builder = CreatorBufferedIdentityLayer
    identity, _ = identity_builder().build_layer(shape, {})
    model = nn.Sequential(
        conv,
        identity,
        nn.ReLU(),
        ToLinearAdapter(),
        Spartan7Requantize((8, 4), (10, 5)),
        Spartan7Linear(16, 2, 10, 5),
    ).eval()
    samples = torch.randint(-128, 128, (5, 2, 6)).float() / 16
    generator = CreatorSpartan7S50Generator()
    bundle = generator.generate(model, tmp_path / "model", samples[0])
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["input_shape"] == [2, 6]
    assert manifest["output_shape"] == [2]
    verification = generator.verify(model, bundle, samples, executable=ghdl)
    assert (verification.inputs_checked, verification.outputs_checked) == (5, 10)
    resources = synthesize_spartan7(bundle, tmp_path / "synthesis", ghdl=ghdl, yosys=yosys)
    assert resources["dsp48e1"] <= 2
    assert resources["logic_luts"] > 0


@pytest.mark.parametrize(
    ("fmt", "shape", "hidden", "outputs", "bias"),
    [
        ((8, 4), [4, 2], 3, 2, True),
        pytest.param((6, 3), [3, 2], 2, 2, True, marks=pytest.mark.spartan7_extended),
        pytest.param((10, 5), [2, 3], 2, 3, False, marks=pytest.mark.spartan7_extended),
        pytest.param((12, 6), [3, 1], 3, 2, False, marks=pytest.mark.spartan7_extended),
    ],
)
def test_creator_lstm_rtl_matches_reference(tmp_path, fmt, shape, hidden, outputs, bias):
    pytest.importorskip("elasticai.creator")
    ghdl, yosys = shutil.which("ghdl"), shutil.which("yosys")
    if not ghdl or not yosys:
        pytest.skip("This test requires GHDL and Yosys.")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_lstm import CreatorLSTMNetworkLayer

    torch.manual_seed(218)
    model, _ = CreatorLSTMNetworkLayer(fmt).get_last_layer(
        shape, {"hidden_size": hidden, "bias": bias}, outputs
    )
    model.eval()
    bound = 1 << (fmt[0] - 1)
    samples = torch.randint(-bound, bound, (5, *shape)).float() / (1 << fmt[1])
    generator = CreatorSpartan7S50Generator()
    bundle = generator.generate(model, tmp_path / "model", samples[0])
    verification = generator.verify(model, bundle, samples, executable=ghdl)
    assert (verification.inputs_checked, verification.outputs_checked) == (5, 5 * outputs)
    resources = synthesize_spartan7(bundle, tmp_path / "synthesis", ghdl=ghdl, yosys=yosys)
    assert resources["logic_luts"] > 0
