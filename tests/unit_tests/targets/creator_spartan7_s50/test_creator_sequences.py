import json

import pytest
import torch

from elasticai.explorer.targets.creator_spartan7_s50.spartan7 import CreatorSpartan7S50Generator
from tests.unit_tests.tensor_assertions import assert_tensor_close


def test_creator_conv_builder_shapes():
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_sequences import CreatorConv1dLayer

    builder = CreatorConv1dLayer()
    conv, shape = builder.build_layer([2, 8], {"out_channels": 3, "kernel_size": 3})
    assert shape == [3, 6]
    sample = torch.ones(4, 2, 8, requires_grad=True)
    conv(sample).sum().backward()
    assert conv.weight.grad is not None
    assert sample.grad is not None

    last, shape = builder.get_last_layer([2, 8], {"kernel_size": 3}, [4, 6])
    assert last.out_channels == 4
    assert shape == [4, 6]
    with pytest.raises(ValueError, match="expected"):
        builder.get_last_layer([2, 8], {"kernel_size": 3}, [4, 7])


@pytest.mark.parametrize(
    ("fixed_point", "input_shape", "hidden_size", "output_size", "bias"),
    [
        ((6, 3), [3, 2], 2, 2, True),
        ((8, 4), [4, 2], 3, 2, True),
        ((10, 5), [2, 3], 2, 3, False),
        ((12, 6), [3, 1], 3, 2, False),
    ],
)
def test_creator_lstm_trains_and_exports_format(
    tmp_path, fixed_point, input_shape, hidden_size, output_size, bias
):
    pytest.importorskip("elasticai.creator")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_lstm import CreatorLSTMNetworkLayer

    torch.manual_seed(218)
    model, shape = CreatorLSTMNetworkLayer(fixed_point).get_last_layer(
        input_shape, {"hidden_size": hidden_size, "bias": bias}, output_size
    )
    assert shape == output_size
    model(torch.randn(4, *input_shape)).sum().backward()
    assert model.lstm.cell.linear_ih.weight.grad.abs().any()
    model.eval()
    bits, frac = fixed_point
    bound = 1 << (bits - 1)
    samples = torch.randint(-bound, bound, (5, *input_shape)).float() / (1 << frac)
    with torch.no_grad():
        assert model(samples).unique().numel() > 1
    generator = CreatorSpartan7S50Generator()
    bundle = generator.generate(model, tmp_path / "model", samples[0])
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert (manifest["total_bits"], manifest["fractional_bits"]) == fixed_point
    assert manifest["input_shape"] == input_shape
    assert manifest["output_shape"] == [output_size]
    assert all((bundle / source).is_file() for source in manifest["vhdl_sources"])


@pytest.mark.parametrize("affine", [True, False])
def test_creator_conv_folds_batch_norm_per_output_channel(affine):
    pytest.importorskip("elasticai.creator")
    from torch.nn.utils.fusion import fuse_conv_bn_weights

    from elasticai.explorer.targets.creator_spartan7_s50.creator_sequences import (
        CreatorBatchNormedConv1dLayer,
        CreatorConv1dLayer,
    )

    params = {"out_channels": 4, "kernel_size": 3, "bias": False}
    conv, _ = CreatorBatchNormedConv1dLayer().build_layer(
        [2, 6], {**params, "bn_affine": affine, "bn_eps": 0.125, "bn_momentum": 0.2}
    )
    reference, _ = CreatorConv1dLayer().build_layer([2, 6], {**params, "bias": True})
    bn = conv.batch_norm
    assert (bn.affine, bn.eps, bn.momentum) == (affine, 0.125, 0.2)
    with torch.no_grad():
        bn.running_mean.copy_(torch.tensor([0.25, -0.5, 0.125, 0.75]))
        bn.running_var.copy_(torch.tensor([0.25, 0.5, 1.25, 0.75]))
        if affine:
            bn.weight.copy_(torch.tensor([0.5, -1.25, 1.5, 0.625]))
            bn.bias.copy_(torch.tensor([0.125, -0.25, 0.375, -0.5]))
        weights, bias = fuse_conv_bn_weights(
            conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
        )
        reference.weight.copy_(weights)
        reference.bias.copy_(bias)
        samples = torch.randn(5, 2, 6, generator=torch.Generator().manual_seed(211))
        assert_tensor_close(conv.eval()(samples), reference.eval()(samples), rtol=0, atol=0)
