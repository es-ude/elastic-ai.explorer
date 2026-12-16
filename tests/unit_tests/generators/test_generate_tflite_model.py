import re
from importlib.util import find_spec

import numpy as np
import pytest
import torch
from torch import nn

from elasticai.explorer.hw_nas.search_space.architecture_components import SimpleLSTM, TimeDistributed
from elasticai.explorer.platforms.generator.litert_generator import (
    LitertGenerator,
    _write_model_cpp,
    logger,
)

requires_litert = pytest.mark.skipif(find_spec("litert_torch") is None, reason="Install the pico group")


def test_cpp_uses_pico_symbols_and_preserves_every_byte(tmp_path):
    path = tmp_path / "arbitrary-name.tflite"
    path.write_bytes(bytes(range(256)) + b"\x00")
    _write_model_cpp(path)

    cpp = path.with_suffix(".cpp").read_text()
    assert cpp.startswith('#include "model.h"')
    assert "const unsigned char model_tflite[] = {" in cpp
    assert "const unsigned int model_tflite_len = sizeof(model_tflite);" in cpp
    assert bytes.fromhex("".join(re.findall(r"0x([0-9a-f]{2})", cpp))) == path.read_bytes()


@requires_litert
@pytest.mark.parametrize(
    ("model", "shape"),
    [
        (nn.Sequential(nn.Linear(5, 3), nn.ReLU(), nn.Linear(3, 5)), (2, 5)),
        (nn.Sequential(nn.Conv1d(2, 3, 3), nn.MaxPool1d(2), nn.Flatten()), (2, 2, 10)),
        (
            nn.Sequential(
                nn.Conv2d(3, 3, 3, groups=3),
                nn.Conv2d(3, 4, 1),
                nn.BatchNorm2d(4),
                nn.ReLU(),
                nn.AvgPool2d(2),
                nn.Flatten(),
                nn.Linear(48, 2),
            ),
            (2, 3, 8, 10),
        ),
        (
            nn.Sequential(
                SimpleLSTM(3, 4, 1, False, True, True, 0.0),
                TimeDistributed(nn.Linear(4, 2), batch_first=True),
            ),
            (1, 6, 3),
        ),
    ],
    ids=["autoencoder", "conv1d", "depthwise-conv2d", "lstm"],
)
def test_generate_tflite_model(tmp_path, model, shape):
    import litert_torch

    path = tmp_path / "nested" / "network.tflite"
    sample = torch.randn(shape)
    model.train()
    converted = LitertGenerator().generate(model, path, sample)
    assert model.training
    assert path.with_suffix(".cpp").is_file()

    # Check another input too, so a constant trace cannot pass.
    model.eval()
    for runtime, inputs in [(converted, sample), (litert_torch.load(str(path)), torch.randn(shape))]:
        output = runtime(inputs)
        assert isinstance(output, np.ndarray)
        np.testing.assert_allclose(output, model(inputs).detach().numpy(), atol=1e-5)


class TwoInputs(nn.Module):
    def forward(self, left, right):
        return left + right, left - right


@requires_litert
@pytest.mark.parametrize("named", [False, True])
def test_multiple_inputs_and_outputs(tmp_path, named):
    left, right = torch.randn(2, 3), torch.randn(2, 3)
    args = () if named else (left, right)
    kwargs = {"left": left, "right": right} if named else {}
    converted = LitertGenerator().generate(TwoInputs(), tmp_path / "model", kwargs or args)
    outputs = converted(*args, **kwargs)
    assert isinstance(outputs, tuple)
    total, difference = outputs
    np.testing.assert_allclose(np.asarray(total), (left + right).numpy(), atol=1e-5)
    np.testing.assert_allclose(np.asarray(difference), (left - right).numpy(), atol=1e-5)


@requires_litert
def test_float64_uses_float32_without_changing_original_model(tmp_path):
    model = nn.Linear(4, 3).double()
    sample = torch.randn(1, 4, dtype=torch.float64)
    converted = LitertGenerator().generate(model, tmp_path / "linear", sample)
    assert model.weight.dtype == torch.float64
    output = converted(sample.float())
    assert isinstance(output, np.ndarray)
    np.testing.assert_allclose(output, model(sample).detach().numpy(), atol=1e-5)


@requires_litert
def test_integer_indices_keep_their_dtype(tmp_path):
    model = nn.Embedding(7, 3)
    sample = torch.tensor([[1, 3]], dtype=torch.int64)
    converted = LitertGenerator().generate(model, tmp_path / "embedding", sample)
    output = converted(sample)
    assert isinstance(output, np.ndarray)
    np.testing.assert_allclose(output, model(sample).detach().numpy(), atol=1e-5)


@requires_litert
def test_dynamic_int8_export(tmp_path, caplog):
    from ai_edge_litert.interpreter import Interpreter

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        sample = torch.randn(2, 32)
        model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 2))
    path = tmp_path / "quantized.tflite"
    converted = LitertGenerator().generate(model, path, sample, quantization="int8")
    assert not any(record.name == logger.name for record in caplog.records)
    interpreter = Interpreter(model_path=str(path))
    assert any(t["dtype"] == np.int8 for t in interpreter.get_tensor_details())
    output = converted(sample)
    assert isinstance(output, np.ndarray)
    np.testing.assert_allclose(output, model(sample).detach().numpy(), atol=0.03)


@requires_litert
def test_static_int8_warns_once_for_float_operations_inside_lstm(tmp_path, caplog):
    model = nn.Sequential(
        nn.Linear(2, 2),
        SimpleLSTM(2, 2, 1, False, True, True, 0.0),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    path = tmp_path / "recurrent.tflite"
    LitertGenerator().generate(model, path, torch.randn(1, 4, 2), quantization="int8_static")

    (warning,) = [record for record in caplog.records if record.name == logger.name]
    assert warning.levelname == "WARNING"
    assert "quantization of recurrent.tflite is incomplete" in warning.message
    assert warning.message.count("FULLY_CONNECTED") == 1
    assert path.with_suffix(".cpp").is_file()


@requires_litert
@pytest.mark.parametrize("quantization", ["full_precision", "int8_static"])
def test_linear_export_needs_no_quantization_warning(tmp_path, caplog, quantization):
    LitertGenerator().generate(nn.Linear(4, 2), tmp_path / "linear", torch.randn(1, 4), quantization)
    assert not any(record.name == logger.name for record in caplog.records)


def test_invalid_quantization_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported quantization"):
        LitertGenerator().generate(nn.Identity(), tmp_path / "model", torch.ones(1), "unknown")  # ty: ignore[invalid-argument-type]
