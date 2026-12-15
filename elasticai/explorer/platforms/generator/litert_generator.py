from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator, ModelInput

if TYPE_CHECKING:
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig


class LitertGenerator(Generator):
    """Export a PyTorch model to LiteRT and a matching Pico C++ array."""

    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: ModelInput,
        quantization: Literal["full_precision", "int8"] = "full_precision",
    ) -> litert_torch.Model:
        """Use the supplied PyTorch input shapes, including any batch dimension.

        A tuple supplies positional arguments and a dictionary supplies keyword arguments.
        Floating-point inputs are exported as float32.
        """
        if quantization not in ("full_precision", "int8"):
            raise ValueError(f"Unsupported quantization: {quantization}")

        args, kwargs = _prepare_inputs(input_sample)
        converted = _convert_to_litert(model, args, kwargs, quantize=quantization == "int8")
        _save_model(converted, path)
        return converted


def _prepare_inputs(
    sample: ModelInput,
) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
    """Split the sample into the positional and keyword arguments used by PyTorch and LiteRT."""
    if isinstance(sample, dict):
        return (), {name: _prepare_tensor(value) for name, value in sample.items()}

    if isinstance(sample, torch.Tensor):
        sample = (sample,)
    return tuple(_prepare_tensor(value) for value in sample), {}


def _prepare_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Preserve integer indices and boolean masks when normalizing floating-point inputs."""
    tensor = tensor.detach().cpu()
    return tensor.float() if tensor.is_floating_point() else tensor


def _convert_to_litert(
    model: nn.Module,
    args: tuple[torch.Tensor, ...],
    kwargs: dict[str, torch.Tensor],
    *,
    quantize: bool,
) -> litert_torch.Model:
    litert = _load_litert()

    # Keep the caller's device, weights and training state intact.
    export_model = deepcopy(model).cpu().float().eval()
    quant_config = None
    if quantize:
        export_model, quant_config = _quantize_int8(export_model, args, kwargs)

    # LiteRT otherwise narrows int64 inputs to int32, changing the inference signature.
    has_int64_inputs = any(t.dtype == torch.int64 for t in (*args, *kwargs.values()))
    return litert.convert(
        export_model,
        sample_args=args,
        sample_kwargs=kwargs,
        quant_config=quant_config,
        enable_x64=has_int64_inputs,
    )


def _load_litert():
    """Only require the optional Pico dependencies when converting a model."""
    try:
        import litert_torch
    except ModuleNotFoundError as exc:
        if exc.name != "litert_torch":
            raise
        raise ModuleNotFoundError("Install LiteRT with 'uv sync --group pico'.") from exc
    return litert_torch


def _quantize_int8(
    model: nn.Module,
    args: tuple[torch.Tensor, ...],
    kwargs: dict[str, torch.Tensor],
) -> tuple[nn.Module, QuantConfig]:
    """Apply dynamic int8 quantization to supported weights, keeping floating-point I/O."""
    from litert_torch.quantize import PT2EQuantizer
    from litert_torch.quantize.pt2e_quantizer import get_symmetric_quantization_config
    from litert_torch.quantize.quant_config import QuantConfig
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
    quantizer = PT2EQuantizer().set_global(config)
    exported = torch.export.export(model, args, kwargs=kwargs).module()
    prepared = prepare_pt2e(exported, quantizer)
    prepared(*args, **kwargs)
    quantized = convert_pt2e(prepared, fold_quantize=False)
    return quantized, QuantConfig(pt2e_quantizer=quantizer)


def _save_model(model: litert_torch.Model, path: Path) -> None:
    tflite_path = path.with_suffix(".tflite")
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    model.export(str(tflite_path))
    _write_model_cpp(tflite_path)


def _write_model_cpp(tflite_path: Path) -> None:
    """Embed the serialized model using the symbols declared in Pico's model.h."""
    cpp_path = tflite_path.with_suffix(".cpp")
    with tflite_path.open("rb") as source, cpp_path.open("w") as output:
        output.write('#include "model.h"\n\n')
        output.write("alignas(16) const unsigned char model_tflite[] = {\n")
        while chunk := source.read(16):
            row = ", ".join(f"0x{byte:02x}" for byte in chunk)
            output.write(f"    {row},\n")
        output.write("};\n")
        output.write("const unsigned int model_tflite_len = sizeof(model_tflite);\n")
