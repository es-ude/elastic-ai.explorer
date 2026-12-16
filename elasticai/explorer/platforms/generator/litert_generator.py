from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import tflite
import torch
from tflite.utils import BUILTIN_OPCODE2NAME
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator, ModelInput, Quantization

if TYPE_CHECKING:
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig

logger = logging.getLogger("explorer.platforms.generator.litert_generator")


class LitertGenerator(Generator):
    """Export a PyTorch model to LiteRT and a matching Pico C++ array."""

    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: ModelInput,
        quantization: Quantization = "full_precision",
    ) -> litert_torch.Model:
        """Use the supplied PyTorch input shapes, including any batch dimension.

        A tuple supplies positional arguments and a dictionary supplies keyword arguments.
        "int8" dynamically quantizes weights. "int8_static" also quantizes
        activations, using input_sample to calibrate their ranges.
        """
        if quantization not in ("full_precision", "int8", "int8_static"):
            raise ValueError(f"Unsupported quantization: {quantization}")

        args, kwargs = _prepare_inputs(input_sample)
        converted = _convert_to_litert(model, args, kwargs, quantization=quantization)
        tflite_path = _save_model(converted, path)
        if quantization == "int8_static":
            _warn_if_partially_quantized(tflite_path)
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
    quantization: Quantization,
) -> litert_torch.Model:
    litert = _load_litert()

    # Keep the caller's device, weights and training state intact.
    export_model = deepcopy(model).cpu().float().eval()
    quant_config = None
    if quantization != "full_precision":
        export_model, quant_config = _quantize_int8(
            model=export_model, args=args, kwargs=kwargs, dynamic=quantization == "int8"
        )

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
    *,
    dynamic: bool,
) -> tuple[nn.Module, QuantConfig]:
    """Prepare and calibrate the model before converting its supported operators."""
    from litert_torch.quantize import PT2EQuantizer
    from litert_torch.quantize.pt2e_quantizer import get_symmetric_quantization_config
    from litert_torch.quantize.quant_config import QuantConfig
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=dynamic)
    quantizer = PT2EQuantizer().set_global(config)
    exported = torch.export.export(model, args, kwargs=kwargs).module()
    prepared = prepare_pt2e(exported, quantizer)
    prepared(*args, **kwargs)
    quantized = convert_pt2e(prepared, fold_quantize=False)
    return quantized, QuantConfig(pt2e_quantizer=quantizer)


def _save_model(model: litert_torch.Model, path: Path) -> Path:
    tflite_path = path.with_suffix(".tflite")
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    model.export(str(tflite_path))
    _write_model_cpp(tflite_path)
    return tflite_path


def _warn_if_partially_quantized(path: Path) -> None:
    """INT8 model inputs and outputs can hide floating-point operations inside the graph."""
    model = tflite.Model.GetRootAs(path.read_bytes())
    types = tflite.TensorType
    float_types = {types.FLOAT16, types.BFLOAT16, types.FLOAT32, types.FLOAT64}
    float_ops = set()
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        float_tensors = {
            j for j in range(graph.TensorsLength()) if graph.Tensors(j).Type() in float_types
        }
        if not float_tensors:
            continue
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            inputs = {op.Inputs(k) for k in range(op.InputsLength())}
            outputs = {op.Outputs(k) for k in range(op.OutputsLength())}
            if float_tensors & (inputs | outputs):
                code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                float_ops.add(BUILTIN_OPCODE2NAME.get(code, f"opcode {code}"))

    if float_ops:
        logger.warning(
            "Static INT8 quantization of %s is incomplete. Operators using floating-point tensors include %s.",
            path.name,
            ", ".join(sorted(float_ops)),
        )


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
