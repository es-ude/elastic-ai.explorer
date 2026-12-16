import logging
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator, ModelInput


def _latency_inputs(sample: ModelInput) -> bytes:
    """Record input shapes and dtypes without storing the user's sample values."""

    def placeholder(tensor: torch.Tensor) -> torch.Tensor:
        # A scalar expanded to the requested shape uses one element of storage.
        return torch.zeros((), dtype=tensor.dtype, device="cpu").expand(tensor.shape)

    if isinstance(sample, dict):
        inputs = {name: placeholder(tensor) for name, tensor in sample.items()}
    else:
        args = (sample,) if isinstance(sample, torch.Tensor) else sample
        inputs = tuple(placeholder(tensor) for tensor in args)

    buffer = BytesIO()
    torch.save(inputs, buffer)
    return buffer.getvalue()


class RPiGenerator(Generator):
    def __init__(self):
        self.logger = logging.getLogger("explorer.platforms.generator.generator.PIGenerator")

    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: ModelInput | None = None,
        quantization: Literal["full_precision", "int8"] = "full_precision",
    ):
        """Export a CPU TorchScript model. Supply input_sample for latency measurements."""
        if quantization == "int8":
            raise NotImplementedError("int8-Quantization is currently not supported.")

        output_path = path.resolve().with_suffix(".pt")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info("Generate torchscript model from %s", model)
        scripted_model = torch.jit.script(deepcopy(model).eval().cpu())
        files = {} if input_sample is None else {"latency_inputs.pt": _latency_inputs(input_sample)}
        self.logger.info("Save model to %s", output_path)
        torch.jit.save(scripted_model, str(output_path), _extra_files=files)
        return scripted_model
