from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator


class PyTorchGenerator(Generator):
    def generate(
        self, model: nn.Module, path: Path, input_sample: torch.Tensor, quantization="full_precision"
    ) -> Path:
        """Export CPU inference for a batch containing one dataset sample."""
        if quantization != "full_precision":
            raise ValueError("The pytorch target supports full_precision export only.")
        inference_model = deepcopy(model).cpu().eval()
        inputs = (input_sample.detach().cpu().unsqueeze(0),)
        program = torch.export.export(inference_model, inputs)
        destination = path.with_suffix(".pt2")
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.export.save(program, destination)
        return destination
