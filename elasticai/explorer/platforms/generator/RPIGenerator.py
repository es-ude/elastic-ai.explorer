import logging
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator, ModelInput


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
        """Script the model on the CPU and save it as a .pt file."""
        if quantization == "int8":
            raise NotImplementedError("int8-Quantization is currently not supported.")

        output_path = path.resolve().with_suffix(".pt")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info("Generate torchscript model from %s", model)
        scripted_model = torch.jit.script(model.eval().cpu())
        self.logger.info("Save model to %s", output_path)
        scripted_model.save(output_path)
        return scripted_model
