from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

type ModelInput = torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]
type Quantization = Literal["full_precision", "int8", "int8_static"]


class Generator(ABC):
    @abstractmethod
    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: ModelInput,
        quantization: Quantization = "full_precision",
    ) -> Any:
        pass
