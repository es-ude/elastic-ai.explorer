from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

type ModelInput = torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]


class Generator(ABC):
    @abstractmethod
    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: ModelInput,
        quantization: Literal["full_precision"] = "full_precision",
    ) -> Any:
        pass
