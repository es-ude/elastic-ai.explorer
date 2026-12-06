"""Verification API for targets that can check their generated artifacts."""

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from elasticai.explorer.platforms.generator.generator import Generator


@dataclass(frozen=True)
class VerificationResult:
    inputs_checked: int
    outputs_checked: int
    log_path: Path


class VerificationError(RuntimeError):
    def __init__(self, log_path: Path):
        self.log_path = log_path
        super().__init__(f"Export verification failed. See {log_path}")


class VerifiableGenerator(Generator):
    @abstractmethod
    def verify(
        self,
        model: nn.Module,
        bundle: Path,
        inputs: torch.Tensor | None = None,
        *,
        output_dir: Path | None = None,
        executable: str | None = None,
    ) -> VerificationResult:
        """Check generated outputs against the original model."""
