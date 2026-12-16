"""Serialize transformed classification samples for the Raspberry Pi LibTorch program."""

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from elasticai.explorer.platforms.generator.cpp_dataset import collect_classification_samples

EVALUATION_FILE = "evaluation.bin"


def export_dataset_for_rpi(
    dataset: Dataset, output_dir: Path, sample_count: int | None = None, *, binary_threshold: float = 0.5
) -> Path:
    """Save features, class indices and decision threshold for torch::jit::pickle_load."""
    if not math.isfinite(binary_threshold):
        raise ValueError("binary_threshold must be finite.")
    features, labels = collect_classification_samples(dataset, sample_count, preserve_dtype=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / EVALUATION_FILE
    torch.save(
        (torch.from_numpy(features), torch.from_numpy(labels.astype("int64")), float(binary_threshold)),
        path,
    )
    return path
