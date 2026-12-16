"""Export a fixed-shape classification dataset for embedding in C++ programs."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def _read_sample(sample, *, preserve_dtype: bool) -> tuple[np.ndarray, int]:
    if not isinstance(sample, (tuple, list)) or len(sample) != 2:
        raise ValueError("Classification requires (features, class_index) pairs.")
    features, label = sample
    if isinstance(features, Image.Image):
        features = to_tensor(features)
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu()
        if not preserve_dtype:
            features = features.float()
    try:
        values = np.asarray(features, dtype=None if preserve_dtype else np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Classification requires one numeric input tensor per sample.") from error
    if values.dtype.kind not in "biuf" or not values.size or not np.isfinite(values).all():
        raise ValueError("Classification requires non-empty, finite features.")

    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    target = np.asarray(label)
    if target.size != 1 or target.dtype.kind not in "biu" or not 0 <= target.item() <= 0xFFFFFFFF:
        raise ValueError("Classification requires one non-negative integer class index per sample.")
    return values, int(target.item())


def collect_classification_samples(
    dataset: Dataset, sample_count: int | None = None, *, preserve_dtype: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Collect transformed samples in dataset order, preserving the original feature axes."""
    if sample_count is not None and sample_count <= 0:
        raise ValueError("sample_count must be positive.")

    samples = []
    labels = []
    for sample in islice(iter(dataset), sample_count):
        features, label = _read_sample(sample, preserve_dtype=preserve_dtype)
        if samples and features.shape != samples[0].shape:
            raise ValueError("All evaluation samples must have the same input shape.")
        if samples and features.dtype != samples[0].dtype:
            raise ValueError("All evaluation samples must have the same input dtype.")
        samples.append(features.copy())
        labels.append(label)
    if not samples:
        raise ValueError("Cannot export an empty dataset.")

    return np.stack(samples), np.asarray(labels, dtype=np.uint32)


def export_dataset_for_cpp(
    dataset: Dataset, output_dir: Path, sample_count: int | None = None, *, binary_threshold: float = 0.5
) -> Path:
    """Write dataset.h for a float32 classifier. By default, export the entire dataset."""
    if not np.isfinite(np.float32(binary_threshold)):
        raise ValueError("binary_threshold must be finite.")

    samples, labels = collect_classification_samples(dataset, sample_count)
    output_dir.mkdir(parents=True, exist_ok=True)
    header = output_dir / "dataset.h"
    # Nine significant digits round-trip a float32 through the C++ compiler.
    with header.open("w") as file:
        file.write(
            "#pragma once\n#include <array>\n#include <cstddef>\n#include <cstdint>\n\nnamespace dataset {\n"
        )
        file.write(f"constexpr size_t sampleCount = {len(samples)};\n")
        file.write(f"constexpr size_t featureCount = {samples[0].size};\n")
        # A batch or channel axis of size one does not change flattened memory order.
        shape = [str(dim) for dim in samples[0].shape if dim != 1]
        file.write(f"constexpr std::array<int, {len(shape)}> featureShape = {{{', '.join(shape)}}};\n")
        file.write(f"constexpr float binaryThreshold = {binary_threshold:.8e}f;\n")
        file.write("constexpr uint32_t labels[sampleCount] = {")
        file.write(", ".join(map(str, labels)))
        file.write("};\nconstexpr float features[sampleCount][featureCount] = {\n")
        for sample in samples:
            file.write("    {" + ", ".join(f"{value:.8e}f" for value in sample.flat) + "},\n")
        file.write("};\n}\n")
    return header
