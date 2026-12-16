"""Defaults for embedding a classification dataset in Pico firmware."""

from pathlib import Path

from torch.utils.data import Dataset

from elasticai.explorer.platforms.generator.cpp_dataset import export_dataset_for_cpp

DEFAULT_SAMPLE_COUNT = 256


def export_dataset_for_pico(
    dataset: Dataset, output_dir: Path, sample_count: int | None = None, *, binary_threshold: float = 0.5
) -> Path:
    """Limit the embedded dataset to conserve flash. Use a threshold of zero for binary logits."""
    if sample_count is None:
        sample_count = DEFAULT_SAMPLE_COUNT
    return export_dataset_for_cpp(dataset, output_dir, sample_count, binary_threshold=binary_threshold)
