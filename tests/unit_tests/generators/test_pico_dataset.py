from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.utils.data import Subset, TensorDataset

from elasticai.explorer.platforms.deployment.hw_manager import Metric, PicoHWManager
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.cpp_dataset import (
    collect_classification_samples,
    export_dataset_for_cpp,
)
from elasticai.explorer.platforms.generator.pico_dataset import export_dataset_for_pico
from elasticai.explorer.training.data import DatasetSpecification


def test_only_pico_caps_the_export_by_default(tmp_path):
    dataset = TensorDataset(torch.arange(270).reshape(270, 1), torch.zeros(270, dtype=torch.long))
    full = export_dataset_for_cpp(dataset, tmp_path / "cpp")
    embedded = export_dataset_for_pico(dataset, tmp_path / "pico")
    assert "sampleCount = 270;" in full.read_text()
    assert "sampleCount = 256;" in embedded.read_text()
    assert (
        export_dataset_for_pico(dataset, tmp_path / "large", sample_count=270).read_bytes()
        == full.read_bytes()
    )


def test_selection_reuses_dataset_order_without_creating_a_header():
    dataset = TensorDataset(torch.arange(24).reshape(3, 2, 4), torch.tensor([2, 1, 0]))
    samples, labels = collect_classification_samples(Subset(dataset, [2, 0]))
    np.testing.assert_array_equal(samples, dataset.tensors[0][[2, 0]].numpy())
    np.testing.assert_array_equal(labels, [0, 2])


def test_export_preserves_sensor_channels_and_sample_order(tmp_path):
    signals = torch.arange(24, dtype=torch.float64).reshape(3, 4, 2).transpose(1, 2)
    dataset = TensorDataset(signals, torch.tensor([2, 0, 1]))
    header = export_dataset_for_pico(dataset, tmp_path, sample_count=2).read_text()

    assert "sampleCount = 2;" in header
    assert "featureCount = 8;" in header
    assert "labels[sampleCount] = {2, 0}" in header
    rows = [
        line.strip()[1:-2].replace("f", "") for line in header.splitlines() if line.startswith("    {")
    ]
    actual = [np.fromstring(row, dtype=np.float32, sep=",") for row in rows]
    np.testing.assert_array_equal(actual, signals[:2].reshape(2, 8).numpy())


def test_short_dataset_uses_actual_length_and_accepts_numpy_scalars(tmp_path):
    dataset = [(np.array([0.25, -0.5]), np.int64(1))]
    header = export_dataset_for_pico(dataset, tmp_path, binary_threshold=0).read_text()
    assert "sampleCount = 1;" in header
    assert "featureCount = 2;" in header
    assert "binaryThreshold = 0.00000000e+00f;" in header


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        ([], "empty dataset"),
        ([torch.zeros(3)], "class_index"),
        ([([1], 0), ([[2]], 1)], "same input shape"),
        ([([float("nan")], 0)], "finite features"),
        ([([], 1)], "non-empty"),
        ([([1], -1)], "class index"),
        ([([1], 0.7)], "class index"),
        ([([1], [1, 0])], "class index"),
    ],
)
def test_invalid_dataset_is_rejected_before_writing_header(tmp_path, dataset, message):
    with pytest.raises(ValueError, match=message):
        export_dataset_for_pico(dataset, tmp_path)
    assert not (tmp_path / "dataset.h").exists()


def test_accuracy_dataset_is_staged_only_when_needed(tmp_path, pico_build_context, monkeypatch):
    compiler = Mock(context_path=pico_build_context, resolver_methods={"ADD": "AddAdd"})
    host = Mock()
    host.put_file.return_value = "{}"
    manager = PicoHWManager(host, compiler)
    manager.install_code_on_target(pico_build_context / "code/measure_latency", Metric.LATENCY)
    manager.install_code_on_target(pico_build_context / "code/measure_accuracy", Metric.ACCURACY)
    model = tmp_path / "model.tflite"
    model.with_suffix(".cpp").write_text("// model")
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ["ADD"])
    header = pico_build_context / "code/data/dataset.h"

    manager.install_dataset_on_target(DatasetSpecification(TensorDataset(torch.zeros(2, 3))))
    manager.measure_metric(Metric.LATENCY, model)
    assert not header.exists()
    with pytest.raises(ValueError, match="class_index"):
        manager.measure_metric(Metric.ACCURACY, model)
    compiler.compile_code.assert_called_once()

    dataset = TensorDataset(torch.ones(3, 4), torch.tensor([1, 0, 1]))
    manager.install_dataset_on_target(DatasetSpecification(Subset(dataset, range(2))))
    manager.measure_metric(Metric.ACCURACY, model)
    assert "sampleCount = 2;" in header.read_text()

    prepared = export_dataset_for_pico(dataset, tmp_path, sample_count=1)
    manager.install_dataset_on_target(DatasetSpecification(dataset, deployable_dataset_path=tmp_path))
    manager.measure_metric(Metric.ACCURACY, model)
    assert header.read_bytes() == prepared.read_bytes()
