from pathlib import Path
from unittest.mock import Mock, create_autospec

import pytest
import torch
from torch.utils.data import TensorDataset

from elasticai.explorer import AccuracyMeasurement, Explorer, KnowledgeRepository
from elasticai.explorer.platforms.deployment.hw_manager import (
    HWManager,
    Metric,
    PicoHWManager,
    RPiHWManager,
)
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.training.data import DatasetSpecification


@pytest.fixture
def evaluation():
    return DatasetSpecification(TensorDataset(torch.ones(300, 3), torch.arange(300) % 2))


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_sample_count_must_be_a_positive_integer(evaluation, count):
    with pytest.raises(ValueError, match="sample_count"):
        AccuracyMeasurement(evaluation, sample_count=count)


def test_binary_threshold_must_be_finite(evaluation):
    with pytest.raises(ValueError, match="binary_threshold"):
        AccuracyMeasurement(evaluation, binary_threshold=float("nan"))


def test_setup_requires_a_selected_device(evaluation):
    explorer = Explorer(KnowledgeRepository())
    with pytest.raises(RuntimeError, match="choose_target_hw"):
        explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation))


@pytest.mark.parametrize("metric", [Metric.LATENCY, Metric.ACCURACY])
def test_hardware_setup_only_registers_the_measurement_program(metric):
    explorer = Explorer(KnowledgeRepository())
    manager = create_autospec(HWManager, instance=True)
    explorer.hw_manager = manager
    source = Path("code") / f"measure_{metric.name.lower()}"
    explorer.hw_setup_on_target({metric: source})
    manager.install_code_on_target.assert_called_once_with(source, metric)
    manager.install_dataset_on_target.assert_not_called()
    manager.setup_accuracy_measurement.assert_not_called()


def test_pico_accuracy_uses_current_settings_only_when_measured(
    tmp_path, pico_build_context, evaluation, monkeypatch
):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.model_dir.mkdir()
    (explorer.model_dir / "classifier.cpp").write_text("// model")
    host = Mock()
    host.put_file.return_value = "{}"
    explorer.hw_manager = PicoHWManager(host, Mock(context_path=pico_build_context))
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ["ADD"])
    header = pico_build_context / "code/data/dataset.h"
    explorer.hw_setup_on_target(
        {Metric.LATENCY: Path("code/measure_latency"), Metric.ACCURACY: Path("code/measure_accuracy")}
    )
    with pytest.raises(ValueError, match="setup_accuracy_measurement"):
        explorer.run_measurement(Metric.ACCURACY, "classifier.tflite")

    explorer.setup_accuracy_measurement(
        AccuracyMeasurement(evaluation, sample_count=3, binary_threshold=0.0)
    )
    explorer.run_measurement(Metric.LATENCY, "classifier.tflite")
    assert not header.exists()
    explorer.run_measurement(Metric.ACCURACY, "classifier.tflite")
    assert "sampleCount = 3;" in header.read_text()
    assert "binaryThreshold = 0.00000000e+00f;" in header.read_text()

    explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation))
    explorer.run_measurement(Metric.ACCURACY, "classifier.tflite")
    assert "sampleCount = 256;" in header.read_text()
    assert "binaryThreshold = 5.00000000e-01f;" in header.read_text()


def test_pico_rejects_overrides_for_prepared_headers(tmp_path, evaluation):
    evaluation.deployable_dataset_path = tmp_path
    manager = PicoHWManager(Mock(), Mock(context_path=tmp_path))
    with pytest.raises(ValueError, match="dataset.h"):
        manager.setup_accuracy_measurement(AccuracyMeasurement(evaluation, sample_count=1))


def test_pi_passes_sample_limit_only_to_accuracy_and_resets_to_full_split(tmp_path, evaluation):
    evaluation.deployable_dataset_path = tmp_path / "mnist"
    evaluation.deployable_dataset_path.mkdir()
    host = Mock()
    host.run_command.return_value = "{}"
    explorer = Explorer(KnowledgeRepository())
    explorer.hw_manager = RPiHWManager(host, Mock())
    explorer.hw_setup_on_target(
        {
            Metric.LATENCY: Path("code/measure_latency.cpp"),
            Metric.ACCURACY: Path("code/measure_accuracy_mnist.cpp"),
        }
    )
    explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation, sample_count=65))
    explorer.run_measurement(Metric.ACCURACY, "model.pt")
    host.run_command.assert_called_with("./measure_accuracy_mnist model.pt 65")
    explorer.run_measurement(Metric.LATENCY, "model.pt")
    host.run_command.assert_called_with("./measure_latency model.pt")

    explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation))
    explorer.run_measurement(Metric.ACCURACY, "model.pt")
    host.run_command.assert_called_with("./measure_accuracy_mnist model.pt")
