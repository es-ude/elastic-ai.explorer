from pathlib import Path
from unittest.mock import Mock, create_autospec

import pytest
import serial
import torch
from torch.utils.data import Subset, TensorDataset

from elasticai.explorer import AccuracyMeasurement, Explorer, KnowledgeRepository
from elasticai.explorer.platforms.deployment import device_communication
from elasticai.explorer.platforms.deployment.device_communication import PicoHost, SerialParams
from elasticai.explorer.platforms.deployment.hw_manager import (
    HWManager,
    Metric,
    PicoHWManager,
    RPiHWManager,
)
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.rpi_dataset import export_dataset_for_rpi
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


def test_missing_pico_volume_stops_waiting(tmp_path):
    host = PicoHost(SerialParams(tmp_path / "missing"))
    host.timeout_s = 0
    with pytest.raises(TimeoutError, match="BOOTSEL"):
        host.put_file(tmp_path / "model.uf2", None)


def test_pico_reads_early_firmware_errors(tmp_path, monkeypatch, caplog):
    port = tmp_path / "serial"
    port.touch()
    host = PicoHost(SerialParams(tmp_path, str(port)))
    sleep = Mock()
    monkeypatch.setattr(device_communication.time, "sleep", sleep)
    connection = Mock()
    result = b'{"Accuracy":{"value":-1,"unit":"Error","message":"Tensor allocation failed"}}'
    connection.readline.side_effect = [
        b"num_inputs <= kMaxInputNum was not true",
        result,
        b"Resetting",
        serial.SerialException("disconnected"),
    ]
    host._wait_for_pico(str(port))
    sleep.assert_not_called()
    assert host._read_serial_once(connection) == result.decode()
    assert "kMaxInputNum" in caplog.text


def test_pico_accuracy_uses_current_settings_only_when_measured(
    tmp_path, pico_build_context, evaluation, monkeypatch
):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.model_dir.mkdir()
    (explorer.model_dir / "classifier.cpp").write_text("// model")
    host = Mock()
    host.put_file.return_value = "{}"
    compiler = Mock(context_path=pico_build_context, resolver_methods={"ADD": "AddAdd"})
    explorer.hw_manager = PicoHWManager(host, compiler)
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


def test_pi_uploads_only_selected_samples_and_reuses_them_across_models(tmp_path):
    features = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    labels = torch.tensor([1, 0, 0, 1])
    dataset = TensorDataset(features, labels)
    evaluation = DatasetSpecification(Subset(dataset, [2, 0, 1]))
    uploads = []

    def upload(path, destination):
        if path.name == "evaluation.bin":
            uploads.append(torch.load(path, weights_only=True))

    host = Mock()
    host.put_file.side_effect = upload
    host.run_command.return_value = '{"Accuracy": {"value": 94.8, "unit": "percent"}}'
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.hw_manager = RPiHWManager(host, Mock())
    explorer.hw_setup_on_target(
        {
            Metric.LATENCY: Path("code/measure_latency.cpp"),
            Metric.ACCURACY: Path("code/measure_accuracy.cpp"),
        }
    )
    explorer.setup_accuracy_measurement(
        AccuracyMeasurement(evaluation, sample_count=2, binary_threshold=0.0)
    )
    for model in ("model.pt", "other.pt"):
        result = explorer.run_measurement(Metric.ACCURACY, model)
        assert result["Accuracy"] == {"value": 94.8, "unit": "percent"}
        host.run_command.assert_called_with(f"./measure_accuracy {model} evaluation.bin")
    host.run_command.return_value = '{"Latency": {"value": 30, "unit": "microseconds"}}'
    explorer.run_measurement(Metric.LATENCY, "model.pt")
    host.run_command.assert_called_with("./measure_latency model.pt")

    assert len(uploads) == 1
    torch.testing.assert_close(uploads[0], (features[[2, 0]], labels[[2, 0]], 0.0))
    explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation))
    torch.testing.assert_close(uploads[1], (features[[2, 0, 1]], labels[[2, 0, 1]], 0.5))


def test_pi_accepts_pre_exported_data_without_reapplying_options(tmp_path, evaluation):
    archive = export_dataset_for_rpi(evaluation.dataset, tmp_path, sample_count=5)
    evaluation.deployable_dataset_path = tmp_path
    host = Mock()
    manager = RPiHWManager(host, Mock())
    manager.setup_accuracy_measurement(AccuracyMeasurement(evaluation))
    host.put_file.assert_called_once_with(archive, ".")
    with pytest.raises(ValueError, match="evaluation.bin"):
        manager.setup_accuracy_measurement(AccuracyMeasurement(evaluation, sample_count=1))
