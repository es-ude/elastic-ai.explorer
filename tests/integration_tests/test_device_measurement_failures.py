from pathlib import Path
from unittest.mock import Mock, call

import pandas as pd
import pytest
from torch import nn

from elasticai.explorer import Explorer, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID, UnsupportedModelError
from elasticai.explorer.platforms.deployment.compiler import FirmwareSizeError
from elasticai.explorer.platforms.deployment.device_communication import RemoteCommandError, SSHException
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.platforms.pico import create_pico_platform
from examples import example_helpers


@pytest.fixture
def explorer(tmp_path, monkeypatch):
    explorer = Explorer(KnowledgeRepository())
    explorer.target_hw_platform = create_pico_platform(PlatformID.PICO2)
    explorer.experiment_dir = tmp_path
    explorer.metric_dir.mkdir()
    explorer.model_dir.mkdir()
    (explorer.metric_dir / "metrics.json").write_text('[{"score": 1}, {"score": 2}]')
    (explorer.model_dir / "models.json").write_text('[{"width": 16}, {"width": 5}]')
    trainer = Mock()
    trainer.test.return_value = ({"accuracy": 0.75}, None)
    monkeypatch.setattr(example_helpers, "SupervisedTrainer", Mock(return_value=trainer))
    monkeypatch.setattr(explorer, "generate_for_hw_platform", Mock())
    monkeypatch.setattr(explorer, "run_measurement", Mock())
    return explorer


def measure(explorer, **kwargs):
    return example_helpers.measure_on_device(
        explorer,
        [nn.Linear(2, 16), nn.Linear(2, 5)],
        {Metric.ACCURACY: Path("accuracy"), Metric.LATENCY: Path("latency")},
        retrain_epochs=1,
        device="cpu",
        dataset_spec=Mock(),
        **kwargs,
    )


def test_failed_variants_do_not_shift_measurements_to_another_model(explorer, caplog):
    explorer.generate_for_hw_platform.side_effect = [None, RuntimeError("Cannot convert"), None, None]
    accuracy = {"Accuracy": {"unit": "percent", "value": 90}}
    latency = {"Latency": {"unit": "microseconds", "value": 30}}
    explorer.run_measurement.side_effect = [
        UnsupportedModelError("Too many inputs"),
        accuracy,
        latency,
        {"Accuracy": {"unit": "Error", "value": -1, "message": "Tensor allocation failed"}},
        latency,
    ]

    measure(
        explorer, model_suffix=".tflite", model_variants={"FP32": "full_precision", "INT8": "int8_static"}
    )

    results = pd.read_csv(explorer.experiment_dir / "experiment_data.csv")
    assert results["width"].tolist() == [16, 5]
    assert results["accuracy after retrain in %"].tolist() == [75, 75]
    assert "model_0_fp32.tflite on pico2" in caplog.text
    assert "Too many inputs" in results.at[0, "FP32 Model on device error"]
    assert "Cannot convert" in results.at[0, "INT8 Export on device error"]
    assert pd.isna(results.at[0, "FP32 Accuracy on device (percent)"])
    assert results.at[1, "FP32 Accuracy on device (percent)"] == 90
    assert "Tensor allocation failed" in results.at[1, "INT8 Accuracy on device error"]
    assert results.at[1, "INT8 Latency on device (microseconds)"] == 30
    assert explorer.run_measurement.call_args_list == [
        call(Metric.ACCURACY, "model_0_fp32.tflite"),
        call(Metric.ACCURACY, "model_1_fp32.tflite"),
        call(Metric.LATENCY, "model_1_fp32.tflite"),
        call(Metric.ACCURACY, "model_1_int8.tflite"),
        call(Metric.LATENCY, "model_1_int8.tflite"),
    ]


@pytest.mark.parametrize("failure", [FirmwareSizeError("Flash overflow"), RemoteCommandError("Failed")])
def test_metric_failure_keeps_successful_measurements(explorer, failure):
    explorer.run_measurement.side_effect = [
        {"Accuracy": {"unit": "percent", "value": 0}},
        failure,
        {"Accuracy": {"unit": "percent", "value": 80}},
        {"Latency": {"unit": "microseconds", "value": 40}},
    ]
    results = measure(explorer)
    assert results["Accuracy on device"].tolist() == [0, 80]
    assert str(failure) in results.at[0, "Latency on device error"]
    assert pd.isna(results.at[0, "Latency on device"])
    assert results.at[1, "Latency on device"] == 40


@pytest.mark.parametrize("failure", [SSHException("Connection failed"), ValueError("Missing dataset")])
def test_setup_and_connection_errors_propagate(explorer, failure):
    explorer.run_measurement.side_effect = failure
    with pytest.raises(type(failure), match=str(failure)):
        measure(explorer)


def test_no_compatible_models_still_saves_the_reasons(explorer):
    explorer.run_measurement.side_effect = UnsupportedModelError("Unsupported operator")
    measure(explorer)
    results = pd.read_csv(explorer.experiment_dir / "experiment_data.csv")
    assert results["Model on device error"].tolist() == ["pico2: Unsupported operator"] * 2
    assert explorer.run_measurement.call_count == 2
