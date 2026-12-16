import shutil
import tomllib
from pathlib import Path

import pytest

from elasticai.explorer import AccuracyMeasurement, Explorer
from elasticai.explorer.knowledge_repository import KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import PicoCompilerParams
from elasticai.explorer.platforms.deployment.device_communication import SerialParams
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.platforms.pico import create_pico_platform
from elasticai.explorer.training import data


@pytest.fixture(scope="class")
def pico_explorer(tmp_path_factory, pico_build_context):
    with Path(__file__).with_name("system_test_settings.toml").open("rb") as f:
        config = tomllib.load(f)
    board = PlatformID(config.get("PICO_BOARD", "pico"))
    serial_params = SerialParams(
        device_path=Path(config["PICO_DEVICE_PATH"]),
        serial_port=config.get("PICO_SERIAL_PORT", SerialParams.serial_port),
    )
    compiler_params = PicoCompilerParams(build_context=pico_build_context)
    knowledge_repository = KnowledgeRepository()
    knowledge_repository.register_hw_platform(create_pico_platform(board))
    explorer = Explorer(knowledge_repository)
    explorer.experiment_dir = tmp_path_factory.mktemp("pico-experiment")
    explorer.model_dir.mkdir()
    explorer.choose_target_hw(board, compiler_params, serial_params)

    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy"),  # test relative path
        Metric.LATENCY: (pico_build_context / "code/measure_latency"),  # test absolute path
    }
    explorer.hw_setup_on_target(metric_to_source)
    return explorer


@pytest.fixture(scope="class", params=["fp32", "int8"])
def pico_model(request, pico_explorer):
    if request.param == "int8":
        path, dataset = request.getfixturevalue("pico_int8_classifier")
        expected_accuracy = 75.0
    else:
        path = Path(__file__).parent / "samples/ts_model_0.tflite"
        dataset = request.getfixturevalue("mnist_test_dataset")
        expected_accuracy = 78.516

    shutil.copy(path, pico_explorer.model_dir)
    shutil.copy(path.with_suffix(".cpp"), pico_explorer.model_dir)
    pico_explorer.setup_accuracy_measurement(
        AccuracyMeasurement(dataset=data.DatasetSpecification(dataset), sample_count=256)
    )
    return path.name, expected_accuracy


@pytest.mark.hardware
class TestPicoDeploymentAndMeasurement:
    def test_pico_accuracy_measurement(self, pico_explorer, pico_model):
        model_name, expected_accuracy = pico_model
        accuracy = pico_explorer.run_measurement(Metric.ACCURACY, model_name=model_name)["Accuracy"]
        assert accuracy["unit"] == "percent", accuracy
        assert accuracy["value"] == pytest.approx(expected_accuracy, abs=0.01)

    def test_pico_latency_measurement(self, pico_explorer, pico_model):
        model_name, _ = pico_model
        latency = pico_explorer.run_measurement(Metric.LATENCY, model_name=model_name)["Latency"]
        assert latency["unit"] == "microseconds", latency
        assert isinstance(latency["value"], int)
        assert latency["value"] > 0
