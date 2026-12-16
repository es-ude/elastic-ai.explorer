import math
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

MODEL_NAME = "ts_model_0.tflite"


@pytest.fixture(scope="class")
def pico_explorer(tmp_path_factory, pico_build_context, mnist_test_dataset):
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
    samples = Path(__file__).parent / "samples"
    shutil.copyfile(samples / MODEL_NAME, explorer.model_dir / MODEL_NAME)
    cpp_name = Path(MODEL_NAME).with_suffix(".cpp")
    shutil.copyfile(samples / cpp_name, explorer.model_dir / cpp_name)
    explorer.choose_target_hw(board, compiler_params, serial_params)

    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy"),  # test relative path
        Metric.LATENCY: (pico_build_context / "code/measure_latency"),  # test absolute path
    }
    explorer.hw_setup_on_target(metric_to_source)
    explorer.setup_accuracy_measurement(
        AccuracyMeasurement(dataset=data.DatasetSpecification(mnist_test_dataset), sample_count=256)
    )

    return explorer


class TestPicoDeploymentAndMeasurement:
    @pytest.mark.hardware
    def test_pico_accuracy_measurement(self, pico_explorer):
        assert math.isclose(
            pico_explorer.run_measurement(Metric.ACCURACY, model_name=MODEL_NAME)["Accuracy"]["value"],
            78.516,
            abs_tol=0.01,
        )

    @pytest.mark.hardware
    def test_pico_latency_measurement(self, pico_explorer):
        latency = pico_explorer.run_measurement(Metric.LATENCY, model_name=MODEL_NAME)["Latency"]
        assert latency["unit"] == "microseconds"
        assert isinstance(latency["value"], int)
        assert latency["value"] > 0
