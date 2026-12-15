import math
import tomllib
from pathlib import Path

import pytest
from torchvision import transforms

from elasticai.explorer import get_path_to_pico_environment, get_path_to_project
from elasticai.explorer.explorer import Explorer
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import (
    CompilerParams,
    PicoCompiler,
)
from elasticai.explorer.platforms.deployment.device_communication import (
    PicoHost,
    SerialParams,
)
from elasticai.explorer.platforms.deployment.hw_manager import (
    Metric,
    PicoHWManager,
)
from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator
from elasticai.explorer.training import data
from elasticai.explorer.utils.data_utils import setup_mnist_for_cpp


class TestPicoDeploymentAndMeasurement:
    def setup_class(self):
        with open("./tests/system_tests/example_system_test_settings.toml", "rb") as f:
            config = tomllib.load(f)
        serial_params = SerialParams(config["PICO_DEVICE_PATH"])
        compiler_params = CompilerParams(
            library_path=Path("./code"),
            image_name="picobase",
            build_context=get_path_to_pico_environment(),
            path_to_dockerfile=get_path_to_pico_environment() / "Dockerfile.picobase",
        )  # <-- Configure this only if necessary.
        knowledge_repository = KnowledgeRepository()
        knowledge_repository.register_hw_platform(
            HWPlatform(
                PlatformID.PICO,
                "Pico with RP2040 MCU and 2MB control memory",
                LitertGenerator,
                PicoHWManager,
                PicoHost,
                PicoCompiler,
            )
        )
        self.pico_explorer = Explorer(knowledge_repository)
        self.pico_explorer.experiment_dir = get_path_to_project() / Path(
            "tests/system_tests/test_experiment"
        )
        self.pico_explorer._model_dir = get_path_to_project() / Path("tests/system_tests/samples")
        self.pico_explorer.choose_target_hw("pico", compiler_params, serial_params)
        self.model_name = "ts_model_0.tflite"

        metric_to_source = {
            Metric.ACCURACY: Path("code/measure_accuracy"),  # test relative path
            Metric.LATENCY: (
                get_path_to_pico_environment() / "code/measure_latency"
            ),  # test absolute path
        }
        transf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        path_to_dataset = get_path_to_project() / "data/mnist"
        path_to_deployable_dataset = get_path_to_project() / "data/cpp-mnist"

        setup_mnist_for_cpp(
            root_dir_mnist=path_to_dataset,
            root_dir_cpp_mnist=path_to_deployable_dataset,
            transf=transf,
        )

        self.dataset_spec = data.DatasetSpecification(
            dataset=data.MNISTWrapper(root=path_to_dataset, transform=transf),
            deployable_dataset_path=path_to_deployable_dataset,
        )
        self.pico_explorer.hw_setup_on_target(metric_to_source, self.dataset_spec)

    @pytest.mark.hardware
    def test_pico_accuracy_measurement(self):
        assert math.isclose(
            self.pico_explorer.run_measurement(Metric.ACCURACY, model_name=self.model_name)["Accuracy"][
                "value"
            ],
            78.516,
            abs_tol=0.01,
        )

    @pytest.mark.hardware
    def test_pico_latency_measurement(self):
        assert (
            type(
                self.pico_explorer.run_measurement(
                    Metric.LATENCY,
                    model_name=self.model_name,
                )["Latency"]["value"]
            )
            == int
        )
