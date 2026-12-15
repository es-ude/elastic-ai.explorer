import math
import shutil
import tomllib
from pathlib import Path

import pytest
from torchvision import transforms

from elasticai.explorer import get_path_to_project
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

MODEL_NAME = "ts_model_0.tflite"


@pytest.fixture(scope="class")
def pico_explorer(tmp_path_factory, pico_build_context):
    with open("./tests/system_tests/example_system_test_settings.toml", "rb") as f:
        config = tomllib.load(f)
    serial_params = SerialParams(config["PICO_DEVICE_PATH"])
    compiler_params = CompilerParams(
        library_path=Path("./code"),
        image_name="picobase",
        build_context=pico_build_context,
        path_to_dockerfile=pico_build_context / "Dockerfile.picobase",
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
    explorer = Explorer(knowledge_repository)
    explorer.experiment_dir = tmp_path_factory.mktemp("pico-experiment")
    explorer.model_dir.mkdir()
    samples = Path(__file__).parent / "samples"
    shutil.copyfile(samples / MODEL_NAME, explorer.model_dir / MODEL_NAME)
    cpp_name = Path(MODEL_NAME).with_suffix(".cpp")
    shutil.copyfile(samples / cpp_name, explorer.model_dir / cpp_name)
    explorer.choose_target_hw(PlatformID.PICO, compiler_params, serial_params)

    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy"),  # test relative path
        Metric.LATENCY: (pico_build_context / "code/measure_latency"),  # test absolute path
    }
    transf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    path_to_dataset = get_path_to_project() / "data/mnist"
    path_to_deployable_dataset = explorer.experiment_dir / "cpp-mnist"

    setup_mnist_for_cpp(
        root_dir_mnist=path_to_dataset,
        root_dir_cpp_mnist=path_to_deployable_dataset,
        transf=transf,
    )

    dataset_spec = data.DatasetSpecification(
        dataset=data.MNISTWrapper(root=path_to_dataset, transform=transf),
        deployable_dataset_path=path_to_deployable_dataset,
    )
    explorer.hw_setup_on_target(metric_to_source, dataset_spec)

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
        assert (
            type(
                pico_explorer.run_measurement(
                    Metric.LATENCY,
                    model_name=MODEL_NAME,
                )["Latency"]["value"]
            )
            == int
        )
