import shutil
import tomllib
from pathlib import Path

import pytest
import torch
from torchvision.transforms import transforms

from elasticai.explorer import get_path_to_project, get_path_to_rbpi_environment
from elasticai.explorer.explorer import Explorer
from elasticai.explorer.hw_nas.estimators import LatencyEstimator
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import CompilerParams, RPICompiler
from elasticai.explorer.platforms.deployment.device_communication import (
    RPiHost,
    SSHParams,
)
from elasticai.explorer.platforms.deployment.hw_manager import (
    Metric,
    RPiHWManager,
)
from elasticai.explorer.platforms.generator.RPIGenerator import RPiGenerator
from elasticai.explorer.training import data
from tests.integration_tests.samples.sample_MLP import SampleMLP

MODEL_NAME = "ts_model_0.pt"


@pytest.fixture(scope="class")
def pi_explorer(tmp_path_factory):
    with open("./tests/system_tests/example_system_test_settings.toml", "rb") as f:
        config = tomllib.load(f)

    ssh_params = SSHParams(
        hostname=config["RPI_HOSTNAME"], username=config["RPI_USERNAME"]
    )  # <-- Set the credentials of your RPi
    compiler_params = CompilerParams()
    knowledge_repository = KnowledgeRepository()
    knowledge_repository.register_hw_platform(
        HWPlatform(
            PlatformID.RPI5,
            "Raspberry PI 5 with A76 processor and 8GB RAM",
            RPiGenerator,
            RPiHWManager,
            RPiHost,
            RPICompiler,
        )
    )
    explorer = Explorer(knowledge_repository)
    explorer.experiment_dir = tmp_path_factory.mktemp("pi-experiment")
    explorer.model_dir.mkdir()
    samples = Path(__file__).parent / "samples"
    shutil.copyfile(samples / MODEL_NAME, explorer.model_dir / MODEL_NAME)
    explorer.choose_target_hw(
        PlatformID.RPI5, communication_params=ssh_params, compiler_params=compiler_params
    )
    transf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    path_to_dataset = get_path_to_project() / "data/mnist"
    dataset = data.MNISTWrapper(path_to_dataset, transform=transf)
    # RPiHWManager creates the deployment archive beside the dataset directory.
    staged_dataset = shutil.copytree(path_to_dataset, explorer.experiment_dir / "mnist")
    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy_mnist.cpp"),  # test relative path
        Metric.LATENCY: (
            get_path_to_rbpi_environment() / Path("code/measure_latency.cpp")
        ),  # test absolute path
    }
    explorer.hw_setup_on_target(
        metric_to_source,
        data.DatasetSpecification(dataset=dataset, deployable_dataset_path=staged_dataset),
    )

    return explorer


class TestDeploymentAndMeasurement:
    @pytest.mark.hardware
    def test_pi_accuracy_measurement(self, pi_explorer):
        assert (
            type(pi_explorer.run_measurement(Metric.ACCURACY, model_name=MODEL_NAME)["Accuracy"]["value"])
            == float
        )

    @pytest.mark.hardware
    def test_pi_latency_measurement(self, pi_explorer):
        assert (
            type(
                pi_explorer.run_measurement(
                    Metric.LATENCY,
                    model_name=MODEL_NAME,
                )["Latency"]["value"]
            )
            == int
        )


class TestLatencyEstimator:
    def setup_class(self):
        with open("./tests/system_tests/system_test_settings.toml", "rb") as f:
            config = tomllib.load(f)

        ssh_params = SSHParams(hostname=config["RPI_HOSTNAME"], username=config["RPI_USERNAME"])
        compiler_params = CompilerParams()

        host = RPiHost(ssh_params)
        compiler = RPICompiler(compiler_params, target_platform=PlatformID.RPI5)
        self.hw_manager = RPiHWManager(host, compiler)
        self.generator = RPiGenerator()

        self.hw_manager.install_code_on_target(
            get_path_to_rbpi_environment() / "code/measure_latency.cpp",
            Metric.LATENCY,
        )

        self.data_sample = torch.ones(1, 1, 28, 28)

    @pytest.mark.hardware
    def test_latency_estimator_returns_int_latency(self, tmp_path):
        model = SampleMLP(input_dim=28 * 28)
        estimator = LatencyEstimator(
            hw_manager=self.hw_manager,
            generator=self.generator,
            model_output_path=tmp_path / "test_model.pt",
            data_sample=self.data_sample,
        )
        latency, intermediates = estimator.estimate(model)
        assert isinstance(latency, int)
        assert intermediates == []
