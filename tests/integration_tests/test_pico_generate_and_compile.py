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
    PicoHWManager,
)
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator
from elasticai.explorer.training.data import DatasetSpecification, MNISTWrapper
from elasticai.explorer.utils.data_utils import setup_mnist_for_cpp
from tests.integration_tests.samples import sample_MLP


@pytest.mark.hardware
class TestPicoGenerateAndCompile:
    @pytest.fixture(autouse=True)
    def setup_explorer(self, tmp_path, pico_build_context):
        with open(
            get_path_to_project() / Path("tests/system_tests/system_test_settings.toml"),
            "rb",
        ) as f:
            data = tomllib.load(f)
        self.serial_params = SerialParams(device_path=data["PICO_DEVICE_PATH"])
        self.compiler_params = CompilerParams(
            library_path=Path("./code"),
            image_name="picobase",
            build_context=pico_build_context,
            path_to_dockerfile=pico_build_context / "Dockerfile.picobase",
        )  # <-- Configure this only if necessary.
        knowledge_repository = KnowledgeRepository()
        knowledge_repository.register_hw_platform(
            HWPlatform(
                PlatformID.PICO,
                "Pico mit RP2040",
                LitertGenerator,
                PicoHWManager,
                PicoHost,
                PicoCompiler,
            )
        )
        self.pico_explorer = Explorer(knowledge_repository)
        self.pico_explorer.experiment_dir = tmp_path
        self.pico_explorer.model_dir.mkdir()
        self.model_name = "model"

        self.pico_explorer.choose_target_hw("pico", self.compiler_params, self.serial_params)
        transf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        path_to_dataset = get_path_to_project() / "data/mnist"
        path_to_deployable_dataset = pico_build_context / "code/data"

        setup_mnist_for_cpp(
            root_dir_mnist=path_to_dataset,
            root_dir_cpp_mnist=path_to_deployable_dataset,
            transf=transf,
        )

        self.dataset_spec = DatasetSpecification(
            dataset=MNISTWrapper(path_to_dataset, transform=transf),
            deployable_dataset_path=path_to_deployable_dataset,
        )

    def test_generate_for_hw_platform(self):
        model = sample_MLP.SampleMLP(28 * 28)

        self.pico_explorer.generate_for_hw_platform(
            model=model, model_name=self.model_name, dataset_spec=self.dataset_spec
        )
        assert (self.pico_explorer.model_dir / "model.tflite").is_file()
        assert (self.pico_explorer.model_dir / "model.cpp").is_file()

    def test_pico_docker_compile(self, pico_build_context):
        compiler = PicoCompiler(compiler_params=self.compiler_params)
        executable = compiler.compile_code(Path("code/measure_accuracy"))
        assert executable == pico_build_context / "bin" / "measure_accuracy.uf2"
        assert executable.is_file()

    def test_tflite_to_resolver(self):
        model = sample_MLP.SampleMLP(28 * 28)
        self.pico_explorer.generate_for_hw_platform(
            model=model, model_name=self.model_name, dataset_spec=self.dataset_spec
        )
        sample_model_path = self.pico_explorer.model_dir / (self.model_name + ".tflite")
        tflite_to_resolver.generate_resolver_h(
            sample_model_path, self.pico_explorer.experiment_dir / "resolver_ops.h"
        )

        assert (self.pico_explorer.experiment_dir / "resolver_ops.h").is_file()
