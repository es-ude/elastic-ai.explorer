from importlib.util import find_spec
from pathlib import Path
from unittest.mock import create_autospec

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision import transforms

from elasticai.explorer import get_path_to_project
from elasticai.explorer.explorer import Explorer
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import CompilerParams, PicoCompiler
from elasticai.explorer.platforms.deployment.device_communication import PicoHost, SerialParams
from elasticai.explorer.platforms.deployment.hw_manager import Metric, PicoHWManager
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator
from elasticai.explorer.training.data import BaseDataset, DatasetSpecification
from elasticai.explorer.utils.data_utils import setup_mnist_for_cpp
from tests.integration_tests.samples.sample_MLP import SampleMLP

pytestmark = pytest.mark.skipif(find_spec("litert_torch") is None, reason="Install the pico group")


@pytest.fixture
def pico_explorer(tmp_path):
    repository = KnowledgeRepository()
    repository.register_hw_platform(
        HWPlatform(
            PlatformID.PICO,
            "Pico RP2040",
            LitertGenerator,
            PicoHWManager,
            PicoHost,
            create_autospec(PicoCompiler),
        )
    )
    explorer = Explorer(repository)
    explorer.experiment_dir = tmp_path
    explorer.choose_target_hw(PlatformID.PICO, CompilerParams(), SerialParams(tmp_path))
    return explorer


def test_generate_for_hw_platform(pico_explorer):
    images = torch.randn(2, 3, 8, 10)
    dataset = TensorDataset(images, torch.tensor([0, 1]))
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(192, 2)).eval()
    converted = pico_explorer.generate_for_hw_platform(model, "rgb.tflite", DatasetSpecification(dataset))

    sample = images[:1]
    np.testing.assert_allclose(converted(sample), model(sample).detach().numpy(), atol=1e-5)
    assert (pico_explorer.model_dir / "rgb.tflite").is_file()
    assert (pico_explorer.model_dir / "rgb.cpp").is_file()


class UnlabelledSignals(BaseDataset):
    def __len__(self):
        return 2

    def __getitem__(self, idx):
        return np.arange(16, dtype=np.float32).reshape(2, 8) + idx


def test_unlabelled_signal_keeps_both_channels(pico_explorer):
    dataset = UnlabelledSignals()
    model = nn.Conv1d(2, 3, 3).eval()
    converted = pico_explorer.generate_for_hw_platform(model, "signal", DatasetSpecification(dataset))
    sample = torch.from_numpy(dataset[0]).unsqueeze(0)
    np.testing.assert_allclose(converted(sample), model(sample).detach().numpy(), atol=1e-5)


def test_custom_input_bypasses_dataset_inference(pico_explorer):
    empty = DatasetSpecification(TensorDataset(torch.empty(0, 3)))
    model = nn.Linear(3, 2)
    with pytest.raises(ValueError, match="empty dataset"):
        pico_explorer.generate_for_hw_platform(model, "linear", empty)

    batch = torch.ones(4, 3)
    converted = pico_explorer.generate_for_hw_platform(model, "linear", empty, input_sample=batch)
    np.testing.assert_allclose(converted(batch), model(batch).detach().numpy(), atol=1e-5)


def test_tflite_to_resolver(pico_explorer):
    dataset = TensorDataset(torch.randn(2, 5))
    pico_explorer.generate_for_hw_platform(SampleMLP(5), "model", DatasetSpecification(dataset))
    resolver = pico_explorer.experiment_dir / "resolver_ops.h"
    tflite_to_resolver.generate_resolver_h(pico_explorer.model_dir / "model.tflite", resolver)
    assert "AddFullyConnected()" in resolver.read_text()


@pytest.mark.hardware
def test_pico_docker_compile(pico_build_context):
    params = CompilerParams(
        library_path=Path("./code"),
        image_name="picobase",
        build_context=pico_build_context,
        path_to_dockerfile=pico_build_context / "Dockerfile.picobase",
    )
    setup_mnist_for_cpp(
        root_dir_mnist=get_path_to_project() / "data/mnist",
        root_dir_cpp_mnist=pico_build_context / "code/data",
        transf=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
    )
    # Compile a real export in place of the base image's placeholder model.
    model_path = pico_build_context / "code/data/model.tflite"
    LitertGenerator().generate(SampleMLP(28 * 28), model_path, torch.zeros(1, 1, 28, 28))
    tflite_to_resolver.generate_resolver_h(
        model_path, pico_build_context / "code/measure_accuracy/resolver_ops.h"
    )
    compiler = PicoCompiler(compiler_params=params)
    executable = compiler.compile_code(Path("code/measure_accuracy"))
    assert executable == pico_build_context / "bin" / "measure_accuracy.uf2"
    assert executable.is_file()


@pytest.mark.hardware
def test_pico_latency_compiles_without_dataset(pico_build_context, tmp_path):
    class RegressionModel(nn.Module):
        def forward(self, features, offset):
            return features.mean(dim=1, keepdim=True) + offset

    model_path = tmp_path / "regression.tflite"
    LitertGenerator().generate(RegressionModel(), model_path, (torch.ones(1, 12), torch.ones(1, 1)))
    compiler = PicoCompiler(
        CompilerParams(
            library_path=Path("code"),
            image_name="picobase",
            build_context=pico_build_context,
            path_to_dockerfile=pico_build_context / "Dockerfile.picobase",
        )
    )
    host = create_autospec(PicoHost, instance=True)
    host.put_file.return_value = '{"Latency":{"value":42,"unit":"microseconds"}}'
    manager = PicoHWManager(host, compiler)
    manager.install_code_on_target(Path("code/measure_latency"), Metric.LATENCY)
    manager.measure_metric(Metric.LATENCY, model_path)

    executable = pico_build_context / "bin/measure_latency.uf2"
    assert executable.stat().st_size > 0
    host.put_file.assert_called_once_with(executable, None)
