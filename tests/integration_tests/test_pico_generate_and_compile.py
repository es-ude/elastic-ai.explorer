from importlib.util import find_spec
from pathlib import Path
from struct import unpack_from
from unittest.mock import create_autospec

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from elasticai.explorer import AccuracyMeasurement, Explorer
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import (
    CompilerParams,
    PicoCompiler,
    PicoCompilerParams,
)
from elasticai.explorer.platforms.deployment.device_communication import PicoHost, SerialParams
from elasticai.explorer.platforms.deployment.hw_manager import Metric, PicoHWManager
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator
from elasticai.explorer.platforms.generator.pico_dataset import export_dataset_for_pico
from elasticai.explorer.training.data import BaseDataset, DatasetSpecification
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


@pytest.fixture(params=[PlatformID.PICO, PlatformID.PICO2])
def pico_compiler(request, pico_build_context):
    compiler = PicoCompiler(PicoCompilerParams(build_context=pico_build_context), request.param)
    assert compiler.board == request.param.value
    return compiler


def assert_firmware_for_board(path, board):
    # UF2 block headers carry the SDK's RP2040 or RP2350 Arm Secure family ID.
    family = {"pico": 0xE48BFF56, "pico2": 0xE48BFF59}
    data = path.read_bytes()
    assert data and len(data) % 512 == 0
    families = {unpack_from("<I", data, offset + 28)[0] for offset in range(0, len(data), 512)}
    assert families.intersection(family.values()) == {family[board]}


@pytest.mark.hardware
def test_pico_docker_compile(pico_build_context, pico_compiler, mnist_test_dataset):
    export_dataset_for_pico(mnist_test_dataset, pico_build_context / "code/data")
    model_path = pico_build_context / "code/data/model.tflite"
    LitertGenerator().generate(SampleMLP(28 * 28), model_path, torch.zeros(1, 1, 28, 28))
    tflite_to_resolver.generate_resolver_h(
        model_path, pico_build_context / "code/measure_accuracy/resolver_ops.h"
    )
    executable = pico_compiler.compile_code(Path("code/measure_accuracy"))
    assert executable == pico_build_context / "bin" / pico_compiler.board / "measure_accuracy.uf2"
    assert_firmware_for_board(executable, pico_compiler.board)


@pytest.mark.hardware
def test_pico_latency_compiles_without_dataset(pico_build_context, pico_compiler, tmp_path):
    class RegressionModel(nn.Module):
        def forward(self, features, offset):
            return features.mean(dim=1, keepdim=True) + offset

    model_path = tmp_path / "regression.tflite"
    LitertGenerator().generate(RegressionModel(), model_path, (torch.ones(1, 12), torch.ones(1, 1)))
    host = create_autospec(PicoHost, instance=True)
    host.put_file.return_value = '{"Latency":{"value":42,"unit":"microseconds"}}'
    manager = PicoHWManager(host, pico_compiler)
    manager.install_code_on_target(Path("code/measure_latency"), Metric.LATENCY)
    manager.measure_metric(Metric.LATENCY, model_path)

    executable = pico_build_context / "bin" / pico_compiler.board / "measure_latency.uf2"
    assert_firmware_for_board(executable, pico_compiler.board)
    host.put_file.assert_called_once_with(executable, None)


@pytest.mark.hardware
@pytest.mark.parametrize("shape, outputs", [((2, 8), 3), ((5,), 1)], ids=["sensor", "tabular"])
def test_pico_accuracy_compiles_with_custom_dataset(
    pico_build_context, pico_compiler, tmp_path, shape, outputs
):
    features = torch.randn(4, *shape)
    dataset = TensorDataset(features, torch.tensor([0, 1, 0, 1]))
    model = nn.Sequential(nn.Flatten(), nn.Linear(features[0].numel(), outputs))
    if outputs == 1:
        model.append(nn.Sigmoid())
    model_path = tmp_path / "classification.tflite"
    LitertGenerator().generate(model, model_path, features[:1])

    host = create_autospec(PicoHost, instance=True)
    host.put_file.return_value = '{"Accuracy":{"value":75.0,"unit":"percent"}}'
    manager = PicoHWManager(host, pico_compiler)
    manager.setup_accuracy_measurement(AccuracyMeasurement(DatasetSpecification(dataset), sample_count=3))
    manager.install_code_on_target(pico_build_context / "code/measure_accuracy", Metric.ACCURACY)
    manager.measure_metric(Metric.ACCURACY, model_path)

    header = (pico_build_context / "code/data/dataset.h").read_text()
    assert "sampleCount = 3;" in header
    assert f"featureCount = {features[0].numel()};" in header
    executable = pico_build_context / "bin" / pico_compiler.board / "measure_accuracy.uf2"
    assert_firmware_for_board(executable, pico_compiler.board)
    host.put_file.assert_called_once_with(executable, None)
