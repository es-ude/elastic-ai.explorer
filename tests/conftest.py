import logging
from shutil import copytree, ignore_patterns

import pytest


def pytest_sessionstart(session):
    logging.getLogger("optuna").setLevel(logging.WARNING)
    logging.getLogger("explorer").setLevel(logging.WARNING)


@pytest.fixture(scope="class")
def pico_build_context(tmp_path_factory):
    from elasticai.explorer import get_path_to_pico_environment

    return copytree(
        get_path_to_pico_environment(),
        tmp_path_factory.mktemp("pico-build") / "pico",
        ignore=ignore_patterns("bin", "model.cpp", "dataset.h", "mnist_*.h", "resolver_ops.h"),
    )


@pytest.fixture(scope="session")
def pico_int8_classifier(tmp_path_factory):
    import tflite
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset

    from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator

    pytest.importorskip("litert_torch")
    # Opposite weights classify the direction of a ramp. The last label is
    # deliberately wrong so a constant prediction or a perfect score both fail.
    ramp = torch.linspace(-0.25, 0.25, 128)
    model = nn.Linear(ramp.numel(), 2)
    with torch.no_grad():
        model.weight.copy_(torch.stack([ramp, -ramp]))
        model.bias.copy_(torch.tensor([0.1, -0.1]))
    features = torch.stack([ramp, -ramp, ramp / 2, ramp / 4])
    dataset = TensorDataset(features, torch.tensor([0, 1, 0, 1]))
    path = tmp_path_factory.mktemp("int8") / "classifier.tflite"
    LitertGenerator().generate(model, path, features[:1], quantization="int8_static")
    # Fail before flashing if the converter falls back to floating-point I/O.
    graph = tflite.Model.GetRootAs(path.read_bytes(), 0).Subgraphs(0)
    assert graph.Tensors(graph.Inputs(0)).Type() == tflite.TensorType.INT8
    assert graph.Tensors(graph.Outputs(0)).Type() == tflite.TensorType.INT8
    return path, dataset


@pytest.fixture(scope="session")
def mnist_test_dataset():
    from torchvision import transforms

    from elasticai.explorer import get_path_to_project
    from elasticai.explorer.training.data import MNISTWrapper

    return MNISTWrapper(
        root=get_path_to_project() / "data/mnist",
        train=False,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
    )
