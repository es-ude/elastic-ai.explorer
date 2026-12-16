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
def mnist_test_dataset():
    from torchvision import transforms

    from elasticai.explorer import get_path_to_project
    from elasticai.explorer.training.data import MNISTWrapper

    return MNISTWrapper(
        root=get_path_to_project() / "data/mnist",
        train=False,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
    )
