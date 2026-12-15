import logging
from shutil import copytree, ignore_patterns

import pytest


def pytest_sessionstart(session):
    logging.getLogger("optuna").setLevel(logging.WARNING)
    logging.getLogger("explorer").setLevel(logging.WARNING)


@pytest.fixture(scope="class")
def pico_build_context(tmp_path_factory):
    from elasticai.explorer import get_path_to_pico_environment
    from elasticai.explorer.platforms.deployment import hw_manager

    context = copytree(
        get_path_to_pico_environment(),
        tmp_path_factory.mktemp("pico-build") / "pico",
        ignore=ignore_patterns("bin", "model.cpp", "mnist_*.h", "resolver_ops.h"),
    )
    # The hardware manager stages files separately from the compiler.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hw_manager, "PICO_CROSSCOMPILE_DIR", context)
        yield context
