import pytest

from elasticai.explorer import Explorer, KnowledgeRepository
from elasticai.explorer.targets import TARGET_ENTRY_POINT_GROUP
from tests.fixture_target import create_target


@pytest.fixture
def stub_explorer():
    """Select the test target directly in an isolated repository."""
    repository = KnowledgeRepository()
    target = create_target()
    repository.register_hw_platform(target)
    explorer = Explorer(repository)
    explorer.choose_target_hw(target.id, export_only=True)
    return explorer


@pytest.fixture
def test_target(tmp_path_factory, monkeypatch):
    """Expose the test plugin to this test and its spawned workers."""
    site = tmp_path_factory.mktemp("target_plugins")
    dist = site / "explorer_test_target-1.0.dist-info"
    dist.mkdir()
    dist.joinpath("METADATA").write_text(
        "Metadata-Version: 2.1\nName: explorer-test-target\nVersion: 1.0\n"
    )
    dist.joinpath("entry_points.txt").write_text(
        f"[{TARGET_ENTRY_POINT_GROUP}]\ntest-target = tests.fixture_target:create_target\n"
    )
    monkeypatch.syspath_prepend(str(site))
    return "test-target"
