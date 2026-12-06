import subprocess
from dataclasses import replace
from importlib.metadata import EntryPoint, EntryPoints, PackageNotFoundError
from types import SimpleNamespace

import pytest

from elasticai.explorer import KnowledgeRepository, cli
from elasticai.explorer.knowledge_repository import PROJECT_TARGET_FILE, TARGET_ENTRY_POINT_GROUP
from elasticai.explorer.targets import catalog, management
from tests.fixture_target import create_target

TEST_DEPENDENCY = management.TargetDependency(
    "test-sdk", revision="a" * 40, git_url="https://example.org/sdk.git"
)


def _plugin_platform():
    return replace(
        create_target(),
        id="test-board",
        capabilities_factory=None,
        dependency=None,
        required_tools=(),
    )


@pytest.fixture
def versioned_board(monkeypatch):
    platform = replace(_plugin_platform(), id="versioned-board", dependency=TEST_DEPENDENCY)
    package = SimpleNamespace(create_target=lambda: platform)
    monkeypatch.setattr(catalog, "bundled_targets", lambda: {platform.id: package})


def test_fixture_target_is_only_visible_with_its_plugin(tmp_path, capsys, request):
    args = ["targets", "list", "--project-dir", str(tmp_path)]
    assert cli.main(args) == 0
    assert "test-target" not in capsys.readouterr().out
    target_id = request.getfixturevalue("test_target")
    assert cli.main(args) == 0
    assert any(line.split()[0] == target_id for line in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("name", ["pico", "rpi4", "rpi5"])
def test_cli_rejects_undiscovered_targets(name, tmp_path, capsys, monkeypatch):
    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    assert name not in capsys.readouterr().out
    monkeypatch.setattr(management, "install_package", lambda *a, **kw: pytest.fail("unexpected install"))
    for args in (
        ["use", name, "--project-dir", str(tmp_path)],
        ["add", name],
        ["update", name],
        ["remove", name, "--project-dir", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as failure:
            cli.main(["targets", *args])
        assert failure.value.code == 1
        assert f"Unknown target {name!r}" in capsys.readouterr().err
    assert not (tmp_path / PROJECT_TARGET_FILE).exists()


def test_clear_project_target_only(tmp_path, monkeypatch, test_target):
    selection = tmp_path / PROJECT_TARGET_FILE
    selection.parent.mkdir()
    selection.write_text(f"{test_target}\n")

    def unexpected_uninstall(package):
        pytest.fail(f"Clear tried to uninstall {package}")

    monkeypatch.setattr(management, "uninstall_package", unexpected_uninstall)
    for _ in range(2):
        assert cli.main(["targets", "clear", "--project-dir", str(tmp_path)]) == 0
        assert not selection.exists()


@pytest.mark.parametrize(
    ("selected", "installed", "cleared"),
    [
        ("versioned-board", True, True),
        ("rpi4", True, False),
        ("versioned-board", False, True),
    ],
)
def test_remove_target_uninstalls_and_clears_only_matching_selection(
    versioned_board, tmp_path, monkeypatch, selected, installed, cleared
):
    selection = tmp_path / PROJECT_TARGET_FILE
    selection.parent.mkdir()
    selection.write_text(f"{selected}\n")
    uninstalled = []
    monkeypatch.setattr(
        management.TargetDependency, "installed", lambda self: object() if installed else None
    )
    monkeypatch.setattr(management, "uninstall_package", uninstalled.append)

    assert cli.main(["targets", "remove", "versioned-board", "--project-dir", str(tmp_path)]) == 0
    assert uninstalled == (["test-sdk"] if installed else [])
    if cleared:
        assert not selection.exists()
    else:
        assert selection.read_text() == f"{selected}\n"


def test_failed_uninstall_keeps_project_selection(versioned_board, tmp_path, monkeypatch):
    selection = tmp_path / PROJECT_TARGET_FILE
    selection.parent.mkdir()
    selection.write_text("versioned-board\n")

    def uninstall(package):
        raise subprocess.CalledProcessError(1, ["uninstall", package])

    monkeypatch.setattr(management.TargetDependency, "installed", lambda self: object())
    monkeypatch.setattr(management, "uninstall_package", uninstall)
    with pytest.raises(SystemExit) as failure:
        cli.main(["targets", "remove", "versioned-board", "--project-dir", str(tmp_path)])
    assert failure.value.code == 1
    assert selection.read_text() == "versioned-board\n"


def test_add_missing_target_from_pinned_source(versioned_board, monkeypatch, tmp_path):
    installations = []

    def installed_distribution(package):
        assert package == "test-sdk"
        if not installations:
            raise PackageNotFoundError(package)
        return SimpleNamespace(version="0.65.1.dev2")

    monkeypatch.setattr(management, "distribution", installed_distribution)
    monkeypatch.setattr(management, "install_package", installations.append)
    with pytest.raises(SystemExit):
        cli.main(["targets", "use", "versioned-board", "--project-dir", str(tmp_path)])
    assert not installations
    assert not (tmp_path / PROJECT_TARGET_FILE).exists()

    assert cli.main(["targets", "add", "versioned-board"]) == 0
    assert installations == [TEST_DEPENDENCY.requirement()]
    assert cli.main(["targets", "add", "versioned-board"]) == 0
    assert installations == [TEST_DEPENDENCY.requirement()]


@pytest.mark.parametrize(
    ("source", "expected_install"),
    [
        ('{"vcs_info":{"commit_id":"another-commit"}}', "another-commit"),
        ('{"dir_info":{"editable":true}}', "0.65.1.dev2 (editable)"),
        (None, "0.65.1.dev2"),
        ("missing", "none"),
    ],
)
def test_list_shows_target_pin_and_installed_revision(
    versioned_board, monkeypatch, tmp_path, capsys, source, expected_install
):
    def installed_distribution(package):
        assert package == "test-sdk"
        if source == "missing":
            raise PackageNotFoundError(package)
        return SimpleNamespace(version="0.65.1.dev2", read_text=lambda _: source)

    monkeypatch.setattr(management, "distribution", installed_distribution)
    monkeypatch.setenv("COLUMNS", "160")
    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("versioned-"))
    status = "installable" if source == "missing" else "available"
    assert row.split("\t") == [
        "versioned-board",
        status,
        f"current: {expected_install}",
        f"   latest: {TEST_DEPENDENCY.revision}",
    ]


def test_list_puts_version_details_on_separate_lines_in_narrow_terminal(
    versioned_board, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(management.TargetDependency, "installed", lambda self: None)
    monkeypatch.setenv("COLUMNS", "80")
    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    start = lines.index("versioned-board  installable")
    assert lines[start + 1 : start + 3] == [
        "  current: none",
        f"  latest:  {TEST_DEPENDENCY.revision}",
    ]
    assert all(len(line.expandtabs()) <= 80 for line in lines)


@pytest.mark.parametrize(
    ("revision_args", "requirement"),
    [
        ([], TEST_DEPENDENCY.requirement()),
        (
            ["--revision", "0123456789abcdef"],
            "test-sdk @ git+https://example.org/sdk.git@0123456789abcdef",
        ),
    ],
)
def test_update_target(versioned_board, monkeypatch, capsys, revision_args, requirement):
    installations = []

    def install(requirement, *, reinstall):
        installations.append((requirement, reinstall))

    monkeypatch.setattr(management, "install_package", install)
    assert cli.main(["targets", "update", "versioned-board", *revision_args]) == 0
    assert installations == [(requirement, "test-sdk")]
    assert "Updated target versioned-board" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("uv", "expected_command"),
    [
        (
            "/tools/uv",
            [
                "/tools/uv",
                "pip",
                "install",
                "--python",
                management.sys.executable,
                "--reinstall-package",
                "test-sdk",
            ],
        ),
        (None, [management.sys.executable, "-m", "pip", "install", "--force-reinstall"]),
    ],
)
def test_update_reinstalls_into_cli_environment(monkeypatch, uv, expected_command):
    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)

    monkeypatch.setattr(management, "find_spec", lambda _: object())
    monkeypatch.setattr(cli.shutil, "which", lambda _: uv)
    monkeypatch.setattr(cli.subprocess, "run", run)
    management.install_package(TEST_DEPENDENCY.requirement(), reinstall="test-sdk")
    assert calls == [[*expected_command, "--", TEST_DEPENDENCY.requirement()]]


def _pico_plugin():
    return replace(_plugin_platform(), id="pico")


def test_add_and_select_plugin_with_platform_name(monkeypatch, tmp_path, capsys):
    installations = []
    plugin = EntryPoint("pico", f"{__name__}:_pico_plugin", TARGET_ENTRY_POINT_GROUP)

    def entry_points(**filters):
        return EntryPoints([plugin] if installations else []).select(**filters)

    monkeypatch.setattr(management, "install_package", installations.append)
    monkeypatch.setattr(catalog, "entry_points", entry_points)
    assert cli.main(["targets", "add", "pico", "--package", "test-board==1.0"]) == 0
    assert installations == ["test-board==1.0"]
    assert cli.main(["targets", "use", "pico", "--project-dir", str(tmp_path)]) == 0
    assert KnowledgeRepository().load_project_target(tmp_path).id == "pico"
    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    assert "pico\tselected" in capsys.readouterr().out.splitlines()


def test_plugin_lifecycle_uses_its_own_dependency_revision_and_tools(tmp_path, monkeypatch, capsys):
    platform = replace(
        _plugin_platform(),
        dependency=management.TargetDependency("test-sdk", revision="1.2"),
        required_tools=("test-compiler",),
    )
    plugin = EntryPoint("test-board", f"{__name__}:_plugin_platform", TARGET_ENTRY_POINT_GROUP)
    monkeypatch.setattr(catalog, "entry_points", lambda **kw: EntryPoints([plugin]).select(**kw))
    monkeypatch.setattr(EntryPoint, "load", lambda self: lambda: platform)
    installed = {}
    calls = []

    def install(requirement, *, reinstall=None):
        calls.append((requirement, reinstall))
        installed["test-sdk"] = SimpleNamespace(
            version=requirement.split("==")[1], read_text=lambda _: None
        )

    monkeypatch.setattr(management, "install_package", install)
    monkeypatch.setattr(management, "uninstall_package", installed.pop)
    monkeypatch.setattr(management.TargetDependency, "installed", lambda dep: installed.get(dep.package))
    monkeypatch.setattr(cli.shutil, "which", lambda _: None)
    monkeypatch.setenv("COLUMNS", "200")
    project = ["--project-dir", str(tmp_path)]
    assert cli.main(["targets", "add", "test-board"]) == 0
    assert "External tools needed: test-compiler" in capsys.readouterr().out
    assert cli.main(["targets", "use", "test-board", *project]) == 0
    assert cli.main(["targets", "update", "test-board", "--revision", "2.0"]) == 0
    assert cli.main(["targets", "list", *project]) == 0
    assert "test-board\tselected\tcurrent: 2.0\t   latest: 1.2" in capsys.readouterr().out
    assert cli.main(["targets", "remove", "test-board", *project]) == 0
    assert not installed and not (tmp_path / PROJECT_TARGET_FILE).exists()
    assert calls == [("test-sdk==1.2", None), ("test-sdk==2.0", "test-sdk")]


def test_discovers_new_bundled_target_for_cli_and_repository(tmp_path, monkeypatch, capsys):
    from elasticai.explorer import targets

    package = tmp_path / "example_board"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from elasticai.explorer.knowledge_repository import HWPlatform\n"
        "from tests.fixture_target.generator import FixtureGenerator\n"
        'TARGET_ID = "rpi4"\n'
        "def create_target():\n"
        '    return HWPlatform(TARGET_ID, "Example board", FixtureGenerator)\n'
    )
    monkeypatch.setattr(targets, "__path__", [*targets.__path__, str(tmp_path)])

    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    assert "rpi4" in capsys.readouterr().out
    assert cli.main(["targets", "use", "rpi4", "--project-dir", str(tmp_path)]) == 0
    assert KnowledgeRepository().load_project_target(tmp_path).info == "Example board"


def test_show_reads_selection_and_can_inspect_another_target(tmp_path, capsys, monkeypatch, test_target):
    from elasticai.explorer import targets

    package = tmp_path / "empty_board"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "target.toml").write_text(
        '[target]\nid = "empty-board"\ndescription = "Empty test board"\n'
        'generator = "tests.fixture_target.generator:FixtureGenerator"\n'
    )
    monkeypatch.setattr(targets, "__path__", [*targets.__path__, str(tmp_path)])
    project = ["--project-dir", str(tmp_path)]
    assert cli.main(["targets", "use", test_target, *project]) == 0
    assert cli.main(["targets", "show", *project]) == 0
    overview = capsys.readouterr().out
    assert "Operations for op_candidates" in overview and "test_linear" in overview
    assert cli.main(["targets", "show", "--operation", "linear", *project]) == 0
    details = capsys.readouterr().out
    assert ">= 1" in details and "required elsewhere" in details and "'relu'" in details
    assert cli.main(["targets", "show", "empty-board", *project]) == 0
    assert "No search operations." in capsys.readouterr().out
    assert (tmp_path / PROJECT_TARGET_FILE).read_text().strip() == test_target


def test_show_reports_missing_selection_and_unknown_operation(tmp_path, capsys, test_target):
    with pytest.raises(SystemExit):
        cli.main(["targets", "show", "--project-dir", str(tmp_path)])
    assert "No target selected" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["targets", "show", test_target, "--operation", "unknown"])
    assert "does not provide operation 'unknown'" in capsys.readouterr().err


def test_command_descriptions_appear_at_all_help_levels(capsys):
    def help_text(*args):
        with pytest.raises(SystemExit) as result:
            cli.main([*args, "-h"])
        assert result.value.code == 0
        return " ".join(capsys.readouterr().out.split())

    root = help_text()
    group = help_text("targets")
    for name in ("list", "show", "add", "update", "remove", "use", "clear"):
        child = help_text("targets", name)
        summary = root.split(f"targets {name} ", 1)[1].split(".", 1)[0] + "."
        assert summary in group and summary in child
