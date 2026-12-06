from textwrap import dedent

import pytest

from elasticai.explorer import KnowledgeRepository, cli, targets
from elasticai.explorer.targets import catalog


def _package(tmp_path, monkeypatch, name, descriptor):
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "target.toml").write_text(dedent(descriptor))
    monkeypatch.setattr(targets, "__path__", [*targets.__path__, str(tmp_path)])
    return package


def test_cli_manages_descriptor_before_optional_sdk_is_installed(tmp_path, monkeypatch, capsys):
    package = _package(
        tmp_path,
        monkeypatch,
        "offline_board",
        """
        [target]
        id = "offline-board"
        description = "Board with an optional SDK"
        generator = ".generator:BoardGenerator"
        required_tools = ["example-compiler"]

        [dependency]
        package = "uninstalled-example-sdk"
        revision = "1.0"
    """,
    )
    (package / "__init__.py").write_text('raise AssertionError("Target imported during management")')

    assert cli.main(["targets", "list", "--project-dir", str(tmp_path)]) == 0
    assert "offline-board" in capsys.readouterr().out
    with pytest.raises(SystemExit) as failure:
        cli.main(["targets", "use", "offline-board", "--project-dir", str(tmp_path)])
    assert failure.value.code == 1
    assert "targets add offline-board" in capsys.readouterr().err
    installed = []
    monkeypatch.setattr(cli.management, "install_package", installed.append)
    assert cli.main(["targets", "add", "offline-board"]) == 0
    assert installed == ["uninstalled-example-sdk==1.0"]
    assert "example-compiler" in capsys.readouterr().out


def test_descriptor_opts_in_to_standard_ops_and_overrides_parameters(tmp_path, monkeypatch):
    package = _package(
        tmp_path,
        monkeypatch,
        "manifest_board",
        """
        [target]
        id = "manifest-board"
        description = "Test board"
        generator = ".backend:MyGenerator"

        [operations]
        include = ["dropout"]
        [operations.linear]
        standard = "linear"
        builder = ".backend:MyDense"
        parameters.width = { value_type = "int", min_value = 2, required = true }
    """,
    )
    (package / "backend.py").write_text(
        dedent("""
        from elasticai.explorer.hw_nas.search_space.layer_builder import LinearLayer
        from tests.fixture_target.generator import FixtureGenerator
        class MyGenerator(FixtureGenerator):
            pass
        class MyDense(LinearLayer):
            pass
    """)
    )
    assert cli.main(["targets", "use", "manifest-board", "--project-dir", str(tmp_path)]) == 0
    repo = KnowledgeRepository()
    target = repo.load_project_target(tmp_path)
    assert target.model_generator.__name__ == "MyGenerator"
    caps = repo.load_target_capabilities(target.id)
    assert set(caps.operations) == {"dropout", "linear"}
    linear = caps.operations["linear"]
    assert linear.builder.__name__ == "MyDense"
    assert set(linear.parameters) == {"width"}
    assert linear.parameters["width"].min_value == 2
    assert linear.output_parameters == ("width",)


def test_descriptor_error_identifies_target_file_and_field(tmp_path, monkeypatch):
    _package(
        tmp_path,
        monkeypatch,
        "bad_board",
        """
        [target]
        id = "bad-board"
        description = "Bad descriptor"
        generator = ".backend:BadGenerator"
        [operations]
        include = ["misspelled"]
    """,
    )
    with pytest.raises(ValueError) as failure:
        # Capability loading may validate either while reading the file or resolving declarations.
        catalog.target_metadata("bad-board").capabilities()
    message = str(failure.value)
    for detail in ("bad-board", "target.toml", "operations", "misspelled"):
        assert detail in message


def test_descriptor_reuses_existing_generator_without_local_module(tmp_path, monkeypatch):
    from tests.fixture_target.generator import FixtureGenerator

    _package(
        tmp_path,
        monkeypatch,
        "mlp_cpu",
        """
        standard_adapters = true
        [target]
        id = "mlp-cpu"
        description = "MLP CPU inference"
        generator = "tests.fixture_target.generator:FixtureGenerator"
        [operations]
        include = ["linear", "relu"]
    """,
    )
    assert cli.main(["targets", "use", "mlp-cpu", "--project-dir", str(tmp_path)]) == 0
    repo = KnowledgeRepository()
    target = repo.load_project_target(tmp_path)
    assert target.model_generator is FixtureGenerator
    assert set(repo.load_target_capabilities(target.id).operations) == {"linear", "relu"}


def test_descriptor_uses_selected_generator_and_installed_dependency(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from elasticai.explorer import Explorer
    from elasticai.explorer.targets.management import TargetDependency

    package = _package(
        tmp_path,
        monkeypatch,
        "validating_board",
        """
        [target]
        id = "validating-board"
        description = "Target with generator validation"
        generator = ".backend:ValidatingGenerator"
        validate_model = "generator"
        revision_provider = "dependency"
        [dependency]
        package = "example-sdk"
        revision = "pinned-elsewhere"
    """,
    )
    (package / "backend.py").write_text(
        dedent("""
        from tests.fixture_target.generator import FixtureGenerator
        class ValidatingGenerator(FixtureGenerator):
            def validate_model(self, model, input_sample):
                pass
    """)
    )
    repo = KnowledgeRepository()
    explorer = Explorer(repo)
    installed = SimpleNamespace(version="1.2", read_text=lambda _: '{"vcs_info":{"commit_id":"abc123"}}')
    monkeypatch.setattr(TargetDependency, "installed", lambda self: installed)
    explorer.choose_target_hw("validating-board", export_only=True)
    caps = explorer.target_capabilities
    assert caps.validate_model == explorer.generator.validate_model
    assert caps.revision == "abc123"
    installed.read_text = lambda _: '{"dir_info":{"editable":true}}'
    assert repo.load_target_capabilities(caps.target_id).revision == "1.2"
    with pytest.raises(ValueError, match="requires revision 'abc123'"):
        repo.restore_target_capabilities(caps.provenance())
    monkeypatch.setattr(TargetDependency, "installed", lambda self: None)
    assert repo.load_target_capabilities(caps.target_id).revision is None


def test_generator_validator_requires_a_validation_method(tmp_path, monkeypatch):
    _package(
        tmp_path,
        monkeypatch,
        "invalid_validator",
        """
        [target]
        id = "invalid-validator"
        description = "Generator without validate_model"
        generator = "tests.fixture_target.generator:FixtureGenerator"
        validate_model = "generator"
    """,
    )
    with pytest.raises(ValueError, match=r"target.toml.*validate_model"):
        KnowledgeRepository().load_target_capabilities("invalid-validator")
