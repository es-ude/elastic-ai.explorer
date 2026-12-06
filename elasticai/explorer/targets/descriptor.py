"""Read a bundled target's target.toml and build Explorer's existing target objects."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.resources.abc import Traversable
from importlib.util import find_spec

from elasticai.explorer.hw_nas.search_space.capabilities import (
    FormatSpec,
    OperationSpec,
    ParameterSpec,
    TargetCapabilities,
)
from elasticai.explorer.knowledge_repository import GeneratorCapabilitiesFactory, HWPlatform
from elasticai.explorer.targets.management import TargetDependency, installed_revision


def _descriptor_file(package: str) -> Traversable:
    # Ask the package loader for resources without executing the target's __init__.
    spec = find_spec(package)
    reader = (
        spec.loader.get_resource_reader(package)
        if spec and hasattr(spec.loader, "get_resource_reader")
        else None
    )
    if reader is None:
        raise ValueError(f"Cannot read package resources for {package!r}.")
    return reader.files().joinpath("target.toml")


@dataclass(frozen=True)
class _Field:
    path: str
    value: object

    def error(self, message):
        return ValueError(f"{self.path}: {message}")

    def table(self, allowed=None):
        if not isinstance(self.value, dict):
            raise self.error("expected a table")
        if allowed is not None:
            for name in self.value:
                if name not in allowed:
                    raise self.child(name).error("unknown field")
        return self.value

    def child(self, key):
        data = self.table()
        if key not in data:
            raise ValueError(f"{self.path}.{key}: missing required field")
        return _Field(f"{self.path}.{key}", data[key])

    def string(self):
        if not isinstance(self.value, str) or not self.value.strip():
            raise self.error("expected a nonempty string")
        return self.value

    def boolean(self):
        if not isinstance(self.value, bool):
            raise self.error("expected a boolean")
        return self.value

    def strings(self):
        if not isinstance(self.value, (list, tuple)) or not all(isinstance(s, str) for s in self.value):
            raise self.error("expected an array of strings")
        return tuple(self.value)


def _parameter(field: _Field) -> ParameterSpec:
    data = field.table({"value_type", "values", "min_value", "max_value", "required"}).copy()
    if "value_type" in data:
        types = {"int": int, "float": float, "str": str, "bool": bool}
        kind = field.child("value_type")
        if kind.string() not in types:
            raise kind.error(f"expected one of {tuple(types)}")
        data["value_type"] = types[kind.value]
    if "values" in data:
        if not isinstance(data["values"], list):
            raise field.child("values").error("expected an array")
        data["values"] = tuple(data["values"])
    for key in ("min_value", "max_value"):
        if key in data and type(data[key]) not in (int, float):
            raise field.child(key).error("expected a number")
    if "min_value" in data and "max_value" in data and data["min_value"] > data["max_value"]:
        raise field.child("max_value").error("must be at least min_value")
    if "required" in data:
        field.child("required").boolean()
    return ParameterSpec(**data)


class TargetDescriptor:
    """Target metadata is readable before its implementation or optional SDK is installed."""

    @classmethod
    def read(cls, package: str) -> TargetDescriptor:
        return cls._from_file(package, _descriptor_file(package))

    @classmethod
    def find(cls, package: str) -> TargetDescriptor | None:
        source = _descriptor_file(package)
        return cls._from_file(package, source) if source.is_file() else None

    @classmethod
    def _from_file(cls, package: str, source: Traversable) -> TargetDescriptor:
        try:
            with source.open("rb") as stream:
                data = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ValueError(f"{package} ({source}): {error}") from error
        name = data.get("target", {})
        target_id = name.get("id", package) if isinstance(name, dict) else package
        return cls(package, _Field(f"target {target_id!r} ({source})", data))

    def __init__(self, package: str, root: _Field):
        self.package = package
        self.root = root
        root.table({"target", "dependency", "operations", "formats", "adapters", "standard_adapters"})
        self.target = root.child("target")
        target = self.target.table(
            {
                "id",
                "description",
                "generator",
                "resource_estimator",
                "required_tools",
                "validate_model",
                "revision_provider",
            }
        )
        self.id = self.target.child("id").string()
        self.description = self.target.child("description").string()
        self.required_tools = (
            self.target.child("required_tools").strings() if "required_tools" in target else ()
        )
        self.dependency = None
        if "dependency" in root.value:
            dep = root.child("dependency")
            names = dep.table({"package", "git_url", "revision"})
            dep.child("package").string()
            self.dependency = TargetDependency(**{key: dep.child(key).string() for key in names})
        self._reference(self.target.child("generator"))
        if "resource_estimator" in target:
            self._reference(self.target.child("resource_estimator"))
        if "revision_provider" in target:
            field = self.target.child("revision_provider")
            if field.value == "dependency":
                if self.dependency is None:
                    raise field.error("dependency revision requires a [dependency] table")
            else:
                self._reference(field)
        self.use_generator_validator = target.get("validate_model") == "generator"
        if "validate_model" in target and not self.use_generator_validator:
            self._reference(self.target.child("validate_model"))

    def _reference(self, field: _Field) -> tuple[str, str]:
        module, _, attr = field.string().partition(":")
        module_parts = module.removeprefix(".").split(".")
        if not attr.isidentifier() or (module != "." and not all(p.isidentifier() for p in module_parts)):
            raise field.error(
                "expected a reference such as '.generator:Generator' or 'package.module:Generator'"
            )
        return module, attr

    def _callable(self, field: _Field):
        module, attr = self._reference(field)
        try:
            function = getattr(import_module(module, self.package), attr)
        except (ImportError, AttributeError) as error:
            raise field.error(f"cannot resolve {field.value!r}: {error}") from error
        if not callable(function):
            raise field.error(f"{field.value!r} must be callable")
        return function

    def _provided(self, field: _Field):
        if not isinstance(field.value, str):
            return field.value
        provider = self._callable(field)
        try:
            return provider()
        except (TypeError, ValueError, ImportError) as error:
            raise field.error(f"provider {field.value!r} failed: {error}") from error

    def create_target(self) -> HWPlatform:
        return HWPlatform(
            id=self.id,
            info=self.description,
            model_generator=self._callable(self.target.child("generator")),
            resource_estimator=self._callable(self.target.child("resource_estimator"))
            if "resource_estimator" in self.target.value
            else None,
            capabilities_factory=GeneratorCapabilitiesFactory(self.capabilities)
            if self.use_generator_validator
            else self.capabilities,
            dependency=self.dependency,
            required_tools=self.required_tools,
        )

    def _formats(self, field: _Field) -> FormatSpec:
        data = field.table({"choices", "default", "network_key", "layer_key", "trial_key", "adapter"})
        choices = self._provided(field.child("choices"))
        if not isinstance(choices, Mapping) or not all(isinstance(key, str) for key in choices):
            raise field.child("choices").error("expected a mapping from format labels to values")
        default = field.child("default").string()
        if default not in choices:
            raise field.child("default").error(f"unknown format {default!r}")
        return FormatSpec(
            choices=choices,
            default=default,
            network_key=field.child("network_key").string(),
            layer_key=field.child("layer_key").string(),
            trial_key=field.child("trial_key").string() if "trial_key" in data else "format",
            adapter=self._callable(field.child("adapter")) if "adapter" in data else None,
        )

    def _operations(self, field: _Field, formats: FormatSpec | None):
        from .standard_operations import standard_operations

        available = standard_operations()
        data = field.table()
        operations = {}
        if "include" in data:
            include = field.child("include")
            for name in include.strings():
                if name not in available or name in operations:
                    raise include.error(f"unknown or duplicate standard operation {name!r}")
                operations[name] = available[name]
        for name in data:
            if name == "include":
                continue
            op = field.child(name)
            fields = op.table(
                {
                    "standard",
                    "builder",
                    "uses_format",
                    "allowed_formats",
                    "parameters",
                    "output_parameters",
                    "standalone",
                }
            )
            base = operations.get(name, OperationSpec(None))
            if "standard" in fields:
                standard = op.child("standard").string()
                if standard not in available:
                    raise op.child("standard").error(f"unknown standard operation {standard!r}")
                base = available[standard]
            updates = {}
            if "builder" in fields:
                updates["builder"] = self._callable(op.child("builder"))
            if "parameters" in fields:
                params = op.child("parameters")
                updates["parameters"] = {key: _parameter(params.child(key)) for key in params.table()}
            for key in ("standalone", "uses_format"):
                if key in fields:
                    updates[key] = op.child(key).boolean()
            if "output_parameters" in fields:
                updates["output_parameters"] = op.child("output_parameters").strings()
            if "allowed_formats" in fields:
                allowed = op.child("allowed_formats")
                updates["allowed_formats"] = _Field(allowed.path, self._provided(allowed)).strings()
            spec = replace(base, **updates)
            if name != "identity" and spec.builder is None:
                raise op.error("missing required builder")
            if spec.uses_format and formats is None:
                raise op.error("uses_format requires a formats table")
            if spec.allowed_formats is not None and (
                not spec.uses_format or not set(spec.allowed_formats) <= formats.choices.keys()
            ):
                raise op.error(
                    "allowed_formats must be registered format choices on a formatted operation"
                )
            operations[name] = spec
        return operations

    def _adapters(self):
        from .standard_operations import standard_adapters

        use_standard = (
            "standard_adapters" in self.root.value and self.root.child("standard_adapters").boolean()
        )
        adapters = dict(standard_adapters()) if use_standard else {}
        if "adapters" in self.root.value:
            field = self.root.child("adapters")
            if not isinstance(field.value, list):
                raise field.error("expected an array of tables")
            for index, value in enumerate(field.value):
                item = _Field(f"{field.path}[{index}]", value)
                item.table({"from", "to", "builder"})
                pair = (item.child("from").string(), item.child("to").string())
                adapters[pair] = self._callable(item.child("builder"))
        return adapters

    def _revision(self) -> str | None:
        if "revision_provider" not in self.target.value:
            return None
        field = self.target.child("revision_provider")
        if field.value == "dependency":
            installed = self.dependency.installed()
            return installed_revision(installed, mark_editable=False) if installed is not None else None
        revision = self._provided(field)
        if revision is not None and not isinstance(revision, str):
            raise field.error("expected a string revision or None")
        return revision

    def _validator(self, generator):
        if "validate_model" not in self.target.value:
            return None
        field = self.target.child("validate_model")
        if not self.use_generator_validator:
            return self._callable(field)
        if generator is None:
            generator = self._callable(self.target.child("generator"))()
        validator = getattr(generator, "validate_model", None)
        if not callable(validator):
            raise field.error("the generator must provide validate_model(model, input_sample)")
        return validator

    def capabilities(self, generator=None) -> TargetCapabilities:
        formats = self._formats(self.root.child("formats")) if "formats" in self.root.value else None
        operations = (
            self._operations(self.root.child("operations"), formats)
            if "operations" in self.root.value
            else {}
        )
        return TargetCapabilities(
            target_id=self.id,
            operations=operations,
            formats=formats,
            adapters=self._adapters(),
            revision=self._revision(),
            validate_model=self._validator(generator),
        )
