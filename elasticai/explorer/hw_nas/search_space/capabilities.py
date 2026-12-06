"""Operation and parameter contracts supplied by a hardware target."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from torch import Tensor, nn

    from elasticai.explorer.hw_nas.search_space.layer_builder import LayerBuilder


FormatValue = TypeVar("FormatValue")


@dataclass(frozen=True)
class FormatSpec(Generic[FormatValue]):
    """Named choices passed to layer builders, and a factory for transitions between them."""

    choices: Mapping[str, FormatValue]
    default: str
    network_key: str
    layer_key: str
    trial_key: str = "format"
    adapter: Callable[[FormatValue, FormatValue], "nn.Module | None"] | None = None

    def __post_init__(self):
        if self.default not in self.choices:
            raise ValueError(f"Unknown default format {self.default!r}.")
        object.__setattr__(self, "choices", MappingProxyType(dict(self.choices)))

    def resolve(self, label: str) -> FormatValue:
        try:
            return self.choices[label]
        except KeyError as error:
            raise ValueError(f"Unknown format {label!r}.") from error


@dataclass(frozen=True)
class ParameterSpec:
    values: tuple | None = None
    min_value: int | float | None = None
    max_value: int | float | None = None
    value_type: type | None = None
    required: bool = False


@dataclass(frozen=True)
class OperationSpec:
    builder: type["LayerBuilder"] | None
    parameters: Mapping[str, ParameterSpec] = field(default_factory=dict)
    uses_format: bool = False
    output_parameters: tuple[str, ...] = ()
    allowed_formats: tuple[str, ...] | None = None
    standalone: bool = False

    def __post_init__(self):
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


@dataclass(frozen=True)
class TargetCapabilities:
    target_id: str
    operations: Mapping[str, OperationSpec]
    formats: FormatSpec | None = None
    revision: str | None = None
    validate_model: Callable[["nn.Module", "Tensor"], None] | None = None
    adapters: Mapping[tuple[str | None, str], type["nn.Module"]] = field(default_factory=dict)

    def __post_init__(self):
        for name, operation in self.operations.items():
            if operation.uses_format and self.formats is None:
                raise ValueError(f"Operation {name!r} requires a registered FormatSpec.")
            if operation.allowed_formats is not None and (
                not operation.uses_format
                or not set(operation.allowed_formats) <= self.formats.choices.keys()
            ):
                raise ValueError(f"Invalid format choices for operation {name!r}.")
        object.__setattr__(self, "operations", MappingProxyType(dict(self.operations)))
        object.__setattr__(self, "adapters", MappingProxyType(dict(self.adapters)))

    @property
    def builders(self) -> dict[str, type["LayerBuilder"]]:
        return {name: op.builder for name, op in self.operations.items() if op.builder is not None}

    def provenance(self) -> dict[str, str | None]:
        return {"target_id": self.target_id, "revision": self.revision}
