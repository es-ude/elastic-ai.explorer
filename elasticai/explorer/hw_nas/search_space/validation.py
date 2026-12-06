"""Validate target-constrained search spaces before sampling trials."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, NoReturn, TypeGuard

from elasticai.explorer.hw_nas.search_space.sample_blocks import RepeatType

if TYPE_CHECKING:
    from elasticai.explorer.hw_nas.search_space.capabilities import ParameterSpec, TargetCapabilities


class SearchSpaceValidationError(ValueError):
    """A search-space configuration cannot be used with the selected target."""


def validate_search_space(search_space: dict, capabilities: TargetCapabilities) -> None:
    """Check all declared choices that the sampler can reach for this target."""
    validator = _Validator(capabilities)
    if not isinstance(search_space, dict):
        validator.error("<root>", "expected a mapping")
    for key in ("input", "output"):
        shape = search_space.get(key)
        dimensions = shape if isinstance(shape, (list, tuple)) else (shape,)
        if not dimensions or any(type(size) is not int or size < 1 for size in dimensions):
            validator.error(key, "expected a positive dimension or a sequence of positive dimensions")
    validator.validate_formats(search_space)
    validator.sequence(search_space, "", {}, ("default_op_params", {}), (), terminal=True, sole=True)


def _is_number(value: object) -> TypeGuard[int | float]:
    return type(value) is int or (type(value) is float and isfinite(value))


class _Validator:
    def __init__(self, capabilities: TargetCapabilities):
        self.capabilities = capabilities
        self.formats: list[tuple[str, str | None]] = []

    def error(self, path: str, message: str) -> NoReturn:
        raise SearchSpaceValidationError(f"Target {self.capabilities.target_id!r}, {path}: {message}")

    def mapping(self, value: object, path: str) -> dict:
        if not isinstance(value, dict):
            self.error(path, "expected a mapping")
        return value

    def choices(self, value: object, path: str) -> list[tuple[object, str]]:
        if not isinstance(value, list):
            return [(value, path)]
        if not value:
            self.error(path, "expected at least one choice")
        return [(choice, f"{path}[{index}]") for index, choice in enumerate(value)]

    def validate_formats(self, space: dict) -> None:
        spec = self.capabilities.formats
        if spec is None:
            return
        self.formats = [(spec.default, None)]
        allowed = tuple(spec.choices)
        for key in (spec.network_key, spec.layer_key):
            if key not in space:
                continue
            formats = []
            for value, path in self.choices(space[key], key):
                if not isinstance(value, str) or value not in allowed:
                    self.error(path, f"unsupported format {value!r} (allowed: {allowed!r})")
                formats.append((value, path))
            self.formats = formats

    def numeric_range(self, value: dict, path: str) -> tuple[int | float, int | float]:
        if value.keys() - {"start", "end", "step"} or not {"start", "end"} <= value.keys():
            self.error(path, "a range requires start and end and accepts an optional step")
        start, end = value["start"], value["end"]
        if not _is_number(start) or not _is_number(end) or start > end:
            self.error(path, "range bounds must be finite numbers in increasing order")
        if type(start) is int and type(end) is not int:
            self.error(f"{path}.end", "an integer range requires an integer end")
        step = value.get("step")
        if step is not None or (type(start) is int and "step" in value):
            if not _is_number(step) or step <= 0 or (type(start) is int and type(step) is not int):
                self.error(f"{path}.step", "expected a positive step of the same kind as the range")
        elif type(start) is float and start <= 0:
            self.error(path, "a float range without a step is logarithmic and needs a positive start")
        return start, end

    def parameter(self, value: object, path: str, spec: ParameterSpec) -> None:
        if isinstance(value, dict) and ("start" in value or "end" in value):
            if spec.values is not None:
                self.error(path, "use explicit choices for a parameter with enumerated values")
            bounds = self.numeric_range(value, path)
            choices = list(zip(bounds, (f"{path}.start", f"{path}.end"), strict=True))
        else:
            choices = self.choices(value, path)

        for choice, choice_path in choices:
            if spec.value_type is not None and type(choice) is not spec.value_type:
                self.error(choice_path, f"expected {spec.value_type.__name__}, got {choice!r}")
            if spec.values is not None and not any(
                type(choice) is type(allowed) and choice == allowed for allowed in spec.values
            ):
                self.error(choice_path, f"unsupported value {choice!r} (allowed: {spec.values!r})")
            if spec.min_value is not None or spec.max_value is not None:
                if not _is_number(choice):
                    self.error(choice_path, f"expected a finite number, got {choice!r}")
                if spec.min_value is not None and choice < spec.min_value:
                    self.error(choice_path, f"value {choice!r} is below the minimum {spec.min_value}")
                if spec.max_value is not None and choice > spec.max_value:
                    self.error(choice_path, f"value {choice!r} is above the maximum {spec.max_value}")

    def parameters(self, operation: str, block: dict, path: str, defaults, terminal: bool) -> None:
        spec = self.capabilities.operations[operation]
        if spec.uses_format and spec.allowed_formats is not None:
            for value, format_path in self.formats:
                if value not in spec.allowed_formats:
                    self.error(
                        format_path or f"{path}.op_candidates",
                        f"unsupported format {value!r} for {operation!r} at {path} "
                        f"(allowed: {spec.allowed_formats!r})",
                    )
        defaults_path, default_params = defaults
        if operation in block:
            param_path = f"{path}.{operation}"
            params = self.mapping(block[operation], param_path)
        else:
            param_path = f"{defaults_path}.{operation}"
            params = self.mapping(default_params.get(operation, {}), param_path)
        for key, value in params.items():
            if key not in spec.parameters:
                self.error(f"{param_path}.{key}", f"unsupported parameter for {operation!r}")
            self.parameter(value, f"{param_path}.{key}", spec.parameters[key])
        for key, parameter in spec.parameters.items():
            if (
                parameter.required
                and key not in params
                and not (terminal and key in spec.output_parameters)
            ):
                self.error(f"{path}.{operation}.{key}", f"missing required parameter for {operation!r}")

    def sequence(
        self, space: dict, prefix: str, composites: dict, defaults, stack, *, terminal: bool, sole: bool
    ) -> None:
        if "composites" in space:
            definitions = self.mapping(space["composites"], f"{prefix}composites")
            composites = composites | {
                name: (definition, f"{prefix}composites.{name}.")
                for name, definition in definitions.items()
            }
        if "default_op_params" in space:
            path = f"{prefix}default_op_params"
            defaults = (path, self.mapping(space["default_op_params"], path))

        sequence = space.get("sequence")
        if not isinstance(sequence, list) or not sequence:
            self.error(f"{prefix}sequence", "expected a nonempty sequence of blocks")
        seen = set()
        for index, raw_block in enumerate(sequence):
            path = f"{prefix}sequence[{index}]"
            block = self.mapping(raw_block, path)
            name = block.get("block")
            if not isinstance(name, str) or not name or name in seen:
                self.error(f"{path}.block", "expected a nonempty, unique block name")
            repeat = self.mapping(block.get("type_repeat", {}), f"{path}.type_repeat")
            mode = repeat.get("type", RepeatType.REPEAT_OP.value)
            if mode == RepeatType.REPEAT_BLOCK.value:
                ref = repeat.get("ref_block")
                if not isinstance(ref, str) or ref not in seen:
                    self.error(f"{path}.type_repeat.ref_block", f"expected an earlier block, got {ref!r}")
                seen.add(name)
                continue
            if mode not in (
                RepeatType.REPEAT_OP.value,
                RepeatType.REPEAT_PARAMS.value,
                RepeatType.VARY_ALL.value,
            ):
                self.error(f"{path}.type_repeat.type", f"unsupported repeat type {mode!r}")
            seen.add(name)

            depth, depth_path = repeat.get("depth", 1), f"{path}.type_repeat.depth"
            if isinstance(depth, dict):
                bounds = self.numeric_range(depth, depth_path)
                depths = list(zip(bounds, (f"{depth_path}.start", f"{depth_path}.end"), strict=True))
            else:
                depths = self.choices(depth, depth_path)
            max_depth = 0
            for value, value_path in depths:
                if type(value) is not int or value < 0:
                    self.error(value_path, "expected a nonnegative integer depth")
                max_depth = max(max_depth, value)
            is_terminal = terminal and index == len(sequence) - 1 and max_depth == 1
            is_sole = sole and len(sequence) == 1 and all(value == 1 for value, _ in depths)

            for operation, op_path in self.choices(block.get("op_candidates"), f"{path}.op_candidates"):
                if not isinstance(operation, str):
                    self.error(op_path, f"expected an operation name, got {operation!r}")
                if operation != "identity" and operation in composites:
                    definition, location = composites[operation]
                    if location in stack:
                        self.error(op_path, f"recursive composite {operation!r}")
                    nested = self.mapping(definition, location.removesuffix("."))
                    self.sequence(
                        nested,
                        location,
                        composites,
                        defaults,
                        (*stack, location),
                        terminal=is_terminal,
                        sole=is_sole,
                    )
                elif operation in self.capabilities.operations:
                    if self.capabilities.operations[operation].standalone and not is_sole:
                        self.error(
                            op_path, f"operation {operation!r} must be the only block with depth 1"
                        )
                    self.parameters(operation, block, path, defaults, is_terminal)
                else:
                    self.error(op_path, f"operation {operation!r} is not supported")
