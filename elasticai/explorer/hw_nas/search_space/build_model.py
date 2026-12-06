from collections import OrderedDict
from typing import TYPE_CHECKING, Sequence

from torch import nn

from elasticai.explorer.hw_nas.search_space.layer_builder import LAYER_REGISTRY
from elasticai.explorer.hw_nas.search_space.registry import ADAPTER_REGISTRY

if TYPE_CHECKING:
    from elasticai.explorer.hw_nas.search_space.capabilities import TargetCapabilities


class ShapeValueError(ValueError):
    pass


def insert_needed_adapters(input_shape, op, prev_operation, layers, *, adapters=ADAPTER_REGISTRY):
    adapter_cls = adapters.get((prev_operation, op))
    if adapter_cls is None:
        adapter_cls = adapters.get(("*", op))
    if adapter_cls is not None:
        adapter = adapter_cls()
        layers.append(adapter)
        next_input_shape = adapter_cls.infer_output_shape(input_shape)
        return layers, next_input_shape
    return layers, input_shape


def is_negative(value):
    if isinstance(value, Sequence):
        for val in value:
            if val <= 0:
                return True
    else:
        if value <= 0:
            return True
    return False


def construct_model(
    sample: OrderedDict,
    in_dim,
    out_dim,
    *,
    network_format: str | None = None,
    capabilities: "TargetCapabilities | None" = None,
):
    builders = LAYER_REGISTRY if capabilities is None else capabilities.builders
    adapters = ADAPTER_REGISTRY if capabilities is None else capabilities.adapters
    last_layer = next(
        ((block_id, next(reversed(block))) for block_id, block in reversed(sample.items()) if block),
        None,
    )
    if last_layer is None and capabilities is not None:
        raise ShapeValueError("The sampled architecture has no layers.")
    layers = []
    next_in_shape = in_dim
    prev_op = None
    upstream_format = None
    for i, block in sample.items():
        for layer_index, layer_params in block.items():
            layers, next_in_shape = insert_needed_adapters(
                next_in_shape, layer_params["operation"], prev_op, layers, adapters=adapters
            )
            operation = layer_params["operation"]
            if operation not in builders:
                raise ValueError(f"Unknown operation {operation!r}. Select a target that provides it.")
            builder = builders[operation]
            if capabilities is not None and capabilities.operations[operation].uses_format:
                formats = capabilities.formats
                default = formats.default if network_format is None else network_format
                label = layer_params.get("format", default)
                value = formats.resolve(label)
                if upstream_format is not None and upstream_format != label:
                    if formats.adapter is None:
                        raise ShapeValueError(
                            f"No conversion from {upstream_format} to {label} before {operation!r}."
                        )
                    adapter = formats.adapter(formats.resolve(upstream_format), value)
                    if adapter is not None:
                        layers.append(adapter)
                layer = builder(value)
                upstream_format = label
            else:
                layer = builder()
                upstream_format = None
            if (i, layer_index) == last_layer:
                build_layer, next_in_shape = layer.build(
                    input_shape=next_in_shape,
                    search_parameters=layer_params["params"],
                    output_shape=out_dim,
                )
            else:
                build_layer, next_in_shape = layer.build(
                    input_shape=next_in_shape, search_parameters=layer_params["params"]
                )
            layers.append(build_layer)
            prev_op = layer_params["operation"]
            if is_negative(next_in_shape):
                raise ShapeValueError("Shape must not be negative")

    return nn.Sequential(*layers)
