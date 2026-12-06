"""Shared native layer definitions that a target can explicitly include."""

from torch import nn

from elasticai.explorer.hw_nas.search_space.capabilities import OperationSpec, ParameterSpec
from elasticai.explorer.hw_nas.search_space.layer_builder import LAYER_REGISTRY
from elasticai.explorer.hw_nas.search_space.registry import ADAPTER_REGISTRY, activation_mapping


def standard_operations() -> dict[str, OperationSpec]:
    positive = ParameterSpec(value_type=int, min_value=1)
    required_size = ParameterSpec(value_type=int, min_value=1, required=True)
    probability = ParameterSpec(min_value=0, max_value=1)
    activation = ParameterSpec(values=tuple(activation_mapping))
    pool = {
        "kernel_size": required_size,
        "stride": positive,
        "padding": ParameterSpec(value_type=int, min_value=0),
    }
    conv = dict(pool, out_channels=positive, dilation=positive, groups=positive)
    parameters = {
        "linear": {"width": required_size},
        "relu": {},
        "activation": {"op": activation},
        "dropout": {"p": probability},
        "conv1d": conv,
        "conv2d": conv,
        "maxpool": pool,
        "avgpool": pool,
        "lstm": {
            "hidden_size": required_size,
            "num_layers": positive,
            "batch_first": ParameterSpec(values=(True,)),
            "dropout": probability,
        },
    }
    output_parameters = {"linear": ("width",), "lstm": ("hidden_size",)}
    operations = {
        name: OperationSpec(
            LAYER_REGISTRY[name],
            dict(params, activation=activation),
            output_parameters=output_parameters.get(name, ()),
        )
        for name, params in parameters.items()
    }
    operations["identity"] = OperationSpec(None)
    return operations


def standard_adapters() -> dict[tuple[str | None, str | None], type[nn.Module]]:
    return dict(ADAPTER_REGISTRY)
