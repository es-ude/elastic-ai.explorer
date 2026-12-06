"""Creator fixed-point convolutions with an addressed Spartan-7 VHDL interface."""

from copy import deepcopy
from math import prod
from pathlib import Path

import torch
from elasticai.creator.file_generation.template import InProjectTemplate, module_to_package
from elasticai.creator.nn import BufferedIdentity, BufferlessIdentity, Sequential
from elasticai.creator.nn.fixed_point import Conv1d, Linear, ReLU
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from torch import nn
from torch.nn import functional as F

from elasticai.explorer.hw_nas.search_space.layer_adapter import ToLinearAdapter

from .creator_activations import (
    Spartan7HardSigmoid,
    Spartan7Lookup,
)
from .creator_builders import CreatorLayerBuilder
from .creator_fixed_point import (
    Spartan7HardTanh,
    Spartan7Requantize,
)
from .creator_lstm import Spartan7LSTMNetwork, plan_lstm_network


class Spartan7Conv1dDesign(Design):
    """Creator design for a channel-major, sequential convolution MAC."""

    def __init__(self, name, fixed_point, signal_length, weight, bias):
        super().__init__(name)
        out_channels, in_channels, kernel_size = weight.shape
        self._port = create_port(
            x_width=fixed_point[0],
            y_width=fixed_point[0],
            x_count=in_channels * signal_length,
            y_count=out_channels * (signal_length - kernel_size + 1),
        )
        self._parameters = {
            "layer_name": name,
            "data_width": str(fixed_point[0]),
            "frac_width": str(fixed_point[1]),
            "x_addr_width": str(self.port["x_address"].width),
            "y_addr_width": str(self.port["y_address"].width),
            "in_channels": str(in_channels),
            "out_channels": str(out_channels),
            "signal_length": str(signal_length),
            "kernel_size": str(kernel_size),
            "weights": self._aggregate(weight),
            "biases": self._aggregate(bias),
        }

    @property
    def port(self):
        return self._port

    @staticmethod
    def _aggregate(values):
        return (
            ", ".join(str(value) for value in values.reshape(-1).tolist())
            if values.numel() > 1
            else f"0 => {values.item()}"
        )

    def save_to(self, destination):
        template = InProjectTemplate(
            package=module_to_package(__name__),
            file_name="creator_conv1d.tpl.vhd",
            parameters=self._parameters,
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7Conv1d(Conv1d):
    """Train with Creator's quantizer and evaluate using the exported MAC arithmetic."""

    @property
    def fixed_point_format(self):
        return self._config.total_bits, self._config.frac_bits

    def _inference_parameters(self):
        return self.weight, self.bias

    def _encoded(self, value):
        scale = 1 << self._config.frac_bits
        return (self._operations.quantize(value.detach()) * scale).to(torch.int64)

    def forward(self, sample):
        weight, bias = self._inference_parameters()
        sample = self._operations.quantize(sample)
        weight = self._operations.quantize(weight)
        bias = self._operations.quantize(bias) if bias is not None else None
        bits, frac = self.fixed_point_format
        scale = 1 << frac
        with torch.no_grad():
            # The fixed-point operands are at most 16 bits, and double precision
            # represents the integer accumulation exactly for supported tensor sizes.
            accumulator = F.conv1d(
                sample.double() * scale,
                weight.double() * scale,
                bias.double() * scale**2 if bias is not None else None,
            ).to(torch.int64)
            acc_half = 1 << (2 * bits - 1)
            accumulator = (accumulator + acc_half).remainder(2 * acc_half) - acc_half
            half = 1 << (bits - 1)
            narrowed = ((accumulator >> frac) + half).remainder(2 * half) - half
            narrowed += (narrowed < 0) & (accumulator.remainder(scale) != 0)
            narrowed = torch.where((accumulator > 0) & (narrowed < 0), half - 1, narrowed)
            narrowed = torch.where((accumulator < 0) & (narrowed > 0), -half, narrowed)
            rtl_output = narrowed.to(sample.dtype) / scale
        surrogate = F.conv1d(sample, weight, bias)
        return rtl_output + (surrogate - surrogate.detach())

    def create_design(self, name):
        weight, bias = self._inference_parameters()
        if not torch.isfinite(weight).all() or (bias is not None and not torch.isfinite(bias).all()):
            raise ValueError("Cannot export non-finite convolution parameters.")
        encoded_bias = (
            self._encoded(bias) if bias is not None else torch.zeros(self.out_channels, dtype=torch.int64)
        )
        return Spartan7Conv1dDesign(
            name, self.fixed_point_format, self._signal_length, self._encoded(weight), encoded_bias
        )


class Spartan7BatchNormedConv1d(Spartan7Conv1d):
    """Use training-mode batch statistics, then fold channels for fixed-point inference."""

    def __init__(
        self, *args, bn_eps: float = 1e-5, bn_momentum: float = 0.1, bn_affine: bool = True, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.batch_norm = nn.BatchNorm1d(
            self.out_channels, eps=bn_eps, momentum=bn_momentum, affine=bn_affine
        )

    def _inference_parameters(self):
        if self.training:
            return super()._inference_parameters()
        normalization = self.batch_norm
        gain = torch.rsqrt(normalization.running_var + normalization.eps)
        if normalization.weight is not None:
            gain = normalization.weight * gain
        weight = self.weight * gain[:, None, None]
        bias = -normalization.running_mean * gain
        if normalization.bias is not None:
            bias = bias + normalization.bias
        if self.bias is not None:
            bias = bias + self.bias * gain
        return weight, bias

    def forward(self, sample):
        out = super().forward(sample)
        if self.training:
            if out.ndim == 2:
                return self._operations.quantize(self.batch_norm(out.unsqueeze(0)).squeeze(0))
            return self._operations.quantize(self.batch_norm(out))
        return out

    def create_design(self, name):
        if self.training:
            raise ValueError("Set the batch-normalized convolution to evaluation mode before export.")
        return super().create_design(name)


class CreatorConv1dLayer(CreatorLayerBuilder):
    layer = Spartan7Conv1d

    def _options(self, search_parameters):
        return {"bias": search_parameters.get("bias", True)}

    def build_layer(self, input_shape, search_parameters):
        if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 2:
            raise ValueError("Creator Conv1d requires input shape [channels, signal_length].")
        in_channels, signal_length = input_shape
        out_channels = search_parameters["out_channels"]
        kernel_size = search_parameters["kernel_size"]
        output_length = signal_length - kernel_size + 1
        if min(in_channels, out_channels, kernel_size, output_length) < 1:
            raise ValueError(
                "Creator Conv1d channels and lengths must be positive, and the kernel must fit."
            )
        return self.layer(
            self.total_bits,
            self.frac_bits,
            in_channels,
            out_channels,
            signal_length,
            kernel_size,
            **self._options(search_parameters),
        ), [out_channels, output_length]

    def get_last_layer(self, input_shape, search_parameters, output_shape):
        if not isinstance(output_shape, (list, tuple)) or len(output_shape) != 2:
            raise ValueError("Creator Conv1d requires output shape [channels, signal_length].")
        layer, shape = self.build_layer(
            input_shape, {**search_parameters, "out_channels": output_shape[0]}
        )
        if tuple(shape) != tuple(output_shape):
            raise ValueError(f"Creator Conv1d outputs {shape}, expected {output_shape}.")
        return layer, shape


class CreatorBatchNormedConv1dLayer(CreatorConv1dLayer):
    layer = Spartan7BatchNormedConv1d

    def _options(self, search_parameters):
        return {
            **super()._options(search_parameters),
            "bn_eps": search_parameters.get("bn_eps", 1e-5),
            "bn_momentum": search_parameters.get("bn_momentum", 0.1),
            "bn_affine": search_parameters.get("bn_affine", True),
        }


def _sequential_layers(module):
    if isinstance(module, nn.Sequential):
        for child in module:
            yield from _sequential_layers(child)
    else:
        yield module


def _sequence_layers(model, input_shape):
    from .creator_dense_layers import (
        Spartan7BatchNormedLinear,
        Spartan7BufferlessIdentity,
    )
    from .spartan7 import creator_linear_for_export

    layers = list(_sequential_layers(model))
    if len(layers) == 1 and isinstance(layers[0], Spartan7LSTMNetwork):
        return plan_lstm_network(layers[0], input_shape)
    if any(isinstance(layer, Spartan7LSTMNetwork) for layer in layers):
        raise ValueError("Creator LSTMNetwork must be the only layer in the model.")
    if not layers or not isinstance(layers[0], Spartan7Conv1d):
        raise ValueError("Spartan-7 convolution export requires a fixed-point convolution first.")

    shape = input_shape
    fixed_point = layers[0].fixed_point_format
    converted = []
    inference_cycles = 0
    for layer in layers:
        if isinstance(layer, ToLinearAdapter):
            # Creator addresses convolution results in the same channel-major
            # order as PyTorch Flatten, so this needs no RTL component.
            shape = (prod(shape),)
            continue
        if isinstance(layer, Spartan7Requantize):
            if layer.input_format != fixed_point:
                raise ValueError("Requantization input format must match the preceding layer.")
            fixed_point = layer.output_format
        elif isinstance(layer, Spartan7Conv1d):
            if shape != (layer.in_channels, layer._signal_length):
                raise ValueError("Convolution input shape must match the preceding layer.")
            if layer.fixed_point_format != fixed_point:
                raise ValueError("Convolution input format must match the preceding layer.")
            shape = (layer.out_channels, layer._signal_length - layer.kernel_size[0] + 1)
            inference_cycles += prod(shape) * (layer.in_channels * layer.kernel_size[0] + 1) + 2
        elif isinstance(layer, (Linear, nn.Linear, Spartan7BatchNormedLinear)):
            if len(shape) != 1 or shape[0] != layer.in_features:
                raise ValueError("A Creator convolution must be flattened before a Linear layer.")
            converted.append(creator_linear_for_export(layer, fixed_point))
            shape = (layer.out_features,)
            inference_cycles += layer.out_features * (layer.in_features + 1) + 2
            continue
        elif type(layer) is nn.ReLU:
            converted.append(ReLU(total_bits=fixed_point[0]))
            continue
        elif isinstance(layer, ReLU):
            if layer._total_bits != fixed_point[0]:
                raise ValueError("Creator ReLU width must match the incoming signal width.")
        elif isinstance(layer, (Spartan7HardSigmoid, Spartan7HardTanh, Spartan7Lookup)):
            if (layer._config.total_bits, layer._config.frac_bits) != fixed_point:
                raise ValueError("Creator activation format must match the incoming signal.")
        elif isinstance(layer, (BufferedIdentity, BufferlessIdentity)):
            if layer._num_input_bits != fixed_point[0]:
                raise ValueError("Creator identity width must match the incoming signal width.")
            if isinstance(layer, BufferedIdentity) and layer._num_input_features != prod(shape):
                raise ValueError("Buffered Creator identity size must match the preceding layer.")
            if isinstance(layer, BufferedIdentity):
                inference_cycles += prod(shape) + 2
            else:
                layer = Spartan7BufferlessIdentity(fixed_point[0])
        else:
            raise ValueError(f"Spartan-7 convolution export does not support {type(layer).__name__}.")
        converted.append(deepcopy(layer).cpu().eval())
    if not isinstance(converted[-1], (Spartan7Conv1d, Linear)):
        raise ValueError("Spartan-7 convolution export requires a buffered convolution or Linear output.")
    return Sequential(*converted), shape, layers[0].fixed_point_format, fixed_point, inference_cycles


def generate_creator_sequence(
    model: nn.Module, path: Path, input_sample: torch.Tensor, *, part: str, clock_period_ns: float
) -> Path:
    from .spartan7 import save_creator_bundle

    input_shape = tuple(input_sample.shape)
    network, output_shape, input_format, output_format, cycles = _sequence_layers(model, input_shape)
    return save_creator_bundle(
        network.create_design("network"),
        path,
        input_shape,
        output_shape,
        input_format,
        output_format,
        part=part,
        clock_period_ns=clock_period_ns,
        manifest_fields={"inference_cycles": cycles},
    )


def validate_creator_sequence(model: nn.Module, input_sample: torch.Tensor) -> None:
    _sequence_layers(model, tuple(input_sample.shape))
