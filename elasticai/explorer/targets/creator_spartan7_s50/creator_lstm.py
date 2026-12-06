"""Creator LSTM training with a Spartan-7 addressed sequence controller."""

from copy import deepcopy

import torch
from elasticai.creator.file_generation.template import InProjectTemplate, module_to_package
from elasticai.creator.nn.fixed_point.lstm.layer import FixedPointLSTMWithHardActivations, LSTMNetwork
from elasticai.creator.nn.fixed_point.math_operations import MathOperations
from elasticai.creator.nn.sequential.design import Sequential
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design

from .creator_activations import Spartan7HardSigmoid
from .creator_builders import CreatorLayerBuilder
from .creator_fixed_point import Spartan7HardTanh, Spartan7Linear


class Spartan7LSTMCellDesign(Design):
    """Fixed-point recurrent cell with explicit sequence length and feature addressing."""

    def __init__(self, name, model):
        super().__init__(name)
        cell = model.lstm.cell
        bits, frac = model.fixed_point_format
        length, features = model.input_shape
        hidden_size = cell.hidden_size
        self._port = create_port(
            x_width=bits,
            y_width=bits,
            x_count=length * features,
            y_count=hidden_size,
        )
        self.parameters = {
            "layer_name": name,
            "data_width": str(bits),
            "frac_width": str(frac),
            "x_addr_width": str(self.port["x_address"].width),
            "y_addr_width": str(self.port["y_address"].width),
            "input_size": str(features),
            "hidden_size": str(hidden_size),
            "time_steps": str(length),
            "sigmoid_slope": str(cell.sigmoid._config.round_to_integer(1 / 6)),
            "sigmoid_intercept": str(cell.sigmoid._config.round_to_integer(0.5)),
            "weights_input": self._rom(cell.linear_ih, cell.linear_ih.weight),
            "weights_hidden": self._rom(cell.linear_hh, cell.linear_hh.weight),
            "biases_input": self._rom(cell.linear_ih, cell.linear_ih.bias),
            "biases_hidden": self._rom(cell.linear_hh, cell.linear_hh.bias),
        }

    @staticmethod
    def _rom(layer, values) -> str:
        if values is None:
            return "others => 0"
        if not torch.isfinite(values).all():
            raise ValueError("Cannot export non-finite recurrent parameters.")
        grid = layer._operations.quantize(values.detach())
        encoded = (grid.flatten() * (1 << layer._config.frac_bits)).to(torch.int64)
        return ", ".join(str(value) for value in encoded.tolist())

    @property
    def port(self):
        return self._port

    def save_to(self, destination):
        template = InProjectTemplate(
            package=module_to_package(__name__),
            file_name="creator_lstm.tpl.vhd",
            parameters=self.parameters,
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7LSTMNetwork(LSTMNetwork):
    """One Creator LSTM with hard gates and a single fixed-point dense head."""

    def __init__(self, input_shape, hidden_size, output_size, total_bits, frac_bits, bias):
        fixed_point = (total_bits, frac_bits)
        self.input_shape = tuple(input_shape)
        self.output_size = output_size
        self.fixed_point_format = fixed_point
        recurrent = FixedPointLSTMWithHardActivations(
            *fixed_point, input_size=self.input_shape[1], hidden_size=hidden_size, bias=bias
        )
        # The Creator recurrent loop stays the reference. Its gate projections
        # and hard activations use the arithmetic implemented by this target.
        cell = recurrent.cell
        cell.linear_ih = Spartan7Linear(recurrent.input_size, 4 * hidden_size, *fixed_point, bias=bias)
        cell.linear_hh = Spartan7Linear(hidden_size, 4 * hidden_size, *fixed_point, bias=bias)
        cell.sigmoid = Spartan7HardSigmoid(*fixed_point)
        cell.tanh = Spartan7HardTanh(*fixed_point)
        cell._operations = Spartan7LSTMMathOperations(recurrent.fixed_point_config)
        super().__init__([recurrent, Spartan7Linear(hidden_size, output_size, *fixed_point)])

    @property
    def inference_cycles(self) -> int:
        steps, features = self.input_shape
        hidden_size = self.lstm.hidden_size
        # Two dot products, two bias loads and one activation per gate.
        gate_cycles = features + hidden_size + 3
        recurrent_cycles = steps * (hidden_size * (4 * gate_cycles + 1) + 1)
        return recurrent_cycles + self.output_size * (hidden_size + 1) + 2

    def forward(self, sample):
        if sample.ndim != 3 or tuple(sample.shape[1:]) != self.input_shape:
            raise ValueError(f"Creator LSTM expects batched input with sample shape {self.input_shape}.")
        zeros = sample.new_zeros((1, len(sample), self.lstm.hidden_size))
        outputs, _ = self.lstm(sample, (zeros, zeros))
        return self.layers(outputs[:, -1])

    def create_design(self, name):
        from .spartan7 import creator_linear_for_export

        dense = creator_linear_for_export(self.layers[0], self.fixed_point_format)
        designs = [Spartan7LSTMCellDesign(f"{name}_cell", self), dense.create_design(f"{name}_dense")]
        return Sequential(designs, name=name)


class Spartan7LSTMMathOperations(MathOperations):
    def add(self, left, right):
        return (left + right).clamp(self.config.minimum_as_rational, self.config.maximum_as_rational)

    def mul(self, left, right):
        scale = 1 << self.config.frac_bits
        with torch.no_grad():
            product = (left * scale).to(torch.int64) * (right * scale).to(torch.int64)
            narrowed = torch.div(product, scale, rounding_mode="trunc")
            result = (
                narrowed.clamp(self.config.minimum_as_integer, self.config.maximum_as_integer).to(
                    left.dtype
                )
                / scale
            )
        surrogate = super().mul(left, right)
        return result + (surrogate - surrogate.detach())


class CreatorLSTMNetworkLayer(CreatorLayerBuilder):
    def build_layer(self, input_shape, search_parameters):
        raise ValueError("Creator LSTMNetwork must be a standalone output block.")

    def get_last_layer(self, input_shape, search_parameters, output_shape):
        if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 2 or min(input_shape) < 1:
            raise ValueError("Creator LSTMNetwork expects input shape [sequence_length, input_size].")
        hidden_size = search_parameters["hidden_size"]
        if not isinstance(output_shape, int) or min(hidden_size, output_shape) < 2:
            raise ValueError("Creator LSTMNetwork requires at least two hidden units and outputs.")
        layer = Spartan7LSTMNetwork(
            input_shape,
            hidden_size,
            output_shape,
            self.total_bits,
            self.frac_bits,
            search_parameters.get("bias", True),
        )
        return layer, output_shape


def plan_lstm_network(model, input_shape):
    if model.input_shape != input_shape:
        raise ValueError(f"Creator LSTMNetwork expected {model.input_shape}, got {input_shape}.")
    model = deepcopy(model).cpu().eval()
    return (
        model,
        (model.output_size,),
        model.fixed_point_format,
        model.fixed_point_format,
        model.inference_cycles,
    )
