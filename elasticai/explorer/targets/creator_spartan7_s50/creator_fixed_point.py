"""PyTorch forward arithmetic for Creator's Spartan-7 fixed-point dense RTL."""

import torch
from elasticai.creator.arithmetic import FxpArithmetic, FxpParams
from elasticai.creator.file_generation.template import InProjectTemplate, module_to_package
from elasticai.creator.nn.fixed_point import HardTanh, Linear
from elasticai.creator.nn.fixed_point.fxp_round_cut import CutToFixedPoint
from elasticai.creator.nn.fixed_point.hard_tanh.design import HardTanh as HardTanhDesign
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from torch.nn import functional as F


class RequantizeDesign(Design):
    def __init__(self, name, input_format, output_format):
        super().__init__(name)
        self.input_bits, self.input_frac = input_format
        self.output_bits, self.output_frac = output_format

    @property
    def port(self):
        return create_port(x_width=self.input_bits, y_width=self.output_bits)

    def save_to(self, destination):
        shift = self.output_frac - self.input_frac
        bound = 1 << (self.output_bits - 1)
        template = InProjectTemplate(
            package=module_to_package(__name__),
            file_name="creator_requantize.tpl.vhd",
            parameters={
                "layer_name": self.name,
                "input_bits": str(self.input_bits),
                "output_bits": str(self.output_bits),
                "numerator": str(1 << max(shift, 0)),
                "denominator": str(1 << max(-shift, 0)),
                "minimum": str(-bound),
                "maximum": str(bound - 1),
            },
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7Requantize(torch.nn.Module):
    """Convert between adjacent signed fixed-point formats."""

    def __init__(self, input_format, output_format):
        super().__init__()
        self.input_format = input_format
        self.output_format = output_format
        self.arithmetic = FxpArithmetic(FxpParams(*output_format, signed=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CutToFixedPoint.apply(x, self.arithmetic)

    def create_design(self, name: str) -> RequantizeDesign:
        return RequantizeDesign(name, self.input_format, self.output_format)


class CombinationalHardTanhDesign(HardTanhDesign):
    def save_to(self, destination):
        template = InProjectTemplate(
            package=module_to_package(__name__),
            file_name="creator_hard_tanh.tpl.vhd",
            parameters={
                "layer_name": self.name,
                "data_width": str(self._total_bits),
                "min_val": str(self._min_val),
                "max_val": str(self._max_val),
            },
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7HardTanh(HardTanh):
    """Use Creator's hard tanh without adding a clock cycle between dense layers."""

    def create_design(self, name: str) -> CombinationalHardTanhDesign:
        return CombinationalHardTanhDesign(
            name=name,
            total_bits=self._config.total_bits,
            frac_bits=self._config.frac_bits,
            min_val=self._config.round_to_integer(self.min_val),
            max_val=self._config.round_to_integer(self.max_val),
        )


class Spartan7Linear(Linear):
    """Keep Creator's design export and train against its VHDL MAC arithmetic."""

    @property
    def fixed_point_format(self) -> tuple[int, int]:
        return self._config.total_bits, self._config.frac_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return spartan7_linear_forward(x, self.weight, self.bias, self._operations)


def spartan7_linear_forward(x, weight, bias, operations):
    """Evaluate the Creator dense RTL with the given weights and bias."""
    config = operations.config
    scale = 1 << config.frac_bits
    x = operations.quantize(x)
    weight = operations.quantize(weight)
    bias = operations.quantize(bias) if bias is not None else None
    with torch.no_grad():
        accumulator = (x * scale).to(torch.int64) @ (weight * scale).to(torch.int64).T
        if bias is not None:
            # Bias is aligned to the full-precision product.
            accumulator += (bias * scale).to(torch.int64) * scale

        accumulator += scale // 2  # Creator seeds the MAC with half an output LSB.
        # The RTL accumulator wraps at twice the operand width.
        acc_half = 1 << (2 * config.total_bits - 1)
        accumulator = (accumulator + acc_half).remainder(2 * acc_half) - acc_half
        half = 1 << (config.total_bits - 1)
        narrowed = ((accumulator >> config.frac_bits) + half).remainder(2 * half) - half
        narrowed = torch.where((accumulator > 0) & (narrowed < 0), half - 1, narrowed)
        narrowed = torch.where((accumulator < 0) & (narrowed >= 0), -half, narrowed)
        rtl_output = narrowed.to(x.dtype) / scale

    # Backpropagate through a differentiable dense operation. Subtract
    # before adding so the forward result remains exactly on the grid.
    surrogate = F.linear(x, weight, bias)
    return rtl_output + (surrogate - surrogate.detach())
