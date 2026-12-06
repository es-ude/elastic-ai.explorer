"""Creator activations for the addressed dense-layer interface."""

import torch
from elasticai.creator.file_generation.template import InProjectTemplate, module_to_package
from elasticai.creator.nn.fixed_point import AdaptableSiLU, HardSigmoid, Sigmoid, Tanh
from elasticai.creator.vhdl.auto_wire_protocols.port_definitions import create_port
from elasticai.creator.vhdl.design.design import Design
from elasticai.creator.vhdl.shared_designs.precomputed_scalar_function import PrecomputedScalarFunction


class CombinationalHardSigmoidDesign(Design):
    def __init__(self, name, config):
        super().__init__(name)
        self.config = config

    @property
    def port(self):
        return create_port(x_width=self.config.total_bits, y_width=self.config.total_bits)

    def save_to(self, destination):
        cfg = self.config
        template = InProjectTemplate(
            package=module_to_package(__name__),
            file_name="creator_hard_sigmoid.tpl.vhd",
            parameters={
                "layer_name": self.name,
                "data_width": str(cfg.total_bits),
                "scale": str(1 << cfg.frac_bits),
                "slope": str(cfg.round_to_integer(1 / 6)),
                "intercept": str(cfg.round_to_integer(0.5)),
            },
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7HardSigmoid(HardSigmoid):
    """Keep Creator's quantized thresholds and slope with combinational timing."""

    def __init__(self, total_bits: int, frac_bits: int):
        super().__init__(total_bits, frac_bits, slope=1 / 6)
        if self._config.maximum_as_rational < 3:
            raise ValueError("Creator hard sigmoid requires a format that represents +3.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self._config
        scale = 1 << cfg.frac_bits
        with torch.no_grad():
            raw = (x * scale).to(torch.int64)
            middle = torch.div(raw * cfg.round_to_integer(1 / 6), scale, rounding_mode="trunc")
            middle += cfg.round_to_integer(0.5)
            output = torch.where(raw <= -3 * scale, 0, middle)
            output = torch.where(raw >= 3 * scale, scale, output).to(x.dtype) / scale
        surrogate = super().forward(x)
        return output + (surrogate - surrogate.detach())

    def create_design(self, name: str) -> CombinationalHardSigmoidDesign:
        return CombinationalHardSigmoidDesign(name, self._config)


class CombinationalLookupDesign(PrecomputedScalarFunction):
    def save_to(self, destination):
        pairs = self._compute_io_pairs()
        branches = [
            f"{'if' if index == 0 else 'elsif'} signed_x <= {x} then "
            f"signed_y <= to_signed({y}, signed_y'length);"
            for index, (x, y) in enumerate(pairs[:-1])
        ]
        branches.append(f"else signed_y <= to_signed({pairs[-1][1]}, signed_y'length); end if;")
        template = InProjectTemplate(
            file_name="creator_lookup.tpl.vhd",
            package=module_to_package(__name__),
            parameters={
                "name": self.name,
                "input_data_width": str(self._input_width),
                "output_data_width": str(self._output_width),
                "process_content": branches,
            },
        )
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7Lookup:
    """Use Creator's table values and training forward pass."""

    def __init__(self, total_bits: int, frac_bits: int):
        bound = 2 ** (total_bits - frac_bits - 1)
        start, stop = max(-8, -bound), min(8, bound - 0.5)
        super().__init__(
            total_bits=total_bits,
            frac_bits=frac_bits,
            num_steps=int(2 * (stop - start)) + 1,
            sampling_intervall=(start, stop),
        )

    def create_design(self, name: str) -> CombinationalLookupDesign:
        cfg = self._config
        return CombinationalLookupDesign(
            name,
            cfg.total_bits,
            cfg.total_bits,
            self._forward_nograd,
            self.get_lut_integer()[0],
        )


class Spartan7LookupSigmoid(Spartan7Lookup, Sigmoid):
    pass


class Spartan7LookupTanh(Spartan7Lookup, Tanh):
    pass


class Spartan7LookupSiLU(Spartan7Lookup, AdaptableSiLU):
    pass
