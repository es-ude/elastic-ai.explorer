"""Layer and fixed-point choices supported by the Creator Spartan-7 exporter."""

from torch import nn

from elasticai.explorer.hw_nas.search_space.layer_builder import ReLULayer

from .creator_builders import CreatorLayerBuilder


class NativeLinearLayer(CreatorLayerBuilder):
    """Build a stock Linear and retain the sampled format for hardware export."""

    def build_layer(self, input_shape, search_parameters):
        return self.get_last_layer(input_shape, search_parameters, search_parameters["width"])

    def get_last_layer(self, input_shape, search_parameters, output_shape):
        if (
            not isinstance(input_shape, int)
            or not isinstance(output_shape, int)
            or min(input_shape, output_shape) < 2
        ):
            raise ValueError("Spartan-7 linear requires integer input/output widths of at least two.")
        layer = nn.Linear(input_shape, output_shape, bias=search_parameters.get("bias", True))
        layer.fixed_point_format = (self.total_bits, self.frac_bits)
        return layer, output_shape


class FixedPointReLULayer(CreatorLayerBuilder, ReLULayer):
    """Explorer handles format conversion before building the stock ReLU."""


def fixed_point_choices() -> dict[str, tuple[int, int]]:
    return {f"{total}.{frac}": (total, frac) for total in range(3, 17) for frac in range(1, total - 1)}


def hard_sigmoid_formats() -> tuple[str, ...]:
    return tuple(label for label, (total, frac) in fixed_point_choices().items() if total - frac >= 3)
