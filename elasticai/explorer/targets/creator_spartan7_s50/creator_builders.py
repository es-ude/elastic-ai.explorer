"""Creator fixed-point search operations and format configuration."""

from elasticai.explorer.hw_nas.search_space.layer_builder import LayerBuilder

CREATOR_TOTAL_BITS = 8
CREATOR_FRAC_BITS = 4
DEFAULT_CREATOR_FORMAT = (CREATOR_TOTAL_BITS, CREATOR_FRAC_BITS)


def parse_creator_format(value: str) -> tuple[int, int]:
    """Parse a signed fixed-point format written as total.fractional bits."""
    if not isinstance(value, str):
        raise ValueError('Creator fixed-point formats must be quoted strings such as "8.4".')
    total, _, fractional = value.partition(".")
    if not total.isdecimal() or not fractional.isdecimal():
        raise ValueError(f"Invalid Creator fixed-point format: {value!r}")
    total_bits, frac_bits = int(total), int(fractional)
    if not 3 <= total_bits <= 16 or not 1 <= frac_bits < total_bits - 1:
        raise ValueError(f"Unsupported Creator fixed-point format: {value!r}")
    return total_bits, frac_bits


class CreatorLayerBuilder(LayerBuilder):
    def __init__(self, fixed_point: tuple[int, int] = DEFAULT_CREATOR_FORMAT):
        self.total_bits, self.frac_bits = fixed_point


class CreatorLinearLayer(CreatorLayerBuilder):
    def build_layer(self, input_shape, search_parameters: dict):
        return self.get_last_layer(input_shape, search_parameters, search_parameters["width"])

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        from .creator_fixed_point import Spartan7Linear

        if (
            not isinstance(input_shape, int)
            or not isinstance(output_shape, int)
            or min(input_shape, output_shape) < 2
        ):
            raise ValueError("creator_linear requires integer input/output widths of at least two.")
        return Spartan7Linear(input_shape, output_shape, self.total_bits, self.frac_bits), output_shape


class CreatorReLULayer(CreatorLayerBuilder):
    def build_layer(self, input_shape, search_parameters: dict):
        from elasticai.creator.nn.fixed_point import ReLU

        return ReLU(total_bits=self.total_bits), input_shape

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        if input_shape != output_shape:
            raise ValueError("creator_relu preserves its input width.")
        return self.build_layer(input_shape, search_parameters)


class CreatorHardTanhLayer(CreatorLayerBuilder):
    def build_layer(self, input_shape, search_parameters: dict):
        from .creator_fixed_point import Spartan7HardTanh

        return Spartan7HardTanh(self.total_bits, self.frac_bits), input_shape

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        if input_shape != output_shape:
            raise ValueError("creator_hard_tanh preserves its input width.")
        return self.build_layer(input_shape, search_parameters)


class CreatorScalarActivationLayer(CreatorLayerBuilder):
    activation_class: str

    def build_layer(self, input_shape, search_parameters: dict):
        from . import creator_activations

        activation = getattr(creator_activations, self.activation_class)
        return activation(self.total_bits, self.frac_bits), input_shape

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        if input_shape != output_shape:
            raise ValueError("Creator scalar activations preserve their input width.")
        return self.build_layer(input_shape, search_parameters)


class CreatorHardSigmoidLayer(CreatorScalarActivationLayer):
    activation_class = "Spartan7HardSigmoid"


class CreatorLookupSigmoidLayer(CreatorScalarActivationLayer):
    activation_class = "Spartan7LookupSigmoid"


class CreatorLookupTanhLayer(CreatorScalarActivationLayer):
    activation_class = "Spartan7LookupTanh"


class CreatorLookupSiLULayer(CreatorScalarActivationLayer):
    activation_class = "Spartan7LookupSiLU"
