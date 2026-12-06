"""Layer builders for Creator's batch-normalized dense and identity designs."""

from math import prod

from .creator_builders import CreatorLayerBuilder


class CreatorBatchNormedLinearLayer(CreatorLayerBuilder):
    def build_layer(self, input_shape, search_parameters: dict):
        return self.get_last_layer(input_shape, search_parameters, search_parameters["width"])

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        from .creator_dense_layers import Spartan7BatchNormedLinear

        if not isinstance(input_shape, int) or not isinstance(output_shape, int):
            raise ValueError("creator_batch_normed_linear requires flat feature vectors.")
        if min(input_shape, output_shape) < 2:
            raise ValueError("Creator dense layers require at least two input and output features.")
        return (
            Spartan7BatchNormedLinear(
                self.total_bits,
                self.frac_bits,
                input_shape,
                output_shape,
                bias=search_parameters.get("bias", True),
                bn_eps=search_parameters.get("bn_eps", 1e-5),
                bn_momentum=search_parameters.get("bn_momentum", 0.1),
                bn_affine=search_parameters.get("bn_affine", True),
            ),
            output_shape,
        )


class _CreatorIdentityLayer(CreatorLayerBuilder):
    @staticmethod
    def _feature_count(input_shape) -> int:
        shape = (input_shape,) if isinstance(input_shape, int) else input_shape
        if not isinstance(shape, (tuple, list)) or not 1 <= len(shape) <= 2:
            raise ValueError("Creator identity requires a feature vector or channel-by-time tensor.")
        if any(not isinstance(size, int) or size <= 0 for size in shape):
            raise ValueError("Creator identity requires positive input dimensions.")
        return prod(shape)

    def get_last_layer(self, input_shape, search_parameters: dict, output_shape):
        if input_shape != output_shape:
            raise ValueError("Creator identity preserves its input shape.")
        return self.build_layer(input_shape, search_parameters)


class CreatorBufferedIdentityLayer(_CreatorIdentityLayer):
    def build_layer(self, input_shape, search_parameters: dict):
        from elasticai.creator.nn import BufferedIdentity

        features = self._feature_count(input_shape)
        if features < 2:
            raise ValueError("Creator buffered identity requires at least two input features.")
        return BufferedIdentity(features, self.total_bits), input_shape


class CreatorBufferlessIdentityLayer(_CreatorIdentityLayer):
    def build_layer(self, input_shape, search_parameters: dict):
        from .creator_dense_layers import Spartan7BufferlessIdentity

        self._feature_count(input_shape)
        return Spartan7BufferlessIdentity(self.total_bits), input_shape
