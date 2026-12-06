"""Match batch-normalized dense inference to the exported Creator RTL."""

import torch
from elasticai.creator.file_generation.template import InProjectTemplate
from elasticai.creator.nn import BufferlessIdentity
from elasticai.creator.nn.fixed_point import BatchNormedLinear
from elasticai.creator.nn.fixed_point.linear.design import LinearDesign
from elasticai.creator.nn.identity.design import BufferlessDesign

from .creator_fixed_point import spartan7_linear_forward


class _BufferlessIdentityDesign(BufferlessDesign):
    def save_to(self, destination):
        template = InProjectTemplate(
            package="elasticai.creator.nn.identity",
            file_name="bufferless_identity.tpl.vhd",
            parameters={
                "name": self.name,
                "x_width": str(self._num_input_bits),
                "y_width": str(self._num_input_bits),
            },
        )
        # Creator emits a trailing semicolon after port y, which GHDL rejects.
        template.content = [
            line.removesuffix(";") if "$y_width" in line else line for line in template.content
        ]
        destination.create_subpath(self.name).as_file(".vhd").write(template)


class Spartan7BufferlessIdentity(BufferlessIdentity):
    def create_design(self, name: str) -> BufferlessDesign:
        return _BufferlessIdentityDesign(name, self._num_input_bits)


class Spartan7BatchNormedLinear(BatchNormedLinear):
    @property
    def in_features(self) -> int:
        return self._linear.in_features

    @property
    def out_features(self) -> int:
        return self._linear.out_features

    @property
    def fixed_point_format(self) -> tuple[int, int]:
        config = self._operations.config
        return config.total_bits, config.frac_bits

    def _folded_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        norm = self._batch_norm
        scale = (norm.running_var + norm.eps).rsqrt()
        if norm.affine:
            scale = scale * norm.weight
        weight = self.lin_weight * scale[:, None]
        bias = self.lin_bias if self.lin_bias is not None else torch.zeros_like(norm.running_mean)
        bias = (bias - norm.running_mean) * scale
        if norm.affine:
            bias = bias + norm.bias
        return weight, bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return super().forward(x)
        weight, bias = self._folded_parameters()
        return spartan7_linear_forward(x, weight, bias, self._operations)

    def create_design(self, name: str) -> LinearDesign:
        weight, bias = self._folded_parameters()
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("Cannot export non-finite batch-normalized dense parameters.")
        total_bits, frac_bits = self.fixed_point_format
        scale = 1 << frac_bits
        return LinearDesign(
            name=name,
            in_feature_num=self.in_features,
            out_feature_num=self.out_features,
            total_bits=total_bits,
            frac_bits=frac_bits,
            weights=(self._operations.quantize(weight) * scale).int().tolist(),
            bias=(self._operations.quantize(bias) * scale).int().tolist(),
        )
