"""Full-precision CPU inference using PyTorch's exported program format."""

from elasticai.explorer.targets.descriptor import TargetDescriptor

_descriptor = TargetDescriptor.read(__name__)
TARGET_ID = _descriptor.id
create_target = _descriptor.create_target
