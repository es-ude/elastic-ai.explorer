"""Creator VHDL target for the AMD Spartan-7 XC7S50."""

from elasticai.explorer.targets.descriptor import TargetDescriptor

_descriptor = TargetDescriptor.read(__name__)
TARGET_ID = _descriptor.id
CREATOR_DEPENDENCY = _descriptor.dependency
create_target = _descriptor.create_target
spartan7_s50_platform = create_target
