from elasticai.explorer.targets.descriptor import TargetDescriptor


def create_target():
    return TargetDescriptor.read(__name__).create_target()
