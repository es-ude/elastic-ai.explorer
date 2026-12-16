from enum import StrEnum


class UnsupportedModelError(ValueError):
    """The target cannot run this exported model for any metric."""


class PlatformID(StrEnum):
    RPI4 = "rpi4"
    RPI5 = "rpi5"
    PICO = "pico"
    PICO2 = "pico2"
