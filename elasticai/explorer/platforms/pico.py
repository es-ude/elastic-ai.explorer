"""Hardware platform registration shared by both generations of Pico."""

from elasticai.explorer.knowledge_repository import HWPlatform
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import PicoCompiler
from elasticai.explorer.platforms.deployment.device_communication import PicoHost
from elasticai.explorer.platforms.deployment.hw_manager import PicoHWManager
from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator


def create_pico_platform(board: PlatformID) -> HWPlatform:
    descriptions = {
        PlatformID.PICO: "Raspberry Pi Pico (RP2040)",
        PlatformID.PICO2: "Raspberry Pi Pico 2 (RP2350, Arm)",
    }
    if board not in descriptions:
        raise ValueError(f"Unsupported Pico board: {board}")
    return HWPlatform(board, descriptions[board], LitertGenerator, PicoHWManager, PicoHost, PicoCompiler)
