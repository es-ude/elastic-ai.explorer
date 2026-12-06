from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Type

from elasticai.explorer.platforms.deployment.compiler import Compiler
from elasticai.explorer.platforms.deployment.device_communication import Host
from elasticai.explorer.platforms.deployment.hw_manager import HWManager
from elasticai.explorer.platforms.generator.generator import Generator
from elasticai.explorer.targets import TARGET_ENTRY_POINT_GROUP as TARGET_ENTRY_POINT_GROUP
from elasticai.explorer.targets.management import TargetDependency

if TYPE_CHECKING:
    from elasticai.explorer.hw_nas.estimators import Estimator
    from elasticai.explorer.hw_nas.search_space.capabilities import TargetCapabilities

PROJECT_TARGET_FILE = Path(".elasticai-explorer/target")


@dataclass(frozen=True)
class GeneratorCapabilitiesFactory:
    """A capabilities factory that can reuse the generator selected for export."""

    build: Callable[[Generator | None], TargetCapabilities]

    def __call__(self, generator: Generator | None = None) -> TargetCapabilities:
        return self.build(generator)


@dataclass
class HWPlatform:
    id: str
    info: str
    model_generator: Type[Generator]
    platform_manager: Type[HWManager] | None = None
    communication_protocol: Type[Host] | None = None
    compiler: Type[Compiler] | None = None
    resource_estimator: Callable[..., Estimator] | None = None
    capabilities_factory: Callable[[], TargetCapabilities] | None = None

    dependency: TargetDependency | None = None
    required_tools: tuple[str, ...] = ()

    def __post_init__(self):
        components = (self.platform_manager, self.communication_protocol, self.compiler)
        if any(component is None for component in components) and any(
            component is not None for component in components
        ):
            raise ValueError("A deployment platform requires a hardware manager, host, and compiler.")


class KnowledgeRepository:
    def __init__(self):
        self.supported_hw_platforms = {}

    def register_hw_platform(self, platform: HWPlatform):
        self.supported_hw_platforms[platform.id] = platform

    def fetch_hw_info(self, name: str) -> HWPlatform:
        return self.supported_hw_platforms[name]

    def available_target_ids(self) -> list[str]:
        """List registered platforms and discoverable managed targets."""
        from elasticai.explorer.targets.catalog import managed_target_ids

        return sorted(self.supported_hw_platforms.keys() | managed_target_ids())

    def load_target(self, name: str) -> HWPlatform:
        """Load a target factory and register it in this repository."""
        if name in self.supported_hw_platforms:
            return self.fetch_hw_info(name)

        from elasticai.explorer.targets.catalog import load_managed_target

        platform = load_managed_target(name)
        self.register_hw_platform(platform)
        return platform

    def load_project_target(self, project_dir: Path) -> HWPlatform:
        """Load the target saved by `explorer targets use` for this project."""
        name = (project_dir / PROJECT_TARGET_FILE).read_text(encoding="utf-8").strip()
        return self.load_target(name)

    def load_target_capabilities(
        self, name: str, *, generator: Generator | None = None
    ) -> TargetCapabilities | None:
        """Resolve the target's search-space contract in the current process."""
        target = self.load_target(name)
        factory = target.capabilities_factory
        if factory is None:
            return None
        capabilities = (
            factory(generator) if isinstance(factory, GeneratorCapabilitiesFactory) else factory()
        )
        if capabilities.target_id != target.id:
            raise ValueError(f"Capabilities for {target.id!r} identify {capabilities.target_id!r}.")
        for operation, spec in capabilities.operations.items():
            if spec.builder is None and operation != "identity":
                raise ValueError(f"Target {target.id!r} provides no builder for {operation!r}.")
        return capabilities

    def restore_target_capabilities(self, provenance: dict[str, str | None]) -> TargetCapabilities:
        """Resolve the target contract recorded with a saved search."""
        target_id = provenance["target_id"]
        capabilities = self.load_target_capabilities(target_id)
        if capabilities is None:
            raise ValueError(f"Target {target_id!r} no longer provides search capabilities.")
        expected_revision = provenance.get("revision")
        if expected_revision is not None and capabilities.revision != expected_revision:
            raise ValueError(
                f"Target {target_id!r} requires revision {expected_revision!r}; "
                f"the installed revision is {capabilities.revision!r}."
            )
        return capabilities
