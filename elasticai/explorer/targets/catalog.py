"""Discover managed targets from bundled declarations and installed plugins."""

from dataclasses import replace
from importlib import import_module
from importlib.metadata import entry_points
from pkgutil import iter_modules
from types import ModuleType

from elasticai.explorer import targets
from elasticai.explorer.knowledge_repository import HWPlatform
from elasticai.explorer.targets import TARGET_ENTRY_POINT_GROUP
from elasticai.explorer.targets.descriptor import TargetDescriptor
from elasticai.explorer.targets.management import TargetDependency


def bundled_targets() -> dict[str, TargetDescriptor | ModuleType]:
    """Discover target declarations in immediate public subpackages."""
    result = {}
    for module in iter_modules(targets.__path__):
        if not module.ispkg or module.name.startswith("_"):
            continue
        name = f"{targets.__name__}.{module.name}"
        package = TargetDescriptor.find(name)
        if package is None:
            package = import_module(name)
            target_id = getattr(package, "TARGET_ID", None)
            if not isinstance(target_id, str) or not target_id:
                raise ValueError(f"{name} must declare a nonempty TARGET_ID.")
            if not callable(getattr(package, "create_target", None)):
                raise ValueError(f"{name} must provide a create_target() factory.")
        else:
            target_id = package.id
        if target_id in result:
            raise ValueError(f"Duplicate bundled target ID {target_id!r}.")
        result[target_id] = package
    return result


def managed_target_ids() -> list[str]:
    plugins = entry_points(group=TARGET_ENTRY_POINT_GROUP)
    return sorted(bundled_targets().keys() | {plugin.name for plugin in plugins})


def check_plugin_package_target(name: str) -> None:
    if name in bundled_targets():
        raise ValueError("--package is for third-party target IDs.")


def load_managed_target(name: str) -> HWPlatform:
    metadata = target_metadata(name)
    return metadata.create_target() if isinstance(metadata, TargetDescriptor) else metadata


def target_metadata(name: str) -> TargetDescriptor | HWPlatform:
    """Read descriptor metadata without importing optional target implementations."""
    package = bundled_targets().get(name)
    if isinstance(package, TargetDescriptor):
        return package
    if package is not None:
        platform = package.create_target()
        if not isinstance(platform, HWPlatform) or platform.id != name:
            raise ValueError(f"Bundled target {name!r} must return an HWPlatform with the same ID.")
        return platform
    plugins = entry_points(group=TARGET_ENTRY_POINT_GROUP, name=name)
    if not plugins:
        raise ValueError(f"Unknown target {name!r}. Install its target package first.")
    if len(plugins) > 1:
        raise ValueError(f"Multiple installed plugins provide target {name!r}.")
    plugin = plugins[name]
    platform = plugin.load()()
    if not isinstance(platform, HWPlatform) or platform.id != name:
        raise ValueError(f"Target plugin {name!r} must return an HWPlatform with the same ID.")
    if platform.dependency is None and plugin.dist is not None:
        platform = replace(platform, dependency=TargetDependency(plugin.dist.metadata["Name"]))
    return platform
