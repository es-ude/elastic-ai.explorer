"""Installation metadata and package operations shared by managed targets."""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import find_spec


@dataclass(frozen=True)
class TargetDependency:
    """A Python distribution from a Git source or the package index."""

    package: str
    revision: str | None = None
    git_url: str | None = None

    def requirement(self, revision: str | None = None) -> str:
        revision = revision or self.revision
        if self.git_url:
            source = f"{self.package} @ git+{self.git_url}"
            return f"{source}@{revision}" if revision else source
        return f"{self.package}=={revision}" if revision else self.package

    def installed(self) -> Distribution | None:
        try:
            return distribution(self.package)
        except PackageNotFoundError:
            return None

    def add(self) -> None:
        if self.installed() is None:
            install_package(self.requirement())

    def update(self, revision: str | None) -> None:
        install_package(self.requirement(revision), reinstall=self.package)

    def remove(self) -> None:
        if self.installed() is not None:
            uninstall_package(self.package)


def installed_revision(installed: Distribution, *, mark_editable: bool = True) -> str:
    try:
        source = json.loads(installed.read_text("direct_url.json") or "{}")
    except (OSError, ValueError):
        return installed.version
    if mark_editable and source.get("dir_info", {}).get("editable"):
        return f"{installed.version} (editable)"
    return source.get("vcs_info", {}).get("commit_id") or installed.version


def install_package(requirement: str, *, reinstall: str | None = None) -> None:
    pip_available = find_spec("pip") is not None
    uv = shutil.which("uv")
    if uv and (reinstall is not None or not pip_available):
        command = [uv, "pip", "install", "--python", sys.executable]
        if reinstall is not None:
            command.extend(["--reinstall-package", reinstall])
    elif pip_available:
        command = [sys.executable, "-m", "pip", "install"]
        if reinstall is not None:
            command.append("--force-reinstall")
    else:
        raise RuntimeError("Package installation requires pip in this environment or uv on PATH.")
    subprocess.run([*command, "--", requirement], check=True)


def uninstall_package(package: str) -> None:
    if find_spec("pip") is not None:
        command = [sys.executable, "-m", "pip", "uninstall", "--yes"]
    elif uv := shutil.which("uv"):
        command = [uv, "pip", "uninstall", "--python", sys.executable]
    else:
        raise RuntimeError("Package removal requires pip in this environment or uv on PATH.")
    subprocess.run([*command, "--", package], check=True)
