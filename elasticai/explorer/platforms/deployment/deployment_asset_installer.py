import argparse
import os
import tarfile
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

from elasticai.explorer import get_path_to_crosscompile_environments
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.device_communication import Host, RPiHost, SSHParams


@dataclass(frozen=True)
class DeploymentAssetArchive:
    name: str
    platform: PlatformID
    tag: str = "deployment-assets"
    base_url: str = "https://github.com/es-ude/elastic-ai.explorer/releases/download"

    @property
    def url(self) -> str:
        return f"{self.base_url}/{self.tag}/{self.name}"


class DeploymentAssetInstaller(ABC):
    def __init__(self, archive: DeploymentAssetArchive) -> None:
        self.archive = archive

    @abstractmethod
    def install(self, destination: Path):
        pass

    def download(self, destination: Path) -> Path:
        local_path = destination / self.archive.name
        urlretrieve(self.archive.url, local_path)
        return local_path

    @staticmethod
    def extract(origin: Path, destination: Path):
        with tarfile.open(origin) as tf:
            tf.extractall(destination, filter='data')


class CrosscompileEnvInstaller(DeploymentAssetInstaller):
    def __init__(self, archive: DeploymentAssetArchive) -> None:
        super().__init__(archive)

    def install(
            self,
            destination: Path,
            pi_host: Host | None = None,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_is_installed = self._env_is_installed(destination)
            pi_needs_libtorch = self._pi_needs_libtorch(pi_host)

            if not env_is_installed or pi_needs_libtorch:
                filepath = self.download(Path(tmp))

            if not env_is_installed:
                os.makedirs(destination, exist_ok=True)
                self.extract(filepath, destination)

            if pi_needs_libtorch and pi_host is not None:
                pi_host.put_file(filepath, ".")
                pi_host.run_command(self._remote_install_command)

    def _pi_host_is_valid(self) -> bool:
        return self.archive.platform == PlatformID.RPI4 or self.archive.platform == PlatformID.RPI5

    def _pi_needs_libtorch(self, pi_host: Host | None) -> bool:
        if pi_host is None or not self._pi_host_is_valid():
            return False

        result = pi_host.run_command("ls -A /code/libtorch 2>/dev/null || true")
        return not bool(result.strip())

    def _env_is_installed(self, destination: Path) -> bool:
        environment_dir = destination / self.archive.platform.value
        return environment_dir.is_dir() and any(environment_dir.iterdir())

    @property
    def _remote_install_command(self) -> str:
        return (
            'set -e && '
            'TMP="$(mktemp -d)" && '
            f'tar xzf ~/{self.archive.name} -C "$TMP" && '
            'sudo rm -rf /code/libtorch && '
            'sudo mkdir -p /code && '
            f'sudo mv "$TMP/{self.archive.platform.value}/code/libtorch" /code/libtorch && '
            f'rm -rf "$TMP" ~/{self.archive.name}'
        )


CROSSCOMPILE_ENV_ARCHIVES: dict[PlatformID, DeploymentAssetArchive] = {
    PlatformID.RPI4: DeploymentAssetArchive(
        name="rpi4-crosscompile-env.tar.gz",
        platform=PlatformID.RPI4
    ),
    PlatformID.RPI5: DeploymentAssetArchive(
        name="rpi5-crosscompile-env.tar.gz",
        platform=PlatformID.RPI5
    ),
    PlatformID.PICO: DeploymentAssetArchive(
        name="pico-crosscompile-env.tar.gz",
        platform=PlatformID.PICO
    )
}

def install_crosscompile_environments(
    platform: PlatformID,
    pi_host: Host | None = None,
    local_install_location: Path | None = None
):
    if local_install_location is None:
        local_install_location = get_path_to_crosscompile_environments()

    installer = CrosscompileEnvInstaller(
        archive=CROSSCOMPILE_ENV_ARCHIVES[platform],
    )

    installer.install(
        destination=local_install_location,
        pi_host=pi_host,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m elasticai.explorer.platforms.deployment.deployment_asset_installer",
        description="Install Crosscompile Environments for a Raspberry Pi 4, 5 or Pico.",
    )
    parser.add_argument(
        "hw_platform",
        choices=["rpi4", "rpi5", "pico"],
        help="Target hardware platform ('rpi4', 'rpi5' or 'pico')",
    )
    parser.add_argument(
        "--pi-host", "-H",
        metavar="HOST",
        help="Pi hostname for SSH installation",
    )
    parser.add_argument(
        "--pi-user", "-u",
        metavar="USER",
        help="Pi SSH username",
    )
    parser.add_argument(
        "path",
        metavar="PATH",
        help="Local Installation Path",
        type=Path
    )

    _args = parser.parse_args()

    if _args.pi_host and not _args.pi_user:
        parser.error("--pi-host requires --pi-user")

    if _args.pi_user and not _args.pi_host:
        parser.error("--pi-user requires --pi-host")

    return _args


if __name__ == "__main__":
    args = _parse_args()

    install_crosscompile_environments(
        platform=PlatformID(args.hw_platform),
        local_install_location=args.path,
        pi_host=RPiHost(
            params=SSHParams(
                hostname=args.pi_host,
                username=args.pi_user
            )
        )
        if args.pi_host is not None else None
    )
