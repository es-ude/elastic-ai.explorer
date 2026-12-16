import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from python_on_whales import docker
from python_on_whales.exceptions import DockerException, NoSuchImage

from elasticai.explorer import get_path_to_pico_environment, get_path_to_rbpi_environment
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.libtorch_installer import install_libtorch


@dataclass
class CompilerParams:
    image_name: str = "cross"
    library_path: Path = Path("./code/libtorch")
    path_to_dockerfile: Path = get_path_to_rbpi_environment() / "Dockerfile.pibase"
    build_context: Path = get_path_to_rbpi_environment()


@dataclass
class PicoCompilerParams(CompilerParams):
    """Pico build settings. Omit arena sizes to use the board defaults."""

    image_name: str = "picobase"
    library_path: Path = Path("code")
    path_to_dockerfile: Path = Path("Dockerfile.picobase")
    build_context: Path = get_path_to_pico_environment()
    latency_tensor_arena_bytes: int | None = None
    accuracy_tensor_arena_bytes: int | None = None

    def __post_init__(self) -> None:
        self.path_to_dockerfile = self.build_context / self.path_to_dockerfile
        for size in (self.latency_tensor_arena_bytes, self.accuracy_tensor_arena_bytes):
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError("Tensor arena sizes must be positive integers in bytes.")

    def arena_build_args(self) -> dict[str, str]:
        sizes = {
            "LATENCY_TENSOR_ARENA_BYTES": self.latency_tensor_arena_bytes,
            "ACCURACY_TENSOR_ARENA_BYTES": self.accuracy_tensor_arena_bytes,
        }
        return {key: str(size) for key, size in sizes.items() if size is not None}


class Compiler(ABC):
    @abstractmethod
    def __init__(self, compiler_params: CompilerParams, target_platform: PlatformID):
        pass

    @abstractmethod
    def is_setup(self) -> bool:
        pass

    @abstractmethod
    def setup(self) -> None:
        pass

    @abstractmethod
    def compile_code(self, source: Path) -> Path:
        pass


class RPICompiler(Compiler):
    def __init__(self, compiler_params: CompilerParams, target_platform: PlatformID):
        self.target_platform: PlatformID = target_platform
        self.logger = logging.getLogger("RPICompiler")
        self.image_name: str = compiler_params.image_name  # "cross"
        self.path_to_dockerfile: Path = Path(compiler_params.path_to_dockerfile)
        self.context_path: Path = Path(compiler_params.build_context)
        self.libtorch_path: Path = Path(compiler_params.library_path)
        if not self.is_setup():
            self.setup()
        self._ensure_libtorch()

    def is_setup(self) -> bool:
        return bool(docker.images(self.image_name))

    # todo: docker image in docker_registry
    def setup(self) -> None:
        self.logger.info("Crosscompiler has not been Setup. Setup Crosscompiler...")
        docker.build(self.context_path, file=self.path_to_dockerfile, tags=self.image_name)
        self.logger.debug("Crosscompiler available now.")

    def _is_libtorch_available(self) -> bool:
        libtorch_dir = (self.context_path / self.libtorch_path).resolve()
        return libtorch_dir.is_dir() and any(libtorch_dir.iterdir())

    def _ensure_libtorch(self) -> None:
        if self._is_libtorch_available():
            return

        install_libtorch(self.target_platform, install_locally=True)

    def compile_code(self, source: Path) -> Path:
        docker.build(
            self.context_path,
            file=self.context_path / "Dockerfile.picross",
            output={"type": "local", "dest": str(self.context_path / "bin")},
            build_args={
                "BASE_IMAGE": self.image_name,
                "NAME_OF_EXECUTABLE": source.stem,
                "PROGRAM_CODE": str(source),
                "HOST_LIBTORCH_PATH": str(self.libtorch_path),
            },
        )
        path_to_executable = self.context_path / "bin" / source.stem
        self.logger.info("Compilation finished. Program available in %s", path_to_executable)
        return path_to_executable


class FirmwareSizeError(RuntimeError):
    """The model and measurement firmware exceed the target's flash or RAM."""


class PicoCompiler(Compiler):
    def __init__(self, compiler_params: CompilerParams, target_platform: PlatformID = PlatformID.PICO):
        if target_platform not in (PlatformID.PICO, PlatformID.PICO2):
            raise ValueError(f"Unsupported Pico board: {target_platform}")
        self.board = PlatformID(target_platform).value
        self.context_path = Path(compiler_params.build_context)
        self.output_dir = self.context_path / "bin" / self.board
        self.image_name = f"{compiler_params.image_name}:{self.board}"
        self.path_to_dockerfile = Path(compiler_params.path_to_dockerfile)
        self.build_args = {
            "PICO_BOARD": self.board,
            "CROSS_COMPILER_PATH": str(compiler_params.library_path),
        }
        self.arena_args = (
            compiler_params.arena_build_args() if isinstance(compiler_params, PicoCompilerParams) else {}
        )
        if not self.is_setup():
            self.setup()

    def is_setup(self) -> bool:
        try:
            labels = docker.image.inspect(self.image_name).config.labels or {}
        except NoSuchImage:
            return False
        # Images built before resolver extraction have the same board tag.
        return labels.get("org.elasticai.pico.resolver") == "1"

    def setup(self) -> None:
        docker.build(
            context_path=self.context_path,
            tags=self.image_name,
            file=self.path_to_dockerfile,
            build_args=self.build_args,
        )
        self.__dict__.pop("resolver_methods", None)

    @cached_property
    def resolver_methods(self) -> dict[str, str]:
        """Read the built-in registrations once from the selected board's image."""
        mapping = docker.run(
            self.image_name, ["cat", "/opt/tflm-resolver.json"], remove=True, networks=["none"]
        )
        return json.loads(mapping)

    def compile_code(self, source: Path) -> Path:
        try:
            self._build_firmware(source)
        except DockerException as exc:
            # Only linker memory errors can be specific to the model and measurement.
            for line in (exc.stderr or "").splitlines():
                if "overflowed by" in line or "will not fit in region" in line:
                    raise FirmwareSizeError(line.strip()) from exc
            raise
        return self.output_dir / f"{source.stem}.uf2"

    def _build_firmware(self, source: Path) -> None:
        docker.build(
            context_path=self.context_path,
            tags=f"pico-builder:{self.board}",
            progress=False,  # Capture linker diagnostics in DockerException.stderr.
            output={"type": "local", "dest": str(self.output_dir)},
            file=self.context_path / "Dockerfile.picocross",
            build_args={
                **self.build_args,
                **self.arena_args,
                "BASE_IMAGE": self.image_name,
                "SOURCE_NAME": source.stem,
                "PATH_TO_SOURCE": str(source),
            },
        )
