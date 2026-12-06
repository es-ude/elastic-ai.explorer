import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from elasticai.explorer import get_path_to_rbpi_environment
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.libtorch_installer import install_libtorch


@dataclass
class CompilerParams:
    image_name: str = "cross"
    library_path: Path = Path("./code/libtorch")
    path_to_dockerfile: Path = get_path_to_rbpi_environment() / "Dockerfile.pibase"
    build_context: Path = get_path_to_rbpi_environment()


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
        from python_on_whales import docker

        return bool(docker.images(self.image_name))

    # todo: docker image in docker_registry
    def setup(self) -> None:
        from python_on_whales import docker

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
        from python_on_whales import docker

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


class PicoCompiler(Compiler):
    def __init__(self, compiler_params: CompilerParams, target_platform: PlatformID = PlatformID.PICO):
        self.logger = logging.getLogger("PicoCompiler")
        self.context_path: Path = Path(compiler_params.build_context)
        self.image_name: str = compiler_params.image_name
        self.path_to_dockerfile: Path = Path(compiler_params.path_to_dockerfile)
        self.context_path: Path = Path(compiler_params.build_context)
        self.cross_compiler_path: Path = Path(compiler_params.library_path)
        if not self.is_setup():
            self.setup()

    def is_setup(self) -> bool:
        from python_on_whales import docker

        return bool(docker.images(self.image_name))

    def setup(self) -> None:
        from python_on_whales import docker

        docker.build(
            context_path=self.context_path,
            tags=self.image_name,
            file=self.path_to_dockerfile,
            build_args={
                "CROSS_COMPILER_PATH": str(self.cross_compiler_path),
            },
        )

    def compile_code(self, source: Path) -> Path:
        from python_on_whales import docker

        docker.build(
            context_path=self.context_path,
            tags="pico-builder",
            output={"type": "local", "dest": str(self.context_path / "bin")},
            file=self.context_path / "Dockerfile.picocross",
            build_args={
                "BASE_IMAGE": self.image_name,
                "SOURCE_NAME": source.stem,
                "PATH_TO_SOURCE": str(source),
                "CROSS_COMPILER_PATH": str(self.cross_compiler_path),
            },
        )
        return self.context_path / "bin" / (source.stem + ".uf2")
