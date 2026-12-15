import json
import logging
import os
import shutil
import tarfile
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

from elasticai.explorer import get_path_to_pico_environment, get_path_to_rbpi_environment
from elasticai.explorer.platforms.deployment.compiler import Compiler, RPICompiler
from elasticai.explorer.platforms.deployment.device_communication import (
    Host,
    PicoHost,
    RPiHost,
)
from elasticai.explorer.platforms.deployment.libtorch_installer import install_libtorch
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.training.data import DatasetSpecification, RootedDataset

RBPI_CROSSCOMPILE_DIR = get_path_to_rbpi_environment()
PICO_CROSSCOMPILE_DIR = get_path_to_pico_environment()


class Metric(Enum):
    LATENCY = "Latency"
    ACCURACY = "Accuracy"


class HWManager(ABC):
    def __init__(self, target: Host, compiler: Compiler):
        self.compiler = compiler
        self.target: Host = target
        self._metric_to_source: dict[Metric, Path] = {}

    def _register_metric_to_source(self, metric: Metric, source: Path):
        self._metric_to_source.update({metric: source})

    @abstractmethod
    def install_code_on_target(self, source: Path, metric: Metric):
        pass

    @abstractmethod
    def install_dataset_on_target(self, dataset_spec: DatasetSpecification):
        pass

    @abstractmethod
    def deploy_model(self, path_to_model: Path):
        pass

    @abstractmethod
    def measure_metric(self, metric: Metric, path_to_model: Path) -> dict:
        pass


class RPiHWManager(HWManager):
    def __init__(self, target: RPiHost, compiler: Compiler):

        self.logger = logging.getLogger("explorer.platforms.deployment.manager.RPIHWManager")
        self.logger.info("Initializing PI Hardware Manager...")
        super().__init__(target, compiler)

    def _pi_has_libtorch(self) -> bool:
        try:
            result = self.target.run_command("ls -A /code/libtorch 2>/dev/null")
            return bool(result.strip())
        except Exception:
            return False

    def _ensure_libtorch_on_pi(self) -> None:
        if self._pi_has_libtorch():
            return
        if not isinstance(self.compiler, RPICompiler) or self.compiler.target_platform is None:
            self.logger.warning("libtorch not found on Pi and no target platform set in CompilerParams")
            return

        install_libtorch(
            platform=self.compiler.target_platform,
            install_locally=False,
            pi_host=self.target
        )

    def install_code_on_target(self, source: Path, metric: Metric):
        self._ensure_libtorch_on_pi()
        if source.is_relative_to(RBPI_CROSSCOMPILE_DIR):
            relative_path = Path("/" + str(source.relative_to(RBPI_CROSSCOMPILE_DIR)))
        else:
            relative_path = Path("/" + str(source))
        path_to_executable = self.compiler.compile_code(relative_path)
        self._register_metric_to_source(metric, relative_path)
        self.target.put_file(path_to_executable, ".")

    def install_dataset_on_target(self, dataset_spec: DatasetSpecification):
        if dataset_spec.deployable_dataset_path:
            dataset_dir = dataset_spec.deployable_dataset_path
        elif isinstance(dataset_spec.dataset, RootedDataset):
            dataset_dir = Path(dataset_spec.dataset.root)
        else:
            error = ValueError(
                "For dataset installation on device a RootedDataset or a alternative deployable_dataset_path has to be given via the DatasetSpecification."
            )
            self.logger.error(error)
            raise error

        archive_name = dataset_dir.with_suffix(".tar.gz")
        with tarfile.open(archive_name, "w:gz") as tar:
            tar.add(dataset_dir, arcname=dataset_dir.name)
        self.target.put_file(archive_name, ".")
        self.target.run_command("mkdir -p data")
        self.target.run_command(f"tar -xzf {archive_name.name} -C data")

    def measure_metric(self, metric: Metric, path_to_model: Path) -> dict:
        source = self._metric_to_source.get(metric)
        if not source:
            raise Exception(f"No source code registered for Metric: {metric}")
        _, tail = os.path.split(path_to_model)
        self.logger.info("Measure {} of model on device.".format(metric))
        cmd = None

        match metric:
            case metric.ACCURACY:
                cmd = self.build_command(source.stem, [tail])
                print("acc")
            case metric.LATENCY:
                cmd = self.build_command(source.stem, [tail])
                print("lat")

        measurement = self.target.run_command(cmd)
        measurement = self._parse_measurement(measurement)

        self.logger.debug("Measurement on device: %s ", measurement)
        return measurement

    def deploy_model(self, path_to_model: Path):
        self.logger.info("Put model %s on target", path_to_model)
        self.target.put_file(path_to_model, ".")

    @staticmethod
    def _parse_measurement(result: str) -> dict:
        return json.loads(result)

    @staticmethod
    def build_command(name_of_executable: str, arguments: list[str]):
        builder = CommandBuilder(name_of_executable)
        for argument in arguments:
            builder.add_argument(argument)
        command = builder.build()
        return command


class CommandBuilder:
    def __init__(self, name_of_exec: str):
        self.command: list[str] = ["./{}".format(name_of_exec)]

    def add_argument(self, arg):
        self.command.append(arg)

    def build(self) -> str:
        return " ".join(self.command)


class PicoHWManager(HWManager):
    def __init__(self, target: PicoHost, compiler: Compiler):

        self.logger = logging.getLogger("explorer.platforms.deployment.manager.PicoHWManager")
        self.logger.info("Initializing Pico Hardware Manager...")
        super().__init__(target, compiler)

    def install_code_on_target(self, source: Path, metric: Metric):
        if source.is_relative_to(PICO_CROSSCOMPILE_DIR):
            relative_path = Path("/" + str(source.relative_to(PICO_CROSSCOMPILE_DIR)))
        else:
            relative_path = Path("/" + str(source))
        self._register_metric_to_source(metric, relative_path)

    def install_dataset_on_target(self, dataset_spec: DatasetSpecification):
        target_dir = PICO_CROSSCOMPILE_DIR / "code/data"
        if not dataset_spec.deployable_dataset_path:
            raise ValueError(
                "For deployment on Pico the DatasetSpecification must have deployable_dataset_path set."
            )
        for file in dataset_spec.deployable_dataset_path.iterdir():
            if file.is_file():
                shutil.copyfile(file, target_dir / file.name)

    def measure_metric(self, metric: Metric, path_to_model: Path) -> dict:

        self.deploy_model(path_to_model)
        source = self._metric_to_source.get(metric)
        if not source:
            self.logger.error(f"No source code registered for Metric: {metric}")
            exit(-1)
        path_to_resolver = Path(str(PICO_CROSSCOMPILE_DIR) + f"{source}/resolver_ops.h")
        if metric == Metric.LATENCY:
            tflite_to_resolver.generate_latency_resolver_h(path_to_model, path_to_resolver)
        else:
            tflite_to_resolver.generate_resolver_h(path_to_model, path_to_resolver)

        path_to_executable = self.compiler.compile_code(source)
        self.measurements = self.target.put_file(path_to_executable, None)
        if self.measurements:
            measurement = self._parse_measurement(self.measurements)
        else:
            return self._parse_measurement('{"' + metric.value + '": { "value": -1, "unit": "Error"}}')

        self.logger.debug("Measurement on device: %s ", measurement)
        return measurement

    def deploy_model(self, path_to_model: Path):
        shutil.copyfile(
            path_to_model.parent / (path_to_model.stem + ".cpp"),
            PICO_CROSSCOMPILE_DIR / "code/data/model.cpp",
        )

    def _parse_measurement(self, result: str) -> dict:
        return json.loads(result)
