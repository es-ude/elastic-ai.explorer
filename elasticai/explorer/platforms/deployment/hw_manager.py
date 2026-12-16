import json
import logging
import math
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory

from elasticai.explorer import get_path_to_pico_environment, get_path_to_rbpi_environment
from elasticai.explorer.platforms.deployment.compiler import Compiler, PicoCompiler, RPICompiler
from elasticai.explorer.platforms.deployment.device_communication import (
    Host,
    PicoHost,
    RPiHost,
)
from elasticai.explorer.platforms.deployment.libtorch_installer import install_libtorch
from elasticai.explorer.platforms.generator import tflite_to_resolver
from elasticai.explorer.platforms.generator.pico_dataset import export_dataset_for_pico
from elasticai.explorer.platforms.generator.rpi_dataset import EVALUATION_FILE, export_dataset_for_rpi
from elasticai.explorer.training.data import DatasetSpecification

RBPI_CROSSCOMPILE_DIR = get_path_to_rbpi_environment()
PICO_CROSSCOMPILE_DIR = get_path_to_pico_environment()


class Metric(Enum):
    LATENCY = "Latency"
    ACCURACY = "Accuracy"


@dataclass(frozen=True)
class AccuracyMeasurement:
    """Evaluate up to sample_count labelled examples, using the target default if omitted."""

    dataset: DatasetSpecification
    sample_count: int | None = None
    binary_threshold: float = 0.5

    def __post_init__(self):
        if self.sample_count is not None and (
            type(self.sample_count) is not int or self.sample_count <= 0
        ):
            raise ValueError("sample_count must be a positive integer.")
        if not math.isfinite(self.binary_threshold):
            raise ValueError("binary_threshold must be finite.")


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

    def setup_accuracy_measurement(self, measurement: AccuracyMeasurement) -> None:
        """Support existing managers that only implement dataset installation."""
        if measurement.sample_count is not None or measurement.binary_threshold != 0.5:
            raise ValueError("This target does not support custom accuracy settings.")
        self.install_dataset_on_target(measurement.dataset)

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
        self._accuracy_ready = False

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
            platform=self.compiler.target_platform, install_locally=False, pi_host=self.target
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
        self.setup_accuracy_measurement(AccuracyMeasurement(dataset_spec))

    def setup_accuracy_measurement(self, measurement: AccuracyMeasurement) -> None:
        spec = measurement.dataset
        self._accuracy_ready = False
        if spec.deployable_dataset_path is not None:
            if measurement.sample_count is not None or measurement.binary_threshold != 0.5:
                raise ValueError(
                    "A pre-exported evaluation.bin already defines its sample count and threshold."
                )
            dataset = spec.deployable_dataset_path / EVALUATION_FILE
            if not dataset.is_file():
                raise ValueError("Expected evaluation.bin in deployable_dataset_path for Pi accuracy.")
            self.target.put_file(dataset, ".")
        else:
            with TemporaryDirectory() as temporary:
                dataset = export_dataset_for_rpi(
                    spec.dataset,
                    Path(temporary),
                    sample_count=measurement.sample_count,
                    binary_threshold=measurement.binary_threshold,
                )
                self.target.put_file(dataset, ".")
        self._accuracy_ready = True

    def measure_metric(self, metric: Metric, path_to_model: Path) -> dict:
        source = self._metric_to_source.get(metric)
        if not source:
            raise ValueError(f"No source code registered for metric {metric.value}")
        self.logger.info("Measure %s of model on device.", metric.value)
        arguments = [path_to_model.name]
        if metric == Metric.ACCURACY:
            if not self._accuracy_ready:
                raise ValueError("Call setup_accuracy_measurement() with a labelled evaluation dataset.")
            arguments.append(EVALUATION_FILE)
        cmd = self.build_command(source.stem, arguments)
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
    compiler: PicoCompiler

    def __init__(self, target: PicoHost, compiler: PicoCompiler):

        self.logger = logging.getLogger("explorer.platforms.deployment.manager.PicoHWManager")
        self.logger.info("Initializing Pico Hardware Manager...")
        super().__init__(target, compiler)

        self.build_context = getattr(compiler, "context_path", PICO_CROSSCOMPILE_DIR)
        self._accuracy: AccuracyMeasurement | None = None
        self._dataset_ready = False

    def install_code_on_target(self, source: Path, metric: Metric):
        if source.is_absolute():
            source = source.relative_to(self.build_context)
        self._register_metric_to_source(metric, source)

    def install_dataset_on_target(self, dataset_spec: DatasetSpecification):
        self.setup_accuracy_measurement(AccuracyMeasurement(dataset_spec))

    def setup_accuracy_measurement(self, measurement: AccuracyMeasurement) -> None:
        if measurement.dataset.deployable_dataset_path is not None and (
            measurement.sample_count is not None or measurement.binary_threshold != 0.5
        ):
            raise ValueError("A pre-exported dataset.h already defines its sample count and threshold.")
        self._accuracy = measurement
        self._dataset_ready = False

    def _prepare_accuracy_dataset(self) -> None:
        if self._dataset_ready:
            return
        measurement = self._accuracy
        if measurement is None:
            raise ValueError("Call setup_accuracy_measurement() with a labelled evaluation dataset.")

        spec = measurement.dataset
        target_dir = self.build_context / "code/data"
        if spec.deployable_dataset_path is None:
            export_dataset_for_pico(
                spec.dataset,
                target_dir,
                sample_count=measurement.sample_count,
                binary_threshold=measurement.binary_threshold,
            )
        else:
            header = spec.deployable_dataset_path / "dataset.h"
            if not header.is_file():
                raise ValueError("Expected dataset.h in deployable_dataset_path for Pico accuracy.")
            destination = target_dir / header.name
            if header.resolve() != destination.resolve():
                shutil.copyfile(header, destination)
        self._dataset_ready = True

    def measure_metric(self, metric: Metric, path_to_model: Path) -> dict:
        source = self._metric_to_source.get(metric)
        if not source:
            raise ValueError(f"No source code registered for metric {metric.value}")
        if metric == Metric.ACCURACY:
            self._prepare_accuracy_dataset()

        self.deploy_model(path_to_model)
        path_to_resolver = self.build_context / source / "resolver_ops.h"
        tflite_to_resolver.generate_resolver_h(
            path_to_model, path_to_resolver, self.compiler.resolver_methods
        )

        path_to_executable = self.compiler.compile_code(source)
        self.measurements = self.target.put_file(path_to_executable, None)
        if self.measurements:
            measurement = self._parse_measurement(self.measurements)
        else:
            return {
                metric.value: {"value": -1, "unit": "Error", "message": "No serial response from Pico"}
            }

        self.logger.debug("Measurement on device: %s ", measurement)
        return measurement

    def deploy_model(self, path_to_model: Path):
        shutil.copyfile(
            path_to_model.parent / (path_to_model.stem + ".cpp"),
            self.build_context / "code/data/model.cpp",
        )

    def _parse_measurement(self, result: str) -> dict:
        return json.loads(result)
