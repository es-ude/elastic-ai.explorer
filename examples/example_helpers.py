from collections import defaultdict
from math import log10
from pathlib import Path

from torch import nn, optim
from torchvision.transforms import transforms

from elasticai.explorer.explorer import Explorer
from elasticai.explorer.hw_nas.estimators import (
    FLOPsEstimator,
    TrainMetricsEstimator,
)
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID, UnsupportedModelError
from elasticai.explorer.platforms.deployment.compiler import FirmwareSizeError, RPICompiler
from elasticai.explorer.platforms.deployment.device_communication import RemoteCommandError, RPiHost
from elasticai.explorer.platforms.deployment.hw_manager import Metric, RPiHWManager
from elasticai.explorer.platforms.generator.generator import Quantization
from elasticai.explorer.platforms.generator.RPIGenerator import RPiGenerator
from elasticai.explorer.platforms.pico import create_pico_platform
from elasticai.explorer.training.data import DatasetSpecification, MNISTWrapper
from elasticai.explorer.training.trainer import SupervisedTrainer, accuracy_fn
from elasticai.explorer.utils.data_to_csv import build_search_space_measurements_file


def setup_knowledge_repository() -> KnowledgeRepository:
    knowledge_repository = KnowledgeRepository()
    for board in (PlatformID.PICO, PlatformID.PICO2):
        knowledge_repository.register_hw_platform(create_pico_platform(board))
    knowledge_repository.register_hw_platform(
        HWPlatform(
            PlatformID.RPI5,
            "Raspberry PI 5 with A76 processor and 8GB RAM",
            RPiGenerator,
            RPiHWManager,
            RPiHost,
            RPICompiler,
        )
    )

    knowledge_repository.register_hw_platform(
        HWPlatform(
            PlatformID.RPI4,
            "Raspberry PI 4 with A72 processor and 4GB RAM",
            RPiGenerator,
            RPiHWManager,
            RPiHost,
            RPICompiler,
        )
    )

    return knowledge_repository


def setup_example_optimization_criteria(dataset_spec, device) -> OptimizationCriteria:
    criteria = OptimizationCriteria()
    data_sample = dataset_spec.example_input().to(device)
    flops_estimator = FLOPsEstimator(data_sample)
    accuracy_estimator = TrainMetricsEstimator(
        SupervisedTrainer(
            device,
            dataset_spec,
            batch_size=64,
        ),
        metric_name="accuracy",
        n_estimation_epochs=3,
    )
    criteria.register_objective(estimator=accuracy_estimator)

    criteria.register_objective(estimator=flops_estimator, transform=log10, weight=-2.0)

    return criteria


def setup_mnist(path_to_test_data: Path, *, train: bool = True) -> DatasetSpecification:
    transf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    return DatasetSpecification(
        dataset=MNISTWrapper(root=path_to_test_data, transform=transf, train=train)
    )


def _measure_variant(
    explorer: Explorer,
    model: nn.Module,
    model_name: str,
    dataset_spec: DatasetSpecification,
    quantization: Quantization,
    label: str,
    metric_to_source: dict[Metric, Path],
) -> dict[str, float | str]:
    """Keep successful metrics even if another measurement cannot run."""
    results: dict[str, float | str] = {}
    prefix = f"{label} " if label else ""

    def record_failure(stage: str, reason: str) -> None:
        target = explorer.target_hw_platform
        board = target.id if target else "target"
        explorer.logger.warning("%s on %s failed during %s. %s", model_name, board, stage, reason)
        results[f"{prefix}{stage} on device error"] = f"{board}: {reason}"

    try:
        explorer.generate_for_hw_platform(model, model_name, dataset_spec, quantization=quantization)
    except (ValueError, RuntimeError) as exc:
        record_failure("Export", str(exc))
        return results

    for metric in metric_to_source:
        try:
            result = explorer.run_measurement(metric, model_name)[metric.value]
        except UnsupportedModelError as exc:
            record_failure("Model", str(exc))
            break
        except (FirmwareSizeError, RemoteCommandError) as exc:
            record_failure(metric.value, str(exc))
            continue

        if result.get("unit") == "Error":
            record_failure(metric.value, result.get("message") or "Device reported an error")
            continue

        column = f"{prefix}{metric.value} on device"
        if label:
            column += f" ({result['unit']})"
        results[column] = result["value"]

    return results


def measure_on_device(
    explorer: Explorer,
    top_models: list[nn.Module],
    metric_to_source: dict[Metric, Path],
    retrain_epochs: int,
    device: str,
    dataset_spec: DatasetSpecification,
    model_suffix: str = ".pt",
    *,
    model_variants: dict[str, Quantization] | None = None,
):
    """Retrain each selected model once, then export and measure all requested variants."""
    variants = model_variants or {"": "full_precision"}
    # Columns may first appear after a failed export. Keep the original model indices.
    metrics_to_measurements: dict[str, list[float | str | None]] = defaultdict(
        lambda: [None] * len(top_models)
    )

    for i, model in enumerate(top_models):
        trainer = SupervisedTrainer(
            device=device,
            dataset_spec=dataset_spec,
            loss_fn=nn.CrossEntropyLoss(),
            batch_size=64,
            extra_metrics={"accuracy": accuracy_fn},
        )
        trainer.configure_optimizer(optimizer=optim.Adam(model.parameters(), lr=1e-3))
        trainer.train(model, epochs=retrain_epochs)
        test_metrics, _ = trainer.test(model)
        metrics_to_measurements["accuracy after retrain in %"][i] = 100 * test_metrics["accuracy"]

        for label, quantization in variants.items():
            suffix = f"_{label.lower()}" if label else ""
            model_name = f"model_{i}{suffix}{model_suffix}"
            results = _measure_variant(
                explorer, model, model_name, dataset_spec, quantization, label, metric_to_source
            )
            for column, value in results.items():
                metrics_to_measurements[column][i] = value

    return build_search_space_measurements_file(
        metrics_to_measurements,
        explorer.metric_dir / "metrics.json",
        explorer.model_dir / "models.json",
        explorer.experiment_dir / "experiment_data.csv",
    )
