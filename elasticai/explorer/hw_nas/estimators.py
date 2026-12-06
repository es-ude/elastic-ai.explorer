import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from logging import Logger
from numbers import Number
from pathlib import Path
from typing import Any

import torch
from torch.optim.adam import Adam

from elasticai.explorer.platforms.deployment.hw_manager import HWManager, Metric
from elasticai.explorer.platforms.generator.generator import Generator
from elasticai.explorer.training.trainer import Trainer


def lstm_flop_jit(inputs: list[Any], outputs: list[Any]) -> Number:
    from fvcore.nn.jit_handles import get_shape

    def shape_of(x: Any) -> list[int]:
        shape = get_shape(x)
        if shape is None:
            raise ValueError(f"{x!r} has no known shape")
        return shape

    num_timesteps, batch_size, feature_width = shape_of(inputs[0])
    *_, proj_size = shape_of(outputs[1])
    *_, hidden_size = shape_of(outputs[2])

    def get_values(vals: list[Any]) -> list[Any]:
        values = [v.toIValue() for v in vals]
        if any(v is None for v in values):
            raise ValueError("Could not determine all values")
        return values

    *_, _, num_layers, _, _, bidirectional, batch_first = get_values(inputs)
    num_directions = 2 if bidirectional else 1
    sigmoid_flops = 1
    tanh_flops = 1
    gate_flops = 2 * (feature_width * hidden_size + hidden_size * hidden_size)
    all_gate_flops = 4 * gate_flops
    hadamard = 3 * hidden_size
    activations = 3 * sigmoid_flops * hidden_size + 2 * tanh_flops * hidden_size
    flops = (
        num_timesteps
        * num_directions
        * num_layers
        * batch_size
        * (all_gate_flops + hadamard + activations)
    )
    return flops


class Estimator(ABC):
    def __init__(self, metric_name, logger_name) -> None:
        self.metric_name: str = metric_name
        self.logger: Logger = logging.getLogger(logger_name)

    @abstractmethod
    def estimate(self, model_sample) -> float | int:
        """
        Returns:
            float | int: The final estimate.
        """
        pass

    def get_metric_history(self) -> list[float | int] | None:
        return None

    def get_extra_metrics_history(self) -> list[dict[str, float | int]] | None:
        return None

    def estimate_trial(self, model_sample, trial):
        """Collect a scalar estimate and its histories for the current search trial."""
        value = self.estimate(model_sample)
        if isinstance(value, tuple):
            # Existing estimators can return the histories together with their estimate.
            return value[0], value[1], value[2] if len(value) == 3 else []
        return value, self.get_metric_history() or [], self.get_extra_metrics_history() or []

    def missing_metric(self, metric: str) -> float | int:
        """Resolve a requested secondary metric that the estimate did not return."""
        raise ValueError(f"{type(self).__name__} did not report metric {metric!r}.")


class ValidationAccuracyEstimator(Estimator):
    """Train a candidate and measure accuracy and loss on its validation split."""

    def __init__(
        self, trainer_factory: Callable[[torch.nn.Module], Trainer], *, epochs: int, learning_rate: float
    ) -> None:
        super().__init__("validation_accuracy", "explorer.ValidationAccuracyEstimator")
        self.trainer_factory = trainer_factory
        self.epochs = epochs
        self.learning_rate = learning_rate

    def estimate(self, model_sample: torch.nn.Module) -> tuple[float, list[float], list[dict]]:
        trainer = self.trainer_factory(model_sample)
        trainer.configure_optimizer(Adam(model_sample.parameters(), lr=self.learning_rate))
        trainer.train(model_sample, epochs=self.epochs, early_stopping=False)
        metrics, loss = trainer.validate(model_sample)
        return metrics["accuracy"], [], [{"validation_loss": loss}]


class FLOPsEstimator(Estimator):
    def __init__(self, data_sample: torch.Tensor):
        super().__init__(metric_name="flops_estimate", logger_name="explorer.FlopsEstimator")
        self.data_sample = data_sample

    def estimate(self, model_sample: torch.nn.Module) -> float | int:
        from fvcore.nn import FlopCountAnalysis

        handlers = {"aten::sigmoid": None, "aten::lstm": lstm_flop_jit}
        flops = FlopCountAnalysis(model_sample, self.data_sample).set_op_handle(**handlers)

        return flops.total()


class ParamEstimator(Estimator):
    def __init__(self):
        super().__init__(
            metric_name="parameter_count_estimate",
            logger_name="explorer.ParamEstimator",
        )
        self.logger: Logger = logging.getLogger()

    def estimate(self, model_sample: torch.nn.Module) -> float | int:
        from fvcore.nn import parameter_count

        param_count = parameter_count(model_sample)[""]
        return param_count


class LatencyEstimator(Estimator):
    def __init__(
        self,
        hw_manager: HWManager,
        generator: Generator,
        model_output_path: Path,
        data_sample: torch.Tensor,
    ) -> None:
        super().__init__(
            metric_name="latency_estimate",
            logger_name="explorer.LatencyEstimator",
        )
        self.hw_manager = hw_manager
        self.generator = generator
        self.model_output_path = model_output_path
        self.data_sample = data_sample

    def estimate(self, model_sample: torch.nn.Module) -> tuple[float | int, list[float | int]]:
        self.generator.generate(model_sample, self.model_output_path, self.data_sample)
        self.hw_manager.deploy_model(self.model_output_path)
        result = self.hw_manager.measure_metric(Metric.LATENCY, self.model_output_path)
        latency = result[Metric.LATENCY.value]["value"]
        self.logger.info("Estimated latency is: %d microseconds", latency)
        return latency, []


class TrainMetricsEstimator(Estimator):
    def __init__(
        self,
        trainer: Trainer,
        metric_name: str = "loss",
        n_estimation_epochs: int = 3,
        learning_rate: float = 1e-3,
    ) -> None:

        super().__init__(metric_name=metric_name, logger_name="explorer.TrainingEstimator")
        self.trainer = trainer
        self.n_estimation_epochs = n_estimation_epochs
        self.learning_rate = learning_rate
        self.metric_history: list[float | int] | None = None
        self.extra_metrics_history: list[dict[str, float | int]] | None = None

    def estimate(self, model_sample: torch.nn.Module) -> float | int:
        self.metric_history = []
        self.extra_metrics_history = []

        optimizer = Adam(model_sample.parameters(), lr=self.learning_rate)
        self.trainer.configure_optimizer(optimizer)
        model_sample.to(self.trainer.device)

        for i in range(self.n_estimation_epochs):
            self.trainer.train_epoch(model_sample, i)
            metrics_dict, loss = self.trainer.validate(model_sample)

            if self.metric_name == "loss":
                estimate_value = loss
            else:
                estimate_value = metrics_dict.get(self.metric_name)

            if estimate_value is None:
                err = TypeError(f"Trainer Type does not support {self.metric_name} estimation.")
                self.logger.error(
                    "%s",
                    err,
                )
                raise err

            self.metric_history.append(estimate_value)
            self.extra_metrics_history.append({**metrics_dict, "validation_loss": loss})

        self.logger.info(f"Estimated {self.metric_name} is: {self.metric_history[-1]:.2f}")
        return self.metric_history[-1]

    def get_metric_history(self) -> list[float | int] | None:
        return self.metric_history

    def get_extra_metrics_history(self) -> list[dict[str, float | int]] | None:
        return self.extra_metrics_history
