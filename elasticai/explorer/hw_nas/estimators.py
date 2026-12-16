import logging
from abc import ABC, abstractmethod
from logging import Logger
from math import prod
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis, parameter_count
from fvcore.nn.jit_handles import get_shape
from torch.optim.adam import Adam

from elasticai.explorer.platforms.deployment.hw_manager import HWManager, Metric
from elasticai.explorer.platforms.generator.generator import Generator
from elasticai.explorer.training.trainer import Trainer


def _tensor_shape(value: torch.Value) -> list[int]:
    shape = get_shape(value)
    if shape is None:
        raise ValueError(f"{value!r} has no known shape")
    return shape


def lstm_flop_jit(inputs: list[torch.Value], outputs: list[torch.Value]) -> int:
    """Estimate LSTM work from traced shapes, counting a multiply and add separately."""
    *sequence_axes, input_width = _tensor_shape(inputs[0])
    output, hidden, cell = outputs
    output_width = _tensor_shape(output)[-1]
    layer_directions, _, recurrent_width = _tensor_shape(hidden)
    hidden_size = _tensor_shape(cell)[-1]

    # The output concatenates directions. The state stacks them for each layer.
    directions = output_width // recurrent_width
    layers = layer_directions // directions
    projection = 2 * hidden_size * recurrent_width if recurrent_width != hidden_size else 0
    elementwise = (3 + 5) * hidden_size  # Three products and five activations per cell.

    per_position = 0
    for _ in range(layers):
        gates = 4 * 2 * hidden_size * (input_width + recurrent_width)
        per_position += directions * (gates + elementwise + projection)
        input_width = output_width

    # Batch and time contribute equally regardless of batch_first.
    return prod(sequence_axes) * per_position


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


class FLOPsEstimator(Estimator):
    def __init__(self, data_sample: torch.Tensor):
        super().__init__(metric_name="flops_estimate", logger_name="explorer.FlopsEstimator")
        self.data_sample = data_sample

    def estimate(self, model_sample: torch.nn.Module) -> float | int:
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
        return parameter_count(model_sample)[""]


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

            if not estimate_value:
                err = TypeError(f"Trainer Type does not support {self.metric_name} estimation.")
                self.logger.error(
                    "%s",
                    err,
                )
                raise err

            self.metric_history.append(estimate_value)
            self.extra_metrics_history.append(metrics_dict)

        self.logger.info(f"Estimated {self.metric_name} is: {self.metric_history[-1]:.2f}")
        return self.metric_history[-1]

    def get_metric_history(self) -> list[float | int] | None:
        return self.metric_history

    def get_extra_metrics_history(self) -> list[dict[str, float | int]] | None:
        return self.extra_metrics_history
