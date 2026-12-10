import logging
import math
from abc import ABC, abstractmethod
from logging import Logger
from numbers import Number
from pathlib import Path
from typing import Any, Sequence

import torch
from fvcore.nn import FlopCountAnalysis, parameter_count
from fvcore.nn.jit_handles import get_shape
from torch.optim.adam import Adam

from elasticai.explorer.platforms.deployment.hw_manager import HWManager, Metric
from elasticai.explorer.platforms.generator.generator import Generator
from elasticai.explorer.training.trainer import Trainer, TrainingMetric


def lstm_flop_jit(inputs: list[Any], outputs: list[Any]) -> Number:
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

    def set_input_shape(self, input_shape: int | Sequence[int]) -> None:
        """Receives the model input shape (without batch dimension) from the search space.

        Called by the search before the estimators run. Estimators that need an input
        sample can override this; the default does nothing.
        """
        return None

    def get_metric_history(self) -> list[float | int] | None:
        return None

    def get_extra_metrics_history(self) -> list[dict[str, float | int]] | None:
        return None


class FLOPsEstimator(Estimator):
    """Estimates the FLOPs of a model for a single random input sample.

    The sample has the shape ``(1, *input_shape)``, where ``input_shape`` is the ``input``
    entry of the search space (set by the search via ``set_input_shape``).
    """

    def __init__(self):
        super().__init__(metric_name="flops_estimate", logger_name="explorer.FlopsEstimator")
        self.input_shape: tuple[int, ...] | None = None

    def set_input_shape(self, input_shape: int | Sequence[int]) -> None:
        self.input_shape = (input_shape,) if isinstance(input_shape, int) else tuple(input_shape)

    def estimate(self, model_sample: torch.nn.Module) -> float | int:
        if self.input_shape is None:
            raise ValueError(
                "FLOPsEstimator needs the input shape of the search space; call set_input_shape()."
            )
        first_param = next(model_sample.parameters(), None)
        device = first_param.device if first_param is not None else None
        data_sample = torch.randn((1, *self.input_shape), dtype=torch.float32, device=device)

        handlers = {"aten::sigmoid": None, "aten::lstm": lstm_flop_jit}
        flops = FlopCountAnalysis(model_sample, data_sample).set_op_handle(**handlers)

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
        metric_name: TrainingMetric | str = "loss",
        n_estimation_epochs: int = 3,
        learning_rate: float = 1e-3,
    ) -> None:

        super().__init__(metric_name=str(metric_name), logger_name="explorer.TrainingEstimator")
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
            if math.isnan(estimate_value):
                err = ValueError(f"{self.metric_name} is undefined: no matching samples.")
                self.logger.error("%s", err)
                raise err

            self.metric_history.append(estimate_value)
            self.extra_metrics_history.append(metrics_dict)

        self.logger.info(f"Estimated {self.metric_name} is: {self.metric_history[-1]:.2f}")
        return self.metric_history[-1]

    def get_metric_history(self) -> list[float | int] | None:
        return self.metric_history

    def get_extra_metrics_history(self) -> list[dict[str, float | int]] | None:
        return self.extra_metrics_history
