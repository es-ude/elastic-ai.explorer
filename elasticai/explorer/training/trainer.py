import logging
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, Callable

import torch
from torch import nn
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader, random_split

from elasticai.explorer.training.data import DatasetSpecification


class TrainingMetric(StrEnum):
    ACCURACY = "accuracy"
    RECALL = "recall"
    SPECIFICITY = "specificity"
    F1_SCORE = "f1_score"


def accuracy_fn(output, target):
    pred = output.argmax(dim=1)
    correct = pred.eq(target).sum()
    return correct, target.size(0)


def _per_class_counts(output, target):
    """Returns the true/false positives/negatives of every class, each of shape (n_classes,)."""
    n_classes = output.size(1)
    predicted = nn.functional.one_hot(output.argmax(dim=1), n_classes).bool()
    actual = nn.functional.one_hot(target, n_classes).bool()
    tp = (predicted & actual).sum(dim=0)
    fp = (predicted & ~actual).sum(dim=0)
    fn = (~predicted & actual).sum(dim=0)
    tn = target.size(0) - tp - fp - fn
    return tp, fp, fn, tn


def recall_fn(output, target):
    tp, _, fn, _ = _per_class_counts(output, target)
    return tp, tp + fn


def specificity_fn(output, target):
    _, fp, _, tn = _per_class_counts(output, target)
    return tn, tn + fp


def f1_score_fn(output, target):
    tp, fp, fn, _ = _per_class_counts(output, target)
    return 2 * tp, 2 * tp + fp + fn


def _to_cpu_float64(value) -> torch.Tensor:
    # first move to the CPU, because e.g. the MPS backend does not support float64
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
    return torch.as_tensor(value, dtype=torch.float64)


DEFAULT_METRICS: dict[TrainingMetric, Callable] = {
    TrainingMetric.ACCURACY: accuracy_fn,
    TrainingMetric.RECALL: recall_fn,
    TrainingMetric.SPECIFICITY: specificity_fn,
    TrainingMetric.F1_SCORE: f1_score_fn,
}


class Trainer(ABC):
    def __init__(
        self,
        device: str,
        dataset_spec: DatasetSpecification,
        loss_fn: Any = nn.CrossEntropyLoss(),
        batch_size: int = 64,
        extra_metrics: dict[str, Callable] = {},
    ):
        self.logger = logging.getLogger("explorer.Trainer")
        self.device = device
        self.loss_fn = loss_fn
        self.dataset_spec = dataset_spec
        self.batch_size = batch_size
        # TrainingMetric members are turned into plain strings, e.g. for Optuna attributes
        self.extra_metrics = {str(name): metric_fn for name, metric_fn in extra_metrics.items()}

        train_subset, val_subset, test_subset = random_split(
            dataset_spec.dataset,
            dataset_spec.train_val_test_ratio,
            generator=torch.Generator().manual_seed(dataset_spec.split_seed),
        )

        self.train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=dataset_spec.shuffle)
        self.val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=dataset_spec.shuffle)
        self.test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=dataset_spec.shuffle)

    def configure_optimizer(self, optimizer: Optimizer):
        self.optimizer = optimizer

    def create_instance(self):
        return self.__class__(
            self.device,
            self.dataset_spec,
            self.loss_fn,
            self.batch_size,
            self.extra_metrics,
        )

    def train(
        self,
        model: nn.Module,
        epochs: int,
        early_stopping: bool = True,
        patience: int = 3,
        min_delta: float = 0.0,
    ):
        """Override this method to customize behavior."""

        self.epochs = epochs

        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = model.state_dict()
        model.to(device=self.device)

        for epoch in range(epochs):
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.train_epoch(model=model, epoch=epoch)
            _, val_loss = self.validate(model=model)
            if val_loss is None:
                raise ValueError("Trainer.validate() does not return Validation Loss")

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = model.state_dict()
            else:
                patience_counter += 1
                self.logger.info(f"No improvement. Patience: {patience_counter}/{patience}")

            if early_stopping and patience_counter >= patience:
                self.logger.info("Early stopping triggered.")
                break

        if early_stopping:
            model.load_state_dict(best_model_state)
            self.logger.info("Loaded best model from early stopping.")

    @abstractmethod
    def validate(self, model: nn.Module) -> tuple[dict, float]:
        pass

    @abstractmethod
    def test(self, model: nn.Module) -> tuple[dict, float]:
        pass

    @abstractmethod
    def train_epoch(self, model: nn.Module, epoch: int):
        pass


class SupervisedTrainer(Trainer):
    def __init__(
        self,
        device: str,
        dataset_spec: DatasetSpecification,
        loss_fn: Any = nn.CrossEntropyLoss(),
        batch_size: int = 64,
        extra_metrics: dict[str, Callable] | None = None,
    ):

        if extra_metrics is None:
            extra_metrics = dict(DEFAULT_METRICS)
        super().__init__(device, dataset_spec, loss_fn, batch_size, extra_metrics)
        self.logger = logging.getLogger("explorer.SupervisedTrainer")

    def train_epoch(self, model: nn.Module, epoch: int) -> None:
        """Trains model for only one epoch.

        Args:
            model: The NN-Model to test.
            epoch: Current epoch number.
        """
        model.train(True)
        dataset_len = len(self.train_loader.dataset)

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data = data.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            output = model(data)
            loss = self.loss_fn(output, target)
            loss.backward()
            self.optimizer.step()

            if batch_idx % 10 == 0:
                self.logger.debug(
                    "Train Epoch: %d [%d/%d (%.0f%%)]\tLoss: %.6f",
                    epoch,
                    batch_idx * len(data),
                    dataset_len,
                    100.0 * batch_idx / len(self.train_loader),
                    loss.item(),
                )

    def evaluate(self, model: nn.Module, data_loader: DataLoader, description="Validation"):
        model.eval()
        total_loss = 0.0
        total_samples = 0
        metric_totals = {name: torch.zeros(1, dtype=torch.float64) for name in self.extra_metrics}
        metric_counts = {name: torch.zeros(1, dtype=torch.float64) for name in self.extra_metrics}
        metric_avg = {name: 0.0 for name in self.extra_metrics}
        with torch.no_grad():
            for data, target in data_loader:
                data = data.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)
                output = model(data)

                loss = self.loss_fn(output, target)
                total_loss += loss.item() * data.size(0)
                total_samples += target.size(0)
                for name, metric_fn in self.extra_metrics.items():
                    val, count = metric_fn(output, target)
                    metric_totals[name] = metric_totals[name] + _to_cpu_float64(val)
                    metric_counts[name] = metric_counts[name] + _to_cpu_float64(count)

        avg_loss = total_loss / total_samples
        self.logger.info(f"{description} set: Loss: {avg_loss:.4f}")

        for name, metric_total, metric_count in zip(
            metric_totals.keys(), metric_totals.values(), metric_counts.values()
        ):
            defined = metric_count > 0
            if not defined.any():
                self.logger.warning(f"{description} set: {name} is undefined, no matching samples.")
                metric_avg[name] = float("nan")
                continue
            metric_avg[name] = (metric_total[defined] / metric_count[defined]).mean().item()
            if metric_total.numel() == 1:
                self.logger.info(
                    f"{description} set: {name}: {metric_total.item()}/{metric_count.item()} ({metric_avg[name]:.4f}%)"
                )
            else:
                self.logger.info(
                    f"{description} set: {name}: {metric_avg[name]:.4f} (average over {int(defined.sum())} classes)"
                )
        return metric_avg, avg_loss

    def validate(self, model: nn.Module):
        return self.evaluate(model, self.val_loader, "Validation")

    def test(self, model: nn.Module):
        return self.evaluate(model, self.test_loader, "Test")


class ReconstructionAutoencoderTrainer(Trainer):
    def __init__(
        self,
        device: str,
        dataset_spec: DatasetSpecification,
        loss_fn: Any = nn.MSELoss(),
        batch_size: int = 64,
    ):
        super().__init__(
            device,
            dataset_spec,
            loss_fn,
            batch_size,
        )
        self.logger = logging.getLogger("explorer.AutoencoderTrainer")

    def train_epoch(self, model: nn.Module, epoch: int):
        model.train()
        train_loss = 0

        for data in self.train_loader:
            data = data.to(torch.float32)
            data = data.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            reconstructed = model(data)
            loss = self.loss_fn(reconstructed, data)

            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()
        train_loss /= len(self.train_loader)
        self.logger.debug("Train Epoch: {}\tLoss: {:.6f}".format(epoch, train_loss))

    def evaluate(self, model: nn.Module, data_loader: DataLoader, description):
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in data_loader:
                batch = batch.to(self.device, non_blocking=True)
                reconstructed = model(batch)
                loss = self.loss_fn(reconstructed, batch)
                total_loss += loss.item()
        total_loss /= len(data_loader)
        self.logger.info("{} Loss: {:.6f}".format(description, total_loss))
        return {}, total_loss

    def validate(self, model: nn.Module) -> tuple[dict, float]:
        return self.evaluate(model, self.val_loader, "Validation")

    def test(self, model: nn.Module) -> tuple[dict, float]:
        return self.evaluate(model, self.test_loader, "Test")
