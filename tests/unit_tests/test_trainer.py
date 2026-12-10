import math
from pathlib import Path
from typing import Any, Callable

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from elasticai.explorer.training.data import BaseDataset, DatasetSpecification
from elasticai.explorer.training.trainer import (
    DEFAULT_METRICS,
    ReconstructionAutoencoderTrainer,
    SupervisedTrainer,
    TrainingMetric,
    accuracy_fn,
    f1_score_fn,
    recall_fn,
    specificity_fn,
)

INPUT_DIM = 10
SEQ_LENGTH = 3
BATCH_SIZE = 64


class DatasetExample(BaseDataset):

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.test_data = torch.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_DIM)

    def __getitem__(self, idx) -> Any:
        return self.test_data[idx]

    def __len__(self) -> int:
        return len(self.test_data)


# LSTM Autoencoder
class SimpleLSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)
        self.info = "LSTMAutoencoder"

    def forward(self, x):

        _, (hidden, _) = self.encoder(x)
        hidden = hidden.repeat(x.size(1), 1, 1).permute(
            1, 0, 2
        )  # Repeat for each timestep
        reconstructed, _ = self.decoder(hidden)
        return reconstructed


class TestAutoencoderTrainer:
    def setup_class(self):
        self.dataset_spec = DatasetSpecification(
            dataset=DatasetExample(),
        )
        self.autoencoder = SimpleLSTMAutoencoder(INPUT_DIM)

    def test_autoencoder_trainer(self):

        autoencoder_trainer = ReconstructionAutoencoderTrainer(
            "cpu",
            dataset_spec=self.dataset_spec,
        )
        autoencoder_trainer.configure_optimizer(torch.optim.Adam(self.autoencoder.parameters(), lr=1e-3))  # type: ignore
        autoencoder_trainer.train(self.autoencoder, 20)
        assert autoencoder_trainer.validate(self.autoencoder)[1] > 0
        assert autoencoder_trainer.test(self.autoencoder)[1] > 0


def make_dataset_spec(inputs, labels) -> DatasetSpecification:
    return DatasetSpecification(
        dataset=TensorDataset(inputs, labels),  # type: ignore[arg-type]
        train_val_test_ratio=[0.0, 0.0, 1.0],
    )


class TestSupervisedTrainerMetrics:
    # pred [1, 1, 0, 0, 1, 0]
    OUTPUT = torch.tensor(
        [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    )
    TARGET = torch.tensor([1, 1, 1, 0, 0, 0])  # TP=2, FN=1, FP=1, TN=2

    MULTI_OUTPUT = torch.eye(3)[[0, 1, 2, 2, 2, 0, 2]]
    MULTI_TARGET = torch.tensor([0, 1, 1, 2, 2, 2, 2])

    def test_recall_fn_returns_values_per_class(self):
        tp, positives = recall_fn(self.MULTI_OUTPUT, self.MULTI_TARGET)
        assert tp.tolist() == [1, 1, 3]
        assert positives.tolist() == [1, 2, 4]  # TP + FN

    def test_specificity_fn_returns_values_per_class(self):
        tn, negatives = specificity_fn(self.MULTI_OUTPUT, self.MULTI_TARGET)
        assert tn.tolist() == [5, 5, 2]
        assert negatives.tolist() == [6, 5, 3]  # TN + FP

    def test_f1_score_fn_returns_values_per_class(self):
        numerator, denominator = f1_score_fn(self.MULTI_OUTPUT, self.MULTI_TARGET)
        assert numerator.tolist() == [2, 2, 6]  # 2*TP
        assert denominator.tolist() == [3, 3, 8]  # 2*TP + FP + FN

    def test_binary_metrics_use_both_classes(self):
        tp, positives = recall_fn(self.OUTPUT, self.TARGET)
        assert tp.tolist() == [2, 2]
        assert positives.tolist() == [3, 3]

    def test_trainer_averages_metrics_over_all_classes(self):
        # batch_size 2 -> the counts have to be summed over batches before averaging
        trainer = SupervisedTrainer(
            "cpu", make_dataset_spec(self.MULTI_OUTPUT, self.MULTI_TARGET), batch_size=2
        )
        metrics, _ = trainer.test(nn.Identity())
        assert metrics["accuracy"] == pytest.approx(5 / 7)
        assert metrics["recall"] == pytest.approx((1 + 1 / 2 + 3 / 4) / 3)
        assert metrics["specificity"] == pytest.approx((5 / 6 + 1 + 2 / 3) / 3)
        assert metrics["f1_score"] == pytest.approx((2 / 3 + 2 / 3 + 3 / 4) / 3)

    def test_classes_without_samples_are_left_out_of_recall_and_f1(self):
        output = torch.nn.functional.pad(self.MULTI_OUTPUT, (0, 1))  # 4th class never occurs
        trainer = SupervisedTrainer("cpu", make_dataset_spec(output, self.MULTI_TARGET))
        metrics, _ = trainer.test(nn.Identity())
        assert metrics["recall"] == pytest.approx((1 + 1 / 2 + 3 / 4) / 3)
        assert metrics["f1_score"] == pytest.approx((2 / 3 + 2 / 3 + 3 / 4) / 3)

    def test_training_metric_is_string(self):
        assert TrainingMetric.RECALL == "recall"
        assert TrainingMetric("f1_score") is TrainingMetric.F1_SCORE
        assert {TrainingMetric.ACCURACY: 1}["accuracy"] == 1

    def test_default_metrics_cover_all_training_metrics(self):
        assert list(DEFAULT_METRICS) == list(TrainingMetric)
        for metric_fn in DEFAULT_METRICS.values():
            _, count = metric_fn(self.OUTPUT, self.TARGET)
            assert torch.as_tensor(count).sum() > 0

    def test_trainer_computes_all_metrics_by_default(self):
        spec = make_dataset_spec(torch.zeros(4, 1), torch.zeros(4, dtype=torch.long))
        trainer = SupervisedTrainer("cpu", spec)
        assert list(trainer.extra_metrics) == [
            "accuracy",
            "recall",
            "specificity",
            "f1_score",
        ]

    def test_extra_metrics_keys_are_plain_strings(self):
        spec = make_dataset_spec(torch.zeros(4, 1), torch.zeros(4, dtype=torch.long))
        trainer = SupervisedTrainer(
            "cpu", spec, extra_metrics={TrainingMetric.RECALL: recall_fn}
        )
        assert all(type(name) is str for name in trainer.extra_metrics)
        assert trainer.extra_metrics == {"recall": recall_fn}

    def test_custom_metrics_replace_the_defaults(self):
        spec = make_dataset_spec(torch.zeros(4, 1), torch.zeros(4, dtype=torch.long))
        custom = {"mine": accuracy_fn}
        assert SupervisedTrainer("cpu", spec, extra_metrics=custom).extra_metrics == custom
        assert SupervisedTrainer("cpu", spec, extra_metrics={}).extra_metrics == {}

    def test_trainer_evaluates_selected_metrics(self):
        inputs = torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
        model = nn.Linear(1, 2)
        with torch.no_grad():  # x=1 -> class 1, x=0 -> class 0
            model.weight.copy_(torch.tensor([[-1.0], [1.0]]))
            model.bias.copy_(torch.tensor([0.5, 0.0]))
        trainer = SupervisedTrainer(
            "cpu",
            make_dataset_spec(inputs, self.TARGET),
            extra_metrics={
                TrainingMetric.RECALL: recall_fn,
                TrainingMetric.F1_SCORE: f1_score_fn,
            },
        )
        metrics, _ = trainer.test(model)
        assert set(metrics) == {"recall", "f1_score"}
        assert metrics[TrainingMetric.RECALL] == 1.0
        assert metrics["f1_score"] == 1.0

    def test_trainer_all_metrics_with_errors(self):
        # model predicts class 1 for x=1 and class 0 for x=0, but the labels differ
        inputs = torch.tensor([[1.0], [1.0], [0.0], [0.0], [1.0], [0.0]])
        model = nn.Linear(1, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-1.0], [1.0]]))
            model.bias.copy_(torch.tensor([0.5, 0.0]))
        trainer = SupervisedTrainer("cpu", make_dataset_spec(inputs, self.TARGET))
        metrics, _ = trainer.test(model)  # pred [1, 1, 0, 0, 1, 0]
        assert metrics["accuracy"] == pytest.approx(4 / 6)
        assert metrics["recall"] == pytest.approx(2 / 3)
        assert metrics["specificity"] == pytest.approx(2 / 3)
        assert metrics["f1_score"] == pytest.approx(2 / 3)

    def test_undefined_metric_is_nan(self):
        def never_defined(output, target):
            return torch.tensor(0), 0

        spec = make_dataset_spec(torch.zeros(4, 1), torch.zeros(4, dtype=torch.long))
        trainer = SupervisedTrainer("cpu", spec, extra_metrics={"never": never_defined})
        metrics, _ = trainer.test(nn.Linear(1, 2))
        assert math.isnan(metrics["never"])
