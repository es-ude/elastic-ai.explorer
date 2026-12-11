import pytest
import torch
from optuna.trial import FixedTrial
from torch import nn
from torch.utils.data import TensorDataset

from elasticai.explorer.hw_nas.estimators import (
    FLOPsEstimator,
    ParamEstimator,
    TrainMetricsEstimator,
)
from elasticai.explorer.hw_nas.hw_nas import objective_wrapper
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.training.data import DatasetSpecification
from elasticai.explorer.training.trainer import SupervisedTrainer, TrainingMetric

IN_FEATURES = 20
OUT_FEATURES = 4
LINEAR_FLOPS = IN_FEATURES * OUT_FEATURES  # fvcore counts one multiply-add per weight


class TestFLOPsEstimator:
    def setup_method(self):
        self.model = nn.Linear(IN_FEATURES, OUT_FEATURES)

    def test_random_sample_from_input_shape(self):
        estimator = FLOPsEstimator()
        estimator.set_input_shape([IN_FEATURES])
        assert estimator.estimate(self.model) == LINEAR_FLOPS

    def test_input_shape_as_int(self):
        estimator = FLOPsEstimator()
        estimator.set_input_shape(IN_FEATURES)
        assert estimator.estimate(self.model) == LINEAR_FLOPS

    def test_multi_dimensional_input_shape(self):
        model = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        estimator = FLOPsEstimator()
        estimator.set_input_shape([1, 8, 8])
        assert estimator.estimate(model) == 2 * 1 * 3 * 3 * 8 * 8

    def test_without_any_shape_raises(self):
        with pytest.raises(ValueError):
            FLOPsEstimator().estimate(self.model)


def test_objective_passes_search_space_input_to_estimators():
    search_space = {
        "input": IN_FEATURES,
        "output": OUT_FEATURES,
        "sequence": [{"block": "1", "op_candidates": "linear", "linear": {"width": 8}}],
    }
    estimator = FLOPsEstimator()
    criteria = OptimizationCriteria()
    criteria.register_objective(estimator=estimator)

    objective_wrapper(FixedTrial({}), search_space, criteria)

    assert estimator.input_shape == (IN_FEATURES,)


class TestParamEstimator:
    def test_counts_weights_and_biases(self):
        model = nn.Linear(10, 4)
        assert ParamEstimator().estimate(model) == 10 * 4 + 4

    def test_sums_over_all_layers(self):
        model = nn.Sequential(nn.Linear(10, 4), nn.ReLU(), nn.Linear(4, 2))
        assert ParamEstimator().estimate(model) == (10 * 4 + 4) + (4 * 2 + 2)

    def test_model_without_parameters(self):
        assert ParamEstimator().estimate(nn.ReLU()) == 0

    def test_metric_name(self):
        assert ParamEstimator().metric_name == "parameter_count_estimate"


class TestTrainMetricsEstimator:
    N_EPOCHS = 3

    def setup_method(self):
        torch.manual_seed(0)
        features = torch.randn(200, 4)
        labels = (features[:, 0] > 0).long()
        dataset_spec = DatasetSpecification(
            dataset=TensorDataset(features, labels),  # type: ignore[arg-type]
            train_val_test_ratio=[0.6, 0.2, 0.2],
        )
        self.trainer = SupervisedTrainer("cpu", dataset_spec, batch_size=32)
        self.model = nn.Linear(4, 2)

    def create_estimator(self, metric_name: str) -> TrainMetricsEstimator:
        return TrainMetricsEstimator(
            self.trainer, metric_name=metric_name, n_estimation_epochs=self.N_EPOCHS
        )

    def test_loss_is_estimated_by_default(self):
        estimator = TrainMetricsEstimator(self.trainer, n_estimation_epochs=self.N_EPOCHS)
        assert estimator.metric_name == "loss"
        assert estimator.estimate(self.model) > 0

    def test_history_has_one_entry_per_epoch(self):
        estimator = self.create_estimator("loss")
        estimate = estimator.estimate(self.model)
        history = estimator.get_metric_history()
        assert history is not None
        assert len(history) == self.N_EPOCHS
        assert estimate == history[-1]

    def test_accuracy_estimate(self):
        estimator = self.create_estimator("accuracy")
        assert 0.0 < estimator.estimate(self.model) <= 1.0

    def test_extra_metrics_history_has_trainer_metrics(self):
        estimator = self.create_estimator("loss")
        estimator.estimate(self.model)
        extra_metrics_history = estimator.get_extra_metrics_history()
        assert extra_metrics_history is not None
        assert len(extra_metrics_history) == self.N_EPOCHS
        assert all("accuracy" in metrics for metrics in extra_metrics_history)

    def test_histories_are_empty_before_estimating(self):
        estimator = self.create_estimator("loss")
        assert estimator.get_metric_history() is None
        assert estimator.get_extra_metrics_history() is None

    def test_metric_not_supported_by_trainer_raises(self):
        estimator = self.create_estimator("unknown_metric")
        with pytest.raises(TypeError):
            estimator.estimate(self.model)

    def test_metric_name_as_enum(self):
        estimator = self.create_estimator(TrainingMetric.RECALL)
        assert type(estimator.metric_name) is str
        assert estimator.metric_name == "recall"
        assert 0.0 <= estimator.estimate(self.model) <= 1.0

    @pytest.mark.parametrize("metric", list(TrainingMetric))
    def test_all_trainer_metrics_can_be_estimated(self, metric):
        estimator = self.create_estimator(metric)
        assert 0.0 <= estimator.estimate(self.model) <= 1.0

    def test_undefined_metric_raises(self):
        def never_defined(output, target):
            return torch.tensor(0), 0

        trainer = SupervisedTrainer(
            "cpu", self.trainer.dataset_spec, extra_metrics={"never": never_defined}
        )
        estimator = TrainMetricsEstimator(trainer, metric_name="never", n_estimation_epochs=1)
        with pytest.raises(ValueError):
            estimator.estimate(self.model)
