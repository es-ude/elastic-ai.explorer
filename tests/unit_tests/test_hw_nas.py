import json
import operator

import optuna
import pytest
import torch
from optuna.trial import FixedTrial, create_trial
from torch import nn

from elasticai.explorer import (
    Explorer,
    HWNASParameters,
    IncompatibleSamplerError,
    KnowledgeRepository,
    ParetoCriteria,
    SearchOptimization,
    WeightedCriteria,
    get_path_to_project,
)
from elasticai.explorer.hw_nas.estimators import Estimator
from elasticai.explorer.hw_nas.hw_nas import (
    collect_top_k_results,
    count_configurations,
    sample_and_create_model,
)
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria, hard_constraint_values
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler
from elasticai.explorer.hw_nas.search_space.utils import yaml_to_dict
from tests.unit_tests.tensor_assertions import assert_tensor_close


def test_sample_and_create_model_uses_given_input_shape():
    search_space = {
        "input": 20,
        "output": 2,
        "sequence": [
            {
                "block": "1",
                "op_candidates": "linear",
                "linear": {"width": 8},
            }
        ],
    }

    model = sample_and_create_model(
        trial=FixedTrial({}),
        search_space=search_space,
        input_shape=30,
    )

    linear_layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    assert linear_layers[0].in_features == 30


@pytest.fixture
def pooling_grid():
    path = get_path_to_project() / "tests/unit_tests/searchspace/files/mnist_search_space.yaml"
    space = yaml_to_dict(path)
    space["input"] = [1, 8, 8]
    space["default_op_params"]["conv2d"].update(kernel_size=3, out_channels=[2, 4])
    space["default_op_params"]["maxpool"].update(kernel_size=2, stride=2)
    return space


def test_count_configurations_matches_actual_grid(pooling_grid):
    # Both channel counts fit at depths 1–3. A fourth pool collapses the image.
    assert count_configurations(pooling_grid) == (8, 6)


def test_count_configurations_respects_limit(pooling_grid):
    assert count_configurations(pooling_grid, limit=2) == (2, 2)


WIDTH_KEY = "block_hidden/l0/test_linear/width"


class WidthProposalSampler(optuna.samplers.TPESampler):
    """Supply one fixed width per trial while retaining Optuna's constraint handling."""

    def __init__(self, widths, **options):
        super().__init__(**options)
        self.widths = widths

    def sample_independent(self, study, trial, param_name, param_distribution):
        assert param_name == WIDTH_KEY
        return self.widths[trial.number]


@pytest.fixture
def ranking_explorer(tmp_path, stub_explorer):
    explorer = stub_explorer
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = {
        "input": 3,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": "test_linear", "test_linear": {"width": [4, 8, 12]}},
            {"block": "output", "op_candidates": "test_linear"},
        ],
    }
    return explorer


@pytest.mark.usefixtures("study_storage")
def test_explorer_ranks_feasible_trials_with_a_custom_objective(ranking_explorer):
    explorer = ranking_explorer
    seen_widths = set()

    def objective(trial):
        model = sample_and_create_model(
            trial, explorer.search_space_cfg, capabilities=explorer.target_capabilities
        )
        width = trial.params[WIDTH_KEY]
        seen_widths.add(width)
        violation = 1 if width == 12 else 0
        trial.set_user_attr("violation", violation)
        if hasattr(trial, "set_constraint"):
            trial.set_constraint("dsp_budget", violation)
        return (1.0 if width == 12 else 0.9), model

    sampler_options = {}
    if not hasattr(optuna.trial.Trial, "set_constraint"):
        sampler_options["constraints_func"] = lambda trial: (trial.user_attrs["violation"],)
    (winner,) = explorer.search(
        sampler=WidthProposalSampler((4, 8, 12), **sampler_options),
        hw_nas_parameters=HWNASParameters(max_search_trials=3, top_n_models=1),
        objective=objective,
        trial_sort_key=lambda trial: (trial.value, trial.params[WIDTH_KEY]),
        count_search_space=False,
    )
    assert seen_widths == {4, 8, 12}
    assert next(layer for layer in winner.model if isinstance(layer, nn.Linear)).out_features == 8
    (params,) = json.loads((explorer.model_dir / "models.json").read_text())
    assert params[WIDTH_KEY] == 8


def test_explorer_builtin_objective_reports_hard_limits_and_skips_duplicate_trials(
    ranking_explorer, study_storage
):
    explorer = ranking_explorer

    class WidthEstimator(Estimator):
        def estimate(self, model):
            layer = next(layer for layer in model if isinstance(layer, nn.Linear))
            width = layer.out_features
            with torch.no_grad():
                layer.bias.fill_(width)
            return width, [width], [{"validation_accuracy": width / 16, "validation_loss": 1 / width}]

    width = WidthEstimator("width", "explorer.test")
    criteria = OptimizationCriteria()
    criteria.register_objective(width)
    criteria.register_hard_constraint(width, operator.le, 8, violation=operator.sub)
    sampler_options = {}
    if not hasattr(optuna.trial.Trial, "set_constraint"):
        sampler_options["constraints_func"] = hard_constraint_values
    results = explorer.search(
        sampler=WidthProposalSampler((4, 8, 12, 8), **sampler_options),
        optimization_criteria=criteria,
        hw_nas_parameters=HWNASParameters(
            max_search_trials=4, top_n_models=2, skip_duplicate_trials=True
        ),
        count_search_space=False,
    )
    assert not hasattr(explorer, "search_results")
    winner, runner_up = results
    assert winner is results.winner is results[0]
    assert len(results) == 2
    for result, expected_width in ((winner, 8), (runner_up, 4)):
        assert not hasattr(result, "duplicate_of")
        layer = next(layer for layer in result.model if isinstance(layer, nn.Linear))
        assert layer.out_features == expected_width
        assert_tensor_close(layer.bias, torch.full((expected_width,), float(expected_width)))
        assert result.artifacts is None
        assert result.metrics["validation_accuracy"] == expected_width / 16
        assert result.metrics["validation_loss"] == 1 / expected_width
        assert result.metric_history["validation_loss"] == [1 / expected_width]
    assert not (explorer.experiment_dir / "checkpoints").exists()
    assert not hasattr(results, "trials")
    rng_state = torch.random.get_rng_state()
    first = winner.build_model(seed=123)
    second = winner.build_model(seed=123)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    for field in first.state_dict():
        assert_tensor_close(first.state_dict()[field], second.state_dict()[field])
    fresh_layer = next(layer for layer in winner.build_model() if isinstance(layer, nn.Linear))
    assert fresh_layer.out_features == 8
    assert not torch.equal(fresh_layer.bias, torch.full((8,), 8.0))
    study = optuna.load_study(study_name="study", storage=study_storage)
    measured = [trial for trial in study.trials if "width" in trial.user_attrs]
    assert [trial.params[WIDTH_KEY] for trial in study.trials] == [4, 8, 12, 8]
    assert len(measured) == 3
    assert len([trial for trial in study.trials if "duplicate_of" in trial.user_attrs]) == 1
    assert {trial.value: hard_constraint_values(trial) for trial in measured} == {
        4.0: (-4.0,),
        8.0: (0.0,),
        12.0: (4.0,),
    }


@pytest.mark.parametrize(
    ("mode", "direction", "expected_score"),
    [
        ("weighted", SearchOptimization.MAXIMIZE, 0.825),
        ("weighted", SearchOptimization.MINIMIZE, -0.825),
        ("pareto", SearchOptimization.MAXIMIZE, None),
    ],
)
def test_search_can_use_mixed_objective_directions(
    tmp_path, mode, direction, expected_score, stub_explorer, study_storage
):
    explorer = stub_explorer
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = {
        "input": 3,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": "linear", "linear": {"width": [4, 8, 12, 16]}},
            {"block": "output", "op_candidates": "linear"},
        ],
    }

    class CandidateEstimator(Estimator):
        def estimate(self, model):
            width = next(layer for layer in model if isinstance(layer, nn.Linear)).out_features
            accuracy, latency, memory_mb = {
                4: (0.90, 100, 2),
                8: (0.95, 125, 2),
                12: (0.94, 145, 2),
                16: (0.99, 80, 3),
            }[width]
            return accuracy, [], [{"latency_ms": latency, "memory_mb": memory_mb}]

    estimator = CandidateEstimator("validation_accuracy", "explorer.test")
    criteria = WeightedCriteria() if mode == "weighted" else ParetoCriteria()
    criteria.register_objective(estimator, direction="maximize")
    criteria.register_objective(
        estimator,
        metric="latency_ms",
        direction="minimize",
        **({"weight": 0.001} if mode == "weighted" else {}),
    )
    criteria.register_hard_constraint(
        estimator, operator.le, 2, metric="memory_mb", violation=operator.sub
    )
    results = explorer.search(
        sampler=ExhaustiveGridSampler(shuffle=False),
        optimization_criteria=criteria,
        hw_nas_parameters=HWNASParameters(max_search_trials=4, top_n_models=1),
        count_search_space=False,
        mode=mode,
        direction=direction,
    )
    study = optuna.load_study(study_name="study", storage=study_storage)
    assert len(study.trials) == 4
    assert all(result.model is not None for result in results)
    assert all(result.feasible for result in results)
    assert all(not hasattr(result, "number") for result in results)
    if mode == "pareto":
        assert results.winner is None
        assert results.score_direction is None
        assert results.objective_directions == {
            "validation_accuracy": "maximize",
            "latency_ms": "minimize",
        }
        assert [result.objective_values for result in results.pareto_front] == [
            {"validation_accuracy": 0.90, "latency_ms": 100},
            {"validation_accuracy": 0.95, "latency_ms": 125},
        ]
        assert all(result.score is None for result in results)
        assert [direction.name for direction in study.directions] == ["MAXIMIZE", "MINIMIZE"]
        assert study.trials[1].values == [0.95, 125]
    else:
        assert len(results) == 1
        assert not results.pareto_front
        assert results.score_direction == direction.value == study.direction.name.lower()
        assert results.winner.metrics["validation_accuracy"] == 0.95
        assert results.winner.metrics["latency_ms"] == 125
        assert results.winner.score == pytest.approx(expected_score)


def test_pareto_rejects_single_objective_sampler_before_creating_study(tmp_path):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path / "study"

    class UnusedEstimator(Estimator):
        def estimate(self, model):
            raise AssertionError("The search should not evaluate a model.")

    estimator = UnusedEstimator("validation_accuracy", "explorer.test")
    criteria = ParetoCriteria()
    criteria.register_objective(estimator, direction="maximize")
    criteria.register_objective(estimator, metric="logic_luts", direction="minimize")
    with pytest.raises(IncompatibleSamplerError, match="CmaEsSampler.*validation_accuracy, logic_luts"):
        explorer.search(optuna.samplers.CmaEsSampler(), criteria, mode="pareto")
    assert not explorer.experiment_dir.exists()


@pytest.mark.parametrize(
    ("mode", "criteria_type", "expected_type"),
    [("weighted", ParetoCriteria, WeightedCriteria), ("pareto", WeightedCriteria, ParetoCriteria)],
)
def test_search_rejects_criteria_that_do_not_match_the_mode(tmp_path, mode, criteria_type, expected_type):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path / "study"
    with pytest.raises(ValueError, match=f"Search mode '{mode}' requires {expected_type.__name__}"):
        explorer.search(optuna.samplers.TPESampler(seed=42), criteria_type(), mode=mode)
    assert not explorer.experiment_dir.exists()


def test_pareto_criteria_require_directions_and_have_no_weight_argument():
    class UnusedEstimator(Estimator):
        def estimate(self, model):
            raise AssertionError("The search should not evaluate a model.")

    estimator = UnusedEstimator("validation_accuracy", "explorer.test")
    criteria = ParetoCriteria()
    with pytest.raises(TypeError, match="weight"):
        criteria.register_objective(estimator, direction="maximize", weight=0.001)
    with pytest.raises(TypeError, match="direction"):
        criteria.register_objective(estimator)
    assert not hasattr(criteria, "register_soft_constraint")


def test_criteria_score_transformed_objectives_and_soft_penalties():
    class UnusedEstimator(Estimator):
        def estimate(self, model):
            raise AssertionError("Scoring should only use supplied measurements.")

    estimator = UnusedEstimator("validation_accuracy", "explorer.test")
    criteria = OptimizationCriteria()
    criteria.register_objective(
        estimator, transform=lambda accuracy: accuracy / 100, weight=2, direction="maximize"
    )
    criteria.register_objective(estimator, metric="logic_luts", weight=0.002, direction="minimize")
    criteria.register_soft_constraint(
        estimator, operator.le, 2, penalty_fn=operator.sub, penalty_weight=0.1, metric="dsps"
    )

    measured = {"validation_accuracy": 80, "logic_luts": 100, "dsps": 3}
    assert criteria.weighted_score(estimator, measured, score=0.5) == pytest.approx(1.8)


@pytest.mark.parametrize(("direction", "expected_score"), [("minimize", 0.1), ("maximize", 0.8)])
def test_collect_top_k_results_ranks_by_study_direction(direction, expected_score):
    study = optuna.create_study(direction=direction)
    for score in (0.1, 0.8):
        study.add_trial(create_trial(value=score))
    search_space = {
        "input": 1,
        "output": 1,
        "sequence": [{"block": "output", "op_candidates": "linear"}],
    }

    _, _, metrics = collect_top_k_results(
        study, HWNASParameters(top_n_models=1), WeightedCriteria(), search_space
    )

    assert [trial_metrics["score"] for trial_metrics in metrics] == [expected_score]
