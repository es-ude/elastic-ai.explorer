import optuna
import pytest
from optuna.trial import FixedTrial, create_trial
from torch import nn

from elasticai.explorer import get_path_to_project
from elasticai.explorer.hw_nas.hw_nas import (
    HWNASParameters,
    collect_top_k_results,
    count_configurations,
    sample_and_create_model,
)
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.hw_nas.search_space.utils import yaml_to_dict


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


def test_count_configurations_matches_actual_grid():
    path2yaml = get_path_to_project() / "tests" / "unit_tests" / "searchspace" / "files" / "mnist_search_space.yaml"
    search_space = yaml_to_dict(path2yaml.resolve())
    total, valid = count_configurations(search_space)
    assert total == 432
    assert valid == 360


def test_count_configurations_respects_limit():
    path2yaml = get_path_to_project() / "tests" / "unit_tests" / "searchspace" / "files" / "mnist_search_space.yaml"
    search_space = yaml_to_dict(path2yaml.resolve())
    total, valid = count_configurations(search_space, limit=10)
    assert total == 10
    assert valid == 10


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
        study, HWNASParameters(top_n_models=1), OptimizationCriteria(), search_space
    )

    assert [trial_metrics["score"] for trial_metrics in metrics] == [expected_score]
