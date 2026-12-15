import operator

import pytest

from elasticai.explorer.explorer import Explorer
from elasticai.explorer.hw_nas.estimators import ParamEstimator
from elasticai.explorer.hw_nas.hw_nas import HWNASParameters, SearchOptimization
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler
from elasticai.explorer.knowledge_repository import KnowledgeRepository


@pytest.fixture
def search_space():
    return {
        "input": 2,
        "output": 1,
        "sequence": [
            {
                "block": "hidden",
                "op_candidates": "linear",
                # Sample out of rank order so taking the first two trials would fail.
                "linear": {"width": [3, 2, 5, 4, 1]},
            },
            {"block": "output", "op_candidates": "linear"},
        ],
    }


@pytest.fixture
def explorer(tmp_path, search_space):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.search_space_cfg = search_space
    return explorer


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_search_returns_top_k_models(explorer):
    criteria = OptimizationCriteria()
    criteria.register_objective(ParamEstimator())

    models = explorer.search(
        sampler=ExhaustiveGridSampler(shuffle=False),
        optimization_criteria=criteria,
        hw_nas_parameters=HWNASParameters(max_search_trials=5, top_n_models=2),
        direction=SearchOptimization.MINIMIZE,
    )

    # A 2 -> width -> 1 network has 4 * width + 1 parameters including biases.
    assert [parameter_count(model) for model in models] == [5, 9]


def test_search_rejects_models_violating_constraints(explorer):
    estimator = ParamEstimator()
    criteria = OptimizationCriteria()
    criteria.register_objective(estimator)
    criteria.register_hard_constraint(estimator, operator.le, value=9)

    models = explorer.search(
        sampler=ExhaustiveGridSampler(shuffle=False),
        optimization_criteria=criteria,
        hw_nas_parameters=HWNASParameters(max_search_trials=5, top_n_models=5),
    )

    # Only widths 1 and 2 meet the budget, including the model exactly at the limit.
    assert [parameter_count(model) for model in models] == [9, 5]
