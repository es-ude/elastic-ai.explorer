import operator

import optuna

from elasticai.explorer import HWNASParameters, WeightedCriteria
from elasticai.explorer.hw_nas.estimators import ParamEstimator
from elasticai.explorer.hw_nas.optimization_criteria import hard_constraint_values


def test_search_persists_measured_and_duplicate_trials_in_sqlite(tmp_path, stub_explorer):
    explorer = stub_explorer
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = {
        "input": 3,
        "output": 2,
        "sequence": [{"block": "output", "op_candidates": "test_linear"}],
    }
    parameters = ParamEstimator()
    criteria = WeightedCriteria()
    criteria.register_objective(parameters)
    criteria.register_hard_constraint(parameters, operator.le, 10, violation=operator.sub)
    explorer.search(
        optuna.samplers.RandomSampler(seed=42),
        criteria,
        HWNASParameters(max_search_trials=2, top_n_models=1, skip_duplicate_trials=True),
        count_search_space=False,
    )

    database = explorer.experiment_dir / "results.db"
    assert database.is_file()
    study = optuna.load_study(study_name="study", storage=f"sqlite:///{database}")
    assert study.user_attrs["search_space_cfg"] == explorer.search_space_cfg
    measured, duplicate = study.trials
    assert measured.state == optuna.trial.TrialState.COMPLETE
    assert measured.value == measured.user_attrs[parameters.metric_name] == 8
    assert hard_constraint_values(measured) == (-2.0,)
    assert duplicate.state == optuna.trial.TrialState.PRUNED
    assert duplicate.user_attrs["duplicate_of"] == measured.number
