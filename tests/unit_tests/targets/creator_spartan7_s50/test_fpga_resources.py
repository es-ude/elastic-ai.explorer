import operator

import optuna
import pytest
import torch
from torch import nn

from elasticai.explorer import Explorer, HWNASParameters, KnowledgeRepository, load_checkpoint
from elasticai.explorer.hw_nas.hw_nas import evaluate_model
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler
from elasticai.explorer.targets.creator_spartan7_s50 import fpga_resources
from tests.unit_tests.tensor_assertions import assert_tensor_close


@pytest.mark.parametrize(("dsps", "pruned"), [(2, False), (3, True)])
def test_synthesis_predictions_drive_explorer_constraints(monkeypatch, dsps, pruned):
    predictor = fpga_resources.Spartan7ResourcePredictor(torch.zeros(8))
    model = nn.Linear(8, 2)
    synthesized = []

    def generate(candidate, path, sample):
        assert candidate is model
        path.mkdir()
        return path

    def synthesize(bundle, output, **tools):
        assert bundle.is_dir()
        synthesized.append(bundle)
        return {"logic_luts": 187, "lutram_primitives": 4, "dsp48e1": dsps, "ramb18e1": 0, "ramb36e1": 0}

    monkeypatch.setattr(predictor.generator, "generate", generate)
    monkeypatch.setattr(fpga_resources, "synthesize_spartan7", synthesize)
    criteria = OptimizationCriteria()
    criteria.register_hard_constraint(predictor, operator.le, 2)
    study = optuna.create_study()
    study.optimize(lambda trial: evaluate_model(trial, model, criteria), n_trials=1)
    trial = study.trials[0]
    assert trial.state == (optuna.trial.TrialState.PRUNED if pruned else optuna.trial.TrialState.COMPLETE)
    assert trial.user_attrs["predicted_dsp48e1"] == dsps
    assert trial.user_attrs["predicted_logic_luts"] == 187
    assert trial.user_attrs["predicted_ramb36e1"] == 0
    assert len(synthesized) == 1
    assert not synthesized[0].exists()


@pytest.mark.parametrize(("flipflops", "pruned"), [(42, False), (51, True)])
def test_one_prediction_supplies_multiple_cell_criteria(monkeypatch, flipflops, pruned):
    predictor = fpga_resources.Spartan7ResourcePredictor(torch.zeros(8))
    synthesized = []

    def predict(model, bundle):
        synthesized.append(bundle)
        return {"dsp48e1": 2, "cell:DSP48E1": 2, "cell:FDRE": flipflops, "cell:CARRY4": 7}

    monkeypatch.setattr(predictor, "_predict", predict)
    criteria = OptimizationCriteria()
    criteria.register_hard_constraint(predictor, operator.le, 2)
    criteria.register_hard_constraint(predictor, operator.le, 50, metric="predicted_cell:FDRE")
    criteria.register_hard_constraint(predictor, operator.eq, 0, metric="predicted_cell:RAMB36E1")
    criteria.register_objective(predictor, weight=-1, metric="predicted_cell:FDRE")

    study = optuna.create_study()
    model = nn.Linear(8, 2)
    study.optimize(lambda trial: evaluate_model(trial, model, criteria), n_trials=1)
    trial = study.trials[0]
    assert trial.state == (optuna.trial.TrialState.PRUNED if pruned else optuna.trial.TrialState.COMPLETE)
    assert trial.value == (None if pruned else -flipflops)
    assert trial.user_attrs["predicted_cell:DSP48E1"] == 2
    assert trial.user_attrs["predicted_cell:CARRY4"] == 7
    assert trial.user_attrs["predicted_cell:RAMB36E1"] == 0
    assert len(synthesized) == 1


@pytest.mark.usefixtures("study_storage")
def test_search_results_expose_winning_checkpoint_and_counts(tmp_path, monkeypatch):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.search_space_cfg = {
        "input": 8,
        "output": 2,
        "sequence": [{"block": "output", "op_candidates": "linear"}],
    }
    predictor = fpga_resources.Spartan7ResourcePredictor(torch.zeros(8), trial_bundles=explorer.model_dir)

    def predict(model, bundle):
        layer = next(layer for layer in model if isinstance(layer, nn.Linear))
        with torch.no_grad():
            layer.bias.fill_(7)
        bundle.mkdir(parents=True)
        return {"dsp48e1": 2, "cell:FDRE": 17}

    monkeypatch.setattr(predictor, "_predict", predict)
    criteria = OptimizationCriteria()
    criteria.register_hard_constraint(predictor, operator.le, 2)
    results = explorer.search(
        ExhaustiveGridSampler(shuffle=False),
        criteria,
        HWNASParameters(max_search_trials=1, top_n_models=1, save_checkpoints=True),
        result_sort_key=lambda result: -result.artifacts.resource_counts["cell:FDRE"],
        count_search_space=False,
    )
    assert len(results.top_trials) == 1
    winner = results.winner
    assert winner is results[0]
    assert winner.feasible
    assert winner.artifacts.resource_counts == {"dsp48e1": 2, "cell:FDRE": 17}
    assert winner.artifacts.checkpoint_path == tmp_path / "checkpoints" / "trial_0.pt"
    assert winner.artifacts.checkpoint_path.is_file()
    assert not (winner.artifacts.bundle_path / "model.pt").exists()
    assert winner.model is not None
    layer = next(layer for layer in winner.model if isinstance(layer, nn.Linear))
    assert_tensor_close(layer.bias, torch.full((2,), 7.0))
    checkpoint_model = load_checkpoint(winner.artifacts.checkpoint_path)
    sample = torch.zeros(1, 8)
    assert_tensor_close(checkpoint_model(sample), winner.model(sample))


@pytest.mark.usefixtures("study_storage")
def test_search_can_save_a_checkpoint_without_a_resource_predictor(tmp_path):
    explorer = Explorer(KnowledgeRepository())
    explorer.experiment_dir = tmp_path
    explorer.search_space_cfg = {
        "input": 8,
        "output": 2,
        "sequence": [{"block": "output", "op_candidates": "linear"}],
    }
    results = explorer.search(
        ExhaustiveGridSampler(shuffle=False),
        hw_nas_parameters=HWNASParameters(max_search_trials=1, top_n_models=1, save_checkpoints=True),
        count_search_space=False,
    )
    winner = results.winner
    assert winner.artifacts.bundle_path is None
    assert winner.artifacts.resource_counts == {}
    assert winner.model is not None
    assert winner.model(torch.zeros(1, 8)).shape == (1, 2)
