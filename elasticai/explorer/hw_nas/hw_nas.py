import logging
import os
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal

import optuna
from optuna.study import MaxTrialsCallback
from optuna.trial import FrozenTrial, TrialState
from torch import manual_seed, save, zeros
from torch.nn import Module

from elasticai.explorer.hw_nas.optimization_criteria import (
    ParetoCriteria,
    SearchCriteria,
    WeightedCriteria,
)
from elasticai.explorer.hw_nas.search_results import SearchResults, TrialResult, is_feasible, trial_result
from elasticai.explorer.hw_nas.search_space.build_model import (
    ShapeValueError,
    construct_model,
)
from elasticai.explorer.hw_nas.search_space.capabilities import TargetCapabilities
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler
from elasticai.explorer.hw_nas.search_space.sample_blocks import Sampler, parse_search_param
from elasticai.explorer.hw_nas.search_space.validation import (
    SearchSpaceValidationError,
    validate_search_space,
)

logger = logging.getLogger("explorer.nas")
intermediate_metrics_template = "{metric_name}_intermediates"


@dataclass
class HWNASParameters:
    max_search_trials: int | None = 2
    top_n_models: int = 2
    count_only_completed_trials: bool = False
    model_seed: int | None = None
    skip_duplicate_trials: bool = False
    save_checkpoints: bool = False


class SearchOptimization(Enum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


SearchMode = Literal["weighted", "pareto"]


class IncompatibleSamplerError(ValueError):
    """The sampler cannot solve the requested optimization problem."""


def _validate_criteria_mode(mode: SearchMode, criteria: SearchCriteria) -> None:
    expected = {"weighted": WeightedCriteria, "pareto": ParetoCriteria}.get(mode)
    if expected is None:
        raise ValueError(f"Unknown search mode: {mode!r}.")
    if not isinstance(criteria, expected):
        raise ValueError(
            f"Search mode {mode!r} requires {expected.__name__}; got {type(criteria).__name__}."
        )


def validate_search_mode(mode, criteria, sampler, *, custom_objective=False, custom_ranking=False):
    _validate_criteria_mode(mode, criteria)
    if isinstance(criteria, WeightedCriteria):
        return {}
    if custom_objective or custom_ranking:
        raise ValueError("Pareto mode uses registered objectives and returns the full feasible front.")
    directions = criteria.pareto_directions()
    if (
        isinstance(sampler, optuna.samplers.CmaEsSampler)
        or getattr(sampler, "supports_multi_objective", None) is False
    ):
        raise IncompatibleSamplerError(
            f"{type(sampler).__name__} cannot optimize Pareto objectives ({', '.join(directions)}). "
            "Use a multi-objective sampler or select weighted mode."
        )
    return directions


def evaluate_model(
    trial,
    model,
    optimization_criteria: SearchCriteria,
    *,
    mode: SearchMode = "weighted",
    direction: SearchOptimization = SearchOptimization.MAXIMIZE,
) -> float | tuple[float, ...]:
    """Score an existing model and apply the study's registered constraints."""
    _validate_criteria_mode(mode, optimization_criteria)
    score = 0.0
    objective_values = {}
    violations = {}
    for estimator in optimization_criteria:
        final_estimate, estimates, metrics = estimator.estimate_trial(model, trial)
        measured = {estimator.metric_name: final_estimate}
        trial.set_user_attr(estimator.metric_name, final_estimate)
        trial.set_user_attr(
            intermediate_metrics_template.format(metric_name=estimator.metric_name),
            estimates,
        )

        if estimator.metric_name in {"parameter_count_estimate"}:
            value = max(int(round(final_estimate)), 1)
            trial.suggest_int(estimator.metric_name, value, value, log=False)
        history = {}
        for observation in metrics:
            for name, value in observation.items():
                if name != estimator.metric_name:
                    history.setdefault(name, []).append(value)
        for name, values in history.items():
            measured[name] = values[-1]
            trial.set_user_attr(name, measured[name])
            trial.set_user_attr(intermediate_metrics_template.format(metric_name=name), values)
        for name in optimization_criteria.get_metric_names(estimator):
            if name not in measured:
                measured[name] = estimator.missing_metric(name)
                trial.set_user_attr(name, measured[name])
                trial.set_user_attr(intermediate_metrics_template.format(metric_name=name), [])

        hard_constraints = optimization_criteria.get_hard_constraints(estimator)
        for index, hc in enumerate(hard_constraints):
            name = hc.metric or estimator.metric_name
            estimate = measured[name]
            if hc.violation is not None:
                value = float(hc.violation(estimate, hc.constraint_value))
                if (value <= 0) != bool(hc.comparator(estimate, hc.constraint_value)):
                    raise ValueError(f"Violation disagrees with the hard constraint on {name}.")
                violations[f"{name}:{index}"] = value
                continue
            if not hc.comparator(estimate, hc.constraint_value):
                logger.info(
                    f"Trial {trial.number} pruned, because {name} does not meet constraint: {hc.comparator}({estimate:.2f}, {hc.constraint_value})."
                )
                raise optuna.TrialPruned()

        if isinstance(optimization_criteria, ParetoCriteria):
            objective_values.update(optimization_criteria.pareto_values(estimator, measured))
        else:
            score = optimization_criteria.weighted_score(
                estimator, measured, direction=direction.value, score=score
            )
    if violations:
        trial.set_user_attr("hard_constraint_violations", violations)
        if hasattr(trial, "set_constraint"):
            for name, value in violations.items():
                trial.set_constraint(name, value)
    if mode == "pareto":
        trial.set_user_attr("objective_values", objective_values)
        return tuple(objective_values.values())
    return score


def sample_and_create_model(
    trial, search_space: dict, input_shape=None, *, capabilities: TargetCapabilities | None = None
):
    search_space_sampler = Sampler(trial, capabilities=capabilities)
    try:
        if input_shape is not None:
            model_input_shape = input_shape
        else:
            model_input_shape = search_space["input"]
        formats = capabilities.formats if capabilities is not None else None
        network_format = None
        if formats is not None:
            network_format = parse_search_param(
                trial, formats.network_key, search_space, formats.network_key, formats.default
            )
        sample = search_space_sampler.construct_sample(search_space)
        if formats is not None and formats.layer_key in search_space:
            for block_id, block in sample.items():
                # Repeated blocks and composites can share sampled dictionaries.
                sample[block_id] = block = block.copy()
                for layer_id, layer in block.items():
                    operation = layer["operation"]
                    if capabilities.operations[operation].uses_format:
                        choice = parse_search_param(
                            trial,
                            f"block_{block_id}/{layer_id}/{formats.trial_key}",
                            search_space,
                            formats.layer_key,
                        )
                        block[layer_id] = {**layer, "format": choice}
        model = construct_model(
            sample,
            model_input_shape,
            search_space["output"],
            network_format=network_format,
            capabilities=capabilities,
        )
        _validate_candidate(model, model_input_shape, capabilities)
        return model

    except (ValueError, NotImplementedError) as e:
        if capabilities is not None:
            raise SearchSpaceValidationError(
                f"Target {capabilities.target_id!r} cannot build the sampled architecture: {e}"
            ) from e
        if not isinstance(e, (ShapeValueError, NotImplementedError)):
            raise
        logger.warning(f"Failed to construct model due to exception: {e}. Pruning trial.")
        raise optuna.TrialPruned()


def _validate_candidate(model: Module, input_shape, capabilities: TargetCapabilities | None):
    if capabilities is not None and capabilities.validate_model is not None:
        capabilities.validate_model(model, zeros(input_shape))


def objective_wrapper(
    trial: optuna.Trial,
    search_space_cfg: dict[str, Any],
    optimization_criteria: SearchCriteria,
    *,
    model_seed: int | None = None,
    seen_parameters: dict | None = None,
    checkpoint_dir: Path | None = None,
    retain_model: Callable[[Module], None] | None = None,
    mode: SearchMode = "weighted",
    direction: SearchOptimization = SearchOptimization.MAXIMIZE,
    capabilities: TargetCapabilities | None = None,
) -> float | tuple[float, ...]:
    if model_seed is not None:
        manual_seed(model_seed)
    model = sample_and_create_model(trial, search_space_cfg, capabilities=capabilities)
    if seen_parameters is not None:
        key = tuple(sorted(trial.params.items()))
        if key in seen_parameters:
            trial.set_user_attr("duplicate_of", seen_parameters[key])
            raise optuna.TrialPruned("Architecture already measured")
        seen_parameters[key] = trial.number
    pruned = None
    try:
        score = evaluate_model(trial, model, optimization_criteria, mode=mode, direction=direction)
    except optuna.TrialPruned as error:
        pruned = error
    if checkpoint_dir is not None:
        _save_checkpoint(trial, model, search_space_cfg, checkpoint_dir, capabilities=capabilities)
    if pruned is not None:
        raise pruned
    if retain_model is not None:
        retain_model(model)
    logger.info("Trial %d has objective value(s) %s", trial.number, score)
    return score


def _save_checkpoint(
    trial: optuna.Trial,
    model: Module,
    search_space: dict,
    directory: Path,
    *,
    capabilities: TargetCapabilities | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / f"trial_{trial.number}.pt"
    data = {"state_dict": model.state_dict(), "search_space": search_space, "trial_params": trial.params}
    if capabilities is not None:
        data["target_capabilities"] = capabilities.provenance()
    save(data, checkpoint)
    trial.set_user_attr("checkpoint_path", str(checkpoint))


def count_configurations(
    search_space_cfg: dict,
    limit: int | None = None,
    *,
    capabilities: TargetCapabilities | None = None,
) -> tuple[int, int]:
    if capabilities is not None:
        validate_search_space(search_space_cfg, capabilities)
    previous_opt = optuna.logging.get_verbosity()
    previous_exp = logging.getLogger("explorer.nas").level
    logging.getLogger("explorer.nas").setLevel(logging.ERROR)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        study = optuna.create_study(sampler=ExhaustiveGridSampler(shuffle=False))
        callbacks = []
        if limit is not None:
            callbacks.append(optuna.study.MaxTrialsCallback(limit, states=None))

        def objective_wrapper_nonopt(
            trial: optuna.Trial,
            search_space_cfg: dict[str, Any],
        ) -> float:
            def objective(trial: optuna.Trial) -> float:
                sample_and_create_model(trial, search_space_cfg, capabilities=capabilities)
                return 0.0

            return objective(trial)

        study.optimize(
            func=partial(
                objective_wrapper_nonopt,
                search_space_cfg=search_space_cfg,
            ),
            n_trials=None,
            callbacks=callbacks,
        )
    except Exception:
        if capabilities is not None:
            raise
    finally:
        optuna.logging.set_verbosity(previous_opt)
        logging.getLogger("explorer.nas").setLevel(previous_exp)

    valid = sum(t.state == TrialState.COMPLETE for t in study.trials)
    return len(study.trials), valid


def create_trial_callbacks(hw_nas_parameters: HWNASParameters) -> tuple[int | None, list]:
    if hw_nas_parameters.max_search_trials is None:
        return None, []
    if hw_nas_parameters.count_only_completed_trials:
        n_trials = None
        callbacks = [
            MaxTrialsCallback(hw_nas_parameters.max_search_trials, states=(TrialState.COMPLETE,))
        ]
    else:
        n_trials = hw_nas_parameters.max_search_trials
        callbacks = [MaxTrialsCallback(hw_nas_parameters.max_search_trials, states=None)]

    return n_trials, callbacks


def collect_top_k_results(
    study: optuna.Study,
    hw_nas_parameters: HWNASParameters,
    optimization_criteria: SearchCriteria,
    search_space_cfg: dict,
    *,
    trial_sort_key: Callable[[FrozenTrial], Any] | None = None,
    capabilities: TargetCapabilities | None = None,
) -> tuple[list[Any], list[dict[str, Any]], list[Any]]:
    trials = _rank_trials(study.get_trials(deepcopy=False), _ranking_key(study.direction, trial_sort_key))
    return _collect_models(
        trials[: hw_nas_parameters.top_n_models],
        optimization_criteria,
        search_space_cfg,
        capabilities=capabilities,
    )


def _trial_score(trial: FrozenTrial) -> float:
    return trial.value if trial.value is not None else float("-inf")


def _ranking_key(
    direction: optuna.study.StudyDirection, sort_key: Callable[[FrozenTrial], Any] | None
) -> Callable[[FrozenTrial], Any]:
    if sort_key is not None:
        return sort_key
    if direction == optuna.study.StudyDirection.MINIMIZE:
        return lambda trial: -_trial_score(trial)
    return _trial_score


def _rank_trials(trials: list[FrozenTrial], sort_key: Callable[[FrozenTrial], Any]) -> list[FrozenTrial]:
    return sorted(filter(is_feasible, trials), key=sort_key, reverse=True)


def _dominates(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    pairs = tuple(zip(left, right, strict=True))
    return all(a >= b for a, b in pairs) and any(a > b for a, b in pairs)


def _collect_models(
    top_trials: list[FrozenTrial],
    optimization_criteria: SearchCriteria,
    search_space_cfg: dict,
    *,
    build_models: bool = True,
    capabilities: TargetCapabilities | None = None,
) -> tuple[list[Any], list[dict[str, Any]], list[Any]]:
    if not top_trials:
        logger.warning("No models found in the search space.")
        return [], [], []

    top_k_models: list[Any] = []
    top_k_params: list[dict[str, Any]] = []
    top_k_metrics: list[dict] = []

    metric_names = [
        name
        for estimator in optimization_criteria
        for name in optimization_criteria.get_metric_names(estimator)
    ]
    if hasattr(optimization_criteria.get_estimators(), "trainer"):
        metric_names.extend(
            key
            for estimator in optimization_criteria.get_estimators()
            for key in list(estimator.trainer.extra_metrics.keys())
        )

    for frozen_trial in top_trials:
        if build_models:
            top_k_models.append(
                sample_and_create_model(frozen_trial, search_space_cfg, capabilities=capabilities)
            )
        top_k_params.append(frozen_trial.params)
        values = frozen_trial.user_attrs.get("objective_values")
        top_k_metrics.append(
            {"objective_values": values} if values is not None else {"score": _trial_score(frozen_trial)}
        )
        for metric_name in metric_names:
            intermediates_key = intermediate_metrics_template.format(metric_name=metric_name)
            top_k_metrics[-1][metric_name] = frozen_trial.user_attrs[metric_name]
            top_k_metrics[-1][intermediates_key] = frozen_trial.user_attrs[intermediates_key]
    return top_k_models, top_k_params, top_k_metrics


def search(
    path2study: Path,
    search_space_cfg: dict,
    optimization_criteria: SearchCriteria,
    hw_nas_parameters: HWNASParameters,
    sampler: optuna.samplers.BaseSampler,
    direction: SearchOptimization = SearchOptimization.MAXIMIZE,
    *,
    objective: Callable[[optuna.Trial], float | tuple[float, Module]] | None = None,
    trial_sort_key: Callable[[FrozenTrial], Any] | None = None,
    result_sort_key: Callable[[TrialResult], Any] | None = None,
    include_results: bool = False,
    mode: SearchMode = "weighted",
    capabilities: TargetCapabilities | None = None,
) -> (
    tuple[list[Any], list[dict[str, Any]], list[Any]]
    | tuple[SearchResults, list[dict[str, Any]], list[Any]]
):
    """
    Return top models or structured results, plus parameter and metric reports.
    """
    if result_sort_key is not None and trial_sort_key is not None:
        raise ValueError("Supply either result_sort_key or trial_sort_key.")
    if hw_nas_parameters.top_n_models < 0:
        raise ValueError("top_n_models must be nonnegative.")
    if capabilities is not None:
        validate_search_space(search_space_cfg, capabilities)
    directions = validate_search_mode(
        mode,
        optimization_criteria,
        sampler,
        custom_objective=objective is not None,
        custom_ranking=trial_sort_key is not None or result_sort_key is not None,
    )
    if result_sort_key is not None:

        def rank_result(trial: FrozenTrial):
            return result_sort_key(trial_result(trial))

        trial_sort_key = rank_result
    path2study.mkdir(parents=True, exist_ok=True)
    if (path2study / "results.db").exists():
        os.remove(path2study / "results.db")

    study_directions = (
        {"directions": list(directions.values())} if directions else {"direction": direction.value}
    )
    study = optuna.create_study(
        study_name=f"{path2study.name}",
        storage=f"sqlite:////{path2study.resolve()}/results.db",
        sampler=sampler,
        load_if_exists=True,
        **study_directions,
    )
    study.set_user_attr("search_space_cfg", search_space_cfg)
    if capabilities is not None:
        study.set_user_attr("target_capabilities", capabilities.provenance())
    if directions:
        study.set_user_attr("objective_directions", directions)

    n_trials, callbacks = create_trial_callbacks(hw_nas_parameters=hw_nas_parameters)
    rank_key = _trial_score if directions else _ranking_key(study.direction, trial_sort_key)
    pending_model = None
    retained: dict[int, tuple[Any, Module]] = {}
    front: dict[int, tuple[float, ...]] = {}
    signs = tuple(1 if value == "maximize" else -1 for value in directions.values())

    def capture_model(model: Module) -> None:
        nonlocal pending_model
        pending_model = model

    def retain_top_model(_study: optuna.Study, trial: FrozenTrial) -> None:
        nonlocal pending_model
        model, pending_model = pending_model, None
        if model is not None and is_feasible(trial):
            retained[trial.number] = (rank_key(trial), model)
            if len(retained) > hw_nas_parameters.top_n_models:
                lowest = min(retained, key=lambda number: (retained[number][0], -number))
                del retained[lowest]

    def retain_pareto_model(_study: optuna.Study, trial: FrozenTrial) -> None:
        nonlocal pending_model
        model, pending_model = pending_model, None
        if not is_feasible(trial):
            return
        values = tuple(sign * value for sign, value in zip(signs, trial.values, strict=True))
        if any(_dominates(other, values) for other in front.values()):
            return
        for number in [number for number, other in front.items() if _dominates(values, other)]:
            del front[number]
            retained.pop(number, None)
        front[trial.number] = values
        if model is not None:
            retained[trial.number] = (None, model)

    retain = include_results and (mode == "pareto" or hw_nas_parameters.top_n_models > 0)
    checkpoint_dir = path2study.resolve() / "checkpoints" if hw_nas_parameters.save_checkpoints else None
    if directions:
        callbacks.append(retain_pareto_model)
    elif retain:
        callbacks.append(retain_top_model)
    if objective is None:
        evaluate_trial = partial(
            objective_wrapper,
            search_space_cfg=search_space_cfg,
            optimization_criteria=optimization_criteria,
            model_seed=hw_nas_parameters.model_seed,
            seen_parameters={} if hw_nas_parameters.skip_duplicate_trials else None,
            checkpoint_dir=checkpoint_dir,
            retain_model=capture_model if retain else None,
            mode=mode,
            direction=direction,
            capabilities=capabilities,
        )
    else:

        def evaluate_trial(trial: optuna.Trial) -> float:
            result = objective(trial)
            if isinstance(result, tuple):
                score, model = result
                _validate_candidate(model, search_space_cfg["input"], capabilities)
                if checkpoint_dir is not None:
                    _save_checkpoint(
                        trial, model, search_space_cfg, checkpoint_dir, capabilities=capabilities
                    )
                if retain:
                    capture_model(deepcopy(model))
                return score
            if include_results or checkpoint_dir is not None:
                raise TypeError(
                    "A custom objective must return (score, model) for structured results or checkpointing."
                )
            return result

    study.optimize(
        func=evaluate_trial,
        n_trials=n_trials,
        callbacks=callbacks,
        show_progress_bar=True,
        gc_after_trial=True,
    )
    trials = study.get_trials(deepcopy=False)
    ranked = (
        [trial for trial in trials if trial.number in front]
        if directions
        else _rank_trials(trials, rank_key)[: hw_nas_parameters.top_n_models]
    )
    models, parameters, metrics = _collect_models(
        ranked,
        optimization_criteria,
        search_space_cfg,
        build_models=not include_results,
        capabilities=capabilities,
    )
    if not include_results:
        return models, parameters, metrics
    space = deepcopy(search_space_cfg)
    results = tuple(
        trial_result(
            trial,
            model=retained[trial.number][1] if trial.number in retained else None,
            search_space=space,
            capabilities=capabilities,
        )
        for trial in ranked
    )
    return (
        SearchResults(
            top_trials=results,
            objective_directions=directions,
            score_direction=None if directions else direction.value,
        ),
        parameters,
        metrics,
    )
