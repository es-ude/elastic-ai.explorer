import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable, Literal

from elasticai.explorer.hw_nas.estimators import Estimator

logger = logging.getLogger("explorer.constraints")
Comparator = Callable[[float, float], bool]
Transform = Callable[[float], float]
ConstraintViolation = Callable[[float, float], float]
ObjectiveDirection = Literal["maximize", "minimize"]


def hard_constraint_values(trial) -> tuple[float, ...]:
    """Read constraint observations for Optuna 4's sampler callback."""
    return tuple(trial.user_attrs.get("hard_constraint_violations", {}).values())


@dataclass
class _Objective:
    transform: Transform | None
    metric: str | None

    def value(self, estimate: float) -> float:
        return self.transform(estimate) if self.transform else estimate


@dataclass
class _WeightedObjective(_Objective):
    direction: ObjectiveDirection | None
    weight: float | None


@dataclass
class _ParetoObjective(_Objective):
    direction: ObjectiveDirection


@dataclass
class _HardConstraint:
    comparator: Comparator
    constraint_value: float
    violation: ConstraintViolation | None = None
    metric: str | None = None


@dataclass
class _SoftConstraint:
    comparator: Comparator
    constraint_value: float
    penalty_fn: Callable[[float, float], float]
    penalty_estimate_transform: Callable[[float], float]
    penalty_weight: float = 1.0
    metric: str | None = None


class _Criteria:
    def __init__(self):
        self._optimization_criteria: dict[
            Estimator, list[_Objective | _HardConstraint | _SoftConstraint]
        ] = {}

    def get_hard_constraints(self, estimator: Estimator) -> list[_HardConstraint]:
        return [(c) for c in self._optimization_criteria[estimator] if isinstance(c, _HardConstraint)]

    def get_estimators(self) -> list[Estimator]:
        return list(self._optimization_criteria.keys())

    def get_criteria(self, estimator: Estimator) -> list[_Objective | _HardConstraint | _SoftConstraint]:
        return self._optimization_criteria[estimator]

    def get_metric_names(self, estimator: Estimator) -> tuple[str, ...]:
        """Return primary and explicitly selected metrics for this estimator."""
        names = [estimator.metric_name]
        names.extend(
            criterion.metric for criterion in self.get_criteria(estimator) if criterion.metric is not None
        )
        return tuple(dict.fromkeys(names))

    def register_hard_constraint(
        self,
        estimator: Estimator,
        operator: Comparator,
        value: float,
        *,
        violation: ConstraintViolation | None = None,
        metric: str | None = None,
    ):
        """Optionally report a signed violation without pruning the trial.

        The violation must be positive exactly when the comparator fails.
        Such trials retain their measured score and remain ineligible to win.
        """
        if estimator not in self._optimization_criteria:
            self._optimization_criteria[estimator] = []

        self._optimization_criteria[estimator].append(_HardConstraint(operator, value, violation, metric))

    def __iter__(self):
        return iter(self._optimization_criteria)

    def __len__(self):
        return len(self._optimization_criteria)


class WeightedCriteria(_Criteria):
    """Objectives and soft penalties that contribute to one score."""

    def get_soft_constraints(self, estimator: Estimator) -> list[_SoftConstraint]:
        return [(c) for c in self._optimization_criteria[estimator] if isinstance(c, _SoftConstraint)]

    def get_objectives(self, estimator: Estimator) -> list[_WeightedObjective]:
        return [(c) for c in self._optimization_criteria[estimator] if isinstance(c, _WeightedObjective)]

    def register_objective(
        self,
        estimator: Estimator,
        transform: Transform | None = None,
        weight: float | None = None,
        *,
        metric: str | None = None,
        direction: ObjectiveDirection | None = None,
    ):
        """Register a metric with an optional direction and a weight for weighted mode."""
        if direction is not None:
            if direction not in ("maximize", "minimize"):
                raise ValueError(f"Unknown objective direction: {direction!r}.")
            if weight is not None and weight < 0:
                raise ValueError("An objective with an explicit direction requires a nonnegative weight.")
        if estimator not in self._optimization_criteria:
            self._optimization_criteria[estimator] = []
        self._optimization_criteria[estimator].append(
            _WeightedObjective(transform, metric, direction, weight)
        )

    def register_soft_constraint(
        self,
        estimator: Estimator,
        comparator: Comparator,
        constraint_value: float = 0,
        penalty_fn: Callable[[float, float], float] = (lambda x, y: x),
        penalty_estimate_transform: Callable[[float], float] = lambda x: x,
        penalty_weight: float = 1.0,
        *,
        metric: str | None = None,
    ):
        """
        Soft constraints will be evaluated like this:
        if(comparator(estimate, boundary_value)):
            penalty_value += weight * penalty_fn(transform(estimate), boundary_value)
        """
        if estimator not in self._optimization_criteria:
            self._optimization_criteria[estimator] = []

        self._optimization_criteria[estimator].append(
            _SoftConstraint(
                comparator=comparator,
                constraint_value=constraint_value,
                penalty_fn=penalty_fn,
                penalty_estimate_transform=penalty_estimate_transform,
                penalty_weight=penalty_weight,
                metric=metric,
            )
        )

    def weighted_score(
        self,
        estimator: Estimator,
        measured: Mapping[str, float],
        *,
        direction: ObjectiveDirection = "maximize",
        score: float = 0.0,
    ) -> float:
        """Add one estimator's objectives and soft penalties to the trial score."""
        for constraint in self.get_soft_constraints(estimator):
            name = constraint.metric or estimator.metric_name
            estimate = measured[name]
            if not constraint.comparator(estimate, constraint.constraint_value):
                penalty = constraint.penalty_weight * constraint.penalty_fn(
                    constraint.penalty_estimate_transform(estimate), constraint.constraint_value
                )
                score -= penalty
                logger.info("Soft penalty %.2f for %s at %.2f", penalty, name, estimate)

        for objective in self.get_objectives(estimator):
            name = objective.metric or estimator.metric_name
            weight = 1.0 if objective.weight is None else objective.weight
            contribution = weight * objective.value(measured[name])
            if objective.direction is not None and objective.direction != direction:
                contribution = -contribution
            score += contribution
            logger.info("Weighted contribution %.2f for %s", contribution, name)
        return score


class ParetoCriteria(_Criteria):
    """Directed objectives and hard constraints for Pareto optimization."""

    def register_objective(
        self,
        estimator: Estimator,
        transform: Transform | None = None,
        *,
        direction: ObjectiveDirection,
        metric: str | None = None,
    ):
        if direction not in ("maximize", "minimize"):
            raise ValueError(f"Unknown objective direction: {direction!r}.")
        self._optimization_criteria.setdefault(estimator, []).append(
            _ParetoObjective(transform, metric, direction)
        )

    def get_objectives(self, estimator: Estimator) -> list[_ParetoObjective]:
        return [c for c in self._optimization_criteria[estimator] if isinstance(c, _ParetoObjective)]

    def pareto_directions(self) -> dict[str, ObjectiveDirection]:
        """Validate the criteria and return the directions in evaluation order."""
        directions = {}
        for estimator in self:
            for objective in self.get_objectives(estimator):
                name = objective.metric or estimator.metric_name
                if name in directions:
                    raise ValueError(f"Pareto objectives need unique metric names ({name!r}).")
                directions[name] = objective.direction
        if len(directions) < 2:
            raise ValueError("Pareto mode requires at least two objectives.")
        return directions

    def pareto_values(self, estimator: Estimator, measured: Mapping[str, float]) -> dict[str, float]:
        """Compute objective values for a search validated by pareto_directions()."""
        values = {}
        for objective in self.get_objectives(estimator):
            name = objective.metric or estimator.metric_name
            values[name] = float(objective.value(measured[name]))
        return values


# Existing weighted searches can continue using the original name.
OptimizationCriteria = WeightedCriteria
SearchCriteria = WeightedCriteria | ParetoCriteria
