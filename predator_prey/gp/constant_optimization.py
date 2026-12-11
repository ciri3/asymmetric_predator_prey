"""Optimize a GP individual's ephemeral constants through a fitness callback."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from deap import gp
from scipy.optimize import minimize

from .config import ConstantOptimizationConfig
from .individual import Individual, clone_individual

TerminationReason = Literal[
    "disabled", "no_ercs", "evaluation_budget", "converged", "solver_stopped"
]


@dataclass(frozen=True)
class ConstantOptimizationResult:
    """Best detached candidate and statistics from its local evaluation context."""

    candidate: Individual
    baseline_fitness: float | None
    best_fitness: float | None
    objective_probes: int
    evaluator_calls: int
    elapsed_seconds: float
    termination_reason: TerminationReason
    solver_message: str | None = None

    @property
    def improvement(self) -> float | None:
        """Return the fitness gain when the optimizer evaluated the baseline."""
        if self.baseline_fitness is None or self.best_fitness is None:
            return None
        return self.best_fitness - self.baseline_fitness


class _EvaluationBudgetReached(Exception):
    """Stop a solver that requests a probe beyond the objective budget."""


def optimize_constants(
    individual: Individual,
    evaluate: Callable[[Individual], float],
    config: ConstantOptimizationConfig,
) -> ConstantOptimizationResult:
    """Maximize a finite callback score over all ERCs in tree order.

    The budget counts the original vector and any non-finite probes. A probe
    with non-finite coefficients consumes budget without calling the evaluator.
    The original vector wins ties, and the best recorded score determines
    the return value even when SciPy stops before convergence.

    The callback receives an independent, unevaluated tree and treats its
    genotype as read-only. The returned tree's aggregated fitness stays invalid
    because the callback score belongs to the local evaluation context.
    """
    started = perf_counter()
    indices = [
        index
        for index, node in enumerate(individual)
        if isinstance(type(node), gp.MetaEphemeral)
    ]
    if not config.enabled or not indices:
        candidate = clone_individual(individual)
        del candidate.fitness.values
        return ConstantOptimizationResult(
            candidate=candidate,
            baseline_fitness=None,
            best_fitness=None,
            objective_probes=0,
            evaluator_calls=0,
            elapsed_seconds=perf_counter() - started,
            termination_reason="disabled" if not config.enabled else "no_ercs",
        )

    initial_values = tuple(individual[index].value for index in indices)
    if not all(map(math.isfinite, initial_values)):
        raise ValueError("the original individual must have finite ERC values")

    objective_probes = evaluator_calls = 0
    baseline_fitness: float | None = None
    best_fitness: float | None = None
    best_candidate: Individual | None = None

    def objective(values: Iterable[float]) -> float:
        nonlocal objective_probes, evaluator_calls
        nonlocal baseline_fitness, best_fitness, best_candidate

        if objective_probes >= config.max_evaluations:
            raise _EvaluationBudgetReached
        objective_probes += 1
        # Native Python floats give ERCs a literal representation DEAP can compile.
        coefficients = tuple(map(float, values))
        if not all(map(math.isfinite, coefficients)):
            return math.inf

        candidate = clone_individual(individual)
        del candidate.fitness.values
        for index, value in zip(indices, coefficients, strict=True):
            candidate[index].value = value
        evaluator_calls += 1
        score = float(evaluate(candidate))
        if not math.isfinite(score):
            raise ValueError("the evaluation callback must return finite fitness")

        # Nelder–Mead and Powell both evaluate the original vector first.
        if baseline_fitness is None:
            baseline_fitness = score
        if best_fitness is None or score > best_fitness:
            best_fitness = score
            best_candidate = candidate
        return -score

    termination_reason: TerminationReason
    solver_message = None
    try:
        result = minimize(
            objective,
            initial_values,
            method=config.method,
            options={"maxfev": config.max_evaluations},
        )
    except _EvaluationBudgetReached:
        termination_reason = "evaluation_budget"
    else:
        solver_message = str(result.message)
        if result.success:
            termination_reason = "converged"
        elif objective_probes >= config.max_evaluations:
            termination_reason = "evaluation_budget"
        else:
            termination_reason = "solver_stopped"

    if best_candidate is None:
        raise RuntimeError("SciPy returned before evaluating the original ERC vector")
    del best_candidate.fitness.values
    return ConstantOptimizationResult(
        candidate=best_candidate,
        baseline_fitness=baseline_fitness,
        best_fitness=best_fitness,
        objective_probes=objective_probes,
        evaluator_calls=evaluator_calls,
        elapsed_seconds=perf_counter() - started,
        termination_reason=termination_reason,
        solver_message=solver_message,
    )
