"""Evaluate scheduled GP matchups and aggregate internal fitness."""

import hashlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from deap import gp

from .._workers import spawn_pool
from ..gp.config import _validate_nonnegative_integer
from ..gp.controller import compile_controller
from ..gp.individual import Individual
from ..simulation.agents import AgentRole
from ..simulation.config import (
    ArenaConfig,
    SimulationConfig,
    _validate_positive_integer,
)
from ..simulation.controllers import Controller
from ..simulation.episode import run_episode
from ..simulation.simulator import Simulation, SimulationResult, TerminationReason
from .config import CoevolutionConfig
from .matchmaking import Matchup
from .scenarios import Scenario

FitnessFunction = Callable[[SimulationResult, int], float]
EpisodeKey = tuple[int, int, str, int, str, int]
AggregatedFitness = dict[AgentRole, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    """Store both scores and scalar observations from a completed episode."""

    generation: int
    predator_index: int
    predator_version: str
    prey_index: int
    prey_version: str
    scenario_id: int
    predator_fitness: float
    prey_fitness: float
    executed_steps: int
    termination_reason: TerminationReason
    prey_count: int
    captured_prey_count: int
    total_survival_steps: int
    first_capture_step: int | None
    last_capture_step: int | None

    @property
    def key(self) -> EpisodeKey:
        """Identify the episode by generation, versioned opponents, and scenario."""
        return (
            self.generation,
            self.predator_index,
            self.predator_version,
            self.prey_index,
            self.prey_version,
            self.scenario_id,
        )


@dataclass(frozen=True, slots=True)
class _EvaluationSetup:
    arena: ArenaConfig
    simulation: SimulationConfig
    primitive_sets: dict[AgentRole, gp.PrimitiveSet]
    predator_fitness: FitnessFunction
    prey_fitness: FitnessFunction


@dataclass(frozen=True, slots=True)
class _Genotype:
    individual: Individual
    version: str


@dataclass(frozen=True, slots=True)
class _MatchupTask:
    generation: int
    matchup: Matchup
    predator: _Genotype
    prey: _Genotype
    scenarios: tuple[Scenario, ...]
    predator_transient: bool
    prey_transient: bool


_MatchupEvaluator = Callable[[_MatchupTask], tuple[EpisodeEvaluation, ...]]


def genotype_version(individual: Individual) -> str:
    """Fingerprint the genotype independently of its assigned fitness."""
    # The expression contains the ERC values. Their positions distinguish ERCs
    # from fixed terminals that have the same value at evaluation time.
    erc_positions = tuple(
        index
        for index, node in enumerate(individual)
        if isinstance(type(node), gp.MetaEphemeral)
    )
    return hashlib.sha256(
        repr((str(individual), erc_positions)).encode("utf-8")
    ).hexdigest()


def _matchup_tasks(
    generation: int,
    populations: Mapping[AgentRole, Sequence[Individual]],
    matchups: Sequence[Matchup],
    scenarios: Sequence[Scenario],
    transient_controllers: frozenset[tuple[AgentRole, int]],
) -> Iterator[_MatchupTask]:
    _validate_nonnegative_integer("generation", generation)
    common_scenarios = tuple(scenarios)
    if not common_scenarios or len(
        {scenario.identifier for scenario in common_scenarios}
    ) != len(common_scenarios):
        raise ValueError("scenarios must be nonempty and have unique identifiers")
    calendar = tuple(matchups)
    if not calendar or len(set(calendar)) != len(calendar):
        raise ValueError("matchups must be nonempty and contain unique pairs")

    predators = populations[AgentRole.PREDATOR]
    prey = populations[AgentRole.PREY]
    for matchup in calendar:
        if not (
            0 <= matchup.predator_index < len(predators)
            and 0 <= matchup.prey_index < len(prey)
        ):
            raise ValueError(
                f"matchup indices are outside their populations: {matchup}"
            )

    predator_genotypes = {
        index: _Genotype(predators[index], genotype_version(predators[index]))
        for index in dict.fromkeys(matchup.predator_index for matchup in calendar)
    }
    prey_genotypes = {
        index: _Genotype(prey[index], genotype_version(prey[index]))
        for index in dict.fromkeys(matchup.prey_index for matchup in calendar)
    }
    for matchup in calendar:
        yield _MatchupTask(
            generation,
            matchup,
            predator_genotypes[matchup.predator_index],
            prey_genotypes[matchup.prey_index],
            common_scenarios,
            (AgentRole.PREDATOR, matchup.predator_index) in transient_controllers,
            (AgentRole.PREY, matchup.prey_index) in transient_controllers,
        )


def _evaluate_episode(
    setup: _EvaluationSetup,
    task: _MatchupTask,
    scenario: Scenario,
    policies: Mapping[AgentRole, Controller],
) -> EpisodeEvaluation:
    simulation = Simulation(
        setup.arena,
        setup.simulation,
        scenario.initial_agents,
        obstacles=scenario.obstacles,
    )
    controllers = {
        agent.identifier: policies[agent.role] for agent in scenario.initial_agents
    }
    result = run_episode(simulation, controllers)
    timeout = setup.simulation.timeout_steps
    predator_score = setup.predator_fitness(result, timeout)
    prey_score = setup.prey_fitness(result, timeout)
    if not (math.isfinite(predator_score) and math.isfinite(prey_score)):
        raise ValueError(
            f"episode fitness must be finite for {task.matchup}, scenario {scenario.identifier}"
        )
    captures = result.capture_events
    return EpisodeEvaluation(
        generation=task.generation,
        predator_index=task.matchup.predator_index,
        predator_version=task.predator.version,
        prey_index=task.matchup.prey_index,
        prey_version=task.prey.version,
        scenario_id=scenario.identifier,
        predator_fitness=predator_score,
        prey_fitness=prey_score,
        executed_steps=result.executed_steps,
        termination_reason=result.termination_reason,
        prey_count=len(result.survival_steps),
        captured_prey_count=len(captures),
        total_survival_steps=sum(result.survival_steps.values()),
        first_capture_step=captures[0].capture_step if captures else None,
        last_capture_step=captures[-1].capture_step if captures else None,
    )


def _make_matchup_evaluator(setup: _EvaluationSetup) -> _MatchupEvaluator:
    generation = None
    compiled_versions: dict[tuple[AgentRole, str], Controller] = {}
    transient_versions: dict[AgentRole, tuple[str, Controller]] = {}

    def controller(role: AgentRole, genotype: _Genotype, transient: bool) -> Controller:
        version_key = (role, genotype.version)
        if transient:
            if version_key in compiled_versions:
                return compiled_versions[version_key]
            cached = transient_versions.get(role)
            if cached is None or cached[0] != genotype.version:
                cached = (
                    genotype.version,
                    compile_controller(genotype.individual, setup.primitive_sets[role]),
                )
                transient_versions[role] = cached
            return cached[1]

        if version_key not in compiled_versions:
            compiled_versions[version_key] = compile_controller(
                genotype.individual, setup.primitive_sets[role]
            )
        return compiled_versions[version_key]

    def evaluate(task: _MatchupTask) -> tuple[EpisodeEvaluation, ...]:
        nonlocal generation
        if task.generation != generation:
            compiled_versions.clear()
            transient_versions.clear()
            generation = task.generation
        policies = {
            AgentRole.PREDATOR: controller(
                AgentRole.PREDATOR, task.predator, task.predator_transient
            ),
            AgentRole.PREY: controller(AgentRole.PREY, task.prey, task.prey_transient),
        }
        return tuple(
            _evaluate_episode(setup, task, scenario, policies)
            for scenario in task.scenarios
        )

    return evaluate


_worker_evaluate: _MatchupEvaluator | None = None


def _initialize_worker(setup: _EvaluationSetup) -> None:
    global _worker_evaluate
    _worker_evaluate = _make_matchup_evaluator(setup)


def _evaluate_in_worker(task: _MatchupTask) -> tuple[EpisodeEvaluation, ...]:
    if _worker_evaluate is None:
        raise RuntimeError("the evaluation worker has not been initialized")
    return _worker_evaluate(task)


class CompetitiveEvaluator:
    """Reuse process-local caches and an optional spawn pool across generations."""

    def __init__(
        self,
        config: CoevolutionConfig,
        primitive_sets: Mapping[AgentRole, gp.PrimitiveSet],
        *,
        predator_fitness: FitnessFunction,
        prey_fitness: FitnessFunction,
    ) -> None:
        self._workers = config.workers
        self._setup = _EvaluationSetup(
            config.arena,
            config.simulation,
            {role: primitive_sets[role] for role in AgentRole},
            predator_fitness,
            prey_fitness,
        )
        self._local_evaluate: _MatchupEvaluator | None = None
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Self:
        if self._local_evaluate is not None or self._pool is not None:
            raise RuntimeError("the evaluator is already open")
        if self._workers == 1:
            self._local_evaluate = _make_matchup_evaluator(self._setup)
        else:
            self._pool = spawn_pool(
                self._workers,
                initializer=_initialize_worker,
                initargs=(self._setup,),
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Discard the local cache or wait for the worker pool to shut down."""
        pool = self._pool
        self._pool = None
        self._local_evaluate = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def evaluate(
        self,
        generation: int,
        populations: Mapping[AgentRole, Sequence[Individual]],
        matchups: Sequence[Matchup],
        scenarios: Sequence[Scenario],
        *,
        transient_controllers: frozenset[tuple[AgentRole, int]] = frozenset(),
    ) -> dict[EpisodeKey, EpisodeEvaluation]:
        """Evaluate fixed inputs in calendar order with optional temporary controllers."""
        pool = self._pool
        local_evaluate = self._local_evaluate
        if pool is None and local_evaluate is None:
            raise RuntimeError(
                "open the evaluator with a context manager before evaluating"
            )

        tasks = _matchup_tasks(
            generation, populations, matchups, scenarios, transient_controllers
        )
        try:
            if local_evaluate is not None:
                batches = map(local_evaluate, tasks)
            else:
                assert pool is not None
                batches = pool.map(_evaluate_in_worker, tasks, chunksize=1)
            return {episode.key: episode for batch in batches for episode in batch}
        except BaseException:
            self.close()
            raise


def aggregate_fitness(
    evaluations: Mapping[EpisodeKey, EpisodeEvaluation],
    predator_population_size: int,
    prey_population_size: int,
) -> AggregatedFitness:
    """Average each individual's episodes without changing the populations."""
    _validate_positive_integer("predator_population_size", predator_population_size)
    _validate_positive_integer("prey_population_size", prey_population_size)
    scores: dict[AgentRole, list[list[float]]] = {
        AgentRole.PREDATOR: [[] for _ in range(predator_population_size)],
        AgentRole.PREY: [[] for _ in range(prey_population_size)],
    }
    generation = None
    versions: dict[tuple[AgentRole, int], str] = {}
    for key, episode in evaluations.items():
        if key != episode.key:
            raise ValueError("episode evaluation key does not match its identifiers")
        if generation is None:
            generation = episode.generation
        elif episode.generation != generation:
            raise ValueError(
                "fitness aggregation requires episodes from one generation"
            )
        for role, index, version, fitness in (
            (
                AgentRole.PREDATOR,
                episode.predator_index,
                episode.predator_version,
                episode.predator_fitness,
            ),
            (
                AgentRole.PREY,
                episode.prey_index,
                episode.prey_version,
                episode.prey_fitness,
            ),
        ):
            if not 0 <= index < len(scores[role]):
                raise ValueError(
                    f"{role.value} index {index} is outside the population"
                )
            if versions.setdefault((role, index), version) != version:
                raise ValueError(
                    f"cannot aggregate different genotype versions of {role.value} {index}"
                )
            if not math.isfinite(fitness):
                raise ValueError(
                    f"cannot aggregate non-finite fitness for {role.value} {index}"
                )
            scores[role][index].append(fitness)

    aggregated = {}
    for role, population_scores in scores.items():
        if any(not individual_scores for individual_scores in population_scores):
            raise ValueError(
                f"every {role.value} must have at least one evaluated episode"
            )
        aggregated[role] = tuple(
            math.fsum(values) / len(values) for values in population_scores
        )
    return aggregated


def assign_fitness(
    populations: Mapping[AgentRole, Sequence[Individual]],
    aggregated: Mapping[AgentRole, Sequence[float]],
) -> None:
    """Assign complete finite scores to the original DEAP populations in the caller."""
    for role in AgentRole:
        if len(aggregated[role]) != len(populations[role]) or any(
            not math.isfinite(score) for score in aggregated[role]
        ):
            raise ValueError(f"expected one finite fitness for every {role.value}")
    for role in AgentRole:
        for individual, score in zip(populations[role], aggregated[role], strict=True):
            individual.fitness.values = (score,)
