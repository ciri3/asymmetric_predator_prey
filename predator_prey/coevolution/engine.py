"""Orchestrate a synchronous competitive coevolution experiment."""

from collections.abc import Callable
from time import perf_counter

from ..gp.individual import Individual, clone_individual
from ..simulation.agents import AgentRole
from .config import CoevolutionConfig, initialize_random_streams
from .constant_optimization import optimize_generation_constants
from .evaluation import (
    CompetitiveEvaluator,
    FitnessFunction,
    aggregate_fitness,
    assign_fitness,
)
from .matchmaking import schedule_matchups
from .population import initialize_populations, reproduce_populations
from .scenarios import generate_scenarios
from .statistics import (
    GenerationStatistics,
    RunResult,
    best_individuals,
    collect_generation_statistics,
)


class CoevolutionEngine:
    """Run both GP populations with the same generation's evaluation context."""

    def __init__(
        self,
        config: CoevolutionConfig,
        *,
        predator_fitness: FitnessFunction,
        prey_fitness: FitnessFunction,
    ) -> None:
        if not isinstance(config, CoevolutionConfig):
            raise TypeError("config must be a CoevolutionConfig")
        if not callable(predator_fitness) or not callable(prey_fitness):
            raise TypeError("predator_fitness and prey_fitness must be callable")
        self._config = config
        self._predator_fitness = predator_fitness
        self._prey_fitness = prey_fitness

    def run(
        self,
        *,
        on_generation: Callable[
            [GenerationStatistics, dict[AgentRole, Individual]], None
        ]
        | None = None,
    ) -> RunResult:
        """Start a seeded run and optionally report each generation before reproduction.

        The callback receives synchronized statistics and independent champion copies.
        """
        started = perf_counter()
        config = self._config
        streams = initialize_random_streams(config.master_seed)
        populations, primitive_sets = initialize_populations(config)
        predator_size = config.predator_population_size
        prey_size = config.prey_population_size
        history = []

        with CompetitiveEvaluator(
            config,
            primitive_sets,
            predator_fitness=self._predator_fitness,
            prey_fitness=self._prey_fitness,
        ) as evaluator:
            for generation in range(config.generations):
                generation_started = perf_counter()
                calendar = schedule_matchups(
                    predator_size, prey_size, config.matchmaking, streams.matchmaking
                )
                scenarios = generate_scenarios(config, streams.scenarios)
                episodes = evaluator.evaluate(
                    generation, populations, calendar, scenarios
                )
                ordinary_episodes = len(episodes)
                ordinary_steps = sum(
                    episode.executed_steps for episode in episodes.values()
                )
                aggregated = aggregate_fitness(episodes, predator_size, prey_size)
                assign_fitness(populations, aggregated)

                optimization = optimize_generation_constants(
                    generation,
                    populations,
                    calendar,
                    scenarios,
                    episodes,
                    config.constant_optimization_schedule,
                    streams.constant_optimization,
                    evaluator,
                )
                populations, episodes = optimization.populations, optimization.episodes
                if optimization.stats.accepted_changes:
                    aggregated = aggregate_fitness(episodes, predator_size, prey_size)
                    assign_fitness(populations, aggregated)

                statistics = collect_generation_statistics(
                    generation,
                    populations,
                    episodes,
                    ordinary_episodes=ordinary_episodes,
                    ordinary_steps=ordinary_steps,
                    erc=optimization.stats,
                    elapsed_seconds=perf_counter() - generation_started,
                )
                history.append(statistics)
                del episodes, optimization
                if on_generation is not None:
                    on_generation(
                        statistics,
                        {
                            role: clone_individual(individual)
                            for role, individual in best_individuals(
                                populations
                            ).items()
                        },
                    )

                if generation + 1 == config.generations:
                    break
                populations = reproduce_populations(config, populations, primitive_sets)

        return RunResult(config, populations, tuple(history), perf_counter() - started)
