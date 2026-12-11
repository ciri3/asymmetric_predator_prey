"""Score APP-01 champions against fixed manual opponents."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from math import fsum
from pathlib import Path

from deap import gp

from .._workers import spawn_pool
from ..app01_reports import available_generations, load_champions
from ..coevolution.config import CoevolutionConfig
from ..coevolution.scenarios import Scenario
from ..fitness import individual_prey_fitness, predator_fitness
from ..gp.controller import compile_controller
from ..gp.individual import Individual
from ..gp.primitives import build_primitive_set
from ..simulation.agents import AgentRole
from ..simulation.config import ArenaConfig, SimulationConfig
from ..simulation.episode import run_episode
from ..simulation.simulator import Simulation
from .benchmarks import Benchmark, heuristic_controller, random_controller
from .settings import EvaluationSettings, scenario_bank

ExternalFitness = dict[str, dict[str, float]]
_BenchmarkTask = tuple[AgentRole, Benchmark, Individual]


@dataclass(frozen=True)
class _BenchmarkScorer:
    arena: ArenaConfig
    simulation: SimulationConfig
    n_predators: int
    primitive_sets: dict[AgentRole, gp.PrimitiveSet]
    scenarios: tuple[Scenario, ...]

    def __call__(self, task: _BenchmarkTask) -> float:
        role, benchmark, champion = task
        opponent_role = (
            AgentRole.PREY if role is AgentRole.PREDATOR else AgentRole.PREDATOR
        )
        policy = compile_controller(champion, self.primitive_sets[role])
        heuristic = (
            None
            if benchmark is Benchmark.RANDOM
            else heuristic_controller(
                benchmark,
                opponent_role,
                self.n_predators,
                obstacle_count=self.arena.obstacle_count,
            )
        )
        fitness = (
            predator_fitness
            if role is AgentRole.PREDATOR
            else partial(individual_prey_fitness, prey_id="prey-0")
        )
        scores = []
        for scenario in self.scenarios:
            simulation = Simulation(
                self.arena,
                self.simulation,
                scenario.initial_agents,
                obstacles=scenario.obstacles,
            )
            controllers = {
                agent.identifier: (
                    policy
                    if agent.role is role
                    else heuristic or random_controller(scenario.seed, agent)
                )
                for agent in scenario.initial_agents
            }
            result = run_episode(simulation, controllers)
            scores.append(fitness(result, self.simulation.timeout_steps))
        return fsum(scores) / len(scores)


@contextmanager
def external_evaluator(
    config: CoevolutionConfig, settings: EvaluationSettings
) -> Iterator[Callable[[Mapping[AgentRole, Individual]], ExternalFitness]]:
    """Reuse a fixed scenario bank and optional spawn pool across champions."""
    scenarios = scenario_bank(config, settings, "external_fitness")
    n_predators = config.initialization.predator_count
    scorer = _BenchmarkScorer(
        config.arena,
        config.simulation,
        n_predators,
        {
            role: build_primitive_set(
                role,
                n_predators,
                1,
                gp_config,
                obstacle_count=config.arena.obstacle_count,
            )
            for role, gp_config in (
                (AgentRole.PREDATOR, config.predator_gp),
                (AgentRole.PREY, config.prey_gp),
            )
        },
        scenarios,
    )
    with spawn_pool(config.workers) if config.workers > 1 else nullcontext() as pool:

        def evaluate(champions: Mapping[AgentRole, Individual]) -> ExternalFitness:
            tasks = [
                (role, benchmark, champions[role])
                for role in AgentRole
                for benchmark in Benchmark
            ]
            scores = map(scorer, tasks) if pool is None else pool.map(scorer, tasks)
            result: ExternalFitness = {role.value: {} for role in AgentRole}
            for (role, benchmark, _), score in zip(tasks, scores, strict=True):
                result[role.value][benchmark.value] = score
            for breakdown in result.values():
                breakdown["mean"] = fsum(breakdown.values()) / len(Benchmark)
            return result

        yield evaluate


def evaluate_saved_champions(
    output: Path, config: CoevolutionConfig, settings: EvaluationSettings
) -> dict[int, ExternalFitness]:
    """Evaluate every available pair of Hall of Fame champions."""
    generations = available_generations(output)
    if not generations:
        raise ValueError(f"No saved champions in {output}")
    scores = {}
    with external_evaluator(config, settings) as evaluate:
        for generation in generations:
            champions = load_champions(output, generation, config)
            scores[generation] = evaluate(
                {role: individual for role, (individual, _) in champions.items()}
            )
    return scores
