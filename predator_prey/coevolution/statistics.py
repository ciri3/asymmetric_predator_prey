"""Summarize evaluated coevolution generations and completed experiments."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean, pstdev

from ..gp.individual import Individual
from ..simulation.agents import AgentRole
from .config import CoevolutionConfig
from .constant_optimization import ERCOptimizationStats
from .evaluation import EpisodeEvaluation, EpisodeKey, genotype_version


@dataclass(frozen=True, slots=True)
class PopulationStatistics:
    """Fitness, tree complexity, and diversity across one evaluated population."""

    best_fitness: float
    mean_fitness: float
    fitness_stddev: float
    mean_nodes: float
    max_nodes: int
    mean_height: float
    max_height: int
    unique_genotypes: int
    genotypic_diversity: float


@dataclass(frozen=True, slots=True)
class GenerationStatistics:
    """Summarize the final competitive calendar and the work used to produce it."""

    generation: int
    predators: PopulationStatistics
    prey: PopulationStatistics
    capture_percentage: float
    mean_survival_steps: float
    episodes_with_captures: int
    mean_first_capture_step: float | None
    mean_last_capture_step: float | None
    competitive_episodes: int
    competitive_steps: int
    simulated_episodes: int
    simulated_steps: int
    elapsed_seconds: float
    erc: ERCOptimizationStats | None


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final evaluated populations, ordered generation history, and run time."""

    config: CoevolutionConfig
    final_populations: dict[AgentRole, list[Individual]]
    history: tuple[GenerationStatistics, ...]
    elapsed_seconds: float

    @property
    def best_individuals(self) -> dict[AgentRole, Individual]:
        """Return the best final individual per role, breaking ties by index."""
        return best_individuals(self.final_populations)

    @property
    def simulated_episodes(self) -> int:
        return sum(record.simulated_episodes for record in self.history)

    @property
    def simulated_steps(self) -> int:
        return sum(record.simulated_steps for record in self.history)


def best_individuals(
    populations: Mapping[AgentRole, Sequence[Individual]],
) -> dict[AgentRole, Individual]:
    """Select the highest-fitness individual per role, breaking ties by index."""
    return {
        role: max(population, key=lambda individual: individual.fitness.values[0])
        for role, population in populations.items()
    }


def _population_statistics(population: Sequence[Individual]) -> PopulationStatistics:
    fitness = [individual.fitness.values[0] for individual in population]
    nodes = [len(individual) for individual in population]
    heights = [individual.height for individual in population]
    unique_genotypes = len({genotype_version(individual) for individual in population})
    return PopulationStatistics(
        best_fitness=max(fitness),
        mean_fitness=fmean(fitness),
        fitness_stddev=pstdev(fitness),
        mean_nodes=fmean(nodes),
        max_nodes=max(nodes),
        mean_height=fmean(heights),
        max_height=max(heights),
        unique_genotypes=unique_genotypes,
        genotypic_diversity=unique_genotypes / len(population),
    )


def collect_generation_statistics(
    generation: int,
    populations: Mapping[AgentRole, Sequence[Individual]],
    episodes: Mapping[EpisodeKey, EpisodeEvaluation],
    *,
    ordinary_episodes: int,
    ordinary_steps: int,
    erc: ERCOptimizationStats,
    elapsed_seconds: float,
) -> GenerationStatistics:
    """Measure synchronized results, and count ordinary plus additional ERC work."""
    prey_count = captures = survival_steps = competitive_steps = 0
    first_captures = []
    last_captures = []
    for episode in episodes.values():
        prey_count += episode.prey_count
        captures += episode.captured_prey_count
        survival_steps += episode.total_survival_steps
        competitive_steps += episode.executed_steps
        if episode.first_capture_step is not None:
            first_captures.append(episode.first_capture_step)
        if episode.last_capture_step is not None:
            last_captures.append(episode.last_capture_step)

    if prey_count == 0:
        raise ValueError("statistics require competitive episodes with prey")

    return GenerationStatistics(
        generation=generation,
        predators=_population_statistics(populations[AgentRole.PREDATOR]),
        prey=_population_statistics(populations[AgentRole.PREY]),
        capture_percentage=100.0 * captures / prey_count,
        mean_survival_steps=survival_steps / prey_count,
        episodes_with_captures=len(first_captures),
        mean_first_capture_step=fmean(first_captures) if first_captures else None,
        mean_last_capture_step=fmean(last_captures) if last_captures else None,
        competitive_episodes=len(episodes),
        competitive_steps=competitive_steps,
        simulated_episodes=ordinary_episodes + erc.additional_episodes,
        simulated_steps=ordinary_steps + erc.additional_simulated_steps,
        elapsed_seconds=elapsed_seconds,
        erc=erc if erc.scheduled else None,
    )
