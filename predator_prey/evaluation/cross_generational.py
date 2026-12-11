"""Evaluate historical predator and prey champions against each other."""

from dataclasses import dataclass
from functools import partial
from math import fsum
from pathlib import Path

from ..app01_reports import available_generations, load_champions
from ..coevolution.config import CoevolutionConfig
from ..coevolution.evaluation import CompetitiveEvaluator
from ..coevolution.matchmaking import Matchup
from ..fitness import individual_prey_fitness, predator_fitness
from ..simulation.config import _validate_positive_integer
from .settings import EvaluationSettings, scenario_bank


@dataclass(frozen=True)
class CrossGenerationalFitness:
    predator_generations: tuple[int, ...]
    prey_generations: tuple[int, ...]
    predator_fitness: tuple[tuple[float, ...], ...]


def cross_evaluate(
    output: Path,
    config: CoevolutionConfig,
    settings: EvaluationSettings,
    *,
    stride: int,
) -> CrossGenerationalFitness:
    """Evaluate F01 on shared scenarios for each historical predator–prey pair."""
    _validate_positive_integer("stride", stride)
    available = available_generations(output)
    if not available:
        raise ValueError(f"No saved champions in {output}")
    generations = available[::stride]
    if generations[-1] != available[-1]:
        generations.append(available[-1])

    scenarios = scenario_bank(config, settings, "cross_generational")
    first = load_champions(output, generations[0], config)
    primitive_sets = {role: pset for role, (_, pset) in first.items()}
    populations = {role: [individual] for role, (individual, _) in first.items()}
    for generation in generations[1:]:
        for role, (individual, _) in load_champions(output, generation, config).items():
            populations[role].append(individual)

    rows = []
    with CompetitiveEvaluator(
        config,
        primitive_sets,
        predator_fitness=predator_fitness,
        prey_fitness=partial(individual_prey_fitness, prey_id="prey-0"),
    ) as evaluator:
        for predator_index in range(len(generations)):
            matchups = tuple(
                Matchup(predator_index, prey_index)
                for prey_index in range(len(generations))
            )
            # One context and generation key keep compiled controllers cached.
            # Row batches bound the number of episode records held at once.
            episodes = evaluator.evaluate(0, populations, matchups, scenarios)
            scores: list[list[float]] = [[] for _ in generations]
            for episode in episodes.values():
                scores[episode.prey_index].append(episode.predator_fitness)
            rows.append(tuple(fsum(cell) / len(cell) for cell in scores))
    return CrossGenerationalFitness(tuple(generations), tuple(generations), tuple(rows))
