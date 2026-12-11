"""Initialize and reproduce populations of evaluated GP trees."""

import math
import random
from collections.abc import Sequence
from copy import copy
from functools import partial

from deap import gp, tools

from .config import GPConfig, _offspring_count
from .individual import Individual, clone_individual


def initialize_population(
    size: int, pset: gp.PrimitiveSet, config: GPConfig
) -> list[Individual]:
    """Draw unevaluated trees using Half-and-Half and the global random stream."""
    _offspring_count(size, config)
    return [
        Individual(
            gp.genHalfAndHalf(
                pset, config.initial_min_height, config.initial_max_height
            )
        )
        for _ in range(size)
    ]


def _mutate_erc_gaussian(
    individual: Individual, indices: list[int], stddev: float
) -> tuple[Individual]:
    index = random.choice(indices)
    node = individual[index]
    value = random.gauss(node.value, stddev)
    if math.isfinite(value):
        replacement = copy(node)
        replacement.value = value
        individual[index] = replacement
    return (individual,)


def _mutate(
    individual: Individual, pset: gp.PrimitiveSet, config: GPConfig
) -> tuple[Individual]:
    erc_indices = [
        index
        for index, node in enumerate(individual)
        if isinstance(type(node), gp.MetaEphemeral)
    ]
    subtree = partial(
        gp.genHalfAndHalf,
        min_=config.subtree_min_height,
        max_=config.subtree_max_height,
    )
    # In the approved untyped set, a non-root primitive can always shrink
    # to one of its arguments, and every node can be inserted under a primitive.
    options = (
        (
            True,
            config.subtree_mutation_weight,
            partial(gp.mutUniform, expr=subtree, pset=pset),
        ),
        (
            len(individual) > 1,
            config.node_replacement_weight,
            partial(gp.mutNodeReplacement, pset=pset),
        ),
        (individual.height > 1, config.shrink_mutation_weight, gp.mutShrink),
        (True, config.insert_mutation_weight, partial(gp.mutInsert, pset=pset)),
        (
            bool(erc_indices),
            config.erc_uniform_weight,
            partial(gp.mutEphemeral, mode="one"),
        ),
        (
            bool(erc_indices),
            config.erc_gaussian_weight,
            partial(
                _mutate_erc_gaussian,
                indices=erc_indices,
                stddev=config.erc_gaussian_stddev,
            ),
        ),
    )
    applicable = [
        (weight, mutate)
        for eligible, weight, mutate in options
        if eligible and weight > 0
    ]
    if not applicable:
        return (individual,)

    weights, mutations = zip(*applicable)
    # Common scaling preserves the ratios even if the original sum would overflow.
    largest_weight = max(weights)
    mutate = random.choices(
        mutations, weights=[weight / largest_weight for weight in weights]
    )[0]
    return mutate(individual)


def reproduce_population(
    population: Sequence[Individual], pset: gp.PrimitiveSet, config: GPConfig
) -> list[Individual]:
    """Return elite copies and varied offspring with all fitness values invalidated.

    Parents must be valid trees from the supplied primitive set with finite
    evaluated fitness. The input population retains its trees and scores.
    """
    count = _offspring_count(len(population), config)

    def exceeds_limits(individual: Individual) -> bool:
        return (
            len(individual) > config.max_nodes or individual.height > config.max_height
        )

    for individual in population:
        if not individual or exceeds_limits(individual):
            raise ValueError(
                "population must contain nonempty trees within the structural limits"
            )
        if not individual.fitness.valid or not math.isfinite(
            individual.fitness.values[0]
        ):
            raise ValueError(
                "population must have finite evaluated fitness before reproduction"
            )

    # One decorator rejects either violation and can use any valid input as backup.
    limit = gp.staticLimit(key=exceeds_limits, max_value=0)
    crossover = limit(gp.cxOnePoint)
    mutate = limit(partial(_mutate, pset=pset, config=config))
    next_population = [
        clone_individual(elite)
        for elite in tools.selBest(population, config.elite_count)
    ]
    paired_count = count + count % 2
    parents = tools.selTournament(
        population, paired_count, tournsize=config.tournament_size
    )

    for index in range(0, paired_count, 2):
        left = clone_individual(parents[index])
        right = clone_individual(parents[index + 1])
        if random.random() < config.crossover_probability:
            left, right = crossover(left, right)
            # staticLimit can return one backup twice or share its ERCs with
            # the other child after exchanging subtrees.
            left = clone_individual(left)
            right = clone_individual(right)
        for child in (left, right):
            if random.random() < config.mutation_probability:
                (child,) = mutate(child)
            next_population.append(child)

    # Finish varying the final pair before discarding its extra child.
    del next_population[len(population) :]
    for individual in next_population:
        del individual.fitness.values
    return next_population
