"""Native DEAP individuals with independently cloneable ephemeral constants."""

from __future__ import annotations

from copy import copy, deepcopy

from deap import base, creator, gp

if not hasattr(creator, "PredatorPreyFitnessMax"):
    creator.create("PredatorPreyFitnessMax", base.Fitness, weights=(1.0,))
_fitness_type = creator.PredatorPreyFitnessMax
if (
    not isinstance(_fitness_type, type)
    or not issubclass(_fitness_type, base.Fitness)
    or getattr(_fitness_type, "weights", None) != (1.0,)
):
    raise RuntimeError("DEAP creator name PredatorPreyFitnessMax is already in use")

if not hasattr(creator, "PredatorPreyIndividual"):
    creator.create("PredatorPreyIndividual", gp.PrimitiveTree, fitness=_fitness_type)
Individual = creator.PredatorPreyIndividual
if (
    not isinstance(Individual, type)
    or not issubclass(Individual, gp.PrimitiveTree)
    or type(getattr(Individual(()), "fitness", None)) is not _fitness_type
):
    raise RuntimeError("DEAP creator name PredatorPreyIndividual is already in use")


def clone_individual(individual: Individual) -> Individual:
    """Copy the tree, fitness, and every ERC occurrence without resampling."""
    clone = deepcopy(individual)
    # DEAP shares nodes when copying trees. GP treats primitives and fixed
    # terminals as read-only, while each ERC needs its own value slot.
    for index, node in enumerate(individual):
        if isinstance(type(node), gp.MetaEphemeral):
            clone[index] = copy(node)
    return clone
