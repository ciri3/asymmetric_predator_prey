"""Numerical primitives and terminals for existing observation vectors."""

import math
import operator
import random
from functools import partial

from deap import gp

from ..simulation.agents import AgentRole
from ..simulation.observation import observation_size
from .config import GPConfig


def protected_div(a: float, b: float) -> float:
    """Divide when the denominator's magnitude exceeds the protection threshold."""
    return a / b if abs(b) > 1e-6 else 1.0


def protected_sqrt(x: float) -> float:
    """Return the square root of the input's absolute value."""
    return math.sqrt(abs(x))


def square(x: float) -> float:
    return x * x


def if_positive(condition: float, when_positive: float, otherwise: float) -> float:
    """Select a value from eagerly evaluated arguments."""
    return when_positive if condition > 0.0 else otherwise


def _sample_erc(lower: float, upper: float) -> float:
    if math.isfinite(upper - lower):
        return random.uniform(lower, upper)
    # Halving the endpoints keeps uniform sampling finite across a wide span.
    return 2.0 * random.uniform(lower / 2.0, upper / 2.0)


def build_primitive_set(
    role: AgentRole,
    n_predators: int,
    n_prey: int,
    config: GPConfig,
    *,
    obstacle_count: int = 0,
) -> gp.PrimitiveSet:
    """Build an untyped primitive set in the encoder's positional feature order."""
    input_count = observation_size(
        role, n_predators, n_prey, obstacle_count=obstacle_count
    )
    predator_slots = n_predators - (role is AgentRole.PREDATOR)
    prey_slots = n_prey - (role is AgentRole.PREY)
    names = [
        f"predator_{rank}_{feature}"
        for rank in range(1, predator_slots + 1)
        for feature in ("dx", "dy", "distance")
    ]
    names.extend(
        f"prey_{rank}_{feature}"
        for rank in range(1, prey_slots + 1)
        for feature in ("dx", "dy", "distance", "presence")
    )
    names.extend(("wall_left", "wall_right", "wall_bottom", "wall_top"))
    names.extend(
        f"obstacle_{rank}_{feature}"
        for rank in range(1, obstacle_count + 1)
        for feature in ("dx", "dy", "distance")
    )

    pset = gp.PrimitiveSet("MAIN", input_count)
    pset.renameArguments(**dict(zip(pset.arguments, names, strict=True)))
    for primitive, arity in (
        (operator.add, 2),
        (operator.sub, 2),
        (operator.mul, 2),
        (protected_div, 2),
        (operator.neg, 1),
        (abs, 1),
        (min, 2),
        (max, 2),
        (math.sin, 1),
        (math.cos, 1),
        (math.atan2, 2),
        (protected_sqrt, 1),
        (square, 1),
        (math.hypot, 2),
        (if_positive, 3),
    ):
        pset.addPrimitive(primitive, arity)

    for value in (0.0, 1.0, math.pi):
        pset.addTerminal(value)
    pset.addEphemeralConstant(
        "erc", partial(_sample_erc, float(config.erc_lower), float(config.erc_upper))
    )
    return pset
