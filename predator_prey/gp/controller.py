"""Compile a GP tree into a controller that moves in its output direction."""

import math

from deap import gp

from ..simulation.agents import Action
from ..simulation.controllers import Controller
from .individual import Individual


def compile_controller(individual: Individual, pset: gp.PrimitiveSet) -> Controller:
    """Compile one genotype version for reuse with compatible observations."""
    evaluate_angle = gp.compile(individual, pset)

    def controller(observation: tuple[float, ...]) -> Action:
        try:
            angle = evaluate_angle(*observation)
            if math.isfinite(angle):
                return (math.cos(angle), math.sin(angle))
        except (ArithmeticError, ValueError):
            # Float arithmetic can overflow or pass an invalid value to math.
            pass
        return (0.0, 0.0)

    return controller
