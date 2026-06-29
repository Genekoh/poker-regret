"""A faithful Counterfactual Regret Minimization poker solver.

Based on Zinkevich, Johanson, Bowling & Piccione, "Regret Minimization in
Games with Incomplete Information" (NeurIPS 2007).
"""

from .best_response import best_response_value, exploitability
from .cfr import CFRSolver
from .game import Game, State
from .kuhn import KuhnPoker
from .leduc import LeducPoker

GAMES = {
    "kuhn": KuhnPoker,
    "leduc": LeducPoker,
}

__all__ = [
    "CFRSolver",
    "Game",
    "State",
    "KuhnPoker",
    "LeducPoker",
    "GAMES",
    "best_response_value",
    "exploitability",
]
