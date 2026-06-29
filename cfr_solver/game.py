"""Abstract extensive-form game interface used by the CFR solver.

This mirrors the formal model in Zinkevich et al., "Regret Minimization in
Games with Incomplete Information" (Section 2, Definition 1):

  * histories of actions, terminal histories with utilities,
  * a player function P(h) that may return the chance player ``c``,
  * a chance distribution f_c, and
  * information sets: histories the acting player cannot distinguish, and so
    must assign the same action distribution to (Section 2.1).

A concrete game (Kuhn poker, Leduc hold'em) implements ``State`` and exposes a
``new_initial_state()``.  The solver in :mod:`cfr_solver.cfr` is written purely
against this interface, so it never needs to know the rules of poker.

We restrict to two-player zero-sum games with perfect recall, exactly the
setting the paper proves convergence for.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

# Player indices.  Chance is a distinct "player" per Definition 1.
CHANCE = -1
PLAYER0 = 0
PLAYER1 = 1


class State(ABC):
    """A node ``h`` in the game tree (a history of actions)."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """True if ``h`` is a terminal history ``z`` in ``Z``."""

    @abstractmethod
    def current_player(self) -> int:
        """``P(h)``: PLAYER0, PLAYER1, or CHANCE.  Undefined if terminal."""

    @abstractmethod
    def legal_actions(self) -> List[str]:
        """``A(h)``: the actions available after this non-terminal history."""

    @abstractmethod
    def chance_outcomes(self) -> List[Tuple[str, float]]:
        """``f_c(.|h)``: (action, probability) pairs.  Only at chance nodes."""

    @abstractmethod
    def apply_action(self, action: str) -> "State":
        """Return the successor history ``(h, a)``.  Does not mutate ``self``."""

    @abstractmethod
    def information_set(self) -> str:
        """A string key identifying the acting player's information set ``I``.

        Two histories share a key iff the acting player cannot tell them apart.
        With perfect recall the key encodes everything that player has observed:
        their own cards plus the public betting/board so far.
        """

    @abstractmethod
    def returns(self) -> float:
        """Utility ``u_0(z)`` to PLAYER0 at a terminal history.

        The game is zero-sum, so ``u_1(z) = -u_0(z)``.  Only valid when
        :meth:`is_terminal` is True.
        """


class Game(ABC):
    """A factory for the root history of the game tree."""

    name: str = "game"

    @abstractmethod
    def new_initial_state(self) -> State:
        """The empty history (the root, typically a chance node that deals)."""
