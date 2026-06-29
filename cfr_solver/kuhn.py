"""Kuhn poker: the canonical tiny imperfect-information poker game.

Rules (2 players, 3-card deck {J, Q, K}, each antes 1):
  * Each player is dealt one private card; the third is unused.
  * Player 0 acts first and may *check* or *bet* (1 chip).
      - After a check, player 1 may check (showdown for the 2-chip pot) or
        bet.  If player 1 bets, player 0 may fold (player 1 wins the pot) or
        call (showdown for a 4-chip pot).
      - After a bet, player 1 may fold (player 0 wins) or call (showdown).
  * At a showdown the higher card wins the pot.

Kuhn poker has a known analytic Nash equilibrium and a game value of -1/18 to
player 0, which makes it the standard correctness check for a CFR
implementation.  Utilities here are net chips won by player 0.
"""

from __future__ import annotations

import itertools
from typing import List, Tuple

from .game import CHANCE, Game, State

_RANKS = {"J": 0, "Q": 1, "K": 2}
_PASS = "p"  # check / fold
_BET = "b"  # bet / call


class KuhnState(State):
    def __init__(self, cards: Tuple[int, ...], history: str):
        # ``cards`` holds the two dealt private cards once chance has acted.
        self._cards = cards
        self._history = history

    # --- chance ----------------------------------------------------------
    def _dealt(self) -> bool:
        return len(self._cards) == 2

    def is_terminal(self) -> bool:
        h = self._history
        return h in ("pp", "bb", "bp", "pbp", "pbb")

    def current_player(self) -> int:
        if not self._dealt():
            return CHANCE
        # Player to act alternates with history length.
        return len(self._history) % 2

    def legal_actions(self) -> List[str]:
        return [_PASS, _BET]

    def chance_outcomes(self) -> List[Tuple[str, float]]:
        # Deal an ordered pair of distinct cards; each of the 6 permutations
        # is equally likely.
        perms = list(itertools.permutations(range(3), 2))
        p = 1.0 / len(perms)
        return [(f"{a}{b}", p) for a, b in perms]

    def apply_action(self, action: str) -> "KuhnState":
        if not self._dealt():
            a, b = int(action[0]), int(action[1])
            return KuhnState((a, b), "")
        return KuhnState(self._cards, self._history + action)

    def information_set(self) -> str:
        # The acting player sees only their own card plus the public history.
        player = self.current_player()
        card = self._cards[player]
        rank = next(r for r, v in _RANKS.items() if v == card)
        return f"{rank}:{self._history}"

    def returns(self) -> float:
        h = self._history
        c0, c1 = self._cards
        player0_wins = 1 if c0 > c1 else -1
        if h == "pp":  # both check: showdown for pot of 2 (each anted 1)
            return player0_wins
        if h == "bp":  # p0 bet, p1 folded
            return 1
        if h == "pbp":  # p0 checked, p1 bet, p0 folded
            return -1
        if h in ("bb", "pbb"):  # bet & call: showdown for 4-chip pot
            return 2 * player0_wins
        raise ValueError(f"returns() on non-terminal history {h!r}")


class KuhnPoker(Game):
    name = "kuhn"

    def new_initial_state(self) -> KuhnState:
        return KuhnState((), "")
