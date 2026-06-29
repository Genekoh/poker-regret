"""Exact best response and exploitability.

The paper evaluates a near-equilibrium strategy by its *exploitability*: its
performance against a worst-case opponent (Section 5).  A true Nash equilibrium
has zero exploitability, and an epsilon-Nash equilibrium has exploitability
epsilon, so plotting exploitability versus iterations reproduces the
convergence curves of Figure 1.

Computing a best response in an imperfect-information game is subtle: the
responder must commit to one action per *information set*, not per history, so
we cannot simply maximize at each node (that would be a clairvoyant upper
bound).  We use the standard exact algorithm:

  1. Gather, for each responder information set, every history in it together
     with the probability the *opponent and chance* reach that history.
  2. For each information set pick the single action maximizing the
     reach-weighted value over all its histories (memoized, computed bottom-up
     on demand).

NashConv = br_value(player0) + br_value(player1); exploitability is half of it.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .game import CHANCE, Game, State

Strategy = Dict[str, Dict[str, float]]


class _BestResponder:
    def __init__(self, game: Game, responder: int, opponent_strategy: Strategy):
        self.game = game
        self.responder = responder
        self.opp_strategy = opponent_strategy
        self._infoset_histories: Dict[str, List[Tuple[State, float]]] = {}
        self._br_action_cache: Dict[str, str] = {}

    def value(self) -> float:
        root = self.game.new_initial_state()
        self._gather(root, 1.0)
        return self._value(root)

    # --- pass 1: collect responder histories and their counterfactual reach
    def _gather(self, state: State, cf_reach: float) -> None:
        if state.is_terminal():
            return
        player = state.current_player()
        if player == CHANCE:
            for action, prob in state.chance_outcomes():
                self._gather(state.apply_action(action), cf_reach * prob)
            return
        if player == self.responder:
            key = state.information_set()
            self._infoset_histories.setdefault(key, []).append((state, cf_reach))
            for action in state.legal_actions():
                self._gather(state.apply_action(action), cf_reach)
        else:
            strat = self._opp_probs(state)
            for action in state.legal_actions():
                self._gather(state.apply_action(action), cf_reach * strat[action])

    # --- pass 2: evaluate, choosing best response actions per information set
    def _value(self, state: State) -> float:
        if state.is_terminal():
            r = state.returns()
            return r if self.responder == 0 else -r
        player = state.current_player()
        if player == CHANCE:
            return sum(
                prob * self._value(state.apply_action(action))
                for action, prob in state.chance_outcomes()
            )
        if player == self.responder:
            action = self._br_action(state.information_set())
            return self._value(state.apply_action(action))
        strat = self._opp_probs(state)
        return sum(
            strat[action] * self._value(state.apply_action(action))
            for action in state.legal_actions()
        )

    def _br_action(self, infoset: str) -> str:
        cached = self._br_action_cache.get(infoset)
        if cached is not None:
            return cached
        histories = self._infoset_histories[infoset]
        actions = histories[0][0].legal_actions()
        best_action, best_value = actions[0], -math.inf
        for action in actions:
            value = sum(
                cf_reach * self._value(state.apply_action(action))
                for state, cf_reach in histories
            )
            if value > best_value:
                best_value, best_action = value, action
        self._br_action_cache[infoset] = best_action
        return best_action

    def _opp_probs(self, state: State) -> Dict[str, float]:
        key = state.information_set()
        actions = state.legal_actions()
        probs = self.opp_strategy.get(key)
        if probs is None:  # unseen infoset: assume uniform
            return {a: 1.0 / len(actions) for a in actions}
        return probs


def best_response_value(game: Game, responder: int, opponent_strategy: Strategy) -> float:
    """Best-response value to ``responder`` against a fixed opponent strategy."""
    return _BestResponder(game, responder, opponent_strategy).value()


def exploitability(game: Game, strategy: Strategy) -> float:
    """Average per-player exploitability of a profile (0 at equilibrium)."""
    br0 = best_response_value(game, 0, strategy)
    br1 = best_response_value(game, 1, strategy)
    return (br0 + br1) / 2.0
