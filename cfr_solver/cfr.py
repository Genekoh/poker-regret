"""Counterfactual Regret Minimization (CFR).

Direct implementation of Zinkevich, Johanson, Bowling & Piccione,
"Regret Minimization in Games with Incomplete Information" (NeurIPS 2007).

The algorithm (Section 3):

  * For every information set ``I`` and action ``a`` we accumulate
    *counterfactual regret* (Eq. 6):

        R^T_i(I,a) = (1/T) sum_t pi^{sigma_t}_{-i}(I) (u_i(sigma_t|I->a, I)
                                                       - u_i(sigma_t, I))

    i.e. the gain, weighted by the probability the *opponent and chance* would
    reach ``I`` (the "counterfactual" reach), from always having played ``a``.

  * The next strategy is obtained by **regret matching** (Eq. 7 / Eq. 19):
    play each action in proportion to its positive cumulative regret; if no
    action has positive regret, play uniformly.

  * The returned solution is the **average strategy** over all iterations
    (Eq. 4), which is what converges to a Nash equilibrium (Theorem 2), not the
    final-iteration strategy.

Two traversal modes are provided:

  * ``vanilla`` -- walk the whole tree each iteration, enumerating chance.
    This is the non-sampling algorithm of Section 3 / Appendix A.5.1.  Exact
    and fast to converge for the small games here.
  * ``chance_sampling`` -- sample one chance outcome (deal) per iteration, the
    variant the paper actually used at scale (Section 4 / Appendix A.5.2,
    "WalkTrees").  Cheaper per iteration, noisier per iteration.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

from .game import CHANCE, Game, State


@dataclass
class _Node:
    """Per-information-set accumulators (the "player node" of Appendix A.4)."""

    actions: List[str]
    regret_sum: List[float] = field(default_factory=list)
    strategy_sum: List[float] = field(default_factory=list)

    def __post_init__(self):
        n = len(self.actions)
        if not self.regret_sum:
            self.regret_sum = [0.0] * n
        if not self.strategy_sum:
            self.strategy_sum = [0.0] * n

    def current_strategy(self) -> List[float]:
        """Regret matching, Eq. 7: proportional to positive regret."""
        pos = [r if r > 0 else 0.0 for r in self.regret_sum]
        total = sum(pos)
        if total > 0:
            return [r / total for r in pos]
        n = len(self.actions)
        return [1.0 / n] * n

    def average_strategy(self) -> List[float]:
        """The average strategy of Eq. 4 (reach-weighted strategy sum)."""
        total = sum(self.strategy_sum)
        if total > 0:
            return [s / total for s in self.strategy_sum]
        n = len(self.actions)
        return [1.0 / n] * n


class CFRSolver:
    def __init__(self, game: Game, sampling: str = "vanilla", seed: int = 0):
        if sampling not in ("vanilla", "chance_sampling"):
            raise ValueError(f"unknown sampling mode {sampling!r}")
        self.game = game
        self.sampling = sampling
        self.nodes: Dict[str, _Node] = {}
        self.iterations = 0
        self._rng = random.Random(seed)

    # --- public API ------------------------------------------------------
    def train(self, iterations: int) -> float:
        """Run ``iterations`` CFR updates; return the running average game value
        (to player 0) accumulated over them."""
        util = 0.0
        for _ in range(iterations):
            root = self.game.new_initial_state()
            if self.sampling == "chance_sampling":
                util += self._cfr_sampling(root, [1.0, 1.0])
            else:
                util += self._cfr(root, [1.0, 1.0], 1.0)
            self.iterations += 1
        return util / iterations

    def average_strategy(self) -> Dict[str, Dict[str, float]]:
        """The near-equilibrium profile: infoset -> {action: probability}."""
        out: Dict[str, Dict[str, float]] = {}
        for key, node in sorted(self.nodes.items()):
            avg = node.average_strategy()
            out[key] = dict(zip(node.actions, avg))
        return out

    def _get_node(self, state: State) -> _Node:
        key = state.information_set()
        node = self.nodes.get(key)
        if node is None:
            node = _Node(actions=state.legal_actions())
            self.nodes[key] = node
        return node

    # --- vanilla CFR (Section 3) -----------------------------------------
    def _cfr(self, state: State, reach: List[float], chance_reach: float) -> float:
        """Return expected utility to player 0.

        ``reach[p]`` is player ``p``'s contribution to reaching ``state``
        (pi^sigma_p); ``chance_reach`` is chance's contribution.  The
        counterfactual reach pi_{-i} used to weight regret is the product of
        the *other* player's reach and ``chance_reach``.
        """
        if state.is_terminal():
            return state.returns()

        if state.current_player() == CHANCE:
            value = 0.0
            for action, prob in state.chance_outcomes():
                value += prob * self._cfr(
                    state.apply_action(action), reach, chance_reach * prob
                )
            return value

        player = state.current_player()
        node = self._get_node(state)
        strategy = node.current_strategy()
        actions = node.actions

        # Utility (to player 0) of each action and of the node overall.
        action_util = [0.0] * len(actions)
        node_util = 0.0
        for i, action in enumerate(actions):
            new_reach = list(reach)
            new_reach[player] *= strategy[i]
            action_util[i] = self._cfr(
                state.apply_action(action), new_reach, chance_reach
            )
            node_util += strategy[i] * action_util[i]

        # Counterfactual reach of the opponent (and chance) -- Eq. 6 weight.
        cf_reach = reach[1 - player] * chance_reach
        # Convert "utility to player 0" into "utility to the acting player".
        sign = 1.0 if player == 0 else -1.0
        for i in range(len(actions)):
            regret = sign * (action_util[i] - node_util)
            node.regret_sum[i] += cf_reach * regret
            # Average strategy weighted by this player's own reach (Eq. 4).
            node.strategy_sum[i] += reach[player] * strategy[i]
        return node_util

    # --- chance-sampling CFR (Section 4 / Appendix A.5.2) ----------------
    def _cfr_sampling(self, state: State, reach: List[float]) -> float:
        """Like :meth:`_cfr` but samples a single chance outcome per node, so
        ``pi_chance`` is implicitly 1 along the sampled path."""
        if state.is_terminal():
            return state.returns()

        if state.current_player() == CHANCE:
            outcomes = state.chance_outcomes()
            action = self._sample(outcomes)
            return self._cfr_sampling(state.apply_action(action), reach)

        player = state.current_player()
        node = self._get_node(state)
        strategy = node.current_strategy()
        actions = node.actions

        action_util = [0.0] * len(actions)
        node_util = 0.0
        for i, action in enumerate(actions):
            new_reach = list(reach)
            new_reach[player] *= strategy[i]
            action_util[i] = self._cfr_sampling(state.apply_action(action), new_reach)
            node_util += strategy[i] * action_util[i]

        cf_reach = reach[1 - player]  # chance reach is 1 on the sampled path
        sign = 1.0 if player == 0 else -1.0
        for i in range(len(actions)):
            regret = sign * (action_util[i] - node_util)
            node.regret_sum[i] += cf_reach * regret
            node.strategy_sum[i] += reach[player] * strategy[i]
        return node_util

    def _sample(self, outcomes: List) -> str:
        r = self._rng.random()
        cumulative = 0.0
        for action, prob in outcomes:
            cumulative += prob
            if r <= cumulative:
                return action
        return outcomes[-1][0]
