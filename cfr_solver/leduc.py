"""Leduc hold'em: a standard mid-size imperfect-information poker benchmark.

Rules (2 players, 6-card deck = {J, Q, K} x 2 suits, each antes 1):
  * Round 1 (pre-flop): each player is dealt one private card, then a betting
    round.
  * Round 2 (flop): one public board card is revealed, then a second betting
    round.
  * Showdown: a player who pairs the board card wins; otherwise the higher
    private card wins; equal ranks split the pot.

Betting in each round: the standard fixed-limit structure used by the ACPC
Leduc rules -- at most two bets/raises per round.  Bet size is 2 in round 1 and
4 in round 2.  This game has 288 information sets, large enough that the
analytic equilibrium is not obvious but small enough to solve exactly with
vanilla CFR -- a faithful scale-down of the limit-hold'em target in the paper.

Utilities are net chips won by player 0.
"""

from __future__ import annotations

import itertools
from typing import List, Optional, Tuple

from .game import CHANCE, Game, State

_RANKS = ["J", "Q", "K"]
# Two suits give a 6-card deck; suit is irrelevant to hand strength but matters
# for which cards can still be dealt as the board.
_DECK = [(r, s) for r in range(3) for s in range(2)]

_FOLD = "f"
_CALL = "c"  # check or call
_RAISE = "r"  # bet or raise

_ANTE = 1
_RAISE_SIZE = {0: 2, 1: 4}  # per-round raise amount (round 0 = pre-flop)
_MAX_RAISES = 2  # raises allowed per betting round


class LeducState(State):
    def __init__(
        self,
        deck: Optional[Tuple[Tuple[int, int], ...]] = None,
        privates: Tuple[Tuple[int, int], ...] = (),
        board: Optional[Tuple[int, int]] = None,
        round_idx: int = 0,
        # round_history: actions taken in the current betting round
        round_history: str = "",
        # past_bets: betting from completed rounds, kept so that round-2
        # information sets remember the round-1 betting (perfect recall).
        past_bets: str = "",
        pot: Tuple[int, int] = (_ANTE, _ANTE),
        folded: Optional[int] = None,
    ):
        self._deck = deck if deck is not None else tuple(_DECK)
        self._privates = privates
        self._board = board
        self._round = round_idx
        self._rh = round_history
        self._past_bets = past_bets
        self._pot = pot  # contributions (player0, player1)
        self._folded = folded

    # --- structural helpers ---------------------------------------------
    def _both_dealt(self) -> bool:
        return len(self._privates) == 2

    def _round_over(self) -> bool:
        """A betting round ends on call-after-action or check-check."""
        h = self._rh
        if h.endswith(_CALL) and len(h) >= 2:
            return True  # someone called a bet/raise
        if h == _CALL + _CALL:
            return True  # check, check
        return False

    # --- Game interface --------------------------------------------------
    def is_terminal(self) -> bool:
        if self._folded is not None:
            return True
        # Terminal when round 2's betting has concluded.
        return self._round == 1 and self._round_over()

    def current_player(self) -> int:
        if not self._both_dealt():
            return CHANCE
        if self._round == 1 and self._board is None:
            return CHANCE  # need to reveal the board card
        return len(self._rh) % 2

    def legal_actions(self) -> List[str]:
        actions = [_CALL]  # check/call is always legal here
        raises_so_far = self._rh.count(_RAISE)
        if raises_so_far < _MAX_RAISES:
            actions.append(_RAISE)
        # Fold is only meaningful when facing a bet/raise.
        if raises_so_far > 0:
            actions.append(_FOLD)
        return actions

    def chance_outcomes(self) -> List[Tuple[str, float]]:
        if not self._both_dealt():
            # Deal an unordered pair of cards to the two players.  Enumerate
            # ordered draws of two distinct cards from the deck.
            draws = list(itertools.permutations(range(len(self._deck)), 2))
            p = 1.0 / len(draws)
            return [(f"{i},{j}", p) for i, j in draws]
        # Reveal the board card from the remaining deck.
        used = set(self._privates)
        remaining = [i for i, c in enumerate(self._deck) if c not in used]
        p = 1.0 / len(remaining)
        return [(str(i), p) for i in remaining]

    def apply_action(self, action: str) -> "LeducState":
        if not self._both_dealt():
            i, j = (int(x) for x in action.split(","))
            privates = (self._deck[i], self._deck[j])
            return self._clone(privates=privates)
        if self._round == 1 and self._board is None:
            return self._clone(board=self._deck[int(action)])
        return self._apply_bet(action)

    def _apply_bet(self, action: str) -> "LeducState":
        player = len(self._rh) % 2
        pot = list(self._pot)
        if action == _FOLD:
            return self._clone(round_history=self._rh + action, pot=tuple(pot),
                               folded=player)
        if action == _RAISE:
            # To raise you must first match the outstanding bet, then add the
            # raise increment.  ``to_call`` equalises the contributions.
            to_call = pot[1 - player] - pot[player]
            pot[player] += to_call + _RAISE_SIZE[self._round]
            return self._clone(round_history=self._rh + action, pot=tuple(pot))
        # CALL: match the opponent's contribution.
        to_call = pot[1 - player] - pot[player]
        pot[player] += to_call
        new = self._clone(round_history=self._rh + action, pot=tuple(pot))
        if new._round == 0 and new._round_over():
            # Advance to round 2 (board not yet dealt); preserve round-1
            # betting in past_bets so round-2 info sets have perfect recall.
            return new._clone(round_idx=1, round_history="",
                              past_bets=new._rh, board=None)
        return new

    def information_set(self) -> str:
        player = self.current_player()
        card = self._privates[player]
        board = "" if self._board is None else _RANKS[self._board[0]]
        # Full public history: round-1 betting, the board card, and the
        # current round's betting -- everything this player has observed.
        return (f"{_RANKS[card[0]]}|{self._past_bets}|{board}"
                f"|r{self._round}:{self._rh}")

    def returns(self) -> float:
        pot0, pot1 = self._pot
        if self._folded is not None:
            # The folder loses their contribution to the opponent: if player 0
            # folds the payoff to player 0 is -pot0; if player 1 folds it is
            # +pot1 (player 0 wins what player 1 put in).
            return -float(pot0) if self._folded == 0 else float(pot1)
        winner = self._showdown_winner()
        if winner == 0:
            return float(pot1)
        if winner == 1:
            return -float(pot0)
        return 0.0  # split pot

    def _showdown_winner(self) -> Optional[int]:
        (r0, _), (r1, _) = self._privates
        board_rank = self._board[0]
        p0_pair = r0 == board_rank
        p1_pair = r1 == board_rank
        if p0_pair != p1_pair:
            return 0 if p0_pair else 1
        if r0 != r1:
            return 0 if r0 > r1 else 1
        return None  # tie

    # --- util ------------------------------------------------------------
    def _clone(self, **changes) -> "LeducState":
        kwargs = dict(
            deck=self._deck,
            privates=self._privates,
            board=self._board,
            round_idx=self._round,
            round_history=self._rh,
            past_bets=self._past_bets,
            pot=self._pot,
            folded=self._folded,
        )
        kwargs.update(changes)
        return LeducState(**kwargs)


class LeducPoker(Game):
    name = "leduc"

    def new_initial_state(self) -> LeducState:
        return LeducState()
