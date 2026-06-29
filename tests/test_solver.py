"""Correctness checks against known analytic results."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cfr_solver import CFRSolver, KuhnPoker, LeducPoker, exploitability


def test_kuhn_converges_to_equilibrium():
    game = KuhnPoker()
    solver = CFRSolver(game)
    solver.train(30000)
    exp = exploitability(game, solver.average_strategy())
    # An epsilon-Nash equilibrium has exploitability epsilon; CFR converges at
    # O(1/sqrt(T)), so after 30k iterations exploitability is a tiny fraction
    # of a chip (a player who always folds loses 0.5/hand by comparison).
    assert exp < 5e-3, f"exploitability {exp} too high"


def test_kuhn_game_value():
    # Kuhn poker has analytic game value -1/18 to player 0 at equilibrium.
    game = KuhnPoker()
    solver = CFRSolver(game)
    solver.train(30000)
    from cfr_solver import best_response_value

    # At equilibrium, best-responding player 0 can only achieve the game value.
    br0 = best_response_value(game, 0, solver.average_strategy())
    assert abs(br0 - (-1.0 / 18.0)) < 1e-2, f"game value off: {br0}"


def test_kuhn_alpha_relationship():
    # In the known family of Kuhn equilibria, player 0 bets the Jack with
    # probability alpha in [0, 1/3] and the King with probability 3*alpha.
    game = KuhnPoker()
    solver = CFRSolver(game)
    solver.train(50000)
    strat = solver.average_strategy()
    alpha = strat["J:"]["b"]
    king_bet = strat["K:"]["b"]
    assert 0.0 <= alpha <= 0.34, alpha
    assert abs(king_bet - 3 * alpha) < 0.05, (king_bet, alpha)


def test_leduc_converges():
    game = LeducPoker()
    solver = CFRSolver(game)
    solver.train(2000)
    exp = exploitability(game, solver.average_strategy())
    # Leduc is larger; just require clear progress toward equilibrium.
    assert exp < 0.1, f"exploitability {exp} too high"


if __name__ == "__main__":
    test_kuhn_converges_to_equilibrium()
    test_kuhn_game_value()
    test_kuhn_alpha_relationship()
    test_leduc_converges()
    print("All tests passed.")
