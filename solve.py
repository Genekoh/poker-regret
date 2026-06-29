#!/usr/bin/env python3
"""Solve a poker game with CFR and report convergence to equilibrium.

Examples:
    python solve.py kuhn --iterations 20000
    python solve.py leduc --iterations 5000 --sampling chance_sampling
"""

from __future__ import annotations

import argparse

from cfr_solver import GAMES, CFRSolver, exploitability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game", choices=sorted(GAMES), help="game to solve")
    parser.add_argument("-i", "--iterations", type=int, default=10000)
    parser.add_argument("--sampling", choices=("vanilla", "chance_sampling"),
                        default="vanilla", help="tree-traversal mode (Section 3 vs 4)")
    parser.add_argument("--report", type=int, default=10,
                        help="number of exploitability checkpoints to print")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show-strategy", action="store_true",
                        help="print the final near-equilibrium strategy")
    args = parser.parse_args()

    game = GAMES[args.game]()
    solver = CFRSolver(game, sampling=args.sampling, seed=args.seed)

    print(f"Solving {game.name} with CFR ({args.sampling}), "
          f"{args.iterations} iterations\n")
    print(f"{'iterations':>12} {'exploitability':>16}")
    print("-" * 30)

    checkpoints = max(1, args.iterations // max(1, args.report))
    done = 0
    while done < args.iterations:
        step = min(checkpoints, args.iterations - done)
        solver.train(step)
        done += step
        exp = exploitability(game, solver.average_strategy())
        print(f"{done:>12} {exp:>16.6f}")

    if args.show_strategy:
        print("\nNear-equilibrium average strategy (infoset -> action probs):")
        for infoset, probs in solver.average_strategy().items():
            pretty = "  ".join(f"{a}:{p:.3f}" for a, p in probs.items())
            print(f"  {infoset:<24} {pretty}")


if __name__ == "__main__":
    main()
