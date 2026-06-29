# CFR Poker Solver

A faithful Python implementation of **Counterfactual Regret Minimization (CFR)**, the
algorithm from:

> M. Zinkevich, M. Johanson, M. Bowling, C. Piccione.
> *Regret Minimization in Games with Incomplete Information.* NeurIPS 2007.

The paper solves abstracted heads-up limit Texas Hold'em (10¹² states) by decomposing
overall regret into per-information-set **counterfactual regret**, minimizing each with
**regret matching**, and returning the **average strategy** — which in self-play converges
to a Nash equilibrium. This repo implements that algorithm exactly and demonstrates it on
poker games small enough to solve *without* card abstraction, so you can watch it converge
to a true equilibrium.

## What maps to what in the paper

| Paper | Code |
|---|---|
| Extensive game, info sets (Def. 1, §2.1) | [`cfr_solver/game.py`](cfr_solver/game.py) |
| Counterfactual regret, Eq. 6 | regret accumulation in [`cfr_solver/cfr.py`](cfr_solver/cfr.py) |
| Regret matching, Eq. 7 / Eq. 19 | `_Node.current_strategy` |
| Average strategy, Eq. 4 | `_Node.average_strategy` |
| Non-sampling CFR (§3, A.5.1) | `sampling="vanilla"` |
| Chance-sampling "WalkTrees" (§4, A.5.2) | `sampling="chance_sampling"` |
| Exploitability evaluation (§5) | [`cfr_solver/best_response.py`](cfr_solver/best_response.py) |

## Games included

- **Kuhn poker** ([`kuhn.py`](cfr_solver/kuhn.py)) — 3-card deck, the canonical CFR test
  case with a known analytic equilibrium and game value −1/18 to player 0.
- **Leduc hold'em** ([`leduc.py`](cfr_solver/leduc.py)) — 6-card deck, two betting rounds
  with a public board card; a standard mid-size benchmark (288 information sets).

Both are two-player zero-sum with perfect recall — the setting the paper proves
convergence for. Adding a new game means implementing the `State` interface in
[`game.py`](cfr_solver/game.py); the solver needs no changes.

## Usage

```bash
# Solve Kuhn poker and print the near-equilibrium strategy
python solve.py kuhn --iterations 20000 --show-strategy

# Solve Leduc hold'em
python solve.py leduc --iterations 3000

# Use the cheap-per-iteration chance-sampling variant the paper used at scale
python solve.py kuhn --iterations 20000 --sampling chance_sampling
```

Output is an exploitability-vs-iterations table (reproducing Figure 1's convergence
curves). Exploitability is the strategy's loss to a worst-case opponent; it goes to 0 at
a Nash equilibrium.

```python
from cfr_solver import KuhnPoker, CFRSolver, exploitability

game = KuhnPoker()
solver = CFRSolver(game)
solver.train(20000)
print(exploitability(game, solver.average_strategy()))   # ~0.001
strategy = solver.average_strategy()                      # infoset -> {action: prob}
```

## Tests

```bash
python tests/test_solver.py
```

Checks CFR converges to the Kuhn equilibrium, recovers the game value −1/18, satisfies the
known α / 3α betting relationship, and drives Leduc exploitability toward 0.

## Notes on scope

This implements the *algorithm* faithfully and solves the *full, unabstracted* small games
exactly. The paper's headline result additionally requires a hand-strength-squared card
**abstraction** (§4.1) to shrink limit Hold'em to a tractable size — that is an
engineering layer on top of identical CFR mechanics. Plugging a Hold'em game with bucketed
information sets into this same `State` interface would reproduce that pipeline.
