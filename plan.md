# Plan

The goal of the project is to answer questions about Kimble / Trouble with simulation and, eventually, an exact solution of the two-player game:

1. How much skill is involved?
2. Can a player affect the length of a game with their choices, and by how much?
3. What is the win rate difference between a random player and a competent player?
4. What is the difference between a competent player and a perfect player?
5. If both players collaborate to make one of them win, what is the limit of the win rate?

Work is split into workstreams below, roughly in the intended order. Each experiment should be measured with the deterministic benchmarks before keeping any code: changes that don't meaningfully improve win rates or performance are reverted, and only the findings are kept.

## Current state (2026-10-30)

- `examples/search_bench.rs`: deterministic tournament with paired, seat-swapped games (same dice, seats swapped). ~3 minutes for the full suite; pass a multiplier (e.g. `0.25`) for quick runs.
- `examples/search_perf.rs`: single-threaded search throughput on fixed positions, with checksums of move scores and best moves to verify that optimizations don't change results.
- Expectiminimax is correct (dice weighting fixed, unsound alpha-beta removed), ~3x faster than before, and caches internal nodes within a decision.
- `default_heuristic` models threats as the probability of being eaten on the enemy's next turn.

Win rates vs `RandomPlayer` (2-player, ±0.1–0.3 points):

| Player | vs Random | Evaluations / turn |
| --- | --- | --- |
| Expectiminimax(0) | 71.2% | 1 |
| Expectiminimax(1) | 71.8% | 10 |
| Expectiminimax(2) | 72.6% | 100 |
| Expectiminimax(3) | ~73% (±1) | 1000 |
| ExpectiminimaxBasic(2) | 64.0% | 57 |
| ScoreMove | ~64% (blog draft, not re-measured) | – |

Findings so far:

- Gains from search depth flatten after depth 2. This is not caused by leaf parity (whose turn it is at the leaves): extending leaves to a fixed player cost as much as an extra ply and gained the same or less. Leaf parity only matters for heuristics that ignore threats (`minimal_heuristic`).
- Between evenly matched players, ~70% of seat-swapped pairs are split (each seat won once), i.e. the dice decide most games. Against Random, ~50%.
- Repeated positions within a search: 2% at depth 1, 7% at depth 2, 37% at depth 3. Caching leaves doesn't pay off; caching internal nodes gives 1.7x at depth 4.

## 1. Automatic tuning of the heuristic

Goal: find the limits of the current approach (heuristic + shallow expectiminimax), to compare against the exact solution later.

- Make the constants of `heuristic_evaluate_side` a parameter struct (`BASE_PIECE_SCORE`, `OWN_HOME_PENALTY`, `ADVANCE_PIECE_MULTIPLIER`, `RELATIVE_ADVANCEMENT_POWER`, `BASE_PIECE_IN_GOAL_SCORE`, `ADVANCE_PIECE_IN_GOAL_MULTIPLIER`, `CAN_ENTER_GOAL_BONUS`, `THREAT_WEIGHT`). `GameTreePlayer` already accepts closures, so a closure capturing the parameters works without changing the search. `RELATIVE_ADVANCEMENT` is a static lookup table, so the power has to move into the parameters (a per-parameter-set table).
- Tune at depth 0 or 1 (fast), validate the result at depth 2.
- Method: start with SPSA or a simple coordinate search; CMA-ES if that stalls. Use the paired, seeded games so that the candidate and the incumbent see the same dice (common random numbers).
- Objective: head-to-head vs the current best and win rate vs Random. Watch for overfitting to a single opponent.
- Natural normalization: one constant can be fixed (e.g. `BASE_PIECE_SCORE`), since only ratios matter.
- Output: tuned constants, the tuning curve, and the new win rate table. Re-run the depth sweep (0–4) with the tuned heuristic.

## 2. Opponent models and other objectives

The search assumes the opponent plays well (minimizes our score). Several of the questions need different objectives; these are cheap to add as variants of the search and give simulation-based answers before the exact solver exists.

- **Best response to Random (question 3):** expectimax that averages over the opponent's moves instead of minimizing. This measures the maximum win rate against a random player, rather than the win rate of a minimax player against one.
- **Game length (question 2):** shortest and longest achievable games, both when one player controls the length and when both collaborate. `maximize_length_expectiminimax` exists; add a minimizing counterpart and a collaborative mode where both players use the same objective. Report mean and distribution of game lengths.
- **Collaboration (question 5):** both players maximize player A's win probability (a single-agent problem). `StatefulGetItOverWith` is related but picks sides by game state; a cleaner version gives both players the same heuristic from A's perspective.
- **Worst play:** `WorstExpectiminimax` and friends, for the lower bounds of the win rate table.

## 3. Exact solution of the 2-player game

Goal: exact win probabilities under perfect play, which answers question 4 and gives exact answers to 2, 3 and 5 too.

### Problems to solve

All of these share the same state space and only differ in the update rule:

| Problem | Type | Answers |
| --- | --- | --- |
| Both players maximize their own win probability | Zero-sum stochastic game | Perfect play value, skill ceiling (4) |
| A maximizes win probability vs a Random opponent | MDP | Best possible win rate vs Random (3) |
| Both maximize A's win probability | MDP | Collaboration limit (5) |
| Minimize / maximize expected game length | Stochastic shortest path | Length limits (2) |

### State space

- A state is: both players' piece configurations (home count, board tiles, goal slots) plus the player to move. The dice roll is part of the transition, not the state.
- Pieces of the same player are indistinguishable. A naive per-player count is ~41k configurations (choose up to 4 of 32 positions), ~1.7e9 joint states with board conflicts and the side to move removed by rotating the board.
- **Rotate the board so that the player to move is always the same color.** The two seats are symmetric (Red vs Yellow, starts 14 apart), which halves the state space and removes the side-to-move bit.
- Values can be stored compactly (e.g. u16 fixed-point probability), and only for canonical states.

### Pruning and structure

- **Pieces in the goal can never be eaten.** The number of goal pieces of each player never decreases, and goal pieces only move forward. So the state space decomposes into layers by the two goal configurations, which can be solved from the most advanced layers backwards. Within a layer, captures create cycles, so the layer needs iteration (value iteration or policy iteration), but other layers are only read. This keeps memory to roughly one layer plus the layers it transitions into.
- **Dead goal pieces:** a piece in the last goal slot, or a contiguous block of pieces at the end of the goal, can never move again. Such goal configurations can be collapsed to "n dead pieces + remaining goal configuration".
- Check which states are actually reachable (e.g. via a BFS from the start state) and whether unreachable states are a significant fraction.
- Exact state count per layer before committing to an encoding.

### Validation

- Compare solver values for sample positions with Monte Carlo rollouts under the solver's own policy.
- Compare against expectiminimax: move agreement rate and win rate of the heuristic player vs the perfect player, as a function of search depth. This directly measures "competent vs perfect".
- The solved values also make an oracle for tuning heuristics (e.g. fit the heuristic to the true values), which is less noisy than tournaments.

## 4. Cleanup and loose ends

- Unused imports in `main.rs` and `main-viz-twist.rs`; `main.rs` is a scratch file of commented-out matchups.
- `StatefulGetItOverWith` builds a new `GameTreePlayer` on every move.
- `count_moves_heuristic` counts `SkipTurn` as an option.
- The blog draft's `ScoreMove` constants (add new piece: 100) and `minimal_heuristic` weights differ from the code. Re-run the blog's numbers once the code has settled; most of its expectiminimax figures predate the bug fixes.
- `transposition_table.rs` now only contains `BoardHash` / `get_board_hash`; could be renamed, and `STORE_CURRENT_PLAYER_IN_KEY` is redundant since the cache key includes the player.

## Answers so far

| Question | Current answer |
| --- | --- |
| How much skill is involved? | Some: the best player wins ~73% vs Random, and in evenly matched games ~70% of outcomes are decided by the dice. |
| Can you affect game length? | Yes, avoiding captures shortens games (RandomDiet); limits not measured yet. |
| Random vs competent | ~72–73% win rate for expectiminimax vs Random. Best response to Random not measured yet. |
| Competent vs perfect | Unknown, needs the solver. |
| Collaboration limit | Unknown. |
