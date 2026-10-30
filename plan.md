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
- `default_heuristic` models threats as the probability of being eaten on the enemy's next turn. Its constants are a `HeuristicParams` struct, tuned with SPSA (section 1).
- `examples/tune.rs`: sensitivity scan, SPSA and validation of the heuristic constants.

Win rates vs `RandomPlayer` (2-player, ±0.1–0.3 points):

| Player | vs Random | Evaluations / turn |
| --- | --- | --- |
| Expectiminimax(0) | 71.6% (71.2% before tuning) | 1 |
| Expectiminimax(1) | 72.0% (71.8%) | 10 |
| Expectiminimax(2) | 72.9% (72.6%) | 100 |
| Expectiminimax(3) | 72.8% (±0.5) | 1000 |
| ExpectiminimaxBasic(2) | 64.1% | 57 |
| ScoreMove | ~64% (blog draft, not re-measured) | – |

Findings so far:

- Gains from search depth flatten after depth 2. This is not caused by leaf parity (whose turn it is at the leaves): extending leaves to a fixed player cost as much as an extra ply and gained the same or less. Leaf parity only matters for heuristics that ignore threats (`minimal_heuristic`).
- Between evenly matched players, ~70% of seat-swapped pairs are split (each seat won once), i.e. the dice decide most games. Against Random, ~50%.
- Repeated positions within a search: 2% at depth 1, 7% at depth 2, 37% at depth 3. Caching leaves doesn't pay off; caching internal nodes gives 1.7x at depth 4.

## 1. Automatic tuning of the heuristic

Goal: find the limits of the current approach (heuristic + shallow expectiminimax), to compare against the exact solution later.

This tunes the constants of the current heuristic, so it finds the limit of this functional form, not of heuristic search in general. The results should be stated that way.

### Results so far

Setup, the sensitivity scan and SPSA at depths 1 and 2 are done. The tuned constants are the new defaults: `advance_piece_multiplier` 200 → 70, `base_piece_in_goal_score` 1000 → 750, `threat_weight` 1.5 → 1.6. The rest are unchanged.

- Tuned vs the old constants on held-out seeds: +0.12 ±0.10 points at depth 1, +0.32 ±0.12 at depth 2, 0.00 ±0.29 at depth 3. The gains are small: the hand-tuned constants were already close to optimal.
- Sensitivity scan (depth 1, ×0.5 / ×1.5 vs the old constants): only `base_piece_in_goal_score` matters much (40.4% / 48.1%). `own_home_penalty`, `advance_piece_in_goal_multiplier` and `can_enter_goal_bonus` were flat within ±0.1 points and are frozen.
- At depth 1 the optimum is a broad plateau. SPSA from the old constants drifted without gaining anything (49.98% ±0.08 vs the old constants), and from a deliberately bad start (47.8%) it recovered to the plateau (49.95% ±0.10). So the optimizer works, and the result isn't sensitive to the starting point.
- The depth-2 optimum is at lower piece advancement and goal values than the depth-1 optimum. `advance_piece_multiplier` trends downwards along a flat ridge: 69 gave +0.39, 40 gave +0.14 and 0 gave −0.03 vs the old constants, so it was stopped at 70. `relative_advancement_power` barely matters once the advancement multiplier is small.
- Same-dice pairs between similar players are strongly correlated: head-to-head is ±0.15 points at 200k games, about half the noise estimated below.
- Measured throughput is ~100k games/s at depth 1 and ~20k games/s at depth 2. SPSA at depth 2 (600 iterations × 20k games) takes ~15 minutes.

Remaining:

- Re-run the depth sweep (0–4) with the tuned constants.
- Tune all 7 parameters (unfreeze the flat ones) as a check, and tune at depth 0 to compare its optimum with the deeper ones.
- The optional feature regression below, which is the more promising route to bigger gains, since the constants of the current form are close to their limit.

### Setup

- Make the constants of `heuristic_evaluate_side` a parameter struct (`BASE_PIECE_SCORE`, `OWN_HOME_PENALTY`, `ADVANCE_PIECE_MULTIPLIER`, `RELATIVE_ADVANCEMENT_POWER`, `BASE_PIECE_IN_GOAL_SCORE`, `ADVANCE_PIECE_IN_GOAL_MULTIPLIER`, `CAN_ENTER_GOAL_BONUS`, `THREAT_WEIGHT`). `GameTreePlayer` already accepts closures, so a closure capturing the parameters works without changing the search. The struct holds its own `RELATIVE_ADVANCEMENT` table (29 entries) computed from the power, replacing the static `LazyLock`.
- Move the match runner from `search_bench.rs` into the library and make it return its statistics instead of printing them, so the tuner and the benchmark share it.
- Free parameters: only ratios of the six score constants matter (as long as `WIN_SCORE` = 1e10 dominates), so fix `BASE_PIECE_SCORE`. `THREAT_WEIGHT` and `RELATIVE_ADVANCEMENT_POWER` are dimensionless. That leaves 7 free parameters. Bounds: `THREAT_WEIGHT ≥ 0`, power > 0.

### Budget and noise

- Throughput (all cores): ~1M games/s at depth 0, ~250k/s at depth 1, ~30k/s at depth 2. Compute is not the bottleneck.
- Head-to-head between similar players is ±0.34 points at 50k games (~70% split pairs). Resolving a 0.2-point difference takes ~150k games: under 1 s at depth 1, ~5 s at depth 2.
- Tune at depth 1 and do the final runs at depth 2. Don't tune at depth 0: its best constants partly compensate for the missing search (`THREAT_WEIGHT` > 1 likely already does) and won't transfer. If several depths are tuned, report the constants per depth; how they differ is a finding in itself.

### Method

1. **Sensitivity scan** first: change one parameter at a time by ±50% and play head-to-head vs the original. Freeze the parameters that turn out flat (`ADVANCE_PIECE_IN_GOAL_MULTIPLIER` and `CAN_ENTER_GOAL_BONUS` are candidates) and record that as a finding.
2. **SPSA** on the rest. Each step plays θ+ against θ− directly on the same seeds, which estimates the gradient from a single match (the approach used by fishtest).
   - Perturb in log space, or with a separate scale per parameter, since the constants span 1.1–1000.
   - Use large perturbations (~10–20% of the value): at shallow depths small changes often alter no move at all, so the objective is flat locally.
   - Average the last N iterates rather than taking the final θ.
3. CMA-ES only as a fallback if SPSA stalls; at this noise level it needs large populations.

### Seeds

- Common random numbers within a step (θ+ and θ− see the same dice), fresh seeds for every step. Reusing seeds overfits to a fixed set of dice.
- Validate on a held-out seed range, disjoint from the `0..pairs` range used by `search_bench`.

### Objective and acceptance

- Primary objective: self-play (θ+ vs θ−). Don't tune against Random.
- Win rate vs Random stays as a benchmark: it shows how well a competent player does against a random one (question 3, alongside the best-response expectimax in section 2).
- Track drift during tuning with fixed opponents: the original constants, Random and `ScoreMove`. Self-play can drift into a cycle that loses to the original.
- Keep the tuned constants only if they beat the original at depth 2 on held-out seeds with the 95% CI excluding 50%. Otherwise record the finding and revert.

### Output

- Tuned constants, the tuning curve, the sensitivity scan, and the new win rate table (including vs Random). Re-run the depth sweep (0–4) with the tuned heuristic.

### Optional: fit features to outcomes

- Regress position features against self-play game outcomes. This is much less noisy than tournaments, and the residuals can point to features worth adding (e.g. two-turn risk, threats against enemy pieces, blocking). The solver oracle in section 3 is the exact version of this.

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
