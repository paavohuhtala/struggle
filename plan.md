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
- `default_heuristic` (used by `expectiminimax`) is `learned_heuristic`.
- `handcrafted_heuristic` (`handcrafted_expectiminimax`) models threats as the probability of being eaten on the enemy's next turn. Its constants are a `HeuristicParams` struct, tuned with SPSA (section 1).
- `examples/tune.rs`: sensitivity scan, SPSA and validation of the heuristic constants.
- `learned_heuristic` (`tables.rs`): linear piece-square and threat tables fitted to rollout values. It beats the handcrafted heuristic head-to-head at depths 0–2 and is slightly faster per evaluation. `search_perf ... handcrafted` benchmarks the handcrafted one.
- `solver.rs`: exact solution of the 2-player game, zero-sum and collaborative (section 3), with `PerfectPlayer`.

Win rates vs `RandomPlayer` (2-player, ±0.1–0.3 points):

| Player | vs Random | Evaluations / turn |
| --- | --- | --- |
| Expectiminimax(0) (learned) | 71.6% | 1 |
| Expectiminimax(1) | 72.3% | 9 |
| Expectiminimax(2) | 73.2% | 96 |
| Expectiminimax(3) | 73.1% (±0.5) | 930 |
| HandcraftedExpectiminimax(0) | 71.8% (71.2% before tuning and the mobility term) | 1 |
| HandcraftedExpectiminimax(1) | 72.3% (71.8%) | 10 |
| HandcraftedExpectiminimax(2) | 73.1% (72.6%) | 100 |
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
- New features (below): the constants of the current form are close to their limit.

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

### New features

Tools:
- `examples/move_values.rs` samples decisions from depth-1 self-play and estimates each candidate move's win probability with 2000 rollouts. The rollouts use the depth-0 player, and sibling moves share their dice. It reports the regret of the heuristic's choices, broken down by move kind. It also reports which features explain the value differences between sibling moves beyond the heuristic, with weights in heuristic points.
- `examples/try_features.rs` plays the default heuristic plus extra feature terms against the default.
- Candidate features live in `examples/common/features.rs`.

Findings:
- **Regressing on game outcomes is misleading.** A logistic fit of "the player who just moved wins" picks up race features (pips, pieces home or in the goal). These mostly measure how the dice have gone so far, not decision quality. Used as a heuristic, the fitted model lost 47.7% ±0.25 vs the default at depth 1.
- **Rollout values of sibling moves are a good signal.** Their split-half reliability is 0.93, so a perfect predictor could explain about 93% of the differences between sibling moves. The heuristic explains 59%, and all 13 candidate features together add 9%.
- **Regret per decision matches head-to-head results.** In win-probability points vs the rollout-best move: depth 0 0.40, depth 1 0.34, random moves 1.65. The difference between depths 0 and 1 matches their head-to-head result. Depth 1 picks the rollout-best move 69% of the time.
- **Where the regret is.** 68% of depth-1 regret comes from choosing which piece to make a plain move with, and there's no front-or-rear bias in those mistakes. Another 4% is entering a piece when a capture was better, which costs 4.3 points per instance, the most expensive kind of mistake.
- **Mobility features help at depth 1 but not at depth 2.** Examples: a penalty for having no piece on the board while pieces are waiting, the number of dice values with a legal move, or the probability of having to skip. They give +0.2–0.28 ±0.1 points at depth 1 and +0.08 ±0.12 at depth 2. Two plies of search already see whether the next roll can be used. The weight of the no-piece-on-board penalty is flat between −150 and −700.
- **No gain in play from:** pips (−0.07), extra risk aversion (−0.26), two-turn threats (rollouts show no signal), and pieces within reach behind an enemy (+0.15 at depth 1, −0.37 ±0.17 at depth 2).

Proposals, in order:
1. **Learned piece-square and threat tables.** Done: `learned_heuristic`. It has 110 weights:
   - a value per distance to the goal entrance (28) and per goal slot (4);
   - threat counts by enemy distance behind the piece (1–12) × the piece's advancement bucket (4);
   - threats from enemy pieces entering the board (distance 0–6 × bucket);
   - the no-piece-on-board and own-start-blocked indicators.

   The weights are fitted with ridge regression to rollout values of sibling moves (`examples/fit_tables.rs`, 50k decisions × 1000 rollouts per move).
   - Fit quality: held-out R² of sibling differences is 0.64–0.65, vs 0.56–0.58 for the default heuristic. Ridge 1e-4 was best.
   - Round 1 (default heuristic as the policy) played even with the default. Round 2 (round 1's weights as the policy) is the one kept. Round 3 (100k decisions) was no better, so the iteration has converged.
   - Round 2 vs the default (which already has the mobility term): +0.66 ±0.11 at depth 0, +0.47 ±0.11 at depth 1, +0.21 ±0.09 at depth 2 on fresh seeds, +0.09 ±0.32 at depth 3.
   - Against Random it's slightly worse at depth 0 (71.6% vs 71.8%) and equal at depths 1–2. It was fitted to rollouts between competent players, not to exploiting random play.
   - The fitted weights resemble the default heuristic: smooth advancement values, threat penalties that drop off past 6 squares, and about 1.4× the expected loss of a piece. Most entry-threat cells are zero, since the start squares are 14 apart.
   - Split own/enemy tables (aware that the enemy moves next) add only +0.02 R², so making the heuristic aware of whose turn it is isn't promising.
   - Most of the gap to the noise ceiling (R² ~0.9) remains. Candidates: interactions between pieces of the same side (e.g. blocking, two pieces threatened at once), and fitting at depth 1 instead of depth-0 rollouts.
2. **Mobility term for shallow search.** Done: `nothing_on_board_penalty` = 250. Head-to-head vs no penalty: +0.21 ±0.03 at depth 0, +0.25 ±0.04 at depth 1, +0.08 ±0.12 at depth 2. On the benchmark seeds vs Random: +0.19, +0.26 and +0.24 points at depths 0–2. It costs no measurable speed.
3. **Rollout-based player.** Depth-0 games run at about a million per second on all cores, so a player that scores moves by a few hundred shared-dice rollouts is affordable. It gives an upper bound on what a better heuristic could reach and is a stronger opponent for later comparisons.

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

### Rules that matter for the solver

- 28 board tiles; Red starts at 0, Yellow at 14, so the seats are symmetric under a 14-tile rotation. Both players' pieces can be on any tile.
- A 6 is needed to enter a piece, and a 6 always gives another roll, even with no legal move. There's no limit on repeated 6s.
- Classic ruleset: entering the goal needs an exact roll (newer editions of Trouble drop this), and goal pieces move forward by exact rolls and may pass each other.
- Goal pieces can't be eaten. Landing on an enemy piece sends it home. Own pieces block.
- Most rolls have a single legal move, so a state has ~6–10 successors in total (estimate, to be measured).

### State space

- A state is (mover's pieces, opponent's pieces) with the mover to roll. Each side has a goal config (4 slots, 16 subsets), a set of occupied board tiles, and the rest at home. Pieces are indistinguishable, and the board is rotated so that the mover is always Red, which removes the side-to-move bit.
- **Exact count: 1,099,331,955 non-terminal states** (1.10e9), in 225 non-terminal layers, one per pair of goal configs. The earlier estimate of 1.7e9 assumed 32 positions.
- Layer size depends only on the number of non-goal pieces (n_mover, n_other):

  | n_mover \ n_other | 4 | 3 | 2 | 1 |
  | --- | --- | --- | --- | --- |
  | 4 | 322.6M | 57.4M | 7.4M | 0.6M |
  | 3 | 57.4M | 9.8M | 1.2M | 96k |
  | 2 | 7.4M | 1.2M | 144k | 11k |

  The 4/4 layer plus the eight 4/3 and 3/4 layers hold 781M states (71%). Every other layer has under 10M states, i.e. fits in the 96 MB L3 cache as f32.
- Index: layer offset + offset for (b_mover, b_other) board counts + combinatorial rank of the mover's tile set among 28 + rank of the opponent's set among the remaining 28 − b_mover tiles. That's a perfect hash with no gaps, and ranking takes a few lookups in small tables. Successor states after a non-6 roll swap the roles, i.e. rotate by 14 and re-rank.
- Reachability: everything is probably reachable. Check with a BFS on a sample, but don't rely on pruning.

### Algorithm

- Value V(s) = mover's win probability. For roll r: max over legal moves m of V(s') if r = 6 (same mover), else 1 − V(swap(s')). A 6 with no legal move is a self-loop: V(s) = V(s)/6 + rest, so V(s) = rest · 6/5.
- **Layers in topological order.** Goal configs never regress, so solve the layers from the most advanced goal configs backwards. Successors in other layers are final and read-only.
- **Within a layer, Gauss–Seidel in progress order.** Every non-capturing move increases total progress (both players' pips, with home pieces below the start square). The only edges to lower progress are captures, plus skips, which keep progress the same. So process states in descending total progress, with each progress level in parallel (no dependencies within a level except swap pairs). Only captures use stale values, so the number of sweeps is set by capture chains, not game length.
- Iterate each layer until max |ΔV| < 1e-7. Converge from below (V = 0) and from above (V = 1) on a few layers to check that the fixed point is unique: both players could in principle stall forever, which would make the value ill-defined.
- Values in f32 during the solve; the policy doesn't need to be stored, since it's an argmax over successors on demand.

### Results (2026-10-30, Ryzen 9800X3D, 16 threads)

Implemented in `src/games/struggle/solver.rs`; `examples/solve.rs` runs a solve, `examples/perfect.rs` and `examples/collaborate.rs` use the saved values. The values are in `solved/` (gitignored).

- **Zero-sum solve: 20.4 minutes.** 1,099,331,955 states, 32.6 sweeps per state on average, at most 56 per layer pair (53 for the 4/4 layer, 628 s). ~22 ns per state evaluation for layers that fit in L3, ~37 ns for the large ones (memory bound). All layer pairs converged to max |ΔV| < 1e-6; with contraction rates up to ~0.85 that's an error of up to ~5e-6.
- **Collaboration solve: 42 minutes.** Twice the values (one per mover role), 33.3 sweeps on average.
- **Memory / disk:** 4.4 GB f32 for zero-sum, 8.8 GB for collaboration, both raw on disk; loading takes ~1–3 s. Compression not measured. The GPU wasn't needed.
- **Tolerance:** f32 values oscillate by an ulp near 1, so 1e-7 never converges; the update accumulates in f64 and stops at 1e-6.
- **Uniqueness:** solving from 0 and from 1 agrees to within the tolerance (4.5e-6 for zero-sum on the ≥ 1 goal piece subset, 224M states; 4.7e-6 for collaboration on the ≥ 2 subset), so stalling doesn't create other fixed points there. Not checked on the full state space.
- **Validation:** simulated games with the collaborative policy reproduce its exact values (below).
- **Tests:** dense ranking, successors equal to `Board::get_moves` on 200k random states, and both objectives equal to a `Board`-based reference solver on the ≥ 3 goal pieces subset.

**Perfect play.** The first player wins **50.74%** under perfect play.

Decisions with a choice, from 20k games of perfect self-play (48 per game). "Lost" is the perfect player's win probability minus the value of the chosen move:

| Player | Same as perfect | Lost per choice | Perfect's win rate vs it |
| --- | --- | --- | --- |
| Random | 43.1% | 0.0153 | 74.07% ±0.07 |
| ScoreMove | 57.4% | 0.0059 | 63.15% ±0.08 |
| HandcraftedExpectiminimax(0) | 76.6% | 0.0016 | – |
| HandcraftedExpectiminimax(2) | 84.3% | 0.0006 | 51.51% ±0.17 |
| Expectiminimax(0) | 76.9% | 0.0014 | 53.44% ±0.08 |
| Expectiminimax(1) | 79.3% | 0.0010 | 52.53% ±0.08 |
| Expectiminimax(2) | 85.0% | 0.0006 | 51.35% ±0.16 |
| Expectiminimax(3) | 86.2% | 0.0005 | 51.17% ±0.52 |

Perfect play only reaches 74.1% vs Random, against 73.2% for Expectiminimax(2).

**Collaboration** (both players maximize A's win probability): A wins **94.58%** if A starts and **94.18%** if B starts. 1M simulated games per seat agree (94.57% ±0.04, 94.22% ±0.05). Those games last 105 turns on average (median 102, 99th percentile 170) with ~4 captures per game, i.e. A sends B's pieces home; B can't avoid winning sometimes because moves are forced.

Heuristic collaboration (`examples/collaborate.rs`): both players run expectimax on A's heuristic score, maximizing at every node. Paired with the perfect partner, it shows whose play matters:

| A | B | A wins |
| --- | --- | --- |
| Perfect | Perfect | 94.39% ±0.05 |
| Learned(2) | Learned(2) | 80.60% ±0.39 |
| Learned(1) | Learned(1) | 78.50% ±0.18 |
| Learned(0) | Learned(0) | 77.35% ±0.08 |
| Handcrafted(2) | Handcrafted(2) | 79.61% ±0.39 |
| Handcrafted(0) | Handcrafted(0) | 77.27% ±0.08 |
| Learned(2) | Perfect | 92.83% ±0.25 |
| Learned(0) | Perfect | 92.15% ±0.05 |
| Perfect | Learned(2) | 81.81% ±0.38 |
| Perfect | Learned(0) | 80.39% ±0.08 |
| Random | Perfect | 78.58% ±0.08 |
| Perfect | Random | 72.39% ±0.09 |
| Random | Random | 50.06% ±0.10 |

The heuristics are good at A's role (within ~2 points of perfect) but poor at B's: a perfect helper B is worth more than a perfect A (78.6% vs 72.4% with a random partner). The zero-sum heuristics have no notion of losing well, e.g. keeping B's pieces at home or parking them where A can eat them, so B's role would need its own features.

Collaborative tables (`collaborate fit`): the table features of A's and B's pieces with separate weights, plus a separate set for each next mover, fitted to the exact collaborative values of sibling moves. Held-out R² of sibling differences is 0.59, against 0.13 for the zero-sum heuristic. Decisions come from depth-0 collaborative play with the previous round's heuristic (round 1: the learned zero-sum heuristic). Weights are in `solved/collab*.txt`.

| A | B | A wins |
| --- | --- | --- |
| Collab1(0) | Collab1(0) | 91.48% ±0.08 |
| Collab1(1) | Collab1(1) | 89.65% ±0.19 |
| Collab1(2) | Collab1(2) | 92.51% ±0.52 |
| Perfect | Collab1(0) | 92.99% ±0.07 |
| Collab1(0) | Perfect | 93.19% ±0.07 |
| Collab2(0) / Collab3(0) | same | 91.14% / 91.36% |

So the dedicated heuristic closes most of the gap (77% → 91.5% at depth 0, vs 94.4% perfect), and both roles are now ~1.3 points from perfect. Further rounds of policy iteration don't help, and depth 1 is worse than depth 0 (the fit only sees depth-0 positions).

### GPU solve (`examples/solve_gpu.rs`, RTX 4080 Super, wgpu / Vulkan)

A port of the zero-sum solve to a compute shader: same index, update and sweep order, with values in VRAM (5 buffers of up to 1 GB, because a binding is limited to 2 GB) and one dispatch per progress level. States are ordered on the CPU and uploaded per layer pair. Logs in `solved/gpu-*.log`.

| | CPU (16 threads) | GPU, per level | GPU, one dispatch per layer |
| --- | --- | --- | --- |
| Full solve | 1221 s | **49 s** | 54 s |
| of which sweeps | ~1210 s | 37.7 s | 43.1 s |
| State evaluations / s | 29M | 722M | 1080M |
| Sweeps per state | 32.6 | 24.7 | 42.4 |
| 4/4 layer | 628 s, 53 sweeps | 10.9 s, 27 sweeps | 18.8 s, 50 sweeps |
| Largest difference from the CPU values | – | 1.6e-6 | 4.1e-6 |

- ~1.0–1.3 ns per state evaluation on large layers, against 22–37 ns on the CPU, i.e. ~25× for the whole solve. The rest of the GPU run is ordering on the CPU (8 s) and upload (3 s).
- Progress-level ordering still pays off on the GPU: 1.7× fewer sweeps for ~1.3× the time per evaluation. Small layers are dominated by dispatch overhead (~25 µs per dispatch, ~20 ns per state for 288k-state pairs), where the CPU is as fast.
- f32 accumulation (no f64 in WGSL) converges at the 1e-6 tolerance.
- The symmetric layer pairs need about half the sweeps of the CPU run in level order (27 vs 53 for 4/4, 28 vs 53 for 1000/1000), while the others match exactly. Not explained yet; within a level the GPU updates all states at once, while the CPU threads each run through a block in order. Worth checking whether the CPU solver can get the same.
- CUDA without the SDK (tried, not kept unless it gets faster): the same kernel written in Rust, compiled to PTX with nightly rustc's `nvptx64-nvidia-cuda` target and loaded through the driver API in `nvcuda.dll`, which ships with the display driver. It gives the same values and sweep counts. Up to ~1 GB of values it runs at wgpu's speed (224M-state subset: 7.9 s of sweeps vs 8.7 s per level, 5.9 s vs 5.4 s flat), so wgpu's bounds checks and chunked buffers cost little. The full solve is slower, 66 s vs 45 s: 2.0–2.3 ns per evaluation on the large layers against 1.1–1.2 ns. Cause not verified; the values are one 4.4 GB allocation instead of five 1 GB buffers, so the memory mapping is the suspect.
- VRAM: 4.4 GB of values plus up to 2.6 GB of ordered states. The collaborative solve (8.8 GB of values) would also fit.

### What perfect play prefers (`examples/strategy.rs`, log in `solved/strategy.log`)

On ~1M decisions with a choice from 20k games of perfect play per objective. For each property of a move: how often the best move has it when some options do and some don't, and the value of the best option with it minus the best without. Properties overlap (e.g. a capture is usually also the leading or rearmost piece), so these are tendencies, not causal effects.

Zero-sum:
- Capture: best 97% of the time, worth +8.6 points on average; +5.8 for victims 0–6 steps from their start, +11.9 for victims 21–27 steps out. Entering a new piece with a 6: best 94%, +5.8.
- Moving into the goal is best only 57% of the time when possible (heuristics: 64%), moving inside the goal 34% (heuristics: 40–42%), and the deepest available slot 41%. Goal moves are safe moves that can be saved for later.
- Safety: the least exposed option is best 69% of the time (+0.9); landing within an enemy's reach is best only 21% (−1.6).
- Clearing your own start while pieces are waiting is best 63% (heuristics: 48–58%), and moving the rearmost piece 43% (heuristics: 36%). Landing 1–6 behind an enemy is best 61% (Expectiminimax(0): 50%).
- Pieces in goal, from the mover's view: 51% at 0–0, 62% at 1–0, 75% at 2–0, 83% at 3–0; each goal piece is worth ~10–13 points.

Collaboration, helper B: almost never captures A (0.7%, −4.1 points) or enters its own goal (3.9%, −3.2), but enters new pieces 98% of the time, rarely picks the safest move (21%) and lands within A's reach 66% of the time.
Collaboration, A: enters 99%, but captures B only when the victim has come far: 18% for victims 0–6 steps from their start, 91% for 21–27.

### Next steps

- Best response to Random (MDP; the opponent's move is averaged instead of maximized) for question 3.
- Expected game length under min/max objectives for question 2.
- Fit the heuristic tables to the exact values instead of rollouts.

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
| Random vs competent | ~72–73% win rate for expectiminimax vs Random; perfect (zero-sum) play gets 74.1%. Best response to Random not solved yet. |
| Competent vs perfect | Perfect play beats Expectiminimax(2) 51.35% ±0.16 and Expectiminimax(0) 53.4%; depth 2 picks the perfect move 85% of the time. The first player wins 50.74% under perfect play. |
| Collaboration limit | 94.6% (A starts) / 94.2% (B starts). The zero-sum heuristics get 77–81% when collaborating, mostly because they play B's role badly; tables fitted to the collaborative values get 91.5% at depth 0. |
