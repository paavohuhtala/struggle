//! Games where both players help player A win, using the exact collaborative values saved by
//! `cargo run --release --example solve collaborate 0 solved/collaborate.bin 0`.
//!
//! - `collaborate compare [games_multiplier] [weights...]`: plays heuristic collaboration (both
//!   players maximize A's heuristic score) against perfect collaboration, including the
//!   collaborative tables in the given weight files.
//! - `collaborate fit <out> [decisions] [policy weights] [seed]`: samples decisions from depth-0
//!   collaborative play with the policy heuristic (the learned zero-sum heuristic by default),
//!   and fits collaborative tables to the exact values of the moves.

use std::time::Instant;

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use struggle_core::games::struggle::{
    board::{Board, StruggleMove},
    players::handcrafted_heuristic,
    solver::{Solution, State},
    tables::{learned_heuristic, side_table_features, TABLE_FEATURES},
    PlayerColor,
};

#[path = "common/ridge.rs"]
mod ridge;
use ridge::{center, fit, r_squared, Rows};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const A: PlayerColor = PlayerColor::Red;
const B: PlayerColor = PlayerColor::Yellow;
const VALUES: &str = "solved/collaborate.bin";

fn opponent(player: PlayerColor) -> PlayerColor {
    if player == A {
        B
    } else {
        A
    }
}

/// A's exact win probability after `player` makes `mov`.
fn exact_move_value(solution: &Solution, board: &Board, player: PlayerColor, dice: u8, mov: &StruggleMove) -> f32 {
    let after = board.with_move(player, mov);
    match after.get_winner() {
        Some(winner) => (winner == A) as u8 as f32,
        None => {
            let next = if dice == 6 { player } else { opponent(player) };
            solution.collaborative_value(State::from_board(&after, next), next == A)
        }
    }
}

/// A's and B's table features, each from its own side's point of view. With `split`, the
/// features go to a separate block depending on who moves next.
fn collaborative_features(board: &Board, next: PlayerColor, split: bool) -> Vec<f64> {
    let mut x = vec![0.0; 2 * TABLE_FEATURES * (1 + split as usize)];
    let offset = if split && next == B { 2 * TABLE_FEATURES } else { 0 };
    x[offset..offset + TABLE_FEATURES].copy_from_slice(&side_table_features(board, A, B));
    x[offset + TABLE_FEATURES..offset + 2 * TABLE_FEATURES].copy_from_slice(&side_table_features(board, B, A));
    x
}

/// A's score for a position with `next` to move.
#[derive(Clone, Copy)]
enum Heuristic {
    ZeroSum(fn(&Board, PlayerColor, PlayerColor) -> f64),
    Tables(&'static [f64]),
}

impl Heuristic {
    fn eval(self, board: &Board, next: PlayerColor) -> f64 {
        match self {
            Heuristic::ZeroSum(h) => h(board, A, B),
            Heuristic::Tables(w) => match board.get_winner() {
                Some(winner) if winner == A => 1e10,
                Some(_) => -1e10,
                None => {
                    let split = w.len() == 4 * TABLE_FEATURES;
                    collaborative_features(board, next, split).iter().zip(w).map(|(x, w)| x * w).sum()
                }
            },
        }
    }
}

/// Expectimax where every player maximizes A's heuristic score.
fn search(h: Heuristic, board: &Board, mover: PlayerColor, depth: u8) -> f64 {
    if depth == 0 || board.get_winner().is_some() {
        return h.eval(board, mover);
    }
    let mut sum = 0.0;
    for dice in 1..=6 {
        let next = if dice == 6 { mover } else { opponent(mover) };
        sum += board
            .get_moves(dice, mover, opponent(mover))
            .iter()
            .map(|m| search(h, &board.with_move(mover, m), next, depth - 1))
            .fold(f64::MIN, f64::max);
    }
    sum / 6.0
}

#[derive(Clone, Copy)]
enum Policy {
    Random,
    Perfect,
    Search(Heuristic, u8, &'static str),
}

impl Policy {
    fn name(self) -> String {
        match self {
            Policy::Random => "Random".into(),
            Policy::Perfect => "Perfect".into(),
            Policy::Search(_, depth, name) => format!("{name}({depth})"),
        }
    }

    fn choose(self, solution: &Solution, board: &Board, player: PlayerColor, dice: u8, moves: &[StruggleMove], rng: &mut SmallRng) -> usize {
        if moves.len() == 1 {
            return 0;
        }
        let best_by = |value: &dyn Fn(&StruggleMove) -> f64| {
            (0..moves.len()).max_by(|&x, &y| value(&moves[x]).total_cmp(&value(&moves[y]))).unwrap()
        };
        match self {
            Policy::Random => rng.gen_range(0..moves.len()),
            Policy::Perfect => best_by(&|m| exact_move_value(solution, board, player, dice, m) as f64),
            Policy::Search(h, depth, _) => {
                let next = if dice == 6 { player } else { opponent(player) };
                best_by(&|m| search(h, &board.with_move(player, m), next, depth))
            }
        }
    }
}

struct GameResult {
    a_won: bool,
    turns: u32,
}

/// Plays one game and calls `decision` for each position with a choice. Even seeds have A
/// starting, odd seeds B.
fn play(
    solution: &Solution,
    policy_a: Policy,
    policy_b: Policy,
    seed: u64,
    mut decision: impl FnMut(&Board, PlayerColor, u8, &[StruggleMove]),
) -> GameResult {
    let rng = &mut SmallRng::seed_from_u64(seed);
    let mut board = Board::new(A, B);
    let mut current = if seed % 2 == 0 { A } else { B };
    let mut turns = 0;

    while board.get_winner().is_none() {
        let dice = rng.gen_range(1..=6);
        let moves = board.get_moves(dice, current, opponent(current));
        if moves.len() > 1 {
            decision(&board, current, dice, &moves);
        }
        let policy = if current == A { policy_a } else { policy_b };
        let i = policy.choose(solution, &board, current, dice, &moves, rng);
        board.perform_move(current, &moves[i]);
        turns += 1;
        if dice != 6 {
            current = opponent(current);
        }
    }

    GameResult { a_won: board.get_winner() == Some(A), turns }
}

fn load_weights(path: &str) -> &'static [f64] {
    let text = std::fs::read_to_string(path).unwrap();
    let w: Vec<f64> = text.split_whitespace().map(|s| s.parse().unwrap()).collect();
    assert!(w.len() == 2 * TABLE_FEATURES || w.len() == 4 * TABLE_FEATURES, "wrong number of weights");
    Vec::leak(w)
}

fn compare(solution: &Solution, multiplier: f64, weights: &[String]) {
    let g = |n: u64| (n as f64 * multiplier) as u64;
    let exact = [true, false].map(|a_starts| solution.collaborative_value(State::INITIAL, a_starts));
    println!(
        "A's exact win probability: {:.4}% if A starts, {:.4}% if B starts, {:.4}% on average",
        exact[0] * 100.0,
        exact[1] * 100.0,
        (exact[0] + exact[1]) * 50.0
    );

    let learned = Heuristic::ZeroSum(learned_heuristic);
    let both = |p: Policy, games: u64| (p, p, games);
    let mut matchups = vec![
        both(Policy::Random, g(1_000_000)),
        both(Policy::Perfect, g(1_000_000)),
        both(Policy::Search(learned, 0, "Learned"), g(1_000_000)),
        both(Policy::Search(learned, 1, "Learned"), g(200_000)),
        both(Policy::Search(learned, 2, "Learned"), g(40_000)),
        both(Policy::Search(Heuristic::ZeroSum(handcrafted_heuristic), 0, "Handcrafted"), g(1_000_000)),
        both(Policy::Search(Heuristic::ZeroSum(handcrafted_heuristic), 2, "Handcrafted"), g(40_000)),
        (Policy::Perfect, Policy::Random, g(1_000_000)),
        (Policy::Random, Policy::Perfect, g(1_000_000)),
        (Policy::Perfect, Policy::Search(learned, 0, "Learned"), g(1_000_000)),
        (Policy::Search(learned, 0, "Learned"), Policy::Perfect, g(1_000_000)),
        (Policy::Perfect, Policy::Search(learned, 2, "Learned"), g(40_000)),
        (Policy::Search(learned, 2, "Learned"), Policy::Perfect, g(40_000)),
    ];
    for path in weights {
        let name: &'static str = String::leak(
            std::path::Path::new(path).file_stem().unwrap().to_string_lossy().into_owned(),
        );
        let h = Heuristic::Tables(load_weights(path));
        matchups.push(both(Policy::Search(h, 0, name), g(1_000_000)));
        matchups.push(both(Policy::Search(h, 1, name), g(200_000)));
        matchups.push(both(Policy::Search(h, 2, name), g(20_000)));
        matchups.push((Policy::Perfect, Policy::Search(h, 0, name), g(1_000_000)));
        matchups.push((Policy::Search(h, 0, name), Policy::Perfect, g(1_000_000)));
    }

    // Positions with a choice from perfect collaborative play
    let decisions: Vec<(Board, PlayerColor, u8)> = (0..g(20_000))
        .into_par_iter()
        .flat_map_iter(|seed| {
            let mut decisions = vec![];
            play(solution, Policy::Perfect, Policy::Perfect, seed, |board, player, dice, _| {
                decisions.push((board.clone(), player, dice))
            });
            decisions
        })
        .collect();
    println!("{} decisions with a choice from perfect collaborative play\n", decisions.len());
    println!(
        "{:<20} {:<20} {:>8} {:>9} {:>7} {:>10} {:>12} {:>7}",
        "A", "B", "games", "A wins", "95% CI", "turns", "same move", "time"
    );

    for (policy_a, policy_b, games) in matchups {
        let start = Instant::now();
        let results: Vec<GameResult> = (0..games)
            .into_par_iter()
            .map(|seed| play(solution, policy_a, policy_b, seed, |_, _, _, _| {}))
            .collect();
        let n = results.len() as f64;
        let wins = results.iter().filter(|r| r.a_won).count() as f64 / n;
        let turns = results.iter().map(|r| r.turns as f64).sum::<f64>() / n;

        let agree = decisions
            .par_iter()
            .enumerate()
            .filter(|(i, (board, player, dice))| {
                let rng = &mut SmallRng::seed_from_u64(*i as u64);
                let moves = board.get_moves(*dice, *player, opponent(*player));
                let policy = if *player == A { policy_a } else { policy_b };
                let values: Vec<f32> = moves.iter().map(|m| exact_move_value(solution, board, *player, *dice, m)).collect();
                let best = values.iter().copied().fold(f32::MIN, f32::max);
                values[policy.choose(solution, board, *player, *dice, &moves, rng)] >= best - 1e-6
            })
            .count() as f64
            / decisions.len() as f64;

        println!(
            "{:<20} {:<20} {:>8} {:>8.2}% ±{:<5.2} {:>10.1} {:>11.1}% {:>6.1}s",
            policy_a.name(),
            policy_b.name(),
            games,
            wins * 100.0,
            196.0 * (wins * (1.0 - wins) / n).sqrt(),
            turns,
            agree * 100.0,
            start.elapsed().as_secs_f64(),
        );
    }
}

fn fit_command(solution: &Solution, out: &str, wanted: usize, policy: Heuristic, seed: u64) {
    let start = Instant::now();
    let policy = Policy::Search(policy, 0, "policy");

    // Each decision: the exact value, position and next mover of each move
    let mut decisions: Vec<Vec<(f64, (Board, PlayerColor))>> = vec![];
    let mut game = seed;
    while decisions.len() < wanted {
        let batch: Vec<_> = (game..game + 1000)
            .into_par_iter()
            .flat_map_iter(|seed| {
                let mut found = vec![];
                play(solution, policy, policy, seed, |board, player, dice, moves| {
                    let next = if dice == 6 { player } else { opponent(player) };
                    found.push(
                        moves
                            .iter()
                            .map(|m| {
                                let value = exact_move_value(solution, board, player, dice, m) as f64;
                                (value, (board.with_move(player, m).into_owned(), next))
                            })
                            .collect::<Vec<_>>(),
                    );
                });
                found
            })
            .collect();
        decisions.extend(batch);
        game += 1000;
    }
    decisions.truncate(wanted);
    println!("{} decisions from {} games ({:.1}s)", decisions.len(), game - seed, start.elapsed().as_secs_f64());

    let rows = |extract: &(dyn Fn(&(Board, PlayerColor)) -> Vec<f64> + Sync)| -> Vec<Rows> {
        decisions.par_iter().map(|d| center(d, extract)).collect()
    };
    let baseline = rows(&|(b, _)| vec![learned_heuristic(b, A, B).clamp(-1.0, 2.0)]);
    let shared = rows(&|(b, next)| collaborative_features(b, *next, false));
    let split = rows(&|(b, next)| collaborative_features(b, *next, true));

    /// Every fifth decision is held out.
    fn parts(rows: &[Rows]) -> (Vec<&Rows>, Vec<&Rows>) {
        let (test, train): (Vec<_>, Vec<_>) = rows.iter().enumerate().partition(|(i, _)| i % 5 == 0);
        (train.into_iter().map(|x| x.1).collect(), test.into_iter().map(|x| x.1).collect())
    }

    let (train, test) = parts(&baseline);
    println!("held-out R² of sibling differences: learned zero-sum heuristic {:.4}", r_squared(&test, &fit(&train, 0.0)));

    let mut best = (f64::NEG_INFINITY, 0.0, false);
    for (name, rows, is_split) in [("shared", &shared, false), ("split by next mover", &split, true)] {
        let (train, test) = parts(rows);
        for lambda in [1e-5, 1e-4, 1e-3, 1e-2] {
            let r2 = r_squared(&test, &fit(&train, lambda));
            println!("{name} tables, ridge {lambda:e}: {r2:.4}");
            if r2 > best.0 {
                best = (r2, lambda, is_split);
            }
        }
    }

    let all: Vec<&Rows> = if best.2 { split.iter().collect() } else { shared.iter().collect() };
    let w = fit(&all, best.1);
    let text = w.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join("\n");
    std::fs::write(out, text).unwrap();
    println!("wrote {out} ({}, ridge {:e})", if best.2 { "split" } else { "shared" }, best.1);
}

pub fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = |i: usize| args.get(i).map(String::as_str);
    let solution = Solution::load(VALUES.as_ref()).unwrap();

    match arg(0) {
        Some("fit") => fit_command(
            &solution,
            arg(1).unwrap(),
            arg(2).map_or(200_000, |s| s.parse().unwrap()),
            arg(3).filter(|s| *s != "learned").map_or(Heuristic::ZeroSum(learned_heuristic), |p| Heuristic::Tables(load_weights(p))),
            arg(4).map_or(1_000_000, |s| s.parse().unwrap()),
        ),
        Some("compare") | None => compare(
            &solution,
            arg(1).map_or(1.0, |s| s.parse().unwrap()),
            args.get(2..).unwrap_or_default(),
        ),
        Some(other) => panic!("unknown command {other}"),
    }
}
