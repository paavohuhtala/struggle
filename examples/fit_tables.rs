//! Fits the table heuristic (`common/tables.rs`) to rollout values of sibling moves, and plays it
//! against the default heuristic.
//!
//! - `fit_tables fit <out> [decisions] [rollouts] [policy weights] [seed]`: samples decisions from
//!   depth-1 self-play and scores each move with depth-0 rollouts, both using the policy heuristic
//!   (the default heuristic, or the table heuristic with the given weights), then fits the weights.
//! - `fit_tables play <weights> [depth] [pairs] [first seed]`: plays the table heuristic vs the default.

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use struggle_core::games::struggle::{
    board::Board,
    matches::play_match,
    players::{default_heuristic, GameContext, GameTreePlayer},
    tables::{side_table_features, table_features, table_heuristic, TABLE_FEATURES},
    PlayerColor,
};


#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Weights = [f64; TABLE_FEATURES];

/// Own and enemy features separately, for models that know whose turn is next.
fn table_features_split(board: &Board, player: PlayerColor, enemy: PlayerColor) -> Vec<f64> {
    let own = side_table_features(board, player, enemy);
    let theirs = side_table_features(board, enemy, player);
    own.into_iter().chain(theirs).collect()
}

const VALIDATION_SEEDS: u32 = 3_000_000_000;

fn heuristic(weights: Option<Weights>) -> impl Fn(&Board, PlayerColor, PlayerColor) -> f64 + Clone + Send + Sync {
    move |board, player, enemy| match &weights {
        Some(w) => table_heuristic(w, board, player, enemy),
        None => default_heuristic(board, player, enemy),
    }
}

fn load(path: &str) -> Weights {
    let text = std::fs::read_to_string(path).unwrap();
    let values = text.split_whitespace().map(|s| s.parse().unwrap()).collect::<Vec<f64>>();
    values.try_into().expect("wrong number of weights")
}

fn choose<F: Fn(&Board, PlayerColor, PlayerColor) -> f64>(
    player: &mut GameTreePlayer<F>,
    board: &Board,
    current: PlayerColor,
    other: PlayerColor,
    dice: u8,
) -> usize {
    let moves = board.get_moves(dice, current, other);
    if moves.len() == 1 {
        return 0;
    }
    let ctx = GameContext {
        current_player: current,
        other_player: other,
        dice,
    };
    let scores = player.score_moves(&ctx, board, &moves);
    (0..scores.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap()
}

struct Decision {
    board: Board,
    current: PlayerColor,
    other: PlayerColor,
    dice: u8,
}

/// Samples every 8th decision with more than one legal move from one self-play game.
fn sample_decisions(seed: u64, weights: Option<Weights>) -> Vec<Decision> {
    let rng = &mut SmallRng::seed_from_u64(seed);
    let mut policy = GameTreePlayer::new(heuristic(weights), 1, "Policy");
    let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
    let (mut current, mut other) = (PlayerColor::Red, PlayerColor::Yellow);
    let mut decisions = Vec::new();
    let mut count = 0;

    while board.get_winner().is_none() {
        let dice = rng.gen_range(1..=6);
        let moves = board.get_moves(dice, current, other);
        if moves.len() > 1 {
            count += 1;
            if count % 8 == 0 {
                decisions.push(Decision {
                    board: board.clone(),
                    current,
                    other,
                    dice,
                });
            }
        }
        let i = choose(&mut policy, &board, current, other, dice);
        board.perform_move(current, &moves[i]);
        if dice != 6 {
            std::mem::swap(&mut current, &mut other);
        }
    }

    decisions
}

/// Win rate of `player` after each legal move, from rollouts that share their dice across moves.
fn move_values(id: u64, d: &Decision, rollouts: u32, weights: Option<Weights>) -> Vec<(f64, Board)> {
    let moves = d.board.get_moves(d.dice, d.current, d.other);
    let next = if d.dice == 6 { d.current } else { d.other };
    let mut policy = GameTreePlayer::new(heuristic(weights), 0, "Rollout");

    moves
        .iter()
        .map(|mov| {
            let after = d.board.with_move(d.current, mov).into_owned();
            if after.get_winner().is_some() {
                return (1.0, after);
            }
            let mut wins = 0;
            for k in 0..rollouts as u64 {
                let rng = &mut SmallRng::seed_from_u64(id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k);
                let mut board = after.clone();
                let (mut current, mut other) = if next == d.current {
                    (d.current, d.other)
                } else {
                    (d.other, d.current)
                };
                let winner = loop {
                    if let Some(winner) = board.get_winner() {
                        break winner;
                    }
                    let dice = rng.gen_range(1..=6);
                    let moves = board.get_moves(dice, current, other);
                    let i = choose(&mut policy, &board, current, other, dice);
                    board.perform_move(current, &moves[i]);
                    if dice != 6 {
                        std::mem::swap(&mut current, &mut other);
                    }
                };
                if winner == d.current {
                    wins += 1;
                }
            }
            (wins as f64 / rollouts as f64, after)
        })
        .collect()
}

/// Rows of sibling-centered features and values for one decision.
struct Rows {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
}

fn center(values: &[(f64, Board)], d: &Decision, extract: impl Fn(&Board) -> Vec<f64>) -> Rows {
    let features = values.iter().map(|(_, b)| extract(b)).collect::<Vec<_>>();
    let m = values.len() as f64;
    let k = features[0].len();
    let mean_y = values.iter().map(|(v, _)| v).sum::<f64>() / m;
    let mean_x = (0..k).map(|c| features.iter().map(|f| f[c]).sum::<f64>() / m).collect::<Vec<_>>();
    let _ = d;
    Rows {
        x: features
            .iter()
            .map(|f| f.iter().zip(&mean_x).map(|(a, b)| a - b).collect())
            .collect(),
        y: values.iter().map(|(v, _)| v - mean_y).collect(),
    }
}

/// Ridge regression without intercept on the rows. `lambda` is relative to the mean diagonal.
fn fit(rows: &[&Rows], lambda: f64) -> Vec<f64> {
    let k = rows[0].x[0].len();
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for r in rows {
        for (xi, yi) in r.x.iter().zip(&r.y) {
            let nonzero = (0..k).filter(|&c| xi[c] != 0.0).collect::<Vec<_>>();
            for &i in &nonzero {
                b[i] += xi[i] * yi;
                for &j in &nonzero {
                    a[i * k + j] += xi[i] * xi[j];
                }
            }
        }
    }
    let mean_diag = (0..k).map(|i| a[i * k + i]).sum::<f64>() / k as f64;
    for i in 0..k {
        a[i * k + i] += lambda * mean_diag + 1e-12;
    }
    solve(a, b, k)
}

fn r_squared(rows: &[&Rows], w: &[f64]) -> f64 {
    let (mut total, mut residual) = (0.0, 0.0);
    for r in rows {
        for (xi, yi) in r.x.iter().zip(&r.y) {
            let p: f64 = xi.iter().zip(w).map(|(a, b)| a * b).sum();
            total += yi * yi;
            residual += (yi - p).powi(2);
        }
    }
    1.0 - residual / total
}

fn solve(mut a: Vec<f64>, mut b: Vec<f64>, k: usize) -> Vec<f64> {
    for col in 0..k {
        let pivot = (col..k)
            .max_by(|&i, &j| a[i * k + col].abs().total_cmp(&a[j * k + col].abs()))
            .unwrap();
        for c in 0..k {
            a.swap(col * k + c, pivot * k + c);
        }
        b.swap(col, pivot);
        for row in col + 1..k {
            let factor = a[row * k + col] / a[col * k + col];
            for c in col..k {
                a[row * k + c] -= factor * a[col * k + c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let sum: f64 = (row + 1..k).map(|c| a[row * k + c] * x[c]).sum();
        x[row] = (b[row] - sum) / a[row * k + row];
    }
    x
}

fn play(weights: Weights, depth: u8, pairs: u32, seeds: u32) {
    let candidate = GameTreePlayer::new(heuristic(Some(weights)), depth, "Tables");
    let baseline = GameTreePlayer::new(default_heuristic, depth, "Expectiminimax");
    let start = std::time::Instant::now();
    let result = play_match(&candidate, &baseline, seeds..seeds + pairs);
    println!(
        "tables vs default at depth {depth}: {:.2}% ±{:.2} ({} games, {:.1}s)",
        result.a_win_rate * 100.0,
        result.margin * 100.0,
        result.games,
        start.elapsed().as_secs_f64()
    );
}

fn fit_command(out: &str, wanted: usize, rollouts: u32, policy: Option<Weights>, seed: u64) {
    let start = std::time::Instant::now();
    let decisions = (0..)
        .map(|game| sample_decisions(seed + game, policy))
        .flatten()
        .take(wanted)
        .collect::<Vec<_>>();

    let evaluated = decisions
        .par_iter()
        .enumerate()
        .map(|(id, d)| {
            let values = move_values(seed ^ id as u64, d, rollouts, policy);
            let tables = center(&values, d, |b| table_features(b, d.current, d.other).to_vec());
            let default = center(&values, d, |b| vec![default_heuristic(b, d.current, d.other) / 1000.0]);
            // Only decisions where the enemy moves next, so that "own" and "enemy" mean the same thing
            let split = (d.dice != 6).then(|| center(&values, d, |b| table_features_split(b, d.current, d.other)));
            (tables, default, split)
        })
        .collect::<Vec<_>>();
    println!(
        "{} decisions, {rollouts} rollouts per move ({:.1}s)",
        evaluated.len(),
        start.elapsed().as_secs_f64()
    );

    let split = |i: usize| i % 5 == 0;
    let pick = |test: bool, which: fn(&(Rows, Rows, Option<Rows>)) -> Option<&Rows>| {
        evaluated
            .iter()
            .enumerate()
            .filter(|(i, _)| split(*i) == test)
            .filter_map(|(_, e)| which(e))
            .collect::<Vec<_>>()
    };
    let (train_t, test_t) = (pick(false, |e| Some(&e.0)), pick(true, |e| Some(&e.0)));
    let (train_d, test_d) = (pick(false, |e| Some(&e.1)), pick(true, |e| Some(&e.1)));
    let (train_s, test_s) = (pick(false, |e| e.2.as_ref()), pick(true, |e| e.2.as_ref()));

    let w = fit(&train_d, 0.0);
    println!("held-out R² of sibling differences: default heuristic {:.4}", r_squared(&test_d, &w));

    let mut best = (f64::NEG_INFINITY, 0.0);
    for lambda in [1e-4, 1e-3, 1e-2, 3e-2, 1e-1] {
        let w = fit(&train_t, lambda);
        let r2 = r_squared(&test_t, &w);
        println!("tables, ridge {lambda:e}: {r2:.4}");
        if r2 > best.0 {
            best = (r2, lambda);
        }
    }

    for lambda in [1e-4, 1e-3] {
        let w = fit(&train_s, lambda);
        println!("split own/enemy tables (enemy to move), ridge {lambda:e}: {:.4}", r_squared(&test_s, &w));
    }
    // The symmetric tables on the same subset, for comparison
    let (train_ts, test_ts) = (
        pick(false, |e| e.2.as_ref().map(|_| &e.0)),
        pick(true, |e| e.2.as_ref().map(|_| &e.0)),
    );
    let w = fit(&train_ts, 1e-4);
    println!("symmetric tables on the same subset: {:.4}", r_squared(&test_ts, &w));

    let all = train_t.iter().chain(&test_t).copied().collect::<Vec<_>>();
    let w = fit(&all, best.1);
    let text = w.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join("\n");
    std::fs::write(out, text).unwrap();
    println!("wrote {out} (ridge {:e})", best.1);
}

pub fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = |i: usize| args.get(i).map(String::as_str);

    match arg(0) {
        Some("fit") => fit_command(
            arg(1).unwrap(),
            arg(2).map_or(50_000, |s| s.parse().unwrap()),
            arg(3).map_or(1000, |s| s.parse().unwrap()),
            arg(4).filter(|s| *s != "default").map(load),
            arg(5).map_or(10_000_000, |s| s.parse().unwrap()),
        ),
        Some("play") => play(
            load(arg(1).unwrap()),
            arg(2).map_or(1, |s| s.parse().unwrap()),
            arg(3).map_or(100_000, |s| s.parse().unwrap()),
            arg(4).map_or(VALIDATION_SEEDS, |s| s.parse().unwrap()),
        ),
        _ => panic!("Unknown command, see the doc comment for usage"),
    }
}
