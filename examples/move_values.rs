//! Estimates the value of each candidate move in sampled decisions with Monte Carlo rollouts,
//! and measures where the default heuristic's choices lose win probability.
//! Rollouts of sibling moves share their dice, so differences between siblings are low-noise.
//! Run with `cargo run --release --example move_values [decisions] [rollouts]`.

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use struggle_core::games::struggle::{
    board::{Board, StruggleMove},
    players::{default_heuristic, GameContext, GameTreePlayer},
    PlayerColor,
};

#[path = "common/features.rs"]
mod common;
use common::{features, FEATURE_NAMES};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

type Player = GameTreePlayer<fn(&Board, PlayerColor, PlayerColor) -> f64>;

fn player(depth: u8) -> Player {
    GameTreePlayer::new(default_heuristic, depth, "Expectiminimax")
}

fn choose(player: &mut Player, board: &Board, current: PlayerColor, other: PlayerColor, dice: u8) -> usize {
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

/// Plays the game to the end with `to_move` moving first, and returns the winner.
fn rollout(board: &Board, to_move: PlayerColor, rng: &mut SmallRng, policy: &mut Player) -> PlayerColor {
    let mut board = board.clone();
    let mut current = to_move;
    let mut other = if to_move == board.players.0 { board.players.1 } else { board.players.0 };

    loop {
        if let Some(winner) = board.get_winner() {
            return winner;
        }
        let dice = rng.gen_range(1..=6);
        let moves = board.get_moves(dice, current, other);
        let i = choose(policy, &board, current, other, dice);
        board.perform_move(current, &moves[i]);
        if dice != 6 {
            std::mem::swap(&mut current, &mut other);
        }
    }
}

struct Decision {
    board: Board,
    current: PlayerColor,
    other: PlayerColor,
    dice: u8,
}

/// Samples decisions with more than one legal move from self-play at depth 1.
fn sample_decisions(game: u64, sample_every: u32) -> Vec<Decision> {
    let rng = &mut SmallRng::seed_from_u64(game);
    let mut policy = player(1);
    let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
    let (mut current, mut other) = (PlayerColor::Red, PlayerColor::Yellow);
    let mut decisions = Vec::new();
    let mut count = 0;

    while board.get_winner().is_none() {
        let dice = rng.gen_range(1..=6);
        let moves = board.get_moves(dice, current, other);
        if moves.len() > 1 {
            count += 1;
            if count % sample_every == 0 {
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

fn kind(mov: &StruggleMove) -> &'static str {
    match mov {
        StruggleMove::AddNewPiece { eats: false } => "enter",
        StruggleMove::AddNewPiece { eats: true } => "enter+eat",
        StruggleMove::MovePiece { eats: true, .. } => "eat",
        StruggleMove::MovePiece { eats: false, .. } => "move",
        StruggleMove::MoveToGoal { .. } => "to_goal",
        StruggleMove::MoveInGoal { .. } => "in_goal",
        StruggleMove::SkipTurn => "skip",
    }
}

struct Evaluated {
    /// For moves of a board piece: the piece's distance to the goal entrance before the move
    distances: Vec<Option<u8>>,
    values: Vec<f64>,
    /// Values from the even and odd rollouts separately, for estimating noise
    halves: Vec<[f64; 2]>,
    kinds: Vec<&'static str>,
    features: Vec<[f64; 15]>,
    choice: [usize; 2],
}

fn evaluate(id: u64, decision: &Decision, rollouts: u32) -> Evaluated {
    let Decision { board, current, other, dice } = decision;
    let moves = board.get_moves(*dice, *current, *other);
    let next = if *dice == 6 { *current } else { *other };
    let mut policy = player(0);

    let halves = moves
        .iter()
        .map(|mov| {
            let after = board.with_move(*current, mov);
            if after.get_winner().is_some() {
                return [1.0; 2];
            }
            let mut wins = [0u32; 2];
            for k in 0..rollouts as u64 {
                let rng = &mut SmallRng::seed_from_u64(id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k);
                if rollout(&after, next, rng, &mut policy) == *current {
                    wins[(k % 2) as usize] += 1;
                }
            }
            wins.map(|w| w as f64 / (rollouts / 2) as f64)
        })
        .collect::<Vec<_>>();

    Evaluated {
        values: halves.iter().map(|[a, b]| (a + b) / 2.0).collect(),
        halves,
        kinds: moves.iter().map(kind).collect(),
        distances: moves
            .iter()
            .map(|mov| match mov {
                StruggleMove::MovePiece { from, eats: false, .. } => {
                    Some(board.distance_to_goal_entrance(*current, *from))
                }
                _ => None,
            })
            .collect(),
        features: moves
            .iter()
            .map(|mov| features(&board.with_move(*current, mov), *current, *other, *dice == 6))
            .collect(),
        choice: [0, 1].map(|depth| choose(&mut player(depth), board, *current, *other, *dice)),
    }
}

/// Least squares without intercept. Returns the fraction of variance explained and the weights.
fn r_squared(x: &[Vec<f64>], y: &[f64]) -> (f64, Vec<f64>) {
    let k = x[0].len();
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for (xi, yi) in x.iter().zip(y) {
        for i in 0..k {
            b[i] += xi[i] * yi;
            for j in 0..k {
                a[i * k + j] += xi[i] * xi[j];
            }
        }
    }
    // Small ridge term for columns that are constant within decisions
    for i in 0..k {
        a[i * k + i] += 1e-9;
    }
    let w = solve(a, b, k);
    let total: f64 = y.iter().map(|v| v * v).sum();
    let residual: f64 = x
        .iter()
        .zip(y)
        .map(|(xi, yi)| (yi - xi.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>()).powi(2))
        .sum();
    (1.0 - residual / total, w)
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

pub fn main() {
    let mut args = std::env::args().skip(1);
    let wanted: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(20_000);
    let rollouts: u32 = args.next().map(|s| s.parse().unwrap()).unwrap_or(200);
    let start = std::time::Instant::now();

    let decisions = (0..)
        .step_by(1)
        .map(|game| sample_decisions(1_000_000 + game, 8))
        .flatten()
        .take(wanted)
        .collect::<Vec<_>>();

    let evaluated = decisions
        .par_iter()
        .enumerate()
        .map(|(id, d)| evaluate(id as u64, d, rollouts))
        .collect::<Vec<_>>();
    println!(
        "{} decisions, {rollouts} rollouts per move ({:.1}s)\n",
        evaluated.len(),
        start.elapsed().as_secs_f64()
    );

    // Regret: win probability lost vs the best move by the rollout estimate
    let regret = |e: &Evaluated, i: usize| e.values.iter().copied().fold(0.0, f64::max) - e.values[i];
    let n = evaluated.len() as f64;
    for (label, depth) in [("depth 0", 0), ("depth 1", 1)] {
        let total: f64 = evaluated.iter().map(|e| regret(e, e.choice[depth])).sum();
        let agree = evaluated
            .iter()
            .filter(|e| regret(e, e.choice[depth]) == 0.0)
            .count() as f64;
        println!(
            "{label}: mean regret {:.3} points per decision, picks the rollout-best move in {:.1}%",
            total / n * 100.0,
            agree / n * 100.0
        );
    }
    let random: f64 = evaluated
        .iter()
        .map(|e| (0..e.values.len()).map(|i| regret(e, i)).sum::<f64>() / e.values.len() as f64)
        .sum();
    println!("random:  mean regret {:.3} points per decision", random / n * 100.0);

    // Where depth 1 loses: by (chosen kind, rollout-best kind)
    let mut by_kind: FxHashMap<(&str, &str), (f64, u32)> = FxHashMap::default();
    for e in &evaluated {
        let best = (0..e.values.len())
            .max_by(|&a, &b| e.values[a].total_cmp(&e.values[b]))
            .unwrap();
        let r = regret(e, e.choice[1]);
        if r > 0.0 {
            let entry = by_kind.entry((e.kinds[e.choice[1]], e.kinds[best])).or_default();
            entry.0 += r;
            entry.1 += 1;
        }
    }
    let mut by_kind = by_kind.into_iter().collect::<Vec<_>>();
    by_kind.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    println!("\ndepth 1 regret by (chosen, rollout-best) move kind:");
    println!("{:<12} {:<12} {:>10} {:>8} {:>10}", "chosen", "best", "share", "count", "mean");
    let total_regret: f64 = by_kind.iter().map(|(_, (r, _))| r).sum();
    for ((chosen, best), (r, count)) in by_kind.iter().take(12) {
        println!(
            "{chosen:<12} {best:<12} {:>9.1}% {count:>8} {:>9.2}pt",
            r / total_regret * 100.0,
            r / *count as f64 * 100.0
        );
    }

    // In decisions between plain moves of two pieces: does the best move use the front or rear piece?
    let mut stats = [[0.0; 2]; 2]; // [chosen rear?][best rear?] -> regret sum, plus counts below
    let mut counts = [[0u32; 2]; 2];
    for e in &evaluated {
        if e.distances.len() != 2 || e.distances.iter().any(Option::is_none) {
            continue;
        }
        let d = [e.distances[0].unwrap(), e.distances[1].unwrap()];
        if d[0] == d[1] {
            continue;
        }
        let rear = if d[0] > d[1] { 0 } else { 1 };
        let best = if e.values[0] >= e.values[1] { 0 } else { 1 };
        let chosen = e.choice[1];
        let (c, b) = ((chosen == rear) as usize, (best == rear) as usize);
        stats[c][b] += regret(e, chosen);
        counts[c][b] += 1;
    }
    println!("
depth 1 in two-piece move decisions (count, total regret in points):");
    for (c, cname) in ["front", "rear"].iter().enumerate() {
        for (b, bname) in ["front", "rear"].iter().enumerate() {
            println!("chosen {cname:<5} best {bname:<5} {:>7} {:>9.1}", counts[c][b], stats[c][b] * 100.0);
        }
    }

    // Which features explain the differences between sibling moves beyond the heuristic
    let mut x = Vec::new();
    let mut y = Vec::new();
    for e in &evaluated {
        let m = e.values.len() as f64;
        let mean_value = e.values.iter().sum::<f64>() / m;
        let mean_features: [f64; 15] =
            std::array::from_fn(|c| e.features.iter().map(|f| f[c]).sum::<f64>() / m);
        for (v, f) in e.values.iter().zip(&e.features) {
            y.push(v - mean_value);
            x.push(std::array::from_fn::<f64, 15, _>(|c| f[c] - mean_features[c]));
        }
    }
    let columns = |cs: &[usize]| x.iter().map(|f| cs.iter().map(|&c| f[c]).collect()).collect::<Vec<Vec<f64>>>();

    // Split-half reliability of the sibling differences, i.e. the R² a perfect predictor could reach
    let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
    for e in &evaluated {
        let m = e.values.len() as f64;
        let mean = [0, 1].map(|h| e.halves.iter().map(|v| v[h]).sum::<f64>() / m);
        for v in &e.halves {
            let (a, b) = (v[0] - mean[0], v[1] - mean[1]);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
    }
    let r = ab / (aa * bb).sqrt();
    println!("
split-half reliability of sibling differences: {:.4}", 2.0 * r / (1.0 + r));

    // Weights are also shown in heuristic points per unit of the feature (the heuristic feature is
    // the default heuristic / 1000)
    let (base, _) = r_squared(&columns(&[0]), &y);
    println!("sibling value differences explained by the heuristic: R² {:.4}", base);
    println!("{:<22} {:>10} {:>12}", "added feature", "Δ R²", "points/unit");
    for c in 2..15 {
        let (r2, w) = r_squared(&columns(&[0, c]), &y);
        println!("{:<22} {:>10.4} {:>12.1}", FEATURE_NAMES[c], r2 - base, w[1] / w[0] * 1000.0);
    }
    for set in [
        &[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13][..],
        &[0, 4, 9, 12, 5][..],
        &[0, 4, 9][..],
    ] {
        let (r2, w) = r_squared(&columns(set), &y);
        let names = set[1..]
            .iter()
            .zip(&w[1..])
            .map(|(c, wc)| format!("{} {:.1}", FEATURE_NAMES[*c], wc / w[0] * 1000.0))
            .collect::<Vec<_>>();
        println!("Δ R² {:.4}: {}", r2 - base, names.join(", "));
    }
}
