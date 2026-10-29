//! Fixed set of matchups for measuring changes to the game tree search.
//! Run with `cargo run --release --example search_bench [games_multiplier]`.

use rayon::prelude::*;
use struggle_core::{
    game::{play_game, CreateGame, IntoGameStats},
    games::struggle::{
        players::{expectiminimax, expectiminimax_mvp, RandomPlayer, ScoreMovePlayer, StrugglePlayer},
        PlayerColor, StruggleGame,
    },
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn wilson_score(p_hat: f64, samples: u64) -> (f64, f64) {
    let z: f64 = 1.96;
    let n = samples as f64;
    let a = p_hat + z * z / (2.0 * n);
    let b = z * ((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n).sqrt();
    let c = 1.0 + z * z / n;
    ((a - b) / c, (a + b) / c)
}

fn run<A: StrugglePlayer, B: StrugglePlayer>(a: A, b: B, games: u32) {
    let start = std::time::Instant::now();

    let results = (0..games)
        .into_par_iter()
        .with_min_len(16)
        .map(|_| {
            let mut game = StruggleGame::create_game(
                (PlayerColor::Red, a.clone()),
                (PlayerColor::Yellow, b.clone()),
                true,
            );
            let winner = play_game(&mut game);
            (winner == PlayerColor::Red, game.into_stats().unwrap())
        })
        .collect::<Vec<_>>();

    let elapsed = start.elapsed();
    let n = results.len() as f64;
    let wins = results.iter().filter(|(won, _)| *won).count();
    let p = wins as f64 / n;
    let (lo, hi) = wilson_score(p, games as u64);
    let avg_len = results.iter().map(|(_, s)| s.turns as f64).sum::<f64>() / n;
    let evals_per_turn = results
        .iter()
        .map(|(_, s)| s.expectiminimax_evals[0] as f64 / s.turns_per_player[0] as f64)
        .sum::<f64>()
        / n;

    println!(
        "{:<26} {:<16} {:>8} {:>7.2}% [{:>5.2}, {:>5.2}] {:>7.1} {:>10.1} {:>8.1}s",
        a.name(),
        b.name(),
        games,
        p * 100.0,
        lo * 100.0,
        hi * 100.0,
        avg_len,
        evals_per_turn,
        elapsed.as_secs_f64()
    );
}

pub fn main() {
    let multiplier: f64 = std::env::args()
        .nth(1)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1.0);
    let g = |n: u32| (n as f64 * multiplier) as u32;

    println!(
        "{:<26} {:<16} {:>8} {:>8} {:>14} {:>7} {:>10} {:>9}",
        "Player A", "Player B", "games", "A wins", "95% CI", "turns", "evals/turn", "time"
    );

    // Depth 0 doesn't recurse, so it serves as a control
    run(expectiminimax(0), RandomPlayer, g(1_000_000));
    run(expectiminimax(1), RandomPlayer, g(1_000_000));
    run(expectiminimax(2), RandomPlayer, g(200_000));
    run(expectiminimax(3), RandomPlayer, g(20_000));

    run(expectiminimax(0), ScoreMovePlayer, g(1_000_000));
    run(expectiminimax(1), ScoreMovePlayer, g(1_000_000));
    run(expectiminimax(2), ScoreMovePlayer, g(200_000));

    run(expectiminimax(1), expectiminimax(0), g(1_000_000));
    run(expectiminimax(2), expectiminimax(0), g(200_000));
    run(expectiminimax(2), expectiminimax(1), g(200_000));

    run(expectiminimax_mvp(0), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(1), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(2), RandomPlayer, g(200_000));
}
