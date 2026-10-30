//! Fixed set of matchups for measuring changes to the game tree search.
//! Run with `cargo run --release --example search_bench [games_multiplier]`.

use struggle_core::games::struggle::{
    matches::play_match,
    players::{
        expectiminimax, expectiminimax_mvp, handcrafted_expectiminimax, RandomPlayer,
        ScoreMovePlayer, StrugglePlayer,
    },
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn run<A: StrugglePlayer, B: StrugglePlayer>(a: A, b: B, games: u32) {
    let start = std::time::Instant::now();
    let result = play_match(&a, &b, 0..games / 2);
    let elapsed = start.elapsed();

    println!(
        "{:<29} {:<29} {:>8} {:>7.2}% ±{:<5.2} {:>7.1} {:>10.1} {:>11.1}% {:>7.1}s",
        a.name(),
        b.name(),
        result.games,
        result.a_win_rate * 100.0,
        result.margin * 100.0,
        result.avg_turns,
        result.a_evals_per_turn,
        result.split_pairs * 100.0,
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
        "{:<29} {:<29} {:>8} {:>8} {:>6} {:>7} {:>10} {:>12} {:>8}",
        "Player A", "Player B", "games", "A wins", "95% CI", "turns", "evals/turn", "split pairs", "time"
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

    run(handcrafted_expectiminimax(0), RandomPlayer, g(1_000_000));
    run(handcrafted_expectiminimax(1), RandomPlayer, g(1_000_000));
    run(handcrafted_expectiminimax(2), RandomPlayer, g(200_000));
    run(expectiminimax(2), handcrafted_expectiminimax(2), g(200_000));

    run(expectiminimax_mvp(0), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(1), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(2), RandomPlayer, g(200_000));
}
