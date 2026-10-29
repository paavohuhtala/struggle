//! Fixed set of matchups for measuring changes to the game tree search.
//! Run with `cargo run --release --example search_bench [games_multiplier]`.

use rand::{rngs::SmallRng, SeedableRng};
use rayon::prelude::*;
use struggle_core::{
    game::{play_game_seeded, CreateGame, IntoGameStats},
    games::struggle::{
        players::{expectiminimax, expectiminimax_mvp, RandomPlayer, ScoreMovePlayer, StrugglePlayer},
        PlayerColor, StruggleGame,
    },
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

struct GameResult {
    a_won: bool,
    turns: u16,
    a_evals_per_turn: f64,
}

/// Plays one game where Red always moves first.
fn play_one<A: StrugglePlayer, B: StrugglePlayer>(
    a: &A,
    b: &B,
    a_is_red: bool,
    dice_seed: u64,
    player_seed: u64,
) -> GameResult {
    let dice_rng = &mut SmallRng::seed_from_u64(dice_seed);
    let player_rng = &mut SmallRng::seed_from_u64(player_seed);

    let (a_color, b_color) = if a_is_red {
        (PlayerColor::Red, PlayerColor::Yellow)
    } else {
        (PlayerColor::Yellow, PlayerColor::Red)
    };

    let mut game = StruggleGame::create_game((a_color, a.clone()), (b_color, b.clone()), true);
    let winner = play_game_seeded(&mut game, PlayerColor::Red, dice_rng, player_rng);
    let stats = game.into_stats().unwrap();

    // Player A's stats are always at index 0, regardless of color
    GameResult {
        a_won: winner == a_color,
        turns: stats.turns,
        a_evals_per_turn: stats.expectiminimax_evals[0] as f64 / stats.turns_per_player[0] as f64,
    }
}

/// Plays `games` games in pairs. Both games of a pair use the same dice, with the players' seats
/// swapped, which cancels out some of the luck. Results are deterministic.
fn run<A: StrugglePlayer, B: StrugglePlayer>(a: A, b: B, games: u32) {
    let start = std::time::Instant::now();
    let pairs = games / 2;

    let results = (0..pairs)
        .into_par_iter()
        .with_min_len(8)
        .map(|pair| {
            let pair = pair as u64;
            let first = play_one(&a, &b, true, pair, pair * 2);
            let second = play_one(&a, &b, false, pair, pair * 2 + 1);
            (first, second)
        })
        .collect::<Vec<_>>();

    let elapsed = start.elapsed();

    let pair_scores = results
        .iter()
        .map(|(first, second)| (first.a_won as u8 + second.a_won as u8) as f64 / 2.0)
        .collect::<Vec<_>>();
    let n = pair_scores.len() as f64;
    let p = pair_scores.iter().sum::<f64>() / n;
    let variance = pair_scores.iter().map(|s| (s - p).powi(2)).sum::<f64>() / (n - 1.0);
    let margin = 1.96 * (variance / n).sqrt();

    let games_played = results.iter().flat_map(|(x, y)| [x, y]);
    let avg_len = games_played.clone().map(|g| g.turns as f64).sum::<f64>() / (2.0 * n);
    let evals_per_turn = games_played.map(|g| g.a_evals_per_turn).sum::<f64>() / (2.0 * n);
    // Pairs where the same seat won both games, i.e. the dice decided the outcome
    let split_pairs = results.iter().filter(|(x, y)| x.a_won != y.a_won).count() as f64 / n;

    println!(
        "{:<26} {:<18} {:>8} {:>7.2}% ±{:<5.2} {:>7.1} {:>10.1} {:>11.1}% {:>7.1}s",
        a.name(),
        b.name(),
        pairs * 2,
        p * 100.0,
        margin * 100.0,
        avg_len,
        evals_per_turn,
        split_pairs * 100.0,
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
        "{:<26} {:<18} {:>8} {:>8} {:>6} {:>7} {:>10} {:>12} {:>8}",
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

    run(expectiminimax_mvp(0), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(1), RandomPlayer, g(1_000_000));
    run(expectiminimax_mvp(2), RandomPlayer, g(200_000));
}
