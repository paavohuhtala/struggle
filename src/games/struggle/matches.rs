//! Deterministic two-player matches for comparing players.

use std::ops::Range;

use rand::{rngs::SmallRng, SeedableRng};
use rayon::prelude::*;

use crate::game::{play_game_seeded, CreateGame, IntoGameStats};

use super::{players::StrugglePlayer, PlayerColor, StruggleGame};

pub struct GameResult {
    pub a_won: bool,
    pub turns: u16,
    pub a_evals_per_turn: f64,
}

/// Plays one game where Red always moves first.
pub fn play_one<A: StrugglePlayer, B: StrugglePlayer>(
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

pub struct MatchResult {
    pub games: u64,
    /// Fraction of games won by player A
    pub a_win_rate: f64,
    /// Half-width of the 95% confidence interval of `a_win_rate`
    pub margin: f64,
    pub avg_turns: f64,
    pub a_evals_per_turn: f64,
    /// Pairs where the same seat won both games, i.e. the dice decided the outcome
    pub split_pairs: f64,
}

/// Plays one pair of games for each pair index in `pairs`. Both games of a pair use the same dice,
/// with the players' seats swapped, which cancels out some of the luck. Results are deterministic,
/// and disjoint pair ranges use independent dice.
pub fn play_match<A: StrugglePlayer, B: StrugglePlayer>(
    a: &A,
    b: &B,
    pairs: Range<u32>,
) -> MatchResult {
    let results = pairs
        .into_par_iter()
        .with_min_len(8)
        .map(|pair| {
            let pair = pair as u64;
            let first = play_one(a, b, true, pair, pair * 2);
            let second = play_one(a, b, false, pair, pair * 2 + 1);
            (first, second)
        })
        .collect::<Vec<_>>();

    let pair_scores = results
        .iter()
        .map(|(first, second)| (first.a_won as u8 + second.a_won as u8) as f64 / 2.0)
        .collect::<Vec<_>>();
    let n = pair_scores.len() as f64;
    let p = pair_scores.iter().sum::<f64>() / n;
    let variance = pair_scores.iter().map(|s| (s - p).powi(2)).sum::<f64>() / (n - 1.0);

    let games_played = results.iter().flat_map(|(x, y)| [x, y]);
    let avg_turns = games_played.clone().map(|g| g.turns as f64).sum::<f64>() / (2.0 * n);
    let a_evals_per_turn = games_played.map(|g| g.a_evals_per_turn).sum::<f64>() / (2.0 * n);
    let split_pairs = results.iter().filter(|(x, y)| x.a_won != y.a_won).count() as f64 / n;

    MatchResult {
        games: results.len() as u64 * 2,
        a_win_rate: p,
        margin: 1.96 * (variance / n).sqrt(),
        avg_turns,
        a_evals_per_turn,
        split_pairs,
    }
}
