//! Plays the default heuristic with extra feature terms against the plain default heuristic.
//! Run with `cargo run --release --example try_features [depth] [pairs] [feature=points ...]`,
//! e.g. `try_features 1 100000 pips=-103 nothing_on_board=-244`.

use struggle_core::games::struggle::{
    board::Board,
    matches::play_match,
    players::{default_heuristic, GameTreePlayer},
    PlayerColor,
};

#[path = "common/features.rs"]
#[allow(dead_code)]
mod common;
use common::{side_features, FEATURE_NAMES};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const VALIDATION_SEEDS: u32 = 3_000_000_000;

pub fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let depth: u8 = args[0].parse().unwrap();
    let pairs: u32 = args[1].parse().unwrap();

    // Points per unit of (own - enemy) side feature
    let mut extra = [0.0; 13];
    for term in &args[2..] {
        let (name, points) = term.split_once('=').unwrap();
        let c = FEATURE_NAMES.iter().position(|n| *n == name).expect("unknown feature");
        extra[c - 2] = points.parse().unwrap();
    }
    let used = (0..13).filter(|&i| extra[i] != 0.0).collect::<Vec<_>>();

    let candidate = GameTreePlayer::new(
        move |board: &Board, player: PlayerColor, enemy: PlayerColor| {
            let score = default_heuristic(board, player, enemy);
            if board.get_winner().is_some() {
                return score;
            }
            let mine = side_features(board, player, enemy);
            let theirs = side_features(board, enemy, player);
            score + used.iter().map(|&i| extra[i] * (mine[i] - theirs[i])).sum::<f64>()
        },
        depth,
        "Candidate",
    );
    let baseline = GameTreePlayer::new(default_heuristic, depth, "Expectiminimax");

    let start = std::time::Instant::now();
    let result = play_match(&candidate, &baseline, VALIDATION_SEEDS..VALIDATION_SEEDS + pairs);
    println!(
        "depth {depth} {:?}: {:.2}% ±{:.2} vs default ({} games, {:.1}s)",
        &args[2..],
        result.a_win_rate * 100.0,
        result.margin * 100.0,
        result.games,
        start.elapsed().as_secs_f64()
    );
}
