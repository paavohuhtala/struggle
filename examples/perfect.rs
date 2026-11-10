//! Compares players with perfect play, using the values saved by the `solve` example.
//! Run with `cargo run --release --example perfect [values] [games_multiplier]`.

use std::{sync::Arc, time::Instant};

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use struggle_core::{
    games::struggle::{
        board::Board,
        matches::play_match,
        players::{
            expectiminimax, handcrafted_expectiminimax, GameContext, RandomPlayer, ScoreMovePlayer,
            StrugglePlayer,
        },
        solver::{PerfectPlayer, Solution, State},
        PlayerColor,
    },
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn run<A: StrugglePlayer, B: StrugglePlayer>(a: &A, b: &B, games: u32) {
    let start = Instant::now();
    let result = play_match(a, b, 0..games / 2);
    println!(
        "{:<29} {:<29} {:>8} {:>7.2}% ±{:<5.2} {:>7.1} {:>7.1}s",
        a.name(),
        b.name(),
        result.games,
        result.a_win_rate * 100.0,
        result.margin * 100.0,
        result.avg_turns,
        start.elapsed().as_secs_f64()
    );
}

/// Decisions with more than one legal move from perfect self-play.
fn collect_decisions(perfect: &PerfectPlayer, games: u64) -> Vec<(Board, GameContext)> {
    (0..games)
        .into_par_iter()
        .flat_map_iter(|seed| {
            let rng = &mut SmallRng::seed_from_u64(seed);
            let mut player = perfect.clone();
            let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
            let (mut current, mut other) = (PlayerColor::Red, PlayerColor::Yellow);
            let mut decisions = vec![];

            while board.get_winner().is_none() {
                let dice = rng.gen_range(1..=6);
                let moves = board.get_moves(dice, current, other);
                let ctx = GameContext { current_player: current, other_player: other, dice };
                let mov = player.select_move(&ctx, &board, &moves, rng).clone();
                if moves.len() > 1 {
                    decisions.push((board.clone(), ctx));
                }
                board.perform_move(current, &mov);
                if dice != 6 {
                    std::mem::swap(&mut current, &mut other);
                }
            }
            decisions
        })
        .collect()
}

/// How often a player picks a move as good as the perfect one, and the average win probability
/// it gives up per decision.
fn regret<P: StrugglePlayer>(player: &P, perfect: &PerfectPlayer, decisions: &[(Board, GameContext)], per_game: f64) {
    let (agree, lost) = decisions
        .par_iter()
        .enumerate()
        .map(|(i, (board, ctx))| {
            let rng = &mut SmallRng::seed_from_u64(i as u64);
            let moves = board.get_moves(ctx.dice, ctx.current_player, ctx.other_player);
            let best = moves.iter().map(|m| perfect.move_value(board, ctx, m)).fold(f32::MIN, f32::max);
            let chosen = player.clone().select_move(ctx, board, &moves, rng).clone();
            let loss = (best - perfect.move_value(board, ctx, &chosen)) as f64;
            ((loss < 1e-6) as u64, loss)
        })
        .reduce(|| (0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let n = decisions.len() as f64;
    println!(
        "{:<29} {:>8.2}% {:>12.5} {:>12.3}",
        player.name(),
        agree as f64 / n * 100.0,
        lost / n,
        lost / n * per_game,
    );
}

pub fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or("solved/values.bin".into());
    let multiplier: f64 = args.next().map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let g = |n: u32| (n as f64 * multiplier) as u32;

    let start = Instant::now();
    let solution = Arc::new(Solution::load(path.as_ref()).unwrap());
    println!("loaded in {:.1}s", start.elapsed().as_secs_f64());
    let first = solution.value(State::INITIAL);
    println!("first player's win probability under perfect play: {:.6}", first);

    let perfect = PerfectPlayer { solution };

    let games = g(20_000) as u64;
    let decisions = collect_decisions(&perfect, games);
    let per_game = decisions.len() as f64 / games as f64;
    println!("\n{} decisions with a choice in {} games of perfect self-play ({:.1} per game)", decisions.len(), games, per_game);
    println!("{:<29} {:>9} {:>12} {:>12}", "Player", "agreement", "loss/choice", "loss/game");
    regret(&RandomPlayer, &perfect, &decisions, per_game);
    regret(&ScoreMovePlayer, &perfect, &decisions, per_game);
    regret(&handcrafted_expectiminimax(0), &perfect, &decisions, per_game);
    regret(&handcrafted_expectiminimax(2), &perfect, &decisions, per_game);
    for depth in 0..=3 {
        regret(&expectiminimax(depth), &perfect, &decisions, per_game);
    }

    println!("\n{:<29} {:<29} {:>8} {:>8} {:>6} {:>7} {:>8}", "Player A", "Player B", "games", "A wins", "95% CI", "turns", "time");
    run(&perfect, &RandomPlayer, g(1_000_000));
    run(&perfect, &ScoreMovePlayer, g(1_000_000));
    run(&perfect, &handcrafted_expectiminimax(2), g(200_000));
    run(&perfect, &expectiminimax(0), g(1_000_000));
    run(&perfect, &expectiminimax(1), g(1_000_000));
    run(&perfect, &expectiminimax(2), g(200_000));
    run(&perfect, &expectiminimax(3), g(20_000));
}
