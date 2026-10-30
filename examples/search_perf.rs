//! Single-threaded throughput benchmark for the game tree search.
//! Scores every move in a fixed set of positions and prints a checksum of the scores,
//! which must stay unchanged when optimising the search.
//! Run with `cargo run --release --example search_perf [max_depth] [positions] [handcrafted]`.

use rand::{rngs::SmallRng, Rng, SeedableRng};
use struggle_core::games::struggle::{
    board::Board,
    players::{default_heuristic, handcrafted_heuristic, GameContext, GameTreePlayer},
    PlayerColor,
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Collects positions with more than one legal move from games of random play.
fn collect_positions(count: usize, rng: &mut SmallRng) -> Vec<(Board, GameContext)> {
    let mut positions = Vec::with_capacity(count);

    while positions.len() < count {
        let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
        let (mut current, mut other) = (PlayerColor::Red, PlayerColor::Yellow);

        while board.get_winner().is_none() && positions.len() < count {
            let dice = rng.gen_range(1..=6);
            let moves = board.get_moves(dice, current, other);

            if moves.len() > 1 {
                let ctx = GameContext {
                    current_player: current,
                    other_player: other,
                    dice,
                };
                positions.push((board.clone(), ctx));
            }

            let mov = &moves[rng.gen_range(0..moves.len())];
            board.perform_move(current, mov);

            if dice != 6 {
                std::mem::swap(&mut current, &mut other);
            }
        }
    }

    positions
}

pub fn main() {
    let mut args = std::env::args().skip(1);
    let max_depth: u8 = args.next().map(|s| s.parse().unwrap()).unwrap_or(2);
    let count: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(2000);

    let mut rng = SmallRng::seed_from_u64(0x5747_6761);
    let positions = collect_positions(count, &mut rng);

    match args.next().as_deref() {
        Some("handcrafted") => run(GameTreePlayer::new(handcrafted_heuristic, max_depth, "Handcrafted"), &positions),
        _ => run(GameTreePlayer::new(default_heuristic, max_depth, "Expectiminimax"), &positions),
    }
}

fn run<F: Fn(&Board, PlayerColor, PlayerColor) -> f64>(
    mut player: GameTreePlayer<F>,
    positions: &[(Board, GameContext)],
) {
    let start = std::time::Instant::now();
    let mut checksum = 0.0f64;
    let mut best_moves_checksum = 0u64;

    for (board, ctx) in positions {
        let moves = board.get_moves(ctx.dice, ctx.current_player, ctx.other_player);
        let scores = player.score_moves(ctx, board, &moves);
        for (i, score) in scores.iter().enumerate() {
            checksum += score * (i + 1) as f64;
        }

        // Float rounding differences can change the score checksum, but the best moves should stay the same
        let best = (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        best_moves_checksum = best_moves_checksum.wrapping_mul(31).wrapping_add(best as u64);
    }

    let elapsed = start.elapsed();

    println!(
        "depth {}, {} positions: {:.3}s, {} evals, {:.1} ns/eval, checksum {:016x} ({:.10e}), best moves {:016x}",
        player.max_depth,
        positions.len(),
        elapsed.as_secs_f64(),
        player.evaluations,
        elapsed.as_nanos() as f64 / player.evaluations as f64,
        checksum.to_bits(),
        checksum,
        best_moves_checksum
    );
}
