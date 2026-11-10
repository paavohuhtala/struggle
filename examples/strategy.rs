//! What perfect play prefers, measured on decisions from perfect self-play, for the zero-sum and
//! the collaborative objective. Needs `solved/values.bin` and `solved/collaborate.bin`.
//! Run with `cargo run --release --example strategy [games]`.

use std::sync::Arc;

use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use struggle_core::games::struggle::{
    board::{Board, PiecePosition, StruggleMove},
    players::{expectiminimax, probability_of_being_eaten, GameContext, StrugglePlayer},
    solver::{PerfectPlayer, Solution, State},
    PlayerColor,
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const A: PlayerColor = PlayerColor::Red;
const B: PlayerColor = PlayerColor::Yellow;
const EPS: f32 = 1e-6;

fn opponent(player: PlayerColor) -> PlayerColor {
    if player == A {
        B
    } else {
        A
    }
}

struct Decision {
    board: Board,
    player: PlayerColor,
    dice: u8,
    moves: Vec<StruggleMove>,
    /// Value of each move for the deciding player's objective
    values: Vec<f32>,
    /// Moves chosen by comparison players
    others: Vec<usize>,
}

/// Board steps a piece has taken from its start.
fn progress(board: &Board, player: PlayerColor, pos: u8) -> u8 {
    27 - board.distance_to_goal_entrance(player, pos)
}

/// Sum of the probabilities that each of `player`'s board pieces is eaten on the next turn.
fn exposure(board: &Board, player: PlayerColor) -> f64 {
    let enemy = opponent(player);
    let (own, theirs) = board.get_pieces(player, enemy);
    own.iter()
        .filter_map(|p| p.as_board_index())
        .map(|pos| probability_of_being_eaten(board, pos, enemy, theirs))
        .sum()
}

/// Board position of the moved piece after the move, if it stays on the board.
fn landing(player: PlayerColor, mov: &StruggleMove) -> Option<u8> {
    match mov {
        StruggleMove::AddNewPiece { .. } => Some(Board::get_start(player)),
        StruggleMove::MovePiece { to, .. } => Some(*to),
        _ => None,
    }
}

const TAGS: [&str; 11] = [
    "capture",
    "enter a new piece",
    "move a piece into the goal",
    "move a piece inside the goal",
    "move the leading board piece",
    "move the rearmost board piece",
    "deepest goal slot (among goal moves)",
    "safest (least total exposure)",
    "moved piece lands within reach of an enemy",
    "moved piece lands 1-6 behind an enemy",
    "move off own start (pieces waiting)",
];

/// Each tag is `None` for moves outside the tag's domain.
fn tags(board: &Board, player: PlayerColor, moves: &[StruggleMove]) -> Vec<[Option<bool>; TAGS.len()]> {
    let enemy = opponent(player);
    let (own, theirs) = board.get_pieces(player, enemy);
    let board_progress: Vec<u8> =
        own.iter().filter_map(|p| p.as_board_index()).map(|pos| progress(board, player, pos)).collect();
    let (lead, rear) = (board_progress.iter().max().copied(), board_progress.iter().min().copied());
    let goal_target = |m: &StruggleMove| match m {
        StruggleMove::MoveToGoal { to_goal, .. } | StruggleMove::MoveInGoal { to_goal, .. } => Some(*to_goal),
        _ => None,
    };
    let deepest = moves.iter().filter_map(goal_target).max();
    let goal_moves = moves.iter().filter(|m| goal_target(m).is_some()).count();
    let exposures: Vec<f64> = moves.iter().map(|m| exposure(&board.with_move(player, m), player)).collect();
    let safest = exposures.iter().copied().fold(f64::MAX, f64::min);
    let start = Board::get_start(player);
    let start_blocked = own.contains(&PiecePosition::Board(start)) && board.home_bases[player as usize].pieces_waiting > 0;

    moves
        .iter()
        .zip(&exposures)
        .map(|(m, &exp)| {
            let after = board.with_move(player, m);
            let (_, theirs_after) = after.get_pieces(player, enemy);
            let from = match m {
                StruggleMove::MovePiece { from, .. } => Some(*from),
                StruggleMove::MoveToGoal { from_board, .. } => Some(*from_board),
                _ => None,
            };
            let from_progress = from.map(|f| progress(board, player, f));
            let land = landing(player, m);
            let several_on_board = board_progress.len() >= 2;
            [
                Some(m.eats()),
                Some(matches!(m, StruggleMove::AddNewPiece { .. })),
                Some(matches!(m, StruggleMove::MoveToGoal { .. })),
                Some(matches!(m, StruggleMove::MoveInGoal { .. })),
                from_progress.filter(|_| several_on_board).map(|p| Some(p) == lead),
                from_progress.filter(|_| several_on_board).map(|p| Some(p) == rear),
                goal_target(m).filter(|_| goal_moves >= 2).map(|t| Some(t) == deepest),
                Some(exp <= safest + 1e-9),
                land.map(|pos| probability_of_being_eaten(&after, pos, enemy, theirs_after) > 0.0),
                land.map(|pos| {
                    theirs.iter().filter_map(|p| p.as_board_index()).any(|e| {
                        let d = board.clockwise_distance(pos, e);
                        (1..=6).contains(&d) && d <= board.distance_to_goal_entrance(player, pos)
                    })
                }),
                from.filter(|_| start_blocked).map(|f| f == start),
            ]
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
struct TagStats {
    decisions: u64,
    prefer: u64,
    tie: u64,
    /// Sum of (best value with the tag - best value without)
    gap: f64,
    /// Decisions where comparison player i picked a move with the tag
    others: [u64; 4],
}

fn analyze(decisions: &[Decision], other_names: &[&str]) {
    let mut stats = [TagStats::default(); TAGS.len()];
    for d in decisions {
        let t = tags(&d.board, d.player, &d.moves);
        for (k, s) in stats.iter_mut().enumerate() {
            let best = |want: bool| {
                (0..d.moves.len()).filter(|&i| t[i][k] == Some(want)).map(|i| d.values[i]).fold(f32::NAN, f32::max)
            };
            let (yes, no) = (best(true), best(false));
            if yes.is_nan() || no.is_nan() {
                continue;
            }
            s.decisions += 1;
            if (yes - no).abs() <= EPS {
                s.tie += 1;
            } else if yes > no {
                s.prefer += 1;
            }
            s.gap += (yes - no) as f64;
            for (j, &choice) in d.others.iter().enumerate() {
                // Only counted when the comparison player picked within the tag's domain
                s.others[j] += (t[choice][k] == Some(true)) as u64;
            }
        }
    }

    print!("{:<44} {:>9} {:>8} {:>6} {:>10}", "option", "decisions", "perfect", "tie", "value");
    for name in other_names {
        print!(" {:>15}", name);
    }
    println!();
    for (name, s) in TAGS.iter().zip(&stats) {
        if s.decisions == 0 {
            continue;
        }
        let n = s.decisions as f64;
        print!(
            "{:<44} {:>9} {:>7.1}% {:>5.1}% {:>+9.2}%",
            name,
            s.decisions,
            s.prefer as f64 / n * 100.0,
            s.tie as f64 / n * 100.0,
            s.gap / n * 100.0
        );
        for j in 0..other_names.len() {
            print!(" {:>14.1}%", s.others[j] as f64 / n * 100.0);
        }
        println!();
    }
}

/// How often capturing is best when a capture is available, by how far the victim had come.
fn capture_by_victim_progress(decisions: &[Decision]) {
    let mut buckets = [(0u64, 0u64, 0.0f64); 4];
    for d in decisions {
        let enemy = opponent(d.player);
        let start = Board::get_start(d.player);
        let mut best_capture = (f32::NAN, 0);
        let mut best_other = f32::NAN;
        for (m, &v) in d.moves.iter().zip(&d.values) {
            if m.eats() {
                let pos = landing(d.player, m).unwrap_or(start);
                if !(v <= best_capture.0) {
                    best_capture = (v, progress(&d.board, enemy, pos));
                }
            } else {
                best_other = best_other.max(v);
            }
        }
        if best_capture.0.is_nan() || best_other.is_nan() {
            continue;
        }
        let b = &mut buckets[best_capture.1 as usize / 7];
        b.0 += 1;
        b.1 += (best_capture.0 >= best_other - EPS) as u64;
        b.2 += (best_capture.0 - best_other) as f64;
    }
    println!("\ncapture available, by the victim's progress from its start:");
    for (i, (n, yes, gap)) in buckets.iter().enumerate() {
        if *n > 0 {
            println!(
                "  {:>2}-{:>2} steps: capture is best {:>5.1}% of {:>7} decisions, worth {:+.2}% on average",
                i * 7,
                i * 7 + 6,
                *yes as f64 / *n as f64 * 100.0,
                n,
                gap / *n as f64 * 100.0
            );
        }
    }
}

/// Plays games where both players pick the best move for `value`, collecting the decisions.
fn collect(
    games: u64,
    value: &(dyn Fn(&Board, PlayerColor, u8, &StruggleMove) -> f32 + Sync),
    others: &(dyn Fn(&Board, PlayerColor, u8, &[StruggleMove], &mut SmallRng) -> Vec<usize> + Sync),
    visit: &(dyn Fn(&Board, PlayerColor) + Sync),
) -> Vec<Decision> {
    (0..games)
        .into_par_iter()
        .flat_map_iter(|seed| {
            let rng = &mut SmallRng::seed_from_u64(seed);
            let mut board = Board::new(A, B);
            let mut current = if seed % 2 == 0 { A } else { B };
            let mut decisions = vec![];
            while board.get_winner().is_none() {
                visit(&board, current);
                let dice = rng.gen_range(1..=6);
                let moves = board.get_moves(dice, current, opponent(current)).to_vec();
                let values: Vec<f32> = moves.iter().map(|m| value(&board, current, dice, m)).collect();
                let best = (0..moves.len()).max_by(|&x, &y| values[x].total_cmp(&values[y])).unwrap();
                let mov = moves[best].clone();
                if moves.len() > 1 {
                    let others = others(&board, current, dice, &moves, rng);
                    decisions.push(Decision { board: board.clone(), player: current, dice, moves, values, others });
                }
                board.perform_move(current, &mov);
                if dice != 6 {
                    current = opponent(current);
                }
            }
            decisions
        })
        .collect()
}

pub fn main() {
    let games: u64 = std::env::args().nth(1).map_or(20_000, |s| s.parse().unwrap());

    let zero_sum = Arc::new(Solution::load("solved/values.bin".as_ref()).unwrap());
    let perfect = PerfectPlayer { solution: zero_sum.clone() };
    let ctx = |player: PlayerColor, dice: u8| GameContext { current_player: player, other_player: opponent(player), dice };

    let zero_sum_value = |board: &Board, player: PlayerColor, dice: u8, m: &StruggleMove| perfect.move_value(board, &ctx(player, dice), m);
    let heuristics = |board: &Board, player: PlayerColor, dice: u8, moves: &[StruggleMove], rng: &mut SmallRng| {
        let c = ctx(player, dice);
        [0, 2]
            .map(|depth| {
                let chosen = expectiminimax(depth).select_move(&c, board, moves, rng).clone();
                moves.iter().position(|m| *m == chosen).unwrap()
            })
            .to_vec()
    };

    // Mover's win probability by goal pieces (mover, other), over turns of perfect play
    let race = std::sync::Mutex::new([[(0.0f64, 0u64); 4]; 4]);
    let decisions = collect(games, &zero_sum_value, &heuristics, &|board: &Board, player: PlayerColor| {
        let v = zero_sum.value(State::from_board(board, player)) as f64;
        let (own, other) = (board.pieces_in_goal(player) as usize, board.pieces_in_goal(opponent(player)) as usize);
        let mut race = race.lock().unwrap();
        race[own][other].0 += v;
        race[own][other].1 += 1;
    });

    println!("== Zero-sum: both players maximize their own win probability ==");
    println!("{} decisions with a choice in {} games of perfect play.", decisions.len(), games);
    println!("'perfect' = share of decisions where the best move has the property (strictly better), 'tie' = equally good,");
    println!("'value' = best move with the property minus best move without, in win probability; heuristic columns = how often they pick it.\n");
    analyze(&decisions, &["Expectiminimax(0)", "Expectiminimax(2)"]);
    capture_by_victim_progress(&decisions);

    println!("\nmover's win probability by pieces in goal (rows: mover, columns: other), averaged over visited positions:");
    let race = race.into_inner().unwrap();
    for (own, row) in race.iter().enumerate() {
        print!("  {own}:");
        for (v, n) in row {
            if *n > 0 {
                print!(" {:>6.1}%", v / *n as f64 * 100.0);
            } else {
                print!(" {:>7}", "-");
            }
        }
        println!();
    }
    drop(decisions);
    drop(perfect);
    drop(zero_sum);

    let collaborative = Solution::load("solved/collaborate.bin".as_ref()).unwrap();
    let collaborative_value = |board: &Board, player: PlayerColor, dice: u8, m: &StruggleMove| {
        let after = board.with_move(player, m);
        match after.get_winner() {
            Some(winner) => (winner == A) as u8 as f32,
            None => {
                let next = if dice == 6 { player } else { opponent(player) };
                collaborative.collaborative_value(State::from_board(&after, next), next == A)
            }
        }
    };
    let none = |_: &Board, _: PlayerColor, _: u8, _: &[StruggleMove], _: &mut SmallRng| vec![];
    let decisions = collect(games, &collaborative_value, &none, &|_: &Board, _: PlayerColor| {});

    println!("\n== Collaboration: both players maximize A's win probability ==");
    for (role, name) in [(A, "A (the player meant to win)"), (B, "B (the helper)")] {
        let mine: Vec<Decision> = decisions.iter().filter(|d| d.player == role).map(|d| Decision {
            board: d.board.clone(),
            player: d.player,
            dice: d.dice,
            moves: d.moves.clone(),
            values: d.values.clone(),
            others: vec![],
        }).collect();
        println!("\n-- decisions by {name}: {} --", mine.len());
        analyze(&mine, &[]);
        capture_by_victim_progress(&mine);
    }
}
