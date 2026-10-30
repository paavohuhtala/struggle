//! Linear heuristic over piece-square and threat tables, scored as own side minus enemy side.

use super::{
    board::{Board, PiecePosition},
    PlayerColor,
};

/// Board pieces by distance to the goal entrance
const ADVANCEMENT: usize = 0;
/// Pieces by goal slot
const GOAL: usize = ADVANCEMENT + Board::TILES;
/// (enemy distance behind the piece 1-12, piece advancement bucket)
const THREAT: usize = GOAL + 4;
/// (distance from the enemy's start 0-6, piece advancement bucket), while the enemy has pieces waiting
const ENTRY_THREAT: usize = THREAT + 12 * BUCKETS;
const NOTHING_ON_BOARD: usize = ENTRY_THREAT + 7 * BUCKETS;
const OWN_START_BLOCKED: usize = NOTHING_ON_BOARD + 1;
pub const TABLE_FEATURES: usize = OWN_START_BLOCKED + 1;

const BUCKETS: usize = 4;

fn bucket(distance_to_goal: u8) -> usize {
    distance_to_goal as usize / 7
}

/// Calls `add` with the index of each of one side's features, once per count.
fn for_each_feature(board: &Board, player: PlayerColor, enemy: PlayerColor, mut add: impl FnMut(usize)) {
    let (own, enemy_pieces) = board.get_pieces(player, enemy);
    let waiting = board.home_bases[player as usize].pieces_waiting;
    let enemy_waiting = board.home_bases[enemy as usize].pieces_waiting;
    let start = Board::get_start(player);
    let enemy_start = Board::get_start(enemy);
    let mut on_board = 0;

    for piece in own {
        match *piece {
            PiecePosition::Board(i) => {
                on_board += 1;
                let distance = board.distance_to_goal_entrance(player, i);
                add(ADVANCEMENT + distance as usize);
                let b = bucket(distance);

                for e in enemy_pieces.iter().copied().filter_map(PiecePosition::as_board_index) {
                    let behind = board.clockwise_distance(e, i);
                    // Pieces beyond the enemy's goal entrance can't be reached
                    if (1..=12).contains(&behind) && behind <= board.distance_to_goal_entrance(enemy, e) {
                        add(THREAT + (behind as usize - 1) * BUCKETS + b);
                    }
                }

                if enemy_waiting > 0 {
                    let from_start = board.clockwise_distance(enemy_start, i);
                    if from_start <= 6 {
                        add(ENTRY_THREAT + from_start as usize * BUCKETS + b);
                    }
                }

                if i == start && waiting > 0 {
                    add(OWN_START_BLOCKED);
                }
            }
            PiecePosition::Goal(n) => add(GOAL + n as usize),
        }
    }

    if on_board == 0 && waiting > 0 {
        add(NOTHING_ON_BOARD);
    }
}

/// One side's feature counts, from that side's point of view.
pub fn side_table_features(board: &Board, player: PlayerColor, enemy: PlayerColor) -> [f64; TABLE_FEATURES] {
    let mut f = [0.0; TABLE_FEATURES];
    for_each_feature(board, player, enemy, |i| f[i] += 1.0);
    f
}

pub fn table_features(board: &Board, player: PlayerColor, enemy: PlayerColor) -> [f64; TABLE_FEATURES] {
    let mut f = [0.0; TABLE_FEATURES];
    for_each_feature(board, player, enemy, |i| f[i] += 1.0);
    for_each_feature(board, enemy, player, |i| f[i] -= 1.0);
    f
}

pub fn table_heuristic(weights: &[f64; TABLE_FEATURES], board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    match board.get_winner() {
        Some(winner) if winner == player => 1e10,
        Some(_) => -1e10,
        None => {
            let mut score = 0.0;
            for_each_feature(board, player, enemy, |i| score += weights[i]);
            for_each_feature(board, enemy, player, |i| score -= weights[i]);
            score
        }
    }
}

/// Weights fitted to rollout values of sibling moves (`examples/fit_tables.rs`, second round:
/// decisions and rollouts played with the first round's weights). Units are win probability.
pub const LEARNED_WEIGHTS: [f64; TABLE_FEATURES] = [
    0.166689, 0.163585, 0.160795, 0.157250, 0.151890, 0.147125, 0.141462, 0.132391,
    0.131891, 0.127236, 0.123438, 0.119655, 0.116651, 0.110967, 0.115185, 0.110371,
    0.106423, 0.102115, 0.098958, 0.094895, 0.092652, 0.085827, 0.082565, 0.078144,
    0.075520, 0.071356, 0.067502, 0.068200, 0.173655, 0.177848, 0.182558, 0.187182,
    -0.036213, -0.030306, -0.012946, -0.003768, -0.034725, -0.029900, -0.014181, -0.005225,
    -0.035745, -0.029850, -0.013878, -0.006623, -0.035742, -0.029550, -0.015832, -0.008588,
    -0.037116, -0.028769, -0.017408, -0.009333, -0.029553, -0.025238, -0.012883, -0.006122,
    -0.018928, 0.000000, -0.006814, -0.001400, -0.017145, 0.000000, -0.006347, -0.001920,
    -0.015376, 0.000000, -0.005464, -0.001277, -0.013634, 0.000000, -0.004298, -0.000951,
    -0.011689, 0.000000, -0.002841, -0.001397, -0.010592, 0.000000, -0.001937, -0.000593,
    0.000000, -0.016847, 0.000000, 0.000000, 0.000000, -0.001028, 0.000000, 0.000000,
    0.000000, -0.001422, 0.000000, 0.000000, 0.000000, -0.001283, 0.000000, 0.000000,
    0.000000, -0.001226, 0.000000, 0.000000, 0.000000, -0.000905, 0.000000, 0.000000,
    0.000000, 0.000420, 0.000000, 0.000000, -0.023737, -0.005743,
];

pub fn learned_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    table_heuristic(&LEARNED_WEIGHTS, board, player, enemy)
}
