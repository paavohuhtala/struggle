//! Candidate heuristic features, shared by the feature analysis examples.

use struggle_core::games::struggle::{
    board::{Board, PiecePosition, StruggleMove},
    players::{default_heuristic, probability_of_being_eaten},
    PlayerColor,
};

pub const FEATURE_NAMES: [&str; 15] = [
    "heuristic",
    "moves_again",
    "waiting",
    "in_goal",
    "pips",
    "risk",
    "advancement_risk",
    "mobility",
    "near_entrance",
    "nothing_on_board",
    "two_turn_threats",
    "goal_depth",
    "behind_enemy",
    "skip_probability_sq",
    "pieces_on_board",
];

/// Features of one side, from that side's point of view.
pub fn side_features(board: &Board, player: PlayerColor, enemy: PlayerColor) -> [f64; 13] {
    let (own, enemy_pieces) = board.get_pieces(player, enemy);
    let waiting = board.home_bases[player as usize].pieces_waiting as f64;

    let mut in_goal = 0.0;
    let mut pips = waiting * 28.0;
    let mut risk = 0.0;
    let mut advancement_risk = 0.0;
    let mut near_entrance = 0.0;
    let mut two_turn_threats = 0.0;
    let mut goal_depth = 0.0;
    let mut behind_enemy = 0.0;
    let mut on_board = 0.0;

    for piece in own {
        match *piece {
            PiecePosition::Board(i) => {
                on_board += 1.0;
                let distance = board.distance_to_goal_entrance(player, i) as f64;
                pips += distance + 1.0;
                let r = probability_of_being_eaten(board, i, enemy, enemy_pieces);
                risk += r;
                advancement_risk += r * (1.0 - distance / 28.0);
                if distance <= 4.0 {
                    near_entrance += 1.0;
                }

                for e in enemy_pieces.iter().copied().filter_map(PiecePosition::as_board_index) {
                    // Enemy pieces up to two turns behind
                    let behind = board.clockwise_distance(e, i);
                    if (7..=12).contains(&behind)
                        && behind <= board.distance_to_goal_entrance(enemy, e)
                    {
                        two_turn_threats += 1.0;
                    }
                    // Enemy pieces we can reach
                    let ahead = board.clockwise_distance(i, e);
                    if (1..=6).contains(&ahead) && ahead as f64 <= distance {
                        behind_enemy += 1.0;
                    }
                }
            }
            PiecePosition::Goal(n) => {
                in_goal += 1.0;
                goal_depth += n as f64;
            }
        }
    }

    // Dice values that would leave the side with no legal move
    let skips = (1..=6)
        .filter(|&dice| matches!(board.get_moves(dice, player, enemy)[0], StruggleMove::SkipTurn))
        .count() as f64;

    [
        waiting,
        in_goal,
        pips / 10.0,
        risk,
        advancement_risk,
        6.0 - skips,
        near_entrance,
        (waiting > 0.0 && on_board == 0.0) as u8 as f64,
        two_turn_threats,
        goal_depth,
        behind_enemy,
        (skips / 6.0).powi(2),
        on_board,
    ]
}

pub fn features(board: &Board, player: PlayerColor, enemy: PlayerColor, moves_again: bool) -> [f64; 15] {
    let mine = side_features(board, player, enemy);
    let theirs = side_features(board, enemy, player);
    let mut f = [0.0; 15];
    f[0] = default_heuristic(board, player, enemy) / 1000.0;
    f[1] = moves_again as u8 as f64;
    for i in 0..13 {
        f[i + 2] = mine[i] - theirs[i];
    }
    f
}

