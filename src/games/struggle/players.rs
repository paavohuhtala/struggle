use std::{
    borrow::Cow,
    sync::LazyLock,
};

use ::rand::{prelude::*, rngs::SmallRng};
use arrayvec::ArrayVec;
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rustc_hash::FxHashMap;

use crate::game::NamedPlayer;

use super::{
    board::{Board, PiecePosition, PieceVec, StruggleMove},
    tables::learned_heuristic,
    transposition_table::{get_board_hash, BoardHash},
    PlayerColor,
};

pub trait StrugglePlayer: Clone + Send + Sync + NamedPlayer {
    fn select_move<'a>(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove;

    fn reset(&mut self) {}

    fn total_evaluations(&self) -> u64 {
        0
    }
}

pub struct GameContext {
    pub current_player: PlayerColor,
    pub other_player: PlayerColor,
    pub dice: u8,
}

// Randomly selects any legal move
#[derive(Clone)]
pub struct RandomPlayer;

impl NamedPlayer for RandomPlayer {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("Random")
    }
}

impl StrugglePlayer for RandomPlayer {
    fn select_move<'a>(
        &mut self,
        _ctx: &GameContext,
        _board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        moves.choose(rng).unwrap()
    }
}

// Eat whenever possible, otherwise select move randomly
#[derive(Clone)]
pub struct RandomEaterPlayer;

impl StrugglePlayer for RandomEaterPlayer {
    fn select_move<'a>(
        &mut self,
        _ctx: &GameContext,
        _board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        let eating_moves = moves.iter().find(|mov| mov.eats());

        match eating_moves {
            Some(mov) => mov,
            None => moves.choose(rng).unwrap(),
        }
    }
}

impl NamedPlayer for RandomEaterPlayer {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("RandomEater")
    }
}

// Avoid eating at all costs
#[derive(Clone)]
pub struct RandomDietPlayer;

impl StrugglePlayer for RandomDietPlayer {
    fn select_move<'a>(
        &mut self,
        _ctx: &GameContext,
        _board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        let diet_compatible = moves.iter().filter(|mov| !mov.eats()).collect_vec();

        match diet_compatible.len() {
            0 => moves.choose(rng).unwrap(),
            _ => diet_compatible.choose(rng).unwrap(),
        }
    }
}

impl NamedPlayer for RandomDietPlayer {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("RandomDiet")
    }
}

fn score_move(rng: &mut SmallRng, mov: &StruggleMove) -> OrderedFloat<f64> {
    let score = match mov {
        StruggleMove::AddNewPiece { eats } => {
            if *eats {
                150.0
            } else {
                50.0
            }
        }
        StruggleMove::MovePiece {
            from: _,
            to: _,
            eats,
        } => {
            if *eats {
                100.0
            } else {
                1.0
            }
        }
        StruggleMove::MoveToGoal {
            from_board: _,
            to_goal: _,
        } => 10.0,
        StruggleMove::MoveInGoal {
            from_goal: _,
            to_goal: _,
        } => 1.0,
        StruggleMove::SkipTurn => 0.0,
    };
    OrderedFloat(score + rng.gen::<f64>())
}

// Selects the best move using a simple heuristic
// The board state is not inspected, only the move type
#[derive(Clone)]
pub struct ScoreMovePlayer;

impl StrugglePlayer for ScoreMovePlayer {
    fn select_move<'a>(
        &mut self,
        _ctx: &GameContext,
        _board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        moves.iter().max_by_key(|mov| score_move(rng, mov)).unwrap()
    }
}

impl NamedPlayer for ScoreMovePlayer {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("ScoreMove")
    }
}

// Selects the worst move using the same heuristic as ScoreMovePlayer, but negated
#[derive(Clone)]
pub struct WorstScoreMovePlayer;

impl StrugglePlayer for WorstScoreMovePlayer {
    fn select_move<'a>(
        &mut self,
        _ctx: &GameContext,
        _board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        moves.iter().min_by_key(|mov| score_move(rng, mov)).unwrap()
    }
}

impl NamedPlayer for WorstScoreMovePlayer {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed("WorstScoreMove")
    }
}

pub type HeuristicFunction = fn(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64;

#[derive(Clone)]
pub struct GameTreePlayer<F>
where
    F: Fn(&Board, PlayerColor, PlayerColor) -> f64,
{
    pub heuristic: F,
    pub max_depth: u8,

    name: &'static str,

    pub evaluations: u64,

    /// Scores of positions already searched during the current decision,
    /// keyed by position, player to move and depth.
    cache: FxHashMap<(BoardHash, PlayerColor, u8), f64>,
}

const INFO_LOGGING: bool = false;
const VERBOSE_LOGGING: bool = false;
const USE_TRANSPOSITION_TABLE: bool = true;

const WIN_SCORE: f64 = 1e10;

impl<F: Fn(&Board, PlayerColor, PlayerColor) -> f64> GameTreePlayer<F> {
    pub fn new(f: F, max_depth: u8, name: &'static str) -> Self {
        GameTreePlayer {
            heuristic: f,
            max_depth,
            name,
            evaluations: 0,
            cache: Default::default(),
        }
    }

    fn expectiminimax(
        &mut self,
        board: &Board,
        current_player: PlayerColor,
        maximizing_player: PlayerColor,
        minimizing_player: PlayerColor,
        max_depth: u8,
        depth: u8,
    ) -> f64 {
        if depth == max_depth {
            self.evaluations += 1;
            // Leaves are not cached, because evaluating the heuristic is about as fast as a lookup
            return (self.heuristic)(board, maximizing_player, minimizing_player);
        }

        let key = (get_board_hash(board, current_player), current_player, depth);

        if USE_TRANSPOSITION_TABLE {
            if let Some(&value) = self.cache.get(&key) {
                return value;
            }
        }

        self.evaluations += 1;

        let mut expected_value = 0.0;

        // Rolls 1-5 which force a skip all lead to the same position, so it's evaluated only once
        let mut skip_score = None;

        // The value of this node is the average over all dice rolls of the best move
        // (for the current player) given that roll.
        for dice_roll in 1..=6 {
            let moves = if current_player == maximizing_player {
                board.get_moves(dice_roll, maximizing_player, minimizing_player)
            } else {
                board.get_moves(dice_roll, minimizing_player, maximizing_player)
            };

            let is_skip = dice_roll != 6 && moves[0] == StruggleMove::SkipTurn;

            if is_skip {
                if let Some(score) = skip_score {
                    expected_value += score;
                    continue;
                }
            }

            let score = if current_player == maximizing_player {

                let mut max_score = f64::NEG_INFINITY;
                let mut best_move = moves.first().unwrap();

                for mov in &moves {
                    let board = board.with_move(maximizing_player, mov);

                    let (score, guaranteed_win) = match board.get_winner() {
                        Some(player) if player == maximizing_player => (WIN_SCORE, true),
                        Some(_) => {
                            panic!("This should never happen: minimizing player won after maximizing player's move")
                        }
                        None => (
                            self.expectiminimax(
                                &board,
                                if dice_roll == 6 {
                                    maximizing_player
                                } else {
                                    minimizing_player
                                },
                                maximizing_player,
                                minimizing_player,
                                max_depth,
                                depth + 1,
                            ),
                            false,
                        ),
                    };

                    if score > max_score {
                        best_move = mov;
                    }

                    max_score = max_score.max(score);

                    // The maximizing can guarantee a win with this move, no need to look further
                    if guaranteed_win {
                        break;
                    }
                }

                if VERBOSE_LOGGING {
                    println!(
                        "At depth {}, maximizing player chose move {:?}",
                        depth, best_move
                    );
                }

                max_score
            } else {
                let mut min_score = f64::INFINITY;

                for mov in &moves {
                    let board = board.with_move(minimizing_player, mov);

                    let (score, guaranteed_loss) = match board.get_winner() {
                        Some(player) if player == minimizing_player => (-WIN_SCORE, true),
                        Some(_) => {
                            panic!("This should never happen: maximizing player won after minimizing player's move")
                        }
                        None => (
                            self.expectiminimax(
                                &board,
                                if dice_roll == 6 {
                                    minimizing_player
                                } else {
                                    maximizing_player
                                },
                                maximizing_player,
                                minimizing_player,
                                max_depth,
                                depth + 1,
                            ),
                            false,
                        ),
                    };

                    min_score = min_score.min(score);

                    // The minimizing player can guarantee a loss with this move, no need to look further
                    if guaranteed_loss {
                        break;
                    }
                }

                min_score
            };

            if is_skip {
                skip_score = Some(score);
            }

            // Each roll is equally likely. The extra turn from rolling a 6 is handled by
            // the recursion, which gives the next turn to the same player.
            expected_value += score;
        }

        expected_value /= 6.0;

        if USE_TRANSPOSITION_TABLE {
            self.cache.insert(key, expected_value);
        }

        expected_value
    }

    /// Computes the expectiminimax score of each move from the current player's perspective.
    pub fn score_moves(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &[StruggleMove],
    ) -> ArrayVec<f64, 4> {
        self.cache.clear();
        let next_turn = match ctx.dice {
            6 => ctx.current_player,
            _ => ctx.other_player,
        };

        moves
            .iter()
            .map(|mov| {
                let new_board = board.with_move(ctx.current_player, mov);

                let score = self.expectiminimax(
                    &new_board,
                    next_turn,
                    ctx.current_player,
                    ctx.other_player,
                    self.max_depth,
                    0,
                );

                if INFO_LOGGING {
                    println!("Move {:?} scored: {}", mov, score);
                }

                score
            })
            .collect()
    }
}

impl<F: Fn(&Board, PlayerColor, PlayerColor) -> f64 + Clone + Send + Sync> StrugglePlayer
    for GameTreePlayer<F>
{
    fn select_move<'a>(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        if moves.len() == 1 {
            return moves.first().unwrap();
        }

        if VERBOSE_LOGGING {
            println!("{} is selecting a move...", self.name());
        }

        let scores = self.score_moves(ctx, board, moves);

        let best_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        // Break ties randomly
        moves
            .iter()
            .zip(scores)
            .filter(|(_, score)| *score == best_score)
            .choose(rng)
            .unwrap()
            .0
    }

    fn reset(&mut self) {
        self.evaluations = 0;
    }

    fn total_evaluations(&self) -> u64 {
        self.evaluations
    }
}

impl<F: Fn(&Board, PlayerColor, PlayerColor) -> f64> NamedPlayer for GameTreePlayer<F> {
    fn name(&self) -> Cow<'static, str> {
        Cow::from(format!("{}({})", self.name, self.max_depth))
    }
}

/// Tunable constants of `handcrafted_heuristic`.
#[derive(Clone, Debug)]
pub struct HeuristicParams {
    pub base_piece_score: f64,
    pub own_home_penalty: f64,
    pub advance_piece_multiplier: f64,
    pub base_piece_in_goal_score: f64,
    pub advance_piece_in_goal_multiplier: f64,
    pub can_enter_goal_bonus: f64,
    /// Overweighting the risk a bit works better than the plain expected loss
    pub threat_weight: f64,
    /// Without pieces on the board, only a 6 can be used
    pub nothing_on_board_penalty: f64,
    relative_advancement_power: f64,
    /// `(1 - distance_to_goal / 28) ^ relative_advancement_power` for each possible distance
    relative_advancement: [f64; Board::TILES],
}

impl HeuristicParams {
    pub fn relative_advancement_power(&self) -> f64 {
        self.relative_advancement_power
    }

    pub fn set_relative_advancement_power(&mut self, power: f64) {
        self.relative_advancement_power = power;
        self.relative_advancement = std::array::from_fn(|distance| {
            let relative_advancement = 1.0 - distance as f64 / 28.0;
            relative_advancement.powf(power)
        });
    }
}

impl Default for HeuristicParams {
    fn default() -> Self {
        let mut params = HeuristicParams {
            base_piece_score: 550.0,
            own_home_penalty: 100.0,
            advance_piece_multiplier: 70.0,
            base_piece_in_goal_score: 750.0,
            advance_piece_in_goal_multiplier: 10.0,
            can_enter_goal_bonus: 20.0,
            threat_weight: 1.6,
            nothing_on_board_penalty: 250.0,
            relative_advancement_power: 0.0,
            relative_advancement: [0.0; Board::TILES],
        };
        params.set_relative_advancement_power(1.1);
        params
    }
}

static DEFAULT_PARAMS: LazyLock<HeuristicParams> = LazyLock::new(HeuristicParams::default);

/// Probability that the enemy can eat the piece at `pos` on its next turn, assuming it always does so when possible.
pub fn probability_of_being_eaten(board: &Board, pos: u8, enemy: PlayerColor, enemy_pieces: &PieceVec) -> f64 {
    const ONE_ROLL: f64 = 1.0 / 6.0;
    // A 6 followed by another roll
    const TWO_ROLLS: f64 = 1.0 / 36.0;

    let mut survival = 1.0;

    for enemy_i in enemy_pieces
        .iter()
        .copied()
        .filter_map(PiecePosition::as_board_index)
    {
        let distance = board.clockwise_distance(enemy_i, pos);

        // Moving past the goal entrance enters the goal, so pieces beyond it can't be reached
        if distance > board.distance_to_goal_entrance(enemy, enemy_i) {
            continue;
        }

        match distance {
            1..=6 => survival *= 1.0 - ONE_ROLL,
            7..=12 => survival *= 1.0 - TWO_ROLLS,
            _ => {}
        }
    }

    // A piece entering the board with a 6 eats whatever is in its start slot, and can move again
    if board.home_bases[enemy as usize].pieces_waiting > 0 {
        match board.clockwise_distance(Board::get_start(enemy), pos) {
            0 => survival *= 1.0 - ONE_ROLL,
            1..=6 => survival *= 1.0 - TWO_ROLLS,
            _ => {}
        }
    }

    1.0 - survival
}

fn heuristic_evaluate_side(
    params: &HeuristicParams,
    board: &Board,
    player: PlayerColor,
    enemy: PlayerColor,
) -> f64 {
    let (own_pieces, enemy_pieces) = board.get_pieces(player, enemy);

    let my_home = Board::get_start(player);
    let my_pieces_waiting = board.home_bases[player as usize].pieces_waiting;

    let mut score = 0.0;
    let mut pieces_on_board = 0;

    for piece in own_pieces {
        match piece {
            PiecePosition::Board(i) => {
                pieces_on_board += 1;
                let distance_to_goal = board.distance_to_goal_entrance(player, *i);

                // Encourage moving pieces that are already close to the goal further
                let piece_value = params.base_piece_score
                    + params.relative_advancement[distance_to_goal as usize]
                        * params.advance_piece_multiplier;

                // Expected loss if the enemy eats the piece on its next turn
                let risk = probability_of_being_eaten(board, *i, enemy, enemy_pieces);
                score += piece_value * (1.0 - params.threat_weight * risk);

                // Give a small penalty for being in your own home (if there are still pieces waiting)
                // because it blocks mobilizing other pieces
                if *i == my_home && my_pieces_waiting > 0 {
                    score -= params.own_home_penalty;
                }

                // If the piece can enter a goal slot with a roll of 1-6, give a bonus for each slot.
                // Goal slot n is distance_to_goal + n + 1 steps away.
                if distance_to_goal <= 5 {
                    for goal_position in 0..(6 - distance_to_goal).min(4) {
                        if board.goals[player as usize][goal_position as usize].is_none() {
                            score += params.can_enter_goal_bonus;
                        }
                    }
                }
            }
            PiecePosition::Goal(n) => {
                score +=
                    params.base_piece_in_goal_score
                    + (*n as f64 / 3.0) * params.advance_piece_in_goal_multiplier;
            }
        }
    }

    if pieces_on_board == 0 && my_pieces_waiting > 0 {
        score -= params.nothing_on_board_penalty;
    }

    score
}

/// The strongest heuristic, currently the learned tables.
pub fn default_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    learned_heuristic(board, player, enemy)
}

pub fn handcrafted_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    parameterized_heuristic(&DEFAULT_PARAMS, board, player, enemy)
}

pub fn parameterized_heuristic(
    params: &HeuristicParams,
    board: &Board,
    player: PlayerColor,
    enemy: PlayerColor,
) -> f64 {
    match board.get_winner() {
        Some(winner) if winner == player => {
            return WIN_SCORE;
        }
        Some(_) => {
            return -WIN_SCORE;
        }
        None => {}
    }

    let my_score = heuristic_evaluate_side(params, board, player, enemy);
    let enemy_score = heuristic_evaluate_side(params, board, enemy, player);
    my_score - enemy_score
}

pub fn minimal_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    match board.get_winner() {
        Some(winner) if winner == player => {
            return WIN_SCORE;
        }
        Some(_) => {
            return -WIN_SCORE;
        }
        None => {}
    }

    let mut score = 0.0;

    let (my_pieces, enemy_pieces) = board.get_pieces(player, enemy);

    for piece in my_pieces {
        match piece {
            PiecePosition::Board(_) => {
                score += 1.0;
            }
            PiecePosition::Goal(_) => {
                score += 10.0;
            }
        }
    }

    for piece in enemy_pieces {
        match piece {
            PiecePosition::Board(_) => {
                score -= 10.0;
            }
            PiecePosition::Goal(_) => {
                score -= 100.0;
            }
        }
    }

    score
}

pub fn expectiminimax(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: default_heuristic,
        max_depth: depth,
        name: "Expectiminimax",
        evaluations: 0,
        cache: Default::default(),
    }
}

pub fn handcrafted_expectiminimax(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer::new(handcrafted_heuristic, depth, "HandcraftedExpectiminimax")
}

pub fn parameterized_expectiminimax(
    params: HeuristicParams,
    depth: u8,
    name: &'static str,
) -> impl StrugglePlayer {
    GameTreePlayer::new(
        move |board: &Board, player, enemy| parameterized_heuristic(&params, board, player, enemy),
        depth,
        name,
    )
}

pub fn expectiminimax_mvp(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: minimal_heuristic,
        max_depth: depth,
        name: "ExpectiminimaxBasic",
        evaluations: 0,
        cache: Default::default(),
    }
}

pub fn worst_expectiminimax(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: |b, p1, p2| -default_heuristic(b, p1, p2),
        max_depth: depth,
        name: "WorstExpectiminimax",
        evaluations: 0,
        cache: Default::default(),
    }
}

pub fn participation_trophy(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: |board, player, _| -(board.home_bases[player as usize].pieces_waiting as f64),
        max_depth: depth,
        name: "ParticipationTrophy",
        evaluations: 0,
        cache: Default::default(),
    }
}

pub fn one_at_a_time(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: |board, player, _| board.home_bases[player as usize].pieces_waiting as f64,
        max_depth: depth,
        name: "OneAtATime",
        evaluations: 0,
        cache: Default::default(),
    }
}

fn one_at_a_time_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    let (own_pieces, enemy_pieces) = board.get_pieces(player, enemy);

    let mut score = 0.0;

    match board.get_winner() {
        Some(winner) if winner == player => {
            return 10000000.0;
        }
        Some(_) => {
            return -10000000.0;
        }
        None => {}
    }

    let mut own_pieces_on_board = 0;

    for piece in own_pieces {
        match piece {
            PiecePosition::Board(_) => {
                own_pieces_on_board += 1;
            }
            PiecePosition::Goal(_) => {
                score += 10000.0;
            }
        }
    }

    if own_pieces_on_board > 1 {
        score -= (own_pieces_on_board - 1) as f64 * 100.0;
    }

    for piece in enemy_pieces {
        match piece {
            PiecePosition::Board(_) => {
                score -= 2000.0;
            }
            PiecePosition::Goal(_) => {
                score -= 10000.0;
            }
        }
    }

    score
}

pub fn one_at_a_time_deluxe(max_depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: one_at_a_time_heuristic,
        max_depth,
        name: "OneAtATimeDeluxe",
        evaluations: 0,
        cache: Default::default(),
    }
}

fn count_moves_heuristic(board: &Board, player: PlayerColor, enemy: PlayerColor) -> f64 {
    (1..=6)
        .map(|die| board.get_moves(die, player, enemy).len() as f64)
        .sum::<f64>()
        / 6.0
}

pub fn maximize_options(depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: count_moves_heuristic,
        max_depth: depth,
        name: "MaximizeOptions",
        evaluations: 0,
        cache: Default::default(),
    }
}

pub fn minimize_options(max_depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: |board, player, enemy| -count_moves_heuristic(board, enemy, player),
        max_depth,
        name: "MinimizeOptions",
        evaluations: 0,
        cache: Default::default(),
    }
}

fn maximize_length_heuristic(board: &Board) -> f64 {
    if board.get_winner().is_some() {
        return -1000000.0;
    }

    let players = board.players();
    let (a_pieces, b_pieces) = board.get_pieces(players.0, players.1);
    let mut score = 0.0;

    score -= board.home_bases[players.0 as usize].pieces_waiting as f64 * 2.0;
    score -= board.home_bases[players.1 as usize].pieces_waiting as f64 * 2.0;

    for (player, pieces) in &[(players.0, a_pieces), (players.1, b_pieces)] {
        for piece in pieces.iter() {
            match piece {
                PiecePosition::Board(pos) => {
                    let distance_to_goal = board.distance_to_goal_entrance(*player, *pos);
                    let relative_distance = 1.0 - distance_to_goal as f64 / 28.0;

                    score -= relative_distance * 50.0;
                }
                PiecePosition::Goal(_) => {
                    score -= 1000.0;
                }
            }
        }
    }

    score
}

pub fn maximize_length_expectiminimax(max_depth: u8) -> impl StrugglePlayer {
    GameTreePlayer {
        heuristic: |board, _player, _enemy| maximize_length_heuristic(board),
        max_depth,
        name: "MaximizeLength",
        evaluations: 0,
        cache: Default::default(),
    }
}

#[derive(Clone)]
pub struct StatefulGetItOverWith {
    supporting: Option<PlayerColor>,
    max_depth: u8,
}

pub fn stateful_get_it_over_with(max_depth: u8) -> impl StrugglePlayer {
    StatefulGetItOverWith {
        supporting: None,
        max_depth,
    }
}

impl StrugglePlayer for StatefulGetItOverWith {
    fn select_move<'a>(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        if self.supporting.is_none() {
            let own_pieces_in_goal = board.pieces_in_goal(ctx.current_player);
            let enemy_pieces_in_goal = board.pieces_in_goal(ctx.other_player);

            self.supporting = if own_pieces_in_goal >= 1 {
                Some(ctx.current_player)
            } else if enemy_pieces_in_goal >= 1 {
                Some(ctx.other_player)
            } else {
                None
            };
        }

        if let Some(supporting) = self.supporting {
            GameTreePlayer {
                max_depth: self.max_depth,
                name: "GetItOverWithInternal",
                heuristic: |board, player, enemy| {
                    if player == supporting {
                        default_heuristic(board, player, enemy)
                    } else {
                        default_heuristic(board, enemy, player)
                    }
                },
                evaluations: 0,
                cache: Default::default(),
            }
            .select_move(&ctx, board, moves, rng)
        } else {
            RandomPlayer.select_move(ctx, board, moves, rng)
        }
    }
}

impl NamedPlayer for StatefulGetItOverWith {
    fn name(&self) -> Cow<'static, str> {
        Cow::from("GetItOverWith")
    }
}

#[derive(Clone)]
pub struct DilutedPlayer<P: StrugglePlayer>(pub P, pub f64);

impl<P: StrugglePlayer> StrugglePlayer for DilutedPlayer<P> {
    fn select_move<'a>(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &'a [StruggleMove],
        rng: &mut SmallRng,
    ) -> &'a StruggleMove {
        if rng.gen::<f64>() < self.1 {
            self.0.select_move(ctx, board, moves, rng)
        } else {
            moves.choose(rng).unwrap()
        }
    }
}

impl<P: StrugglePlayer> NamedPlayer for DilutedPlayer<P> {
    fn name(&self) -> Cow<'static, str> {
        Cow::from(format!("{} {:.0}%", self.0.name(), self.1 * 100.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board_with_pieces(red: u8, yellow: u8) -> Board {
        let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
        board.tiles[red as usize] = Some(PlayerColor::Red);
        board.tiles[yellow as usize] = Some(PlayerColor::Yellow);
        board.update_piece_cache();
        board
    }

    #[test]
    fn piece_within_enemy_reach_is_at_risk() {
        let at_risk = board_with_pieces(8, 5);
        let safe = board_with_pieces(8, 20);

        assert!(
            heuristic_evaluate_side(&DEFAULT_PARAMS, &at_risk, PlayerColor::Red, PlayerColor::Yellow)
                < heuristic_evaluate_side(&DEFAULT_PARAMS, &safe, PlayerColor::Red, PlayerColor::Yellow)
        );
    }

    #[test]
    fn no_risk_from_enemy_past_its_goal_entrance() {
        // Yellow's goal entrance is tile 13, so moving 3 tiles from 12 enters the goal instead of tile 15
        let past_goal = board_with_pieces(15, 12);
        let far = board_with_pieces(15, 2);

        assert_eq!(
            heuristic_evaluate_side(&DEFAULT_PARAMS, &past_goal, PlayerColor::Red, PlayerColor::Yellow),
            heuristic_evaluate_side(&DEFAULT_PARAMS, &far, PlayerColor::Red, PlayerColor::Yellow)
        );
    }

    #[test]
    fn probability_of_being_eaten() {
        let one_roll = board_with_pieces(8, 5);
        let two_rolls = board_with_pieces(8, 25);
        let (_, yellow) = one_roll.get_pieces(PlayerColor::Red, PlayerColor::Yellow);
        let (_, yellow_far) = two_rolls.get_pieces(PlayerColor::Red, PlayerColor::Yellow);

        let p_one = super::probability_of_being_eaten(&one_roll, 8, PlayerColor::Yellow, yellow);
        let p_two = super::probability_of_being_eaten(&two_rolls, 8, PlayerColor::Yellow, yellow_far);

        // Yellow also has 3 pieces waiting, and tile 8 is not within reach of its start (14)
        assert!((p_one - 1.0 / 6.0).abs() < 1e-12);
        assert!((p_two - 1.0 / 36.0).abs() < 1e-12);
    }
}
