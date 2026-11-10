//! Exact solver for the two-player game with Red and Yellow on opposite sides of the board.
//!
//! A state is seen from the player about to roll ("mover"), rotated so that the mover is Red.
//! The other player's tiles are stored in the same frame, so their start is tile 14.
//! Pieces of one player are interchangeable, so each side is a goal bitmask, a tile bitmask
//! and the implied number of pieces at home. States are ranked into a dense index, grouped
//! into layers by the pair of goal configs, and solved with Gauss–Seidel value iteration.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicU32, Ordering::Relaxed},
        Arc,
    },
    time::Instant,
};

use arrayvec::ArrayVec;
use rayon::prelude::*;

use crate::game::NamedPlayer;

use super::{
    board::{Board, StruggleMove},
    players::{GameContext, StrugglePlayer},
    PlayerColor,
};

const TILES: u32 = 28;
const TILE_MASK: u32 = (1 << TILES) - 1;
const FULL_GOAL: u8 = 0b1111;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Side {
    pub tiles: u32,
    pub goal: u8,
}

impl Side {
    pub fn home(self) -> u32 {
        4 - self.tiles.count_ones() - self.goal.count_ones()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct State {
    pub mover: Side,
    pub other: Side,
}

/// Maps tiles between the two players' frames. Rotating by half the board is its own inverse.
fn rotate(tiles: u32) -> u32 {
    ((tiles >> 14) | (tiles << 14)) & TILE_MASK
}

impl State {
    pub const INITIAL: State = State {
        mover: Side { tiles: 0, goal: 0 },
        other: Side { tiles: 0, goal: 0 },
    };

    /// The same position with the other player to roll.
    pub fn swapped(self) -> State {
        State {
            mover: Side { tiles: rotate(self.other.tiles), ..self.other },
            other: Side { tiles: rotate(self.mover.tiles), ..self.mover },
        }
    }

    /// Board steps taken by both players' pieces, counting entering as one step.
    /// Every move except a capture increases it.
    pub fn progress(self) -> u32 {
        fn steps(mut tiles: u32) -> u32 {
            let mut sum = 0;
            while tiles != 0 {
                sum += tiles.trailing_zeros() + 1;
                tiles &= tiles - 1;
            }
            sum
        }
        steps(self.mover.tiles) + steps(rotate(self.other.tiles))
    }

    pub fn from_board(board: &Board, player: PlayerColor) -> State {
        let side = |color: PlayerColor| {
            let mut tiles = 0;
            for (i, cell) in board.tiles.iter().enumerate() {
                if *cell == Some(color) {
                    tiles |= 1 << i;
                }
            }
            let mut goal = 0;
            for (i, cell) in board.goals[color as usize].iter().enumerate() {
                if cell.is_some() {
                    goal |= 1 << i;
                }
            }
            Side { tiles, goal }
        };

        let state = State { mover: side(PlayerColor::Red), other: side(PlayerColor::Yellow) };
        match player {
            PlayerColor::Red => state,
            PlayerColor::Yellow => state.swapped(),
            _ => panic!("the solver only supports Red against Yellow"),
        }
    }

    /// A board with Red as the mover.
    pub fn to_board(self) -> Board {
        let mut board = Board::new(PlayerColor::Red, PlayerColor::Yellow);
        for (color, side) in [(PlayerColor::Red, self.mover), (PlayerColor::Yellow, self.other)] {
            for t in 0..TILES {
                if side.tiles & (1 << t) != 0 {
                    board.tiles[t as usize] = Some(color);
                }
            }
            for slot in 0..4 {
                if side.goal & (1 << slot) != 0 {
                    board.goals[color as usize][slot] = Some(color);
                }
            }
            board.home_bases[color as usize].pieces_waiting = side.home() as u8;
        }
        board.update_piece_cache();
        board
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Successor {
    /// The mover filled their goal.
    Win,
    /// After a 6 the mover rolls again.
    Again(State),
    /// The position from the other player's point of view.
    Swap(State),
}

/// The successors of the legal moves for one roll. Empty if the roll has no legal move.
#[inline(always)]
pub fn successors(s: State, roll: u32) -> ArrayVec<Successor, 4> {
    let mut out = ArrayVec::new();
    let Side { tiles: m, goal: gm } = s.mover;
    let o = s.other.tiles;
    let go = s.other.goal;

    let mut push = |m: u32, gm: u8, o: u32| {
        let next = if gm == FULL_GOAL {
            Successor::Win
        } else if roll == 6 {
            Successor::Again(State { mover: Side { tiles: m, goal: gm }, other: Side { tiles: o, goal: go } })
        } else {
            Successor::Swap(State {
                mover: Side { tiles: rotate(o), goal: go },
                other: Side { tiles: rotate(m), goal: gm },
            })
        };
        out.push(next);
    };

    if roll == 6 && s.mover.home() > 0 && m & 1 == 0 {
        push(m | 1, gm, o & !1);
    }

    let mut pieces = m;
    while pieces != 0 {
        let t = pieces.trailing_zeros();
        pieces &= pieces - 1;
        let dest = t + roll;
        if dest < TILES {
            if m & (1 << dest) == 0 {
                push(m ^ (1 << t) ^ (1 << dest), gm, o & !(1 << dest));
            }
        } else {
            let slot = dest - TILES;
            if slot < 4 && gm & (1 << slot) == 0 {
                push(m ^ (1 << t), gm | (1 << slot), o);
            }
        }
    }

    let mut goal_pieces = gm;
    while goal_pieces != 0 {
        let i = goal_pieces.trailing_zeros();
        goal_pieces &= goal_pieces - 1;
        let j = i + roll;
        if j < 4 && gm & (1 << j) == 0 {
            push(m, gm ^ (1 << i) ^ (1 << j), o);
        }
    }

    out
}

/// Binomial coefficients C(n, k) for n ≤ 28, k ≤ 4.
const BINOM: [[u32; 5]; 29] = {
    let mut table = [[0; 5]; 29];
    let mut n = 0;
    while n < 29 {
        table[n][0] = 1;
        let mut k = 1;
        while k < 5 {
            table[n][k] = if n == 0 { 0 } else { table[n - 1][k - 1] + table[n - 1][k] };
            k += 1;
        }
        n += 1;
    }
    table
};

/// Rank of a set of tiles among the sets of the same size (combinatorial number system).
#[inline(always)]
fn rank_subset(mut tiles: u32) -> u32 {
    let mut rank = 0;
    let mut k = 1;
    while tiles != 0 {
        rank += BINOM[tiles.trailing_zeros() as usize][k];
        k += 1;
        tiles &= tiles - 1;
    }
    rank
}

fn unrank_subset(mut rank: u32, k: usize) -> u32 {
    let mut tiles = 0;
    let mut n = TILES as usize;
    for k in (1..=k).rev() {
        n -= 1;
        while BINOM[n][k] > rank {
            n -= 1;
        }
        rank -= BINOM[n][k];
        tiles |= 1 << n;
    }
    tiles
}

/// Packs the bits of `value` selected by `mask` into the low bits.
#[inline(always)]
fn pext(value: u32, mask: u32) -> u32 {
    #[cfg(target_feature = "bmi2")]
    unsafe {
        std::arch::x86_64::_pext_u32(value, mask)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let (mut out, mut bit, mut mask) = (0, 1, mask);
        while mask != 0 {
            if value & mask & mask.wrapping_neg() != 0 {
                out |= bit;
            }
            bit <<= 1;
            mask &= mask - 1;
        }
        out
    }
}

/// Inverse of `pext`.
fn pdep(value: u32, mask: u32) -> u32 {
    #[cfg(target_feature = "bmi2")]
    unsafe {
        std::arch::x86_64::_pdep_u32(value, mask)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let (mut out, mut bit, mut mask) = (0, 1, mask);
        while mask != 0 {
            let lowest = mask & mask.wrapping_neg();
            if value & bit != 0 {
                out |= lowest;
            }
            bit <<= 1;
            mask &= mask - 1;
        }
        out
    }
}

/// Dense index of the non-terminal states where both players have at least `min_goal_pieces`
/// pieces in their goal. That set is closed under moves, so it can be solved on its own.
///
/// Index = layer offset + block offset for the board piece counts
///       + rank(mover tiles) · C(28 − mover count, other count) + rank(other tiles among free tiles).
pub struct Index {
    pub min_goal_pieces: u32,
    layer_offset: [[u64; 16]; 16],
    /// Offsets of the (mover, other) board count blocks, by non-goal pieces (mover, other)
    block_offset: [[[[u32; 5]; 5]; 5]; 5],
    /// Layer sizes by non-goal pieces (mover, other)
    layer_size: [[u32; 5]; 5],
    pub total: u64,
}

impl Index {
    pub fn new(min_goal_pieces: u32) -> Index {
        let mut block_offset = [[[[0; 5]; 5]; 5]; 5];
        let mut layer_size = [[0; 5]; 5];
        for nm in 0..5 {
            for no in 0..5 {
                let mut offset = 0;
                for bm in 0..=nm {
                    for bo in 0..=no {
                        block_offset[nm][no][bm][bo] = offset;
                        offset += BINOM[28][bm] * BINOM[28 - bm][bo];
                    }
                }
                layer_size[nm][no] = offset;
            }
        }

        let mut layer_offset = [[u64::MAX; 16]; 16];
        let mut total = 0;
        for gm in 0..FULL_GOAL {
            for go in 0..FULL_GOAL {
                if gm.count_ones() >= min_goal_pieces && go.count_ones() >= min_goal_pieces {
                    layer_offset[gm as usize][go as usize] = total;
                    total += layer_size[4 - gm.count_ones() as usize][4 - go.count_ones() as usize] as u64;
                }
            }
        }

        Index { min_goal_pieces, layer_offset, block_offset, layer_size, total }
    }

    pub fn contains_layer(&self, gm: u8, go: u8) -> bool {
        gm != FULL_GOAL && go != FULL_GOAL && self.layer_offset[gm as usize][go as usize] != u64::MAX
    }

    pub fn layer_size(&self, gm: u8, go: u8) -> u32 {
        self.layer_size[4 - gm.count_ones() as usize][4 - go.count_ones() as usize]
    }

    /// Position of the state within its layer.
    #[inline(always)]
    pub fn local(&self, s: State) -> u32 {
        let (m, o) = (s.mover.tiles, s.other.tiles);
        let (bm, bo) = (m.count_ones() as usize, o.count_ones() as usize);
        let nm = 4 - s.mover.goal.count_ones() as usize;
        let no = 4 - s.other.goal.count_ones() as usize;
        self.block_offset[nm][no][bm][bo]
            + rank_subset(m) * BINOM[28 - bm][bo]
            + rank_subset(pext(o, !m & TILE_MASK))
    }

    #[inline(always)]
    pub fn index(&self, s: State) -> usize {
        (self.layer_offset[s.mover.goal as usize][s.other.goal as usize] + self.local(s) as u64) as usize
    }

    pub fn unrank(&self, gm: u8, go: u8, local: u32) -> State {
        let nm = 4 - gm.count_ones() as usize;
        let no = 4 - go.count_ones() as usize;
        let offsets = &self.block_offset[nm][no];
        let (mut bm, mut bo) = (0, 0);
        for m in 0..=nm {
            for o in 0..=no {
                if offsets[m][o] <= local {
                    (bm, bo) = (m, o);
                }
            }
        }
        let rest = local - offsets[bm][bo];
        let per_mover = BINOM[28 - bm][bo];
        let m = unrank_subset(rest / per_mover, bm);
        let o = pdep(unrank_subset(rest % per_mover, bo), !m & TILE_MASK);
        State { mover: Side { tiles: m, goal: gm }, other: Side { tiles: o, goal: go } }
    }
}

/// Win probabilities of the mover, stored as f32 bits. Reads and writes are relaxed atomics,
/// so threads may read values that are being updated in the same sweep.
struct Values(Vec<AtomicU32>);

impl Values {
    fn zeroed(len: usize) -> Values {
        // AtomicU32 has the same layout as u32, and zeroed memory comes straight from the OS
        let mut raw = std::mem::ManuallyDrop::new(vec![0u32; len]);
        let (ptr, len, cap) = (raw.as_mut_ptr(), raw.len(), raw.capacity());
        Values(unsafe { Vec::from_raw_parts(ptr as *mut AtomicU32, len, cap) })
    }

    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        f32::from_bits(self.0[i].load(Relaxed))
    }

    #[inline(always)]
    fn set(&self, i: usize, v: f32) {
        self.0[i].store(v.to_bits(), Relaxed)
    }
}

pub struct SolveOptions {
    /// Stop iterating a layer pair when no value changes more than this in a sweep
    pub tolerance: f32,
    /// Starting value of every state
    pub initial_value: f32,
    pub max_sweeps: u32,
    /// Print statistics for layer pairs with at least this many states
    pub log_min_states: u64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions { tolerance: 1e-6, initial_value: 0.5, max_sweeps: 10_000, log_min_states: 1_000_000 }
    }
}

#[derive(Default, Debug, Clone)]
pub struct SolveStats {
    pub states: u64,
    pub sweeps: u64,
    /// States evaluated, summed over sweeps
    pub evaluations: u64,
    pub max_sweeps_per_unit: u32,
    pub unconverged_units: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Both players maximize their own win probability. Values are the mover's win probability.
    ZeroSum,
    /// Both players maximize player A's win probability. Values are A's win probability, stored
    /// twice: for A to move, then for B to move.
    Collaborate,
}

impl Objective {
    fn roles(self) -> usize {
        match self {
            Objective::ZeroSum => 1,
            Objective::Collaborate => 2,
        }
    }
}

pub struct Solution {
    pub index: Index,
    pub objective: Objective,
    values: Values,
}

impl Solution {
    /// Mover's win probability under perfect play by both players.
    #[inline(always)]
    pub fn value(&self, s: State) -> f32 {
        debug_assert_eq!(self.objective, Objective::ZeroSum);
        self.values.get(self.index.index(s))
    }

    /// Player A's win probability when both players help A.
    pub fn collaborative_value(&self, s: State, mover_is_a: bool) -> f32 {
        assert_eq!(self.objective, Objective::Collaborate);
        self.role_value(s, !mover_is_a as usize)
    }

    #[inline(always)]
    fn role_value(&self, s: State, role: usize) -> f32 {
        self.values.get(self.index.index(s) + role * self.index.total as usize)
    }

    /// Bellman update: the mover picks the best move for each roll. A 6 without a legal move
    /// rolls again from the same state, so V = (rest + V) / 6, i.e. V = rest / 5.
    /// `role` is 1 when B is the mover in the collaborative objective.
    #[inline(always)]
    fn evaluate<const COLLABORATE: bool>(&self, s: State, role: usize) -> f32 {
        let after = |next: Successor| -> f64 {
            match (COLLABORATE, next) {
                (false, Successor::Win) => 1.0,
                (false, Successor::Again(t)) => self.role_value(t, 0) as f64,
                (false, Successor::Swap(t)) => 1.0 - self.role_value(t, 0) as f64,
                (true, Successor::Win) => (role == 0) as u32 as f64,
                (true, Successor::Again(t)) => self.role_value(t, role) as f64,
                (true, Successor::Swap(t)) => self.role_value(t, 1 - role) as f64,
            }
        };

        let mut sum = 0.0f64;
        for roll in 1..=6 {
            let mut best = -1.0f64;
            for next in successors(s, roll) {
                best = best.max(after(next));
            }
            if best >= 0.0 {
                sum += best;
            } else if roll == 6 {
                return (sum / 5.0) as f32;
            } else {
                sum += after(Successor::Swap(s.swapped()));
            }
        }
        (sum / 6.0) as f32
    }

    pub fn solve(min_goal_pieces: u32, objective: Objective, options: &SolveOptions) -> (Solution, SolveStats) {
        let index = Index::new(min_goal_pieces);
        let values = Values::zeroed(index.total as usize * objective.roles());
        let solution = Solution { index, objective, values };
        let mut stats = SolveStats::default();

        // Goal moves only increase the goal bitmask, so the layer pairs {a, b} with a larger
        // a + b are final when a pair is solved. Moves within a pair alternate between (a, b) and (b, a).
        let mut units = vec![];
        for a in 0..FULL_GOAL {
            for b in a..FULL_GOAL {
                if solution.index.contains_layer(a, b) {
                    units.push((a, b));
                }
            }
        }
        units.sort_by_key(|&(a, b)| std::cmp::Reverse(a as u32 + b as u32));

        for (a, b) in units {
            match objective {
                Objective::ZeroSum => solution.solve_unit::<false>(a, b, options, &mut stats),
                Objective::Collaborate => solution.solve_unit::<true>(a, b, options, &mut stats),
            }
        }

        (solution, stats)
    }

    fn solve_unit<const COLLABORATE: bool>(&self, a: u8, b: u8, options: &SolveOptions, stats: &mut SolveStats) {
        let roles = self.objective.roles();
        let total = self.index.total as usize;
        let started = Instant::now();
        let layers: Vec<(u8, u8)> = if a == b { vec![(a, a)] } else { vec![(a, b), (b, a)] };

        // States sorted by descending progress, so that non-capturing successors are updated
        // earlier in the same sweep. Key: inverted progress in the top byte, then the tiles.
        let mut orders = vec![];
        for &(gm, go) in &layers {
            let mut entries: Vec<u64> = (0..self.index.layer_size(gm, go))
                .into_par_iter()
                .map(|local| {
                    let s = self.index.unrank(gm, go, local);
                    for role in 0..roles {
                        self.values.set(self.index.index(s) + role * total, options.initial_value);
                    }
                    ((255 - s.progress() as u64) << 56) | ((s.other.tiles as u64) << 28) | s.mover.tiles as u64
                })
                .collect();
            entries.par_sort_unstable();

            let mut levels = vec![0; 257];
            for &e in &entries {
                levels[(e >> 56) as usize + 1] += 1;
            }
            for i in 1..levels.len() {
                levels[i] += levels[i - 1];
            }
            orders.push((gm, go, entries, levels));
        }
        let sort_time = started.elapsed();

        let states = orders.iter().map(|o| o.2.len() as u64).sum::<u64>() * roles as u64;
        let mut sweeps = 0;
        let mut delta = f32::INFINITY;
        let mut deltas = vec![];

        while delta >= options.tolerance && sweeps < options.max_sweeps {
            delta = 0.0;
            for level in 0..256 {
                for (gm, go, entries, levels) in &orders {
                    for role in 0..roles {
                        let chunk = &entries[levels[level]..levels[level + 1]];
                        let d = chunk
                            .par_iter()
                            .with_min_len(1024)
                            .map(|&e| {
                                let s = State {
                                    mover: Side { tiles: e as u32 & TILE_MASK, goal: *gm },
                                    other: Side { tiles: (e >> 28) as u32 & TILE_MASK, goal: *go },
                                };
                                let i = self.index.index(s) + role * total;
                                let v = self.evaluate::<COLLABORATE>(s, role);
                                let d = (v - self.values.get(i)).abs();
                                self.values.set(i, v);
                                d
                            })
                            .reduce(|| 0.0, f32::max);
                        delta = delta.max(d);
                    }
                }
            }
            sweeps += 1;
            deltas.push(delta);
        }

        stats.states += states;
        stats.sweeps += sweeps as u64;
        stats.evaluations += states * sweeps as u64;
        stats.max_sweeps_per_unit = stats.max_sweeps_per_unit.max(sweeps);
        if delta >= options.tolerance {
            stats.unconverged_units += 1;
        }

        if states >= options.log_min_states {
            let elapsed = started.elapsed();
            let solve_time = elapsed - sort_time;
            // Ratio of successive sweep deltas near the end estimates the contraction rate
            let rate = match deltas.len() {
                n if n >= 4 => format!("{:.3}", deltas[n - 2] / deltas[n - 3]),
                _ => "-".into(),
            };
            println!(
                "goals {:04b}/{:04b}: {:>11} states, {:>3} sweeps, rate {}, last Δ {:.1e}, order {:.1}s, solve {:.1}s ({:.1} ns/state/sweep)",
                a,
                b,
                states,
                sweeps,
                rate,
                delta,
                sort_time.as_secs_f64(),
                solve_time.as_secs_f64(),
                solve_time.as_secs_f64() * 1e9 / (states as f64 * sweeps as f64),
            );
        }
    }

    /// Largest difference between two solutions of the same states.
    pub fn max_difference(&self, other: &Solution) -> f32 {
        assert_eq!(self.values.0.len(), other.values.0.len());
        (0..self.values.0.len())
            .into_par_iter()
            .map(|i| (self.values.get(i) - other.values.get(i)).abs())
            .reduce(|| 0.0, f32::max)
    }

    fn magic(objective: Objective) -> &'static [u8; 8] {
        match objective {
            Objective::ZeroSum => b"STRGSOL1",
            Objective::Collaborate => b"STRGCOL1",
        }
    }

    /// Raw little-endian f32 values in index order, after a small header.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut out = BufWriter::with_capacity(1 << 24, File::create(path)?);
        out.write_all(Self::magic(self.objective))?;
        out.write_all(&self.index.min_goal_pieces.to_le_bytes())?;
        out.write_all(&self.index.total.to_le_bytes())?;
        let mut buffer = Vec::with_capacity(1 << 22);
        for chunk in self.values.0.chunks(1 << 20) {
            buffer.clear();
            for v in chunk {
                buffer.extend_from_slice(&v.load(Relaxed).to_le_bytes());
            }
            out.write_all(&buffer)?;
        }
        out.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Solution> {
        let invalid = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string());
        let mut input = BufReader::with_capacity(1 << 24, File::open(path)?);
        let mut header = [0; 20];
        input.read_exact(&mut header)?;
        let objective = [Objective::ZeroSum, Objective::Collaborate]
            .into_iter()
            .find(|&o| &header[..8] == Self::magic(o))
            .ok_or_else(|| invalid("not a solution file"))?;
        let index = Index::new(u32::from_le_bytes(header[8..12].try_into().unwrap()));
        if u64::from_le_bytes(header[12..20].try_into().unwrap()) != index.total {
            return Err(invalid("state count doesn't match the index"));
        }

        let values = Values::zeroed(index.total as usize * objective.roles());
        let mut buffer = vec![0u8; 4 << 20];
        for chunk in values.0.chunks(1 << 20) {
            let bytes = &mut buffer[..chunk.len() * 4];
            input.read_exact(bytes)?;
            for (v, b) in chunk.iter().zip(bytes.chunks_exact(4)) {
                v.store(u32::from_le_bytes(b.try_into().unwrap()), Relaxed);
            }
        }
        Ok(Solution { index, objective, values })
    }
}

/// Picks the move with the highest exact win probability.
#[derive(Clone)]
pub struct PerfectPlayer {
    pub solution: Arc<Solution>,
}

impl NamedPlayer for PerfectPlayer {
    fn name(&self) -> std::borrow::Cow<'static, str> {
        "Perfect".into()
    }
}

impl PerfectPlayer {
    /// Win probability of `player` after making `mov`.
    pub fn move_value(&self, board: &Board, ctx: &GameContext, mov: &StruggleMove) -> f32 {
        let after = board.with_move(ctx.current_player, mov);
        if after.get_winner().is_some() {
            1.0
        } else if ctx.dice == 6 {
            self.solution.value(State::from_board(&after, ctx.current_player))
        } else {
            1.0 - self.solution.value(State::from_board(&after, ctx.other_player))
        }
    }
}

impl StrugglePlayer for PerfectPlayer {
    fn select_move<'a>(
        &mut self,
        ctx: &GameContext,
        board: &Board,
        moves: &'a [StruggleMove],
        _rng: &mut rand::rngs::SmallRng,
    ) -> &'a StruggleMove {
        if moves.len() == 1 {
            return &moves[0];
        }
        moves
            .iter()
            .map(|m| (m, self.move_value(board, ctx, m)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rand::{rngs::SmallRng, Rng, SeedableRng};

    use super::*;

    fn random_state(rng: &mut SmallRng, min_goal_pieces: u32) -> State {
        loop {
            let gm = rng.gen_range(0..FULL_GOAL);
            let go = rng.gen_range(0..FULL_GOAL);
            let index = Index::new(min_goal_pieces);
            if index.contains_layer(gm, go) {
                let local = rng.gen_range(0..index.layer_size(gm, go));
                return index.unrank(gm, go, local);
            }
        }
    }

    #[test]
    fn state_count() {
        assert_eq!(Index::new(0).total, 1_099_331_955);
    }

    #[test]
    fn rank_roundtrip() {
        let index = Index::new(0);
        let mut rng = SmallRng::seed_from_u64(1);
        for _ in 0..200_000 {
            let gm = rng.gen_range(0..FULL_GOAL);
            let go = rng.gen_range(0..FULL_GOAL);
            let local = rng.gen_range(0..index.layer_size(gm, go));
            let s = index.unrank(gm, go, local);
            assert_eq!(s.mover.tiles & s.other.tiles, 0);
            assert_eq!(index.local(s), local);
            assert_eq!(s.swapped().swapped(), s);
        }
    }

    #[test]
    fn small_layers_are_dense() {
        let index = Index::new(3);
        let mut seen = vec![false; index.total as usize];
        for gm in 0..FULL_GOAL {
            for go in 0..FULL_GOAL {
                if index.contains_layer(gm, go) {
                    for local in 0..index.layer_size(gm, go) {
                        let i = index.index(index.unrank(gm, go, local));
                        assert!(!seen[i]);
                        seen[i] = true;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// Successors from the board rules: the state after each legal move, as the solver sees it.
    fn board_successors(s: State, roll: u8) -> Vec<Successor> {
        let board = s.to_board();
        let (red, yellow) = (PlayerColor::Red, PlayerColor::Yellow);
        board
            .get_moves(roll, red, yellow)
            .iter()
            .filter(|m| **m != StruggleMove::SkipTurn)
            .map(|m| {
                let after = board.with_move(red, m);
                if after.get_winner() == Some(red) {
                    Successor::Win
                } else if roll == 6 {
                    Successor::Again(State::from_board(&after, red))
                } else {
                    Successor::Swap(State::from_board(&after, yellow))
                }
            })
            .collect()
    }

    #[test]
    fn successors_match_board_rules() {
        let mut rng = SmallRng::seed_from_u64(2);
        for i in 0..200_000 {
            let s = random_state(&mut rng, (i % 4) as u32);
            assert_eq!(State::from_board(&s.to_board(), PlayerColor::Red), s);
            for roll in 1..=6 {
                let mut expected = board_successors(s, roll as u8);
                let mut actual = successors(s, roll).to_vec();
                let key = |x: &Successor| format!("{x:?}");
                expected.sort_by_key(key);
                actual.sort_by_key(key);
                assert_eq!(actual, expected, "{s:?} roll {roll}");
            }
        }
    }


    /// Plain value iteration over `Board` positions. Keys are (state, role) as in `Objective`.
    fn reference_values(states: &[State], objective: Objective) -> HashMap<(State, usize), f64> {
        let roles = objective.roles();
        let mut values: HashMap<(State, usize), f64> =
            states.iter().flat_map(|s| (0..roles).map(move |r| ((*s, r), 0.0))).collect();

        for _ in 0..2000 {
            let mut delta = 0.0f64;
            for &s in states {
                for role in 0..roles {
                    let after = |values: &HashMap<(State, usize), f64>, n: &Successor| match (objective, n) {
                        (Objective::ZeroSum, Successor::Win) => 1.0,
                        (Objective::ZeroSum, Successor::Again(t)) => values[&(*t, 0)],
                        (Objective::ZeroSum, Successor::Swap(t)) => 1.0 - values[&(*t, 0)],
                        (Objective::Collaborate, Successor::Win) => (role == 0) as u8 as f64,
                        (Objective::Collaborate, Successor::Again(t)) => values[&(*t, role)],
                        (Objective::Collaborate, Successor::Swap(t)) => values[&(*t, 1 - role)],
                    };

                    let mut sum = 0.0;
                    let mut six_skips = false;
                    for roll in 1..=6 {
                        let next = board_successors(s, roll);
                        if next.is_empty() {
                            if roll == 6 {
                                six_skips = true;
                            } else {
                                sum += after(&values, &Successor::Swap(s.swapped()));
                            }
                            continue;
                        }
                        sum += next.iter().map(|n| after(&values, n)).fold(f64::MIN, f64::max);
                    }
                    let v = if six_skips { sum / 5.0 } else { sum / 6.0 };
                    delta = delta.max((v - values[&(s, role)]).abs());
                    values.insert((s, role), v);
                }
            }
            if delta < 1e-12 {
                break;
            }
        }
        values
    }

    /// Compares with the reference solver on the states where both players have at least three
    /// pieces in their goal.
    #[test]
    fn matches_reference_solver() {
        let index = Index::new(3);
        let mut states = vec![];
        for gm in 0..FULL_GOAL {
            for go in 0..FULL_GOAL {
                if index.contains_layer(gm, go) {
                    states.extend((0..index.layer_size(gm, go)).map(|l| index.unrank(gm, go, l)));
                }
            }
        }

        for objective in [Objective::ZeroSum, Objective::Collaborate] {
            let values = reference_values(&states, objective);
            let options = SolveOptions { initial_value: 0.0, log_min_states: u64::MAX, ..Default::default() };
            let (solution, stats) = Solution::solve(3, objective, &options);
            assert_eq!(stats.unconverged_units, 0);
            for (&(s, role), &exact) in &values {
                let fast = solution.role_value(s, role) as f64;
                assert!((exact - fast).abs() < 1e-5, "{objective:?} {s:?} role {role}: {exact} vs {fast}");
            }
        }
    }
}
