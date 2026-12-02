//! Lookup tables and sweep order of the solver's state index, shared by the GPU solver examples.

use rayon::prelude::*;
use struggle_core::games::struggle::solver::{Index, Objective, Side, Solution, SolveOptions, State};

pub const FULL_GOAL: u8 = 0b1111;

/// Offsets of the lookup tables within `tables`: binomials first
pub const BLOCK_TABLE: usize = 29 * 5;
pub const LAYER_TABLE: usize = BLOCK_TABLE + 625;

/// The binomial, block offset and layer offset tables of the state index, read through its public API.
pub fn tables(index: &Index) -> Vec<u32> {
    let mut t = vec![0u32; LAYER_TABLE + 256];
    for n in 0..29 {
        t[n * 5] = 1;
        for k in 1..5 {
            t[n * 5 + k] = if n == 0 { 0 } else { t[(n - 1) * 5 + k - 1] + t[(n - 1) * 5 + k] };
        }
    }
    // The first state of a block has both players' pieces on the lowest free tiles
    for nm in 0..5usize {
        for no in 0..5usize {
            for bm in 0..=nm {
                for bo in 0..=no {
                    let state = State {
                        mover: Side { tiles: (1 << bm) - 1, goal: (1 << (4 - nm)) - 1 },
                        other: Side { tiles: ((1 << bo) - 1) << bm, goal: (1 << (4 - no)) - 1 },
                    };
                    t[BLOCK_TABLE + ((nm * 5 + no) * 5 + bm) * 5 + bo] = index.local(state);
                }
            }
        }
    }
    for gm in 0..FULL_GOAL {
        for go in 0..FULL_GOAL {
            if index.contains_layer(gm, go) {
                let empty = State { mover: Side { tiles: 0, goal: gm }, other: Side { tiles: 0, goal: go } };
                t[LAYER_TABLE + gm as usize * 16 + go as usize] = index.index(empty) as u32;
            }
        }
    }
    t
}

/// The layer pairs in the order of `Solution::solve`.
pub fn units(index: &Index) -> Vec<(u8, u8)> {
    let mut units = vec![];
    for a in 0..FULL_GOAL {
        for b in a..FULL_GOAL {
            if index.contains_layer(a, b) {
                units.push((a, b));
            }
        }
    }
    units.sort_by_key(|&(a, b)| std::cmp::Reverse(a as u32 + b as u32));
    units
}

/// The states of a layer in descending progress order, as in `Solution::solve_unit`.
pub struct LayerOrder {
    pub gm: u8,
    pub go: u8,
    /// Inverted progress in the top byte, then the other player's tiles and the mover's tiles
    pub entries: Vec<u64>,
    /// Start of each progress level in `entries`
    pub levels: Vec<usize>,
}

pub fn order_layer(index: &Index, gm: u8, go: u8) -> LayerOrder {
    let mut entries: Vec<u64> = (0..index.layer_size(gm, go))
        .into_par_iter()
        .map(|local| {
            let s = index.unrank(gm, go, local);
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
    LayerOrder { gm, go, entries, levels }
}

/// Largest difference between `values` (in index order) and the CPU solution: the saved one for
/// the full game, a fresh solve otherwise.
pub fn difference_from_cpu(index: &Index, values: &[f32]) -> f32 {
    let reference = if index.min_goal_pieces == 0 {
        Solution::load("solved/values.bin".as_ref()).unwrap()
    } else {
        let options = SolveOptions { log_min_states: u64::MAX, ..Default::default() };
        Solution::solve(index.min_goal_pieces, Objective::ZeroSum, &options).0
    };
    let mut difference = 0.0f32;
    for gm in 0..FULL_GOAL {
        for go in 0..FULL_GOAL {
            if index.contains_layer(gm, go) {
                let d = (0..index.layer_size(gm, go))
                    .into_par_iter()
                    .map(|local| {
                        let s = index.unrank(gm, go, local);
                        (values[index.index(s)] - reference.value(s)).abs()
                    })
                    .reduce(|| 0.0, f32::max);
                difference = difference.max(d);
            }
        }
    }
    difference
}
