//! Solves the two-player game exactly and saves the values.
//! Run with `cargo run --release --example solve [zero-sum|collaborate] [min_goal_pieces] [output] [initial_value] [log_min_states]`.
//! `min_goal_pieces` > 0 solves only the endgame where both players have that many pieces in their goal.
//! `initial_value` = `bounds` solves from 0 and from 1 instead and prints the largest difference.

use std::{path::PathBuf, time::Instant};

use struggle_core::games::struggle::solver::{Objective, Solution, SolveOptions, State};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub fn main() {
    let mut args = std::env::args().skip(1);
    let objective = match args.next().as_deref() {
        None | Some("zero-sum") => Objective::ZeroSum,
        Some("collaborate") => Objective::Collaborate,
        Some(other) => panic!("unknown objective {other}"),
    };
    let min_goal_pieces: u32 = args.next().map(|s| s.parse().unwrap()).unwrap_or(0);
    let output = args.next().filter(|s| s != "-").map(PathBuf::from);
    let mut options = SolveOptions::default();
    let initial_value = args.next();
    if let Some(v) = args.next() {
        options.log_min_states = v.parse().unwrap();
    }

    if initial_value.as_deref() == Some("bounds") {
        options.initial_value = 0.0;
        let (low, _) = Solution::solve(min_goal_pieces, objective, &options);
        options.initial_value = 1.0;
        let (high, _) = Solution::solve(min_goal_pieces, objective, &options);
        println!("largest difference between solving from 0 and from 1: {:.2e}", low.max_difference(&high));
        return;
    }
    if let Some(v) = initial_value {
        options.initial_value = v.parse().unwrap();
    }

    let started = Instant::now();
    let (solution, stats) = Solution::solve(min_goal_pieces, objective, &options);
    let elapsed = started.elapsed().as_secs_f64();

    println!(
        "{} states, {:.1} sweeps on average, at most {} sweeps, {} unconverged layer pairs, {:.1}s ({:.1} ns per state evaluation)",
        stats.states,
        stats.evaluations as f64 / stats.states as f64,
        stats.max_sweeps_per_unit,
        stats.unconverged_units,
        elapsed,
        elapsed * 1e9 / stats.evaluations as f64,
    );
    if min_goal_pieces == 0 {
        match objective {
            Objective::ZeroSum => {
                println!("first player's win probability: {:.7}", solution.value(State::INITIAL))
            }
            Objective::Collaborate => println!(
                "A's win probability when both help A: {:.7} if A starts, {:.7} if B starts",
                solution.collaborative_value(State::INITIAL, true),
                solution.collaborative_value(State::INITIAL, false),
            ),
        }
    }

    if let Some(path) = output {
        let started = Instant::now();
        solution.save(&path).unwrap();
        println!("saved {} in {:.1}s", path.display(), started.elapsed().as_secs_f64());
    }
}
