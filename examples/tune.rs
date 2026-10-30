//! Automatic tuning of the `handcrafted_heuristic` constants.
//! Run with `cargo run --release --example tune <command>`, where command is one of:
//! - `scan [depth] [pairs]`: change one parameter at a time and play vs the defaults
//! - `spsa [depth] [iterations] [pairs_per_iteration] [7 starting values]`: tune with SPSA via self-play
//! - `validate [depth] [pairs] [7 values]`: play vs the defaults and vs Random on held-out seeds

use rand::{rngs::SmallRng, Rng, SeedableRng};
use struggle_core::games::struggle::{
    matches::play_match,
    players::{parameterized_expectiminimax, HeuristicParams, RandomPlayer},
};

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Free parameters. `base_piece_score` is fixed, since only ratios of the score constants matter.
const PARAM_NAMES: [&str; 7] = [
    "own_home_penalty",
    "advance_piece_multiplier",
    "base_piece_in_goal_score",
    "advance_piece_in_goal_multiplier",
    "can_enter_goal_bonus",
    "threat_weight",
    "relative_advancement_power",
];

/// Parameters tuned by SPSA. The others had no measurable effect in the scan, so they stay fixed.
const TUNED: [bool; 7] = [false, true, true, false, false, true, true];

/// Disjoint seed ranges, so that tuning never sees the dice used for evaluation
const SCAN_SEEDS: u32 = 1_000_000_000;
const SPSA_SEEDS: u32 = 2_000_000_000;
const VALIDATION_SEEDS: u32 = 3_000_000_000;

fn get(params: &HeuristicParams) -> [f64; 7] {
    [
        params.own_home_penalty,
        params.advance_piece_multiplier,
        params.base_piece_in_goal_score,
        params.advance_piece_in_goal_multiplier,
        params.can_enter_goal_bonus,
        params.threat_weight,
        params.relative_advancement_power(),
    ]
}

fn set(values: [f64; 7]) -> HeuristicParams {
    let mut params = HeuristicParams::default();
    params.own_home_penalty = values[0];
    params.advance_piece_multiplier = values[1];
    params.base_piece_in_goal_score = values[2];
    params.advance_piece_in_goal_multiplier = values[3];
    params.can_enter_goal_bonus = values[4];
    params.threat_weight = values[5];
    params.set_relative_advancement_power(values[6]);
    params
}

fn arg<T: std::str::FromStr>(args: &[String], i: usize, default: T) -> T
where
    T::Err: std::fmt::Debug,
{
    args.get(i).map(|s| s.parse().unwrap()).unwrap_or(default)
}

/// Parameter values from `args[from..from + 7]`, or the defaults if there are none.
fn values_arg(args: &[String], from: usize) -> [f64; 7] {
    match args.get(from..from + 7) {
        Some(values) => std::array::from_fn(|i| values[i].parse().unwrap()),
        None => get(&HeuristicParams::default()),
    }
}

fn scan(depth: u8, pairs: u32) {
    let defaults = get(&HeuristicParams::default());
    let baseline = parameterized_expectiminimax(HeuristicParams::default(), depth, "Default");

    println!("depth {depth}, {} games per row, win rate vs defaults", pairs * 2);
    println!("{:<34} {:>10} {:>16} {:>16}", "parameter", "default", "x0.5", "x1.5");

    for (i, name) in PARAM_NAMES.iter().enumerate() {
        let results = [0.5, 1.5].map(|factor| {
            let mut values = defaults;
            values[i] *= factor;
            let candidate = parameterized_expectiminimax(set(values), depth, "Candidate");
            play_match(&candidate, &baseline, SCAN_SEEDS..SCAN_SEEDS + pairs)
        });

        println!(
            "{:<34} {:>10.2} {:>9.2}% ±{:.2} {:>9.2}% ±{:.2}",
            name,
            defaults[i],
            results[0].a_win_rate * 100.0,
            results[0].margin * 100.0,
            results[1].a_win_rate * 100.0,
            results[1].margin * 100.0,
        );
    }
}

fn spsa(depth: u8, iterations: u32, pairs: u32, start: [f64; 7]) {
    // Work in log space, so that a perturbation is a relative change regardless of scale
    let mut theta = start.map(f64::ln);

    // Standard SPSA gain sequences
    let (a, big_a, alpha) = (4.0, iterations as f64 * 0.1, 0.602);
    let (c, gamma) = (0.15, 0.101);

    let mut rng = SmallRng::seed_from_u64(0x5f5a);
    let mut sum = [0.0; 7];
    let average_from = iterations / 2;

    println!("iteration,{}", PARAM_NAMES.join(","));

    for k in 0..iterations {
        let a_k = a / (k as f64 + 1.0 + big_a).powf(alpha);
        let c_k = c / (k as f64 + 1.0).powf(gamma);
        let delta: [f64; 7] = std::array::from_fn(|i| match (TUNED[i], rng.gen()) {
            (false, _) => 0.0,
            (true, true) => 1.0,
            (true, false) => -1.0,
        });

        let plus = std::array::from_fn(|i| (theta[i] + c_k * delta[i]).exp());
        let minus = std::array::from_fn(|i| (theta[i] - c_k * delta[i]).exp());
        let plus = parameterized_expectiminimax(set(plus), depth, "Plus");
        let minus = parameterized_expectiminimax(set(minus), depth, "Minus");

        let seeds = SPSA_SEEDS + k * pairs;
        let result = play_match(&plus, &minus, seeds..seeds + pairs);

        // Win rate of plus minus win rate of minus
        let difference = 2.0 * result.a_win_rate - 1.0;
        for i in 0..7 {
            theta[i] += a_k * difference / (2.0 * c_k) * delta[i];
        }

        if k >= average_from {
            for i in 0..7 {
                sum[i] += theta[i];
            }
        }

        if (k + 1) % 10 == 0 {
            let values = theta.map(|x| format!("{:.4}", x.exp()));
            println!("{},{}", k + 1, values.join(","));
        }
    }

    let average = sum.map(|x| (x / (iterations - average_from) as f64).exp());
    println!("\naverage of the last {} iterations:", iterations - average_from);
    for (name, value) in PARAM_NAMES.iter().zip(average) {
        println!("{name:<34} {value:.4}");
    }
}

fn validate(depth: u8, pairs: u32, values: [f64; 7]) {
    let seeds = VALIDATION_SEEDS..VALIDATION_SEEDS + pairs;
    let candidate = parameterized_expectiminimax(set(values), depth, "Candidate");
    let baseline = parameterized_expectiminimax(HeuristicParams::default(), depth, "Default");

    let print = |label: &str, result: struggle_core::games::struggle::matches::MatchResult| {
        println!(
            "{label:<24} {:>7.2}% ±{:.2}  ({} games)",
            result.a_win_rate * 100.0,
            result.margin * 100.0,
            result.games
        )
    };

    println!("depth {depth}, values {values:?}");
    print("candidate vs default", play_match(&candidate, &baseline, seeds.clone()));
    print("candidate vs Random", play_match(&candidate, &RandomPlayer, seeds.clone()));
    print("default vs Random", play_match(&baseline, &RandomPlayer, seeds));
}

pub fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let start = std::time::Instant::now();

    match args.first().map(String::as_str) {
        Some("scan") => scan(arg(&args, 1, 1), arg(&args, 2, 100_000)),
        Some("spsa") => spsa(
            arg(&args, 1, 1),
            arg(&args, 2, 500),
            arg(&args, 3, 10_000),
            values_arg(&args, 4),
        ),
        Some("validate") => validate(arg(&args, 1, 1), arg(&args, 2, 100_000), values_arg(&args, 3)),
        _ => panic!("Unknown command, see the doc comment for usage"),
    }

    println!("\n{:.1}s", start.elapsed().as_secs_f64());
}
