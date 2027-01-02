//! **Does the geometry buy steps?** The same map, the same text, the same seed, two updates: the plain descent
//! the tree has always used, and the natural gradient that divides each coordinate by the Fisher information.
//!
//! The claim the name makes is that the metric is worth something - that a step in the direction the likelihood
//! says is steepest reaches a lower `H` in fewer steps than a step in the direction the gradient points. The
//! measurement is three numbers and they are all the same measurement read three ways: `H` after a fixed
//! budget, the steps each needs to reach a common `H`, and `J` at the end with each one's own store. If the
//! metric is not stored, its bytes are not in `V` and the line says so; what it costs instead is time, and the
//! run prints that too.

use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use labeed::latent::{self, Map, Step};
use labeed::{objective, BITS};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let d: usize = env_number("D", 16);
    let map_bytes: usize = env_number("MAP_BYTES", 120_000);
    let budget: usize = env_number("EPOCHS", 40);
    let rate: f64 = env_number("RATE", 0.5);
    let cap: usize = env_number("CAP", 2048);
    let eps: f64 = env_number("EPS", 1e-8);
    let checkpoints: usize = env_number("CHECKS", 4);
    let steps = latent::depth(d);
    let train = &text[..map_bytes.min(text.len())];

    println!(
        "CONFIG|text {text_path}|train {map_bytes}|epochs {budget}|rate {rate}|cap {cap}|eps {eps}|d {d}|depth {steps}|eval {held_path}|bytes {}|measured",
        held.len()
    );

    let mut curves = Vec::new();
    for natural in [false, true] {
        let mut map = Map::new(11, d);
        map.quantize();
        let mut points = Vec::new();
        let started = Instant::now();
        let mut spent = 0usize;
        for part in 0..checkpoints {
            let epochs = (budget / checkpoints).max(1);
            if natural {
                latent::train_natural(&mut map, train, epochs, steps, Step { rate, cap, clip: 1.0, eps });
            } else {
                latent::train(&mut map, train, epochs, rate, steps, cap, 1.0);
            }
            spent += epochs;
            map.quantize();
            let (h, n) = latent::bits_per_position(&map, &held, steps, true);
            points.push((spent, h, n));
            let _ = part;
        }
        let elapsed = started.elapsed().as_secs_f64();
        let (last_steps, h_last, n_last) = *points.last().expect("a curve of at least one point");
        let j = objective(h_last, n_last * BITS, map.bytes(), steps + 1);
        for (at, h, _) in points.iter() {
            println!(
                "CURVE|{}|epochs {at}|H {h:.6}|measured",
                if natural { "natural" } else { "plain" }
            );
        }
        println!(
            "RUN|{}|epochs {last_steps}|H {h_last:.6}|N {}|V {} bytes|J {j:.4}|seconds {elapsed:.3}|metric {}|measured",
            if natural { "natural" } else { "plain" },
            n_last * BITS,
            map.bytes(),
            if natural { "batch Fisher, not stored" } else { "none" },
        );
        curves.push((natural, points, elapsed));
    }

    // **The steps to a common `H`**: the first checkpoint at which each curve is at or below the other's final
    // `H`. A curve that never reaches it says so instead of a number that would be a guess.
    let (_, plain, plain_time) = &curves[0];
    let (_, natural, natural_time) = &curves[1];
    let target = plain.last().expect("a curve").1.max(natural.last().expect("a curve").1);
    let reach = |points: &Vec<(usize, f64, usize)>| points.iter().find(|(_, h, _)| *h <= target).map(|(at, _, _)| *at);
    println!(
        "REACH|target H {target:.6}|plain {:?}|natural {:?}|epochs|measured",
        reach(plain),
        reach(natural)
    );
    println!(
        "TIME|plain {plain_time:.3}|natural {natural_time:.3}|ratio {:.3}|seconds|computed",
        natural_time / plain_time.max(1e-9)
    );
    println!(
        "VERDICT|{}|measured",
        if natural.last().expect("a curve").1 < plain.last().expect("a curve").1 {
            "the geometry buys H at this budget"
        } else {
            "the geometry does not buy H at this budget"
        }
    );
    ExitCode::SUCCESS
}
