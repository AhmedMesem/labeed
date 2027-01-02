//! **Does the geometry buy steps?**
//!
//! One map, one text, one update. The run trains the map the way the tree already trains it and again with
//! the update preconditioned by the Fisher, from the same seed, on the same positions, and prints `H` on a
//! held-out text at every epoch, so the comparison is two curves and not two endpoints. The last epoch's
//! store is priced the same way `latent` prices it, and the metric's own bytes are on their own line: it is
//! computed per epoch, so `V` does not move and the price is wall clock.
//!
//! Every line is `KEY|field value|...|measured` or `|computed`.

use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use labeed::geom::{self, Metric};
use labeed::latent::{self, Map};
use labeed::{depth_bits, objective};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(key: &str) -> Result<Vec<u8>, String> {
    let path = std::env::var(key).map_err(|_| format!("{key} names no text"))?;
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

fn main() -> ExitCode {
    let train = match read("TEXT") {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        }
    };
    let held = match read("EVAL") {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        }
    };

    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let epochs: usize = env_number("EPOCHS", 40);
    let cap: usize = env_number("CAP", 4096);
    let rate: f64 = env_number("RATE", 0.5);
    let clip: f64 = env_number("CLIP", 1.0);
    let damp: f64 = env_number("DAMP", 1e-4);
    let check_bytes: usize = env_number("CHECK_BYTES", 2000);
    let eval_bytes: usize = env_number("EVAL_BYTES", 20000);
    let metric = match Metric::parse(&std::env::var("METRIC").unwrap_or_else(|_| "plain".to_string())) {
        Some(metric) => metric,
        None => {
            eprintln!("METRIC is plain, diag or full");
            return ExitCode::from(2);
        }
    };

    let steps = latent::depth(d);
    let mut map = Map::new(seed, d);
    map.quantize();

    let eval = &held[..eval_bytes.min(held.len())];
    let check = &held[..check_bytes.min(held.len())];

    println!(
        "CONFIG|head {}|dirty {}|d {d}|metric {}|rate {rate}|damp {damp}|clip {clip}|seed {seed}|epochs {epochs}|cap {cap}|depth {steps}|V {} bytes|text {} bytes|held {} bytes|held check {} bytes|measured",
        env!("LABEED_HEAD"),
        env!("LABEED_DIRTY"),
        metric.name(),
        map.bytes(),
        train.len(),
        eval.len(),
        check.len(),
    );

    let (h_before, _) = latent::bits_per_position(&map, check, steps, true);
    let (rows, stride) = geom::epoch_rows(&train, d, cap);
    println!(
        "POSITIONS|rows {}|stride {stride}|one epoch reads {}|H before {h_before:.6}|measured",
        rows.len(),
        rows.len()
    );

    let n = geom::params(&map);
    let mut total_fisher = 0.0;
    let mut total_solve = 0.0;
    let mut ridge = 0.0;
    let start = Instant::now();
    for e in 1..=epochs {
        let t = Instant::now();
        let ep = geom::epoch(&map, &rows, steps, metric, damp);
        total_fisher += ep.fisher_seconds;
        total_solve += ep.solve_seconds;
        ridge = ep.ridge;
        let norm = ep.delta.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale = if norm > clip { clip / norm } else { 1.0 };
        let mut theta = geom::pack(&map);
        for at in 0..n {
            theta[at] -= rate * scale * ep.delta[at];
        }
        geom::unpack(&mut map, &theta);
        let seconds = t.elapsed().as_secs_f64();
        let (h, _) = latent::bits_per_position(&map, check, steps, true);
        println!(
            "EPOCH|epoch {e}|H {h:.6}|step {:.6}|norm {norm:.6}|clip {scale:.6}|ridge {ridge:.3e}|seconds {seconds:.3}|fisher {:.3}|solve {:.4}|measured",
            rate * scale,
            ep.fisher_seconds,
            ep.solve_seconds,
        );
    }
    let train_seconds = start.elapsed().as_secs_f64();

    let (h_trained, n_eval) = latent::bits_per_position(&map, eval, steps, true);
    map.quantize();
    let (h_after, _) = latent::bits_per_position(&map, eval, steps, true);
    let m = steps + 1;
    let j = objective(h_after, n_eval, map.bytes(), m);
    println!(
        "TRAIN|epochs {epochs}|rate {rate}|H trained {h_trained:.6}|H after {h_after:.6}|grain costs {:.6} bits a position|seconds {train_seconds:.3}|measured",
        h_after - h_trained,
    );
    println!(
        "PRICE|H {h_after:.6}|N {n_eval}|8V {:.4}|log2M {:.4}|J {j:.4} bits|J per position {:.6}|computed",
        map.store_bits(),
        (m as f64).log2(),
        j / n_eval as f64,
    );
    println!(
        "FISHER|metric {}|params {n}|stored bytes {}|computed bytes 0|fisher seconds {total_fisher:.3}|solve seconds {total_solve:.4}|ridge {ridge:.3e}|depth {:.6}|computed",
        metric.name(),
        metric.stored_bytes(n),
        depth_bits(map.bytes(), map.state_bits(), m),
    );
    ExitCode::SUCCESS
}
