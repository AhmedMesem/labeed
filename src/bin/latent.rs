//! **One text, one map, one number.**
//!
//! The run reads a text, builds the map at the width the line names, trains it on a bounded pass, prices
//! it in bits, and prints the orbit the map produces and the balance of every declaration. It reads no
//! corpus of its own: `TEXT` names the file, and a path that is not there is a run with no text and not
//! a run on a default.
//!
//! Every line is `KEY|field value|...|measured` or `|computed`, and a computed line is arithmetic on the
//! measured ones, named as such. There is no number in this output that is a count of anything: `V` is
//! bytes, `8V` is bits, `M` enters as `log2`, `J` is bits, and a declaration's confidence is a balance in
//! bits.

use std::process::ExitCode;

use labeed::latent::{self, Map};
use labeed::{byte_per_position, depth_bits, objective, orbit_bits};

fn env_number<T: std::str::FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn main() -> ExitCode {
    let path = std::env::var("TEXT")
        .or_else(|_| std::env::var("CORPUS"))
        .unwrap_or_else(|_| "tests/line/text.txt".to_string());
    let text = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{path}: {error}");
            return ExitCode::from(2);
        }
    };
    if text.len() < 2 {
        eprintln!("{path}: a text of {} bytes has no position to price", text.len());
        return ExitCode::from(2);
    }

    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let epochs: usize = env_number("EPOCHS", 200);
    let cap: usize = env_number("CAP", 4096);
    let rate: f64 = env_number("RATE", 0.5);
    let clip: f64 = env_number("CLIP", 1.0);
    let steps = latent::depth(d);
    let mut map = Map::new(seed, d);
    map.quantize();

    println!(
        "CONFIG|head {}|dirty {}|d {d}|value bits {}|state {} bits|V {} bytes|depth {steps}|seed {seed}|epochs {epochs}|rate {rate}|clip {clip}|cap {cap}|text {path}|bytes {}|measured",
        env!("LABEED_HEAD"),
        env!("LABEED_DIRTY"),
        latent::VALUE_BITS,
        map.state_bits(),
        map.bytes(),
        text.len(),
    );

    let (before, n) = latent::bits_per_position(&map, &text, steps, true);
    let stride = latent::train(&mut map, &text, epochs, rate, steps, cap, clip);
    let (trained, _) = latent::bits_per_position(&map, &text, steps, true);
    map.quantize();
    let (after, _) = latent::bits_per_position(&map, &text, steps, true);
    let seen = n.div_ceil(stride.max(1));
    println!(
        "TRAIN|positions {n}|one epoch reads {seen} (stride {stride})|epochs {epochs}|rate {rate}|clip {clip}|H before {before:.6}|H trained {trained:.6}|H after {after:.6}|bits a position|measured"
    );

    let x = latent::first_state(&text, d).expect("a text longer than the state has a first state");
    let cap_orbit = 8 * steps;
    let (mu, c, closed) = latent::orbit(&map, &x, cap_orbit);
    let n_bits = map.state_bits();
    let m = steps + 1;
    let orbit = orbit_bits(mu, c, n_bits);
    let map_cost = labeed::map_bits(map.bytes(), m);
    // **An orbit that did not close is a lower bound and not a length.** The law compares the orbit with
    // the map, and an orbit still moving after every state the run read is at least that long, so the
    // verdict is the bound's and the line says which it is.
    let cheaper = labeed::map_is_cheaper(mu, c, n_bits, map.bytes(), m);
    println!(
        "ORBIT|tail {mu}|cycle {c}|closed {}|states read {cap_orbit}|orbit {} {orbit:.4} bits|map {map_cost:.4} bits|map cheaper {cheaper}{}|measured",
        if closed { "yes" } else { "no" },
        if closed { "" } else { "at least" },
        if closed { "" } else { " (a lower bound)" },
    );

    for line in labeed::step::lines(&map, &text, steps) {
        println!("{line}");
    }

    let j = objective(after, n, map.bytes(), m);
    let depth = depth_bits(map.bytes(), n_bits, m);
    let byte = byte_per_position(n);
    println!(
        "DEPTH|8V {:.4} bits|state {n_bits} bits|8V/state {depth:.6}|depth {steps}|log2M {:.4} bits|computed",
        map.store_bits(),
        (m as f64).log2(),
    );
    println!(
        "PRICE|H {after:.6}|N {n}|8V {:.4}|log2M {:.4}|J {j:.4} bits|J {:.6e} J|J per position {:.6}|one byte {byte:.10} bits a position|computed",
        map.store_bits(),
        (m as f64).log2(),
        labeed::joules(j),
        j / n as f64,
    );
    ExitCode::SUCCESS
}
