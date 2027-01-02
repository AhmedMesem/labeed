//! **Does the store earn a growth?**
//!
//! The run trains the map of `latent.rs` on one text, then asks whether a rank-`r` correction trained on a
//! second text earns its bytes. The question is `J`'s and not a schedule's:
//!
//!     ΔJ = N_old·ΔH_old + N_new·ΔH_new + 8·ΔV < 0
//!
//! so every step prints the two `ΔH`s on held-out text of both tasks, the `ΔV` in bytes, and the `ΔJ` they add
//! to. A step whose `ΔJ` is not negative does not grow the store; the run keeps the best step that does, and the
//! last block re-measures that one on the whole held text rather than on the sample the gate read.
//!
//! The adapter is trained on the new text alone and the old text is never shown to it, so a `ΔH_old` that is
//! not zero is forgetting measured on text the adapter did not train on, which is the number a gate for growth
//! exists to charge for. A random adapter of the same rank is put through the same gate as a control: a gate
//! that says yes to a correction that reads no better is a gate that says nothing.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::adapter::{self, Adapter};
use labeed::latent::{self, Map};
use labeed::{objective, BITS};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|value| value.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

fn main() -> ExitCode {
    let old_text_path = std::env::var("OLD_TEXT").unwrap_or_else(|_| "corpus/old.txt".to_string());
    let old_held_path = std::env::var("OLD_HELD").unwrap_or_else(|_| "corpus/old-held.txt".to_string());
    let new_text_path = std::env::var("NEW_TEXT").unwrap_or_else(|_| "corpus/new.txt".to_string());
    let new_held_path = std::env::var("NEW_HELD").unwrap_or_else(|_| "corpus/new-held.txt".to_string());
    let old_text = read(&old_text_path);
    let old_held = read(&old_held_path);
    let new_text = read(&new_text_path);
    let new_held = read(&new_held_path);

    let d: usize = env_number("D", 16);
    let seed: u64 = env_number("SEED", 11);
    let epochs: usize = env_number("EPOCHS", 100);
    let cap: usize = env_number("CAP", 4093);
    let rate: f64 = env_number("RATE", 0.5);
    let rank: usize = env_number("RANK", 4);
    let steps_adapter: usize = env_number("STEPS", 60);
    let rate_new: f64 = env_number("RATE_NEW", 0.05);
    let cap_new: usize = env_number("CAP_NEW", 8192);
    let sample_size: usize = env_number("SAMPLE", 100_000);
    let every: usize = env_number("EVERY", 5);

    println!(
        "HELD|old {old_text_path} {} bytes|old held {old_held_path} {} bytes|new {new_text_path} {} bytes|new held {new_held_path} {} bytes|measured",
        old_text.len(),
        old_held.len(),
        new_text.len(),
        new_held.len()
    );

    // **The store the old text leaves.** Trained the way the map's own binary trains it, at the width the file
    // holds it, with a cap whose stride is odd: a stride that is a multiple of eight reads one bit offset of the
    // byte and calls it the text, so the cap is chosen to make the stride odd and the stride is printed.
    let steps = latent::depth(d);
    let mut map = Map::new(seed, d);
    map.quantize();
    let stride = latent::train(&mut map, &old_text, epochs, rate, steps, cap, 1.0);
    map.quantize();
    let v = map.bytes();

    // The held text, both tasks, as the gate reads it and as the last block reads it whole.
    let (old_rows, old_stride) = adapter::sample(&old_held, d, sample_size);
    let (new_rows, new_stride) = adapter::sample(&new_held, d, sample_size);
    let n_old = old_held.len() * BITS - d;
    let n_new = new_held.len() * BITS - d;

    let before = (
        adapter::bits(&map, &old_rows, steps),
        adapter::bits(&map, &new_rows, steps),
    );
    println!(
        "BASE|map d {d}|depth {steps}|V {v} bytes|epochs {epochs}|cap {cap}|stride {stride}|rate {rate}|H old {:.6}|H new {:.6}|N old {n_old}|N new {n_new}|bits a bit|sampled 1 in {old_stride} and 1 in {new_stride}|measured",
        before.0, before.1
    );

    // **The rows the adapter trains on**, with the same odd-stride rule and the stride printed beside them.
    let rows = latent::positions(&new_text, d);
    let mut train_stride = rows.len().div_ceil(cap_new.max(1)).max(1);
    if train_stride % 2 == 0 {
        train_stride += 1;
    }
    let train_rows: Vec<(Vec<f64>, u8)> = rows.into_iter().step_by(train_stride).collect();

    // **Both factors start small and non-zero.** A rank-`r` correction whose second factor is zero has no
    // gradient on the first, so the step it can take is set by the other factor's size; two small draws let
    // both sides move from the first epoch. The scale is a training constant, like the map's rate.
    let init: f64 = env_number("INIT", 0.1);
    let mut adapter = Adapter::new(seed, d, rank);
    for (at, value) in adapter.left.iter_mut().chain(adapter.right.iter_mut()).enumerate() {
        *value = latent::draw(seed, 0x0700_0000_0000_0000 + at as u64) * init;
    }
    let mut best: Option<(usize, Adapter, adapter::Gate)> = None;
    let m = steps + 1;

    for epoch in 1..=steps_adapter {
        // One pass: the grown map is fixed for the whole epoch, so it is built once and not once a position.
        let grown = adapter.grown(&map);
        let mut dw = vec![0.0; d * d];
        let mut seen = 0usize;
        for (x, target) in train_rows.iter() {
            let grad = latent::backward(&grown, x, *target, steps, true);
            for at in 0..d * d {
                dw[at] += grad.w[at];
            }
            seen += 1;
        }
        if seen == 0 {
            eprintln!("{new_text_path}: too short to train on");
            return ExitCode::from(2);
        }
        let mean = 1.0 / seen as f64;
        let (mut dleft, mut dright) = adapter.backward(&dw);
        for value in dleft.iter_mut().chain(dright.iter_mut()) {
            *value *= mean;
        }
        let norm: f64 = dleft
            .iter()
            .chain(dright.iter())
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        for (value, grad) in adapter.left.iter_mut().zip(dleft.iter()) {
            *value -= rate_new * scale * grad;
        }
        for (value, grad) in adapter.right.iter_mut().zip(dright.iter()) {
            *value -= rate_new * scale * grad;
        }

        if epoch % every != 0 && epoch != steps_adapter {
            continue;
        }
        // **The gate, on the numbers the file would hold.**
        let mut written = adapter.clone();
        let clipped = written.quantize();
        let grown = written.grown(&map);
        let after = (
            adapter::bits(&grown, &old_rows, steps),
            adapter::bits(&grown, &new_rows, steps),
        );
        let gate = adapter::gate(before, after, n_old, n_new, v, written.bytes(), m);
        println!(
            "GATE|step {epoch}|rank {rank}|dV {} bytes|dH old {:+.6}|dH new {:+.6}|dJ {:+.4} bits|{}|clipped {clipped}|measured",
            gate.d_v,
            gate.d_h_old,
            gate.d_h_new,
            gate.d_j,
            if gate.grows() { "grows" } else { "refused" }
        );
        if gate.grows() && best.as_ref().is_none_or(|(_, _, held)| gate.d_j < held.d_j) {
            best = Some((epoch, written, gate));
        }
    }

    // **The control**: a random correction of the same rank, written at the same width, through the same gate.
    let mut random = Adapter::new(seed ^ 0x5eed_5eed, d, rank);
    for (at, value) in random.left.iter_mut().chain(random.right.iter_mut()).enumerate() {
        *value = latent::draw(seed ^ 0x5eed_5eed, 0x0500_0000_0000_0000 + at as u64) * 0.1;
    }
    random.quantize();
    let grown = random.grown(&map);
    let control = adapter::gate(
        before,
        (
            adapter::bits(&grown, &old_rows, steps),
            adapter::bits(&grown, &new_rows, steps),
        ),
        n_old,
        n_new,
        v,
        random.bytes(),
        m,
    );
    println!(
        "CONTROL|random rank {rank}|dV {} bytes|dH old {:+.6}|dH new {:+.6}|dJ {:+.4} bits|{}|measured",
        control.d_v,
        control.d_h_old,
        control.d_h_new,
        control.d_j,
        if control.grows() { "grows" } else { "refused" }
    );

    // **The decision, re-measured on the whole held text.** The gate reads a sample; this block reads every
    // position of both held texts, so a sampled yes that the whole text does not confirm is printed as a miss.
    let chosen = best;
    let grown_map = match &chosen {
        Some((_, written, _)) => written.grown(&map),
        None => map.clone(),
    };
    let whole_before = (
        latent::bits_per_position(&map, &old_held, steps, true).0,
        latent::bits_per_position(&map, &new_held, steps, true).0,
    );
    let whole_after = (
        latent::bits_per_position(&grown_map, &old_held, steps, true).0,
        latent::bits_per_position(&grown_map, &new_held, steps, true).0,
    );
    let whole = adapter::gate(
        whole_before,
        whole_after,
        n_old,
        n_new,
        v,
        chosen.as_ref().map_or(0, |(_, written, _)| written.bytes()),
        m,
    );
    match &chosen {
        Some((epoch, written, gate)) => println!(
            "DECIDE|adapter rank {rank}|V {} bytes|step {epoch}|gate dJ {:+.4} bits|whole dH old {:+.6}|whole dH new {:+.6}|whole dJ {:+.4} bits|{}|{}|measured",
            written.bytes(),
            gate.d_j,
            whole.d_h_old,
            whole.d_h_new,
            whole.d_j,
            if whole.grows() { "the store grows" } else { "the sample said grow and the whole text says no" },
            if written.clipped() > 0 { "clipped" } else { "no clip" }
        ),
        None => println!(
            "DECIDE|adapter rank {rank}|V {} bytes|no step passed the gate|whole dH old {:+.6}|whole dH new {:+.6}|whole dJ {:+.4} bits|the store does not grow|measured",
            2 * d * rank, whole.d_h_old, whole.d_h_new, whole.d_j
        ),
    }

    let j_before = objective(
        (whole_before.0 * n_old as f64 + whole_before.1 * n_new as f64) / (n_old + n_new) as f64,
        n_old + n_new,
        v,
        m,
    );
    let j_after = objective(
        (whole_after.0 * n_old as f64 + whole_after.1 * n_new as f64) / (n_old + n_new) as f64,
        n_old + n_new,
        v + chosen.as_ref().map_or(0, |(_, written, _)| written.bytes()),
        m,
    );
    println!(
        "PRICE|V before {v} bytes|V after {} bytes|H old {:.6} -> {:.6}|H new {:.6} -> {:.6}|J {j_before:.4} -> {j_after:.4} bits|dJ {:+.4}|computed",
        v + chosen.as_ref().map_or(0, |(_, written, _)| written.bytes()),
        whole_before.0,
        whole_after.0,
        whole_before.1,
        whole_after.1,
        j_after - j_before
    );

    if let Some((_, written, _)) = &chosen {
        println!(
            "ADAPTER|rank {rank}|bytes {}|clipped {} values|code length {:.1} bytes|order 0, table not counted|computed",
            written.bytes(),
            written.clipped(),
            written.code_bytes()
        );
    }
    ExitCode::SUCCESS
}
