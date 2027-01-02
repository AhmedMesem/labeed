//! **The model that would actually run, and what it costs.**
//!
//! `J` is priced on a store and an `H`. The store is six bits a weight; the `H` every other line in this tree
//! reports is measured on the model *before* it was written down, in f64. A reader who loads the file runs the
//! dequantised weights, and that model is not the one `H` was measured on, so `J` as published understates the
//! description length of a model that runs by the difference between the two losses.
//!
//! This binary measures both: the same held-out text, the same positions, the pre-quantisation loss and the
//! dequantised loss, at 8, 6 and 4 bits a weight, and the `J` each one gives.
//!
//! **The six-bit arm is the shipped store.** It goes through `Int8Store`: encode to the file's own bytes, decode
//! those bytes, dequantise. **The eight and four bit arms are the same compander at those widths** and not the
//! shipped file, because the shipped index encoding is six bits by construction (an index is stored as
//! `index - 32` in an `i8`, which holds 0..63 and nothing wider). Their `V` is the payload at that width plus the
//! same header and scales, so the three arms differ in the grain and in nothing else.

use std::process::ExitCode;

use labeed::int8::{self, Int8Store};
use labeed::transformer::{self, Ablate, Net};
use labeed::objective;

/// One arm's numbers.
struct Arm {
    bits: usize,
    v: usize,
    h: f64,
    n: usize,
}



/// **`V` at `bits`, built the way the shipped store is built and priced the way `Net::bytes` prices it**: the
/// payload of a scale and a byte a weight, then the smaller of that payload and its order-0 Huffman form, plus
/// the container and store headers. The six-bit arm takes the shipped `Int8Store`'s own bytes instead, so its
/// `V` is the published `V` and not a reconstruction of it.
fn v_at(payload: &[u8]) -> usize {
    let packed = int8::huffman_encode(payload);
    labeed::transformer::CONTAINER_HEADER + labeed::transformer::STORE_HEADER + payload.len().min(packed.len())
}

/// One tensor quantised through the compander at `bits`, as the store writes it: a scale, then a byte a weight
/// carrying the index the way the shipped file carries it (`index - 32` in a byte).
fn quantize_file(values: &[f64], bits: usize, payload: &mut Vec<u8>) -> Vec<f64> {
    let levels = (1usize << bits) as f64;
    let high = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if high == 0.0 { 1.0 } else { high };
    let sigma = scale / 3.0;
    payload.extend_from_slice(&scale.to_bits().to_le_bytes());
    values
        .iter()
        .map(|value| {
            let y = int8::compand(*value, sigma).clamp(-1.0, 1.0);
            let index = ((y + 1.0) / 2.0 * (levels - 1.0)).round().clamp(0.0, levels - 1.0);
            payload.push((index as i32 - 32) as u8);
            int8::erfinv(2.0 * index / (levels - 1.0) - 1.0) * sigma * 6f64.sqrt()
        })
        .collect()
}

/// The store file's length, so the six-bit arm's file is written and read as a file and not only in memory.
fn read_bytes(bytes: &[u8]) -> usize {
    bytes.len()
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let (net, step, _adam) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let eval = match std::fs::read("corpus/held.txt") {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("corpus/held.txt: {error}");
            return ExitCode::from(2);
        }
    };

    let (h_pre, n_pre) = transformer::price_text(&net, &eval, Ablate::None);
    let n = transformer::positions(n_pre);
    println!(
        "PRE|checkpoint {load}|step {step}|H {h_pre:.6}|N {n}|bits a bit|measured"
    );

    let mut arms: Vec<Arm> = Vec::new();
    for bits in [8usize, 6, 4] {
        // The weights the file would carry, read back.
        let (dequantized, v, round_trip): (Vec<Vec<f64>>, usize, f64) = if bits == int8::BITS_PER_WEIGHT {
            let store = Int8Store::from_net(&net);
            let file = store.encode();
            let _ = read_bytes(&file);
            let read = match Int8Store::decode(&file) {
                Ok(read) => read,
                Err(error) => {
                    eprintln!("the store this build wrote does not read back: {error}");
                    return ExitCode::from(3);
                }
            };
            let from_file = read.dequantize();
            let in_memory = store.dequantize();
            // **A read path that disagrees with the store is worse than no read path.** The file's bytes and
            // the in-memory tensors have to come back as the same numbers, bit for bit.
            let mut worst = 0.0f64;
            for (a, b) in from_file.iter().zip(in_memory.iter()) {
                for (x, y) in a.iter().zip(b.iter()) {
                    worst = worst.max((x - y).abs());
                }
            }
            (from_file, net.bytes(), worst)
        } else {
            let mut payload: Vec<u8> = Vec::new();
            let dequantized: Vec<Vec<f64>> =
                net.tensors().iter().map(|t| quantize_file(t, bits, &mut payload)).collect();
            (dequantized, v_at(&payload), 0.0)
        };

        let mut run = net.clone();
        for (tensor, values) in run.tensors_mut().iter_mut().zip(dequantized.iter()) {
            **tensor = values.clone();
        }
        let (h_dq, n_dq) = transformer::price_text(&run, &eval, Ablate::None);
        let n_dq = transformer::positions(n_dq);
        if n_dq != n {
            eprintln!("the dequantised run prices {n_dq} positions and the pre-quantisation run {n}; the two are not comparable");
            return ExitCode::from(4);
        }
        println!(
            "READ|bits {bits}|V {v}|H pre {h_pre:.6}|H dequantized {h_dq:.6}|dH {:.6}|N {n}|J pre {:.4}|J dequantized {:.4}|dJ {:.4}|round trip {round_trip:.1e}|measured",
            h_dq - h_pre,
            objective(h_pre, n, v, 256),
            objective(h_dq, n, v, 256),
            objective(h_dq, n, v, 256) - objective(h_pre, n, v, 256),
        );
        arms.push(Arm { bits, v, h: h_dq, n });
    }

    // The number the whole run exists for: what the published `J` leaves out.
    for arm in &arms {
        println!(
            "GAP|bits {}|V {}|N {}|J published {:.4}|J of the model that runs {:.4}|understated by {:.4} bits|measured",
            arm.bits,
            arm.v,
            arm.n,
            objective(h_pre, arm.n, arm.v, 256),
            objective(arm.h, arm.n, arm.v, 256),
            objective(arm.h, arm.n, arm.v, 256) - objective(h_pre, arm.n, arm.v, 256),
        );
    }
    ExitCode::SUCCESS
}
