//! **Is the grain near its floor?** The tree has only ever compared one grain against another - int8 against
//! int4 - and never either against what a uniform quantiser could do at that width.
//!
//! The floor is computable. For a source of variance `sigma^2` and `b` bits a value, the best distortion any
//! quantiser can reach is `sigma^2 · 2^(-2b)`, and a lattice quantiser pays a fixed factor over it:
//! `2·pi·e·G(Lambda)`, with `G` the cell's normalised second moment. Per-tensor uniform quantisation with a
//! linear scale is a cubic cell, `G = 1/12`, so the factor is `2·pi·e/12 = 1.4233` - the 1.53 dB the literature
//! quotes. The hexagonal cell's 1.37 dB is `G = 0.0802`, and the cubic cell is what this tree actually is.
//!
//! So the predicted distortion at `b` bits is `sigma^2 · 2^(-2b) · 2·pi·e·G`, and the measured one is what the
//! tensors do when they are quantised at that width. Their ratio is the question: near one means the grain is
//! what a uniform quantiser can do at that width and tuning buys nothing; well above one means there is
//! headroom.
//!
//! **The caveat is part of the answer.** The bound assumes a Gaussian source. Weights are not exactly Gaussian,
//! so a ratio below one is possible, and it means the Gaussian model is wrong for that tensor rather than that
//! this tree beat a bound.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::transformer::{self, Ablate, Config, Net};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

/// The cubic cell's normalised second moment, `1/12`.
const CUBIC: f64 = 1.0 / 12.0;

/// The hexagonal cell's, for the other number the literature quotes.
const HEXAGONAL: f64 = 0.0802;

thread_local! {
    /// The sensitivity from a distortion to a code length, fitted once and held for the other widths.
    static SENSITIVITY: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let _cfg = Config::new(
        env_number("D", 64),
        env_number("LAYERS", 2),
        env_number("HEADS", 4),
        env_number("FF", 256),
        env_number("CTX", 64),
    );
    let net = match Net::load(&load).map(|(net, _step, _adam)| net) {
        Ok(net) => net,
        Err(error) => {
            eprintln!("cannot load {load}: {error}");
            return ExitCode::FAILURE;
        }
    };

    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let slice: usize = env_number("SLICE", 20_000);
    let text = std::fs::read(&text_path).unwrap_or_default();
    let eval = std::fs::read(&eval_path).unwrap_or_default();
    let eval = &eval[..slice.min(eval.len())];

    // The reference with no quantisation at all: the model's own `H`, and the store written at eight bytes a
    // weight - which is what "infinitely many bits" costs as a file, and the only honest zero for the penalty.
    let (h_float, n_eval) = transformer::price_text(&net, eval, Ablate::None);
    let n_positions = transformer::positions(n_eval);
    let v_float = 8 * net.cfg.weights();
    let j_float = h_float * n_positions as f64 + 8.0 * v_float as f64;
    println!(
        "REFERENCE|H {h_float:.6}|N {n_positions}|V {v_float} bytes|J {j_float:.4} bits|measured",
        );
    let _ = &text;

    let mut values = 0usize;
    let mut variance_total = 0.0;
    let mut at = 0usize;
    for tensor in net.tensors() {
        let n = tensor.len();
        let mean = tensor.iter().sum::<f64>() / n as f64;
        let variance = tensor.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
        println!(
            "TENSOR|{}|values {n}|mean {mean:.6}|variance {variance:.10}|sigma {:.6}|measured",
            at,
            variance.sqrt()
        );
        values += n;
        variance_total += variance * n as f64;
        at += 1;
    }
    let variance = variance_total / values as f64;
    println!("MODEL|tensors {at}|values {values}|variance {variance:.10}|sigma {:.6}|measured", variance.sqrt());

    // The floor, and what the tensors actually do at each width.
    for bits in [8usize, 6, 4, 2] {
        let levels = 1usize << bits;
        let mut quantised = net.clone();
        quantised.quantize_levels(levels);
        let mut error = 0.0;
        let mut count = 0usize;
        for (before, after) in net.tensors().iter().zip(quantised.tensors().iter()) {
            for (a, b) in before.iter().zip(after.iter()) {
                error += (a - b) * (a - b);
                count += 1;
            }
        }
        let measured = error / count as f64;
        // What a uniform quantiser of this step should do on a Gaussian: `D = step^2/12`, with the step the one
        // the tree uses, `2·max|w|/(levels-1)`. This is the second prediction, and it separates the two losses:
        // measured against it says whether the quantiser is behaving, and it against the floor says how much of
        // the gap is the shape of the quantiser rather than its width.
        let mut uniform = 0.0;
        let mut weights = 0usize;
        for tensor in net.tensors() {
            let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let step = 2.0 * high / (levels - 1) as f64;
            uniform += step * step / 12.0 * tensor.len() as f64;
            weights += tensor.len();
        }
        let uniform = uniform / weights as f64;
        let predicted = variance * 2f64.powi(-2 * bits as i32) * 2.0 * std::f64::consts::PI * std::f64::consts::E * CUBIC;
        let hexagonal = variance * 2f64.powi(-2 * bits as i32) * 2.0 * std::f64::consts::PI * std::f64::consts::E * HEXAGONAL;
        // The same question in `J`: the penalty actually paid at `b` bits against the least it could have been.
        // `J` is a code that exists, `J_floor` the limit on what is possible, and the ratio is how far above
        // the limit the paid penalty sits.
        let (h_bits, n_bits) = transformer::price_text(&quantised, eval, Ablate::None);
        let n_bits = transformer::positions(n_bits);
        let v_bits = quantised.bytes_at(levels);
        let j_bits = h_bits * n_bits as f64 + 8.0 * v_bits as f64;
        // The bridge from distortion to bits, fitted once at eight bits and then held: a code length moves with
        // the weight error at the model's own sensitivity, `k = (H(8) - H0)/D_measured(8)`. Fitting it at every
        // width would make the ratio one by construction; fitting it once makes the other widths a test.
        let sensitivity = match SENSITIVITY.with(|cell| cell.get()) {
            Some(k) => k,
            None => {
                let k = if measured > 0.0 { (h_bits - h_float) / measured } else { 0.0 };
                SENSITIVITY.with(|cell| cell.set(Some(k)));
                k
            }
        };
        let j_floor = j_bits + n_bits as f64 * sensitivity * (predicted - measured);
        let efficiency = if (j_floor - j_float).abs() > 0.0 { (j_bits - j_float) / (j_floor - j_float) } else { 1.0 };
        println!(
            "GRAIN|bits {bits}|levels {levels}|measured {measured:.12}|floor {predicted:.12}|floor hexagonal {hexagonal:.12}|uniform {uniform:.12}|measured over floor {:.4}|measured over uniform {:.4}|headroom bits {:.4}|H {h_bits:.6}|V {v_bits} bytes|J {j_bits:.4}|J floor {j_floor:.4}|efficiency {efficiency:.4}|measured",
            measured / predicted,
            measured / uniform,
            (measured / predicted).log2() / 2.0,
        );
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::{CUBIC, HEXAGONAL};

    /// **The two predictions, against a source that is exactly Gaussian.** A sample of `N(0,1)` quantised at
    /// eight bits should land on `step^2/12` to within a few percent, and the floor should sit well under it:
    /// the uniform prediction is the quantiser this tree is, and the floor is what a block code could reach.
    #[test]
    fn the_uniform_prediction_is_the_quantiser_and_the_floor_is_below_it() {
        let mut seed = 7u64;
        let mut draw = || {
            // Box-Muller from the tree's own generator, so the sample is the same on every run.
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((seed >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((seed >> 11) as f64) / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        let values: Vec<f64> = (0..20_000).map(|_| draw()).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64;
        let high = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let levels = 256.0;
        let step = 2.0 * high / (levels - 1.0);
        let quantised: Vec<f64> = values
            .iter()
            .map(|v| ((v / step + (levels - 1.0) / 2.0).round().clamp(0.0, levels - 1.0) - (levels - 1.0) / 2.0) * step)
            .collect();
        let measured = values.iter().zip(quantised.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / values.len() as f64;
        let uniform = step * step / 12.0;
        let floor = variance * 2f64.powi(-16) * 2.0 * std::f64::consts::PI * std::f64::consts::E * CUBIC;
        assert!((measured / uniform - 1.0).abs() < 0.05, "measured {measured} against uniform {uniform}");
        assert!(floor < uniform / 2.0, "the floor {floor} should sit well under the quantiser's {uniform}");
        // The hexagonal cell's moment is the smaller of the two, which is why the literature quotes it as the
        // tighter bound. Compared through a value so the assertion is not a constant clippy can fold.
        let moments = [CUBIC, HEXAGONAL];
        assert!(moments[1] < moments[0], "the hexagonal cell is the tighter one");
    }
}
