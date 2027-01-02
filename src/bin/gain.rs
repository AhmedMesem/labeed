//! **How far a perturbation grows through the stack, layer by layer.**
//!
//! The butterfly question, in the form that can be measured here: feed `x` and `x + eps·u`, run both forward, and
//! take the ratio of the distances at each layer. A gain above one amplifies, below one contracts, and the product
//! over the stack is how much a small change at the input is worth at the output.
//!
//! **What a "state" is here.** The trace keeps each block's normalised input and the final normalised state, so
//! `s_0` is the model's input, `s_l` is the state layer `l` reads, and `s_{L+1}` is the final normed state. The
//! gain of a layer is `||Δs_l|| / ||Δs_{l-1}||`, and the per-stack figure is the product of them. The Euclidean
//! norm is used throughout; the numbers are ratios and so are dimensionless.
//!
//! **Why it is worth a run.** The ablation measured the normalisation at 411,981 bits of `J`, far more than the
//! activation or the softmax. If the norm is a contraction - it divides by the row's own scale, so it pulls every
//! state back to a fixed norm - then removing it should leave a stack that amplifies instead, and that is a
//! mechanism rather than a story. The two arms that do not touch the norm are measured as controls: if their gain
//! is unchanged, the norm is isolated as the cause.

use std::process::ExitCode;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Net};

/// The perturbation sizes, each a fraction of the input vector's own norm so the arms are comparable.
const EPSILONS: [f64; 3] = [1e-4, 1e-3, 1e-2];
/// How many windows of the held text are averaged.
const SAMPLES: usize = 4;

fn norm_of(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The states a forward pass reads: the input, then each block's normalised input, then the final normed state.
fn states(trace: &transformer::Trace) -> Vec<Vec<f64>> {
    // **The residual stream, which is the one state that is not rescaled by a norm.** `mid` is the block's state
    // after the attention write and before the second norm, so the ratio between two blocks' `mid`s is the gain
    // of the map and not the gain of a normalisation. A sequence of normalised states would measure the norm's
    // rescaling instead of the dynamics, and in the norm-off arm its first transition would be the identity.
    let mut out: Vec<Vec<f64>> = Vec::new();
    let first: Vec<f64> = trace.x.iter().flat_map(|row| row.iter().copied()).collect();
    out.push(first);
    for layer in trace.layers.iter() {
        let flat: Vec<f64> = layer.mid.iter().flat_map(|row| row.iter().copied()).collect();
        out.push(flat);
    }
    out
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
    let tokens = Tokenizer.encode(&eval);
    let ctx = net.cfg.ctx;
    let layers = net.cfg.layers;

    println!(
        "GAIN|checkpoint {load}|step {step}|layers {layers}|samples {SAMPLES}|window {ctx}|direction: the held text's own bytes as signs, normalised|measured"
    );

    for (name, ablate) in [
        ("baseline", Ablate::None),
        ("norm off", Ablate::Norm),
        ("activation identity", Ablate::ActIdentity),
        ("softmax frozen", Ablate::FrozenAttention),
    ] {
        for eps in EPSILONS {
            let mut per_layer = vec![0.0f64; layers];
            let mut total = 0.0f64;
            let mut counted = 0usize;
            for k in 0..SAMPLES {
                let start = (tokens.len().saturating_sub(ctx + 1)) * k / SAMPLES;
                let window = &tokens[start..start + ctx];
                let x = transformer::inputs(&net, &[], window, ablate);
                // The direction: the window's own bytes as signs, normalised, so `||dx||` is exactly `eps`.
                let mut u: Vec<f64> = (0..x.len()).flat_map(|t| (0..net.cfg.d).map(move |i| if window[(t + i) % ctx] % 2 == 0 { 1.0 } else { -1.0 })).collect();
                let size = norm_of(&u);
                for value in u.iter_mut() {
                    *value /= size;
                }
                let mut moved = x.clone();
                for t in 0..x.len() {
                    for i in 0..net.cfg.d {
                        moved[t][i] += eps * u[t * net.cfg.d + i];
                    }
                }
                let ta = transformer::forward_x(&net, x, ablate, 1.0);
                let tb = transformer::forward_x(&net, moved, ablate, 1.0);
                // The whole stack, input to final state, kept apart from the per-layer ratios.
                let fin = |t: &transformer::Trace| norm_of(&t.xf.iter().flat_map(|r| r.iter().copied()).collect::<Vec<f64>>());
                let start = norm_of(&ta.x.iter().flat_map(|r| r.iter().copied()).collect::<Vec<f64>>());
                let d_end = norm_of(&tb.xf.iter().zip(ta.xf.iter()).flat_map(|(r, s)| r.iter().zip(s.iter()).map(|(y, x)| y - x)).collect::<Vec<f64>>());
                let d_start = norm_of(&tb.x.iter().zip(ta.x.iter()).flat_map(|(r, s)| r.iter().zip(s.iter()).map(|(y, x)| y - x)).collect::<Vec<f64>>());
                let _ = (fin, start);
                total += d_end / d_start;
                let a = states(&ta);
                let b = states(&tb);
                let mut before = 0.0;
                for (l, (sa, sb)) in a.iter().zip(b.iter()).enumerate() {
                    let now = norm_of(&sb.iter().zip(sa.iter()).map(|(y, x)| y - x).collect::<Vec<f64>>());
                    if l > 0 && before > 0.0 {
                        per_layer[l - 1] += now / before;
                    }
                    before = now;
                }
                counted += 1;
            }
            let gains: Vec<f64> = per_layer.iter().map(|g| g / counted as f64).collect();
            let product: f64 = gains.iter().product();
            let geometric = product.powf(1.0 / gains.len() as f64);
            let listed: Vec<String> = gains.iter().map(|g| format!("{g:.4}")).collect();
            println!(
                "LAYER|{name}|epsilon {eps:e}|gains {}|geometric mean {geometric:.4}|cumulative {product:e}|input to final state {:.4}|measured",
                listed.join(" "),
                total / counted as f64
            );
        }
    }
    ExitCode::SUCCESS
}
