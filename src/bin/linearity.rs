//! **How far the linear reading of the model holds, and where it stops.**
//!
//! The read is a stack of linear maps with a few bends in it. If the bends were absent, one linear solve would
//! produce an input for any output the model can produce; with them present that is true only near a point. This
//! run measures how near.
//!
//! **What `J` is here.** `J` is the Jacobian of the model's logits at the last position with respect to the
//! input vector at that position: `vocab × d`, taken by central differences one input dimension at a time, with
//! the step stated on the line. The tree has gradients with respect to weights and no input-side reverse pass,
//! so this is the honest way to get it and the count of forward passes is printed rather than implied.
//!
//! **The radius** is the largest `||dx||` at which `||J·dx - (f(x+dx) - f(x))|| / ||f(x+dx) - f(x)||` stays under
//! the threshold printed on the line. Inside it, `f(x+dx) - f(x)` is a linear solve away from `J·dx`.
//!
//! **The preimage test** then asks the question the radius is for: pick a target output, solve the linear system
//! for the input that should produce it, and check by forward pass. Inside the radius the residual should be at
//! the linearisation's own error; outside it, the residual is what the bends cost.

use std::process::ExitCode;

use labeed::token::Tokenizer;
use labeed::transformer::{self, Ablate, Net};

/// The step a central difference is taken with, on the input vector.
const EPS: f64 = 1e-6;
/// The relative error a point has to stay under to be inside the radius.
const THRESHOLD: f64 = 0.10;
/// How many positions of the held text are sampled.
const SAMPLES: usize = 16;

// The loops index several matrices at once (`J`, `J^T J`, the input vector), so an index is the clearer
// reading than an iterator that would have to zip three of them.
#[allow(clippy::needless_range_loop)]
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
    let d = net.cfg.d;
    let vocab = net.cfg.vocab;

    println!(
        "LINEARITY|checkpoint {load}|step {step}|samples {SAMPLES}|ctx {ctx}|d {d}|vocab {vocab}|step {EPS:e}|threshold {THRESHOLD}|central differences, one input dimension at a time|measured"
    );

    // The sample positions: evenly spaced windows of the held text, the last position of each perturbed.
    let mut starts: Vec<usize> = Vec::new();
    let span = tokens.len().saturating_sub(ctx + 1);
    for k in 0..SAMPLES {
        starts.push(if SAMPLES > 1 { span * k / (SAMPLES - 1) } else { 0 });
    }

    let radii = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0];
    let mut curve: Vec<f64> = vec![0.0; radii.len()];
    let mut passes = 0usize;
    let mut counted = 0usize;

    for start in &starts {
        let window = &tokens[*start..*start + ctx];
        let x = transformer::inputs(&net, &[], window, Ablate::None);
        let at = x.len() - 1;
        let base = transformer::forward_x(&net, x.clone(), Ablate::None, 1.0).logits[at].clone();
        passes += 1;
        // The Jacobian: one central difference a dimension.
        let mut jac = vec![vec![0.0; d]; vocab];
        for i in 0..d {
            let mut plus = x.clone();
            plus[at][i] += EPS;
            let mut minus = x.clone();
            minus[at][i] -= EPS;
            let fp = transformer::forward_x(&net, plus, Ablate::None, 1.0).logits[at].clone();
            let fm = transformer::forward_x(&net, minus, Ablate::None, 1.0).logits[at].clone();
            passes += 2;
            for v in 0..vocab {
                jac[v][i] = (fp[v] - fm[v]) / (2.0 * EPS);
            }
        }
        // A fixed direction: the first `d` bytes of the window as a sign pattern, normalised.
        let mut u: Vec<f64> = (0..d).map(|i| if window[i % ctx] % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        for value in u.iter_mut() {
            *value /= norm;
        }
        for (k, radius) in radii.iter().enumerate() {
            let mut moved = x.clone();
            for i in 0..d {
                moved[at][i] += radius * u[i];
            }
            let out = transformer::forward_x(&net, moved, Ablate::None, 1.0).logits[at].clone();
            passes += 1;
            let mut num = 0.0;
            let mut den = 0.0;
            for v in 0..vocab {
                let linear: f64 = (0..d).map(|i| jac[v][i] * radius * u[i]).sum();
                let real = out[v] - base[v];
                num += (linear - real) * (linear - real);
                den += real * real;
            }
            if den > 0.0 {
                curve[k] += (num / den).sqrt();
                counted += 1;
            }
        }
    }
    let per = counted as f64 / radii.len() as f64;
    for (k, radius) in radii.iter().enumerate() {
        println!(
            "RADIUS|norm {radius:e}|relative error {:.6}|samples {per:.0}|measured",
            curve[k] / per
        );
    }
    let inside = radii
        .iter()
        .zip(curve.iter())
        .filter(|(_, e)| **e / per <= THRESHOLD)
        .map(|(r, _)| *r)
        .fold(0.0f64, f64::max);
    println!("INSIDE|radius {inside:e}|threshold {THRESHOLD}|forward passes {passes}|measured");

    // **The preimage test.** A target output is chosen as the model's own output at a radius inside the bound,
    // solved for the input that should produce it with the linear system alone, and checked by a forward pass.
    for radius in [1e-3, 1e-2, 1e-1, 3e-1, 1.0] {
        let start = starts[SAMPLES / 2];
        let window = &tokens[start..start + ctx];
        let x = transformer::inputs(&net, &[], window, Ablate::None);
        let at = x.len() - 1;
        let base = transformer::forward_x(&net, x.clone(), Ablate::None, 1.0).logits[at].clone();
        let mut u: Vec<f64> = (0..d).map(|i| if window[i % ctx] % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        for value in u.iter_mut() {
            *value /= norm;
        }
        let mut moved = x.clone();
        for i in 0..d {
            moved[at][i] += radius * u[i];
        }
        let target: Vec<f64> = {
            let out = transformer::forward_x(&net, moved, Ablate::None, 1.0).logits[at].clone();
            (0..vocab).map(|v| out[v] - base[v]).collect()
        };
        // The Jacobian at `x`, the same way as above.
        let mut jac = vec![vec![0.0; d]; vocab];
        for i in 0..d {
            let mut plus = x.clone();
            plus[at][i] += EPS;
            let mut minus = x.clone();
            minus[at][i] -= EPS;
            let fp = transformer::forward_x(&net, plus, Ablate::None, 1.0).logits[at].clone();
            let fm = transformer::forward_x(&net, minus, Ablate::None, 1.0).logits[at].clone();
            for v in 0..vocab {
                jac[v][i] = (fp[v] - fm[v]) / (2.0 * EPS);
            }
        }
        // **The least-squares solve, in the small space.** `J` is `vocab × d` with `vocab` far larger than `d`,
        // so `J J^T` is singular and solving it is how a solution norm of 268006 appears out of a target of
        // size one. The normal equations `(J^T J) dx = J^T target` are `d × d` and full rank, so they are what
        // is solved here.
        let n = vocab;
        let mut m = vec![vec![0.0; d + 1]; d];
        for r in 0..d {
            for c in 0..d {
                m[r][c] = (0..n).map(|v| jac[v][r] * jac[v][c]).sum();
            }
            m[r][d] = (0..n).map(|v| jac[v][r] * target[v]).sum();
        }
        // **A ridge, so the small singular values of `J` do not set the solution's size.** The coefficient is a
        // fraction of the mean diagonal of `J^T J` and it is printed on the line rather than left to be guessed.
        let mean = (0..d).map(|r| m[r][r]).sum::<f64>() / d as f64;
        let ridge = 1e-6 * mean;
        for r in 0..d {
            m[r][r] += ridge;
        }
        let mut raw = vec![vec![0.0; d + 1]; d];
        for r in 0..d {
            raw[r][..=d].copy_from_slice(&m[r][..=d]);
        }
        for col in 0..d {
            let mut pivot = col;
            for r in col + 1..d {
                if m[r][col].abs() > m[pivot][col].abs() {
                    pivot = r;
                }
            }
            m.swap(col, pivot);
            let diag = m[col][col];
            if diag.abs() < 1e-18 {
                continue;
            }
            for c in col..=d {
                m[col][c] /= diag;
            }
            for r in 0..d {
                if r != col {
                    let factor = m[r][col];
                    if factor != 0.0 {
                        for c in col..=d {
                            m[r][c] -= factor * m[col][c];
                        }
                    }
                }
            }
        }
        let mut dx: Vec<f64> = (0..d).map(|r| m[r][d]).collect();
        // **Kept inside the radius**, because that is the region the linear reading is claimed for.
        let solved_norm = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if solved_norm > radius {
            for value in dx.iter_mut() {
                *value *= radius / solved_norm;
            }
        }
        // What the linear system itself can reach, before the model is asked: `||J·dx - target|| / ||target||`.
        let mut lin_num = 0.0;
        for v in 0..n {
            let got: f64 = (0..d).map(|i| jac[v][i] * dx[i]).sum();
            lin_num += (got - target[v]) * (got - target[v]);
        }
        let _ = raw;
        let mut solved = x.clone();
        for i in 0..d {
            solved[at][i] += dx[i];
        }
        let out = transformer::forward_x(&net, solved, Ablate::None, 1.0).logits[at].clone();
        let mut num = 0.0;
        let mut den = 0.0;
        for v in 0..n {
            let got = out[v] - base[v];
            num += (got - target[v]) * (got - target[v]);
            den += target[v] * target[v];
        }
        let dx_norm = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!(
            "PREIMAGE|target radius {radius:e}|ridge {ridge:e}|solution norm {dx_norm:.6}|linear residual {:.6}|forward residual {:.6}|relative|measured",
            (lin_num / den).sqrt(),
            if den > 0.0 { (num / den).sqrt() } else { f64::NAN }
        );
    }
    ExitCode::SUCCESS
}
