//! **The geometry: what the metric buys, in steps.**
//!
//! The plain update is a step in the coordinates a parameter happens to be written in: every weight moves
//! by the same multiple of its own gradient, so a direction that barely moves the model's distribution can
//! be walked as fast as one that moves it completely. A metric says which directions are short. The Fisher
//! `F = E[p(1−p)·∇z∇zᵀ]` is the one the model's own likelihood defines, and `F⁻¹g` is the step that buys
//! the most bits for the same movement in the distribution. Whether it buys steps is a measurement, and it
//! is the one this module exists to make.
//!
//! For this model the Fisher is not an approximation: the only random thing is the bit, its variance under
//! the model is `p(1−p)`, and the same number holds whether the outer product is taken at the observed bit
//! or at the model's own expectation, so the empirical and the expected Fisher are the same matrix here.
//!
//! **The metric is not in the store.** It is accumulated from the epoch's positions and thrown away, so `V`
//! does not move and the price of the geometry is wall clock, not bytes. Written down it would be `n²` bytes
//! for the full matrix and `n` for the diagonal, and the `FISHER` line prints both so the alternative is a
//! number and not a caveat.

use std::time::Instant;

use crate::latent::{self, Grad, Map};

/// `ln 2`: the loss is in bits and the Fisher is in nats, so the two are one constant apart.
const LN_2: f64 = std::f64::consts::LN_2;

/// **The preconditioner an update uses.** `Plain` is the update the tree already trains with, `Diag` keeps
/// the diagonal of the Fisher, and `Full` inverts all of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Plain,
    Diag,
    Full,
}

impl Metric {
    pub fn name(self) -> &'static str {
        match self {
            Metric::Plain => "plain",
            Metric::Diag => "diag",
            Metric::Full => "full",
        }
    }

    pub fn parse(text: &str) -> Option<Metric> {
        match text {
            "plain" => Some(Metric::Plain),
            "diag" => Some(Metric::Diag),
            "full" => Some(Metric::Full),
            _ => None,
        }
    }

    /// The bytes the metric would add to the store if it were written down, and none when it is computed.
    pub fn stored_bytes(self, params: usize) -> usize {
        match self {
            Metric::Plain => 0,
            Metric::Diag => params,
            Metric::Full => params * params,
        }
    }
}

/// The number of parameters the map learns: `d² + d + d`.
pub fn params(map: &Map) -> usize {
    map.d * map.d + 2 * map.d
}

/// The parameters as one vector: `w` row-major, then `b`, then `out`.
pub fn pack(map: &Map) -> Vec<f64> {
    let mut theta = Vec::with_capacity(params(map));
    theta.extend_from_slice(&map.w);
    theta.extend_from_slice(&map.b);
    theta.extend_from_slice(&map.out);
    theta
}

/// The same vector back into the map.
pub fn unpack(map: &mut Map, theta: &[f64]) {
    let d = map.d;
    map.w.copy_from_slice(&theta[0..d * d]);
    map.b.copy_from_slice(&theta[d * d..d * d + d]);
    map.out.copy_from_slice(&theta[d * d + d..d * d + 2 * d]);
}

fn grad_vec(grad: &Grad, d: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(d * d + 2 * d);
    v.extend_from_slice(&grad.w);
    v.extend_from_slice(&grad.b);
    v.extend_from_slice(&grad.out);
    v
}

/// **The positions one epoch reads**, at the stride the tree's own sampler takes, so an epoch is the same
/// set of positions the plain `latent::train` reads and the two arms differ only in the update.
pub fn epoch_rows(text: &[u8], d: usize, cap: usize) -> (Vec<(Vec<f64>, u8)>, usize) {
    let total = text.len() * latent::VALUE_BITS;
    let rows = total.saturating_sub(d);
    let stride = latent::sample_stride(rows, cap);
    let mut out = Vec::with_capacity(rows.div_ceil(stride.max(1)));
    let mut at = d;
    while at < total {
        out.push(latent::position(text, d, at));
        at += stride;
    }
    (out, stride)
}

/// **One epoch, and what the metric made of it.**
pub struct Epoch {
    /// The mean gradient of the loss in bits, one entry a parameter.
    pub g: Vec<f64>,
    /// The direction the update takes: `g` itself when the metric is plain, `F⁻¹g` otherwise.
    pub delta: Vec<f64>,
    /// Seconds spent accumulating the metric.
    pub fisher_seconds: f64,
    /// Seconds spent solving for the direction.
    pub solve_seconds: f64,
    /// The ridge that was added to the metric, after any retries for a matrix that was not positive definite.
    pub ridge: f64,
}

/// **Solve `A x = b` by Cholesky**, with `ridge` already on the diagonal. `None` when the matrix is not
/// positive definite, which is the caller's signal to raise the ridge and try again.
fn cholesky_solve(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum.is_nan() || sum <= 0.0 {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

/// **One epoch's gradient, and the direction the metric turns it into.**
///
/// The Fisher is `F = mean(p(1−p)·∇z∇zᵀ)` over the epoch's positions and the gradient is
/// `mean((p−y)/ln2·∇z)`, so one pass over the positions gives both: `∇z` is the backward pass with `dz = 1`
/// and the loss's own gradient is that same vector times `(p−y)/ln2`.
pub fn epoch(map: &Map, rows: &[(Vec<f64>, u8)], steps: usize, metric: Metric, damp: f64) -> Epoch {
    let d = map.d;
    let n = params(map);
    let mut g = vec![0.0; n];

    if metric == Metric::Plain {
        for (x, target) in rows {
            let grad = latent::backward(map, x, *target, steps, true);
            let v = grad_vec(&grad, d);
            for i in 0..n {
                g[i] += v[i];
            }
        }
        let m = 1.0 / rows.len().max(1) as f64;
        for value in g.iter_mut() {
            *value *= m;
        }
        let delta = g.clone();
        return Epoch { g, delta, fisher_seconds: 0.0, solve_seconds: 0.0, ridge: 0.0 };
    }

    let start = Instant::now();
    let mut f = vec![0.0; n * n];
    for (x, target) in rows {
        let trace = latent::forward(map, x, steps, true);
        let z = grad_vec(&latent::grad_z(map, &trace), d);
        let dz = (trace.p - *target as f64) / LN_2;
        for i in 0..n {
            g[i] += dz * z[i];
        }
        let weight = trace.p * (1.0 - trace.p);
        match metric {
            Metric::Diag => {
                for i in 0..n {
                    f[i * n + i] += weight * z[i] * z[i];
                }
            }
            _ => {
                for i in 0..n {
                    let zi = weight * z[i];
                    for j in 0..=i {
                        f[i * n + j] += zi * z[j];
                    }
                }
            }
        }
    }
    let m = 1.0 / rows.len().max(1) as f64;
    for value in g.iter_mut() {
        *value *= m;
    }
    for value in f.iter_mut() {
        *value *= m;
    }
    // **The metric is symmetric and only its lower triangle was written.** The upper triangle is filled
    // here so the matrix a reader checks is the matrix the solver reads.
    if metric == Metric::Full {
        for i in 0..n {
            for j in 0..i {
                f[j * n + i] = f[i * n + j];
            }
        }
    }
    let fisher_seconds = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let mean_diag = (0..n).map(|i| f[i * n + i]).sum::<f64>() / n as f64;
    let base = if mean_diag > 0.0 { mean_diag } else { 1.0 };
    let mut ridge = damp * base + 1e-12;
    let mut delta = None;
    for _ in 0..8 {
        let mut a = f.clone();
        for i in 0..n {
            a[i * n + i] += ridge;
        }
        if metric == Metric::Full {
            match cholesky_solve(&a, n, &g) {
                Some(x) => {
                    delta = Some(x);
                    break;
                }
                None => ridge *= 10.0,
            }
        } else {
            let x = (0..n).map(|i| g[i] / a[i * n + i]).collect();
            delta = Some(x);
            break;
        }
    }
    let solve_seconds = start.elapsed().as_secs_f64();
    // A metric that could not be factored falls back to the plain direction and says so through the ridge,
    // which is `inf` on the line the caller prints.
    let delta = delta.unwrap_or_else(|| {
        ridge = f64::INFINITY;
        g.clone()
    });
    Epoch { g, delta, fisher_seconds, solve_seconds, ridge }
}
