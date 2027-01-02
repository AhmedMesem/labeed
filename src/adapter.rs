//! **A growth beside the store, at rank `r`, and the bytes it is written in.**
//!
//! A text the map was not trained on is a second task, and the tree's own answer to a second task is a
//! question about `J` and not about a schedule: a correction earns its place exactly when
//! `N_old·ΔH_old + N_new·ΔH_new + 8·ΔV < 0` on held-out text of both. This module is that correction and
//! that inequality, and nothing else.
//!
//! The correction is `ΔW = left·right` with `left` a `d×r` matrix and `right` an `r×d` one, so the adapter is
//! `2·d·r` values at one byte a value and `ΔV = 2·d·r`. Nothing else in the map moves: `b`, `out` and `η` stay
//! the numbers the old text left, which is what makes this a growth beside the store and not a retrain of it.
//! At `r = 0` the adapter is no values, no bytes, and the map unchanged, so "no growth" is the same code path
//! as "growth" and not a branch a run can take by accident.
//!
//! **The step of an adapter's byte is `1/256`, and it is not the map's `1/8`.** The map's weights are of order
//! `0.5` and its grain is the finest step that does not round them to zero; an adapter's values are of order
//! `0.01`, and at `1/8` every one of them would be written as `0`. The step is a constant of the code, like the
//! map's grain, so it costs no bytes; a value that reaches the limit is clipped, counted, and printed, because
//! a clipped weight is a weight the run did not choose.

use crate::latent::Map;

/// The step an adapter's byte is written at: `1/256`, so one byte reaches to `±127/256 = ±0.49609375`.
pub const STEP: f64 = 1.0 / 256.0;

/// The largest value a byte of the adapter holds: `127/256`.
pub const LIMIT: f64 = 127.0 * STEP;

/// **The correction.** `left` is `d` rows of `rank` values, `right` is `rank` rows of `d`, both row-major, and
/// `ΔW[i][j] = Σ_k left[i][k]·right[k][j]`.
#[derive(Clone, Debug)]
pub struct Adapter {
    pub d: usize,
    pub rank: usize,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

impl Adapter {
    /// An adapter of rank `rank` with no values in it: `left` is drawn small and `right` is zero, so the
    /// correction is zero and the first gradient moves `right` instead of both sides being a zero that only
    /// the second derivative could move.
    pub fn new(seed: u64, d: usize, rank: usize) -> Adapter {
        let left = (0..d * rank)
            .map(|at| crate::latent::draw(seed, 0x0400_0000_0000_0000 + at as u64) * 0.05)
            .collect();
        let right = vec![0.0; rank * d];
        Adapter { d, rank, left, right }
    }

    /// The bytes the adapter is written in: `2·d·r`, one byte a value.
    pub fn bytes(&self) -> usize {
        2 * self.d * self.rank
    }

    /// **The adapter at the width it is written at.** A value is a byte at `1/256` step, so the map the run
    /// prices is the map the file holds. Returns how many values sit at the limit.
    pub fn quantize(&mut self) -> usize {
        let mut clipped = 0usize;
        for value in self.left.iter_mut().chain(self.right.iter_mut()) {
            let at = (*value / STEP).round().clamp(-127.0, 127.0);
            if at.abs() >= 127.0 {
                clipped += 1;
            }
            *value = at * STEP;
        }
        clipped
    }

    /// How many values sit at the limit, without writing them: the count a line prints beside a run.
    pub fn clipped(&self) -> usize {
        self.left
            .iter()
            .chain(self.right.iter())
            .filter(|value| (**value / STEP).round().abs() >= 127.0)
            .count()
    }

    /// `ΔW`, row-major `d×d`.
    pub fn delta(&self) -> Vec<f64> {
        let (d, rank) = (self.d, self.rank);
        let mut out = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for k in 0..rank {
                    acc += self.left[i * rank + k] * self.right[k * d + j];
                }
                out[i * d + j] = acc;
            }
        }
        out
    }

    /// **The map the file would hold**: the old store with the correction added to `W` and nothing else moved.
    pub fn grown(&self, base: &Map) -> Map {
        let mut map = base.clone();
        for (weight, change) in map.w.iter_mut().zip(self.delta().iter()) {
            *weight += change;
        }
        map
    }

    /// **The gradient of the loss with respect to the adapter**, from the gradient with respect to `W`.
    ///
    /// `W = W_old + left·right`, so `∂L/∂left[i][k] = Σ_j ∂L/∂W[i][j]·right[k][j]` and
    /// `∂L/∂right[k][j] = Σ_i left[i][k]·∂L/∂W[i][j]`. It is the same sum the map's own backward writes, with
    /// the other matrix in place of the state.
    pub fn backward(&self, dw: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (d, rank) = (self.d, self.rank);
        let mut dleft = vec![0.0; d * rank];
        let mut dright = vec![0.0; rank * d];
        for i in 0..d {
            for j in 0..d {
                let g = dw[i * d + j];
                if g == 0.0 {
                    continue;
                }
                for k in 0..rank {
                    dleft[i * rank + k] += g * self.right[k * d + j];
                    dright[k * d + j] += self.left[i * rank + k] * g;
                }
            }
        }
        (dleft, dright)
    }

    /// **What an entropy code would charge for the adapter**, in bytes: the order-0 code length of its own
    /// bytes, with the table that decodes them not counted. It is the floor a shared table would reach and not
    /// a price the gate uses; the gate charges `8V`, the law's own price, and this line is what the gap costs.
    pub fn code_bytes(&self) -> f64 {
        let mut counts = [0usize; 256];
        let mut total = 0usize;
        for value in self.left.iter().chain(self.right.iter()) {
            let at = (value / STEP).round().clamp(-127.0, 127.0) as i32;
            counts[(at + 128) as usize] += 1;
            total += 1;
        }
        if total == 0 {
            return 0.0;
        }
        let mut bits = 0.0;
        for count in counts.iter().filter(|count| **count > 0) {
            let share = *count as f64 / total as f64;
            bits += *count as f64 * -share.log2();
        }
        bits / 8.0
    }
}

/// **One gate, as the numbers it was decided on.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    pub d_h_old: f64,
    pub d_h_new: f64,
    pub d_v: usize,
    pub d_j: f64,
}

impl Gate {
    /// The growth is made exactly when `J` falls: `ΔJ < 0`, and a `ΔJ` of zero is not a gain.
    pub fn grows(&self) -> bool {
        self.d_j < 0.0
    }
}

/// **The gate: the law's own difference, on the two texts together.**
///
/// `before` and `after` are `(H_old, H_new)` in bits a bit, `n_old` and `n_new` the positions they were
/// measured on, `v` the store before the growth and `d_v` the bytes it adds. The two `H`s are combined by the
/// positions each was measured on, so `ΔJ` is `J(after) − J(before)` with `N = n_old + n_new` and `M`
/// unchanged, which is the inequality the law states and not an approximation of it.
pub fn gate(
    before: (f64, f64),
    after: (f64, f64),
    n_old: usize,
    n_new: usize,
    v: usize,
    d_v: usize,
    m: usize,
) -> Gate {
    let n = n_old + n_new;
    let combined = |pair: (f64, f64)| {
        (pair.0 * n_old as f64 + pair.1 * n_new as f64) / n.max(1) as f64
    };
    let j_before = crate::objective(combined(before), n, v, m);
    let j_after = crate::objective(combined(after), n, v + d_v, m);
    Gate {
        d_h_old: after.0 - before.0,
        d_h_new: after.1 - before.1,
        d_v,
        d_j: j_after - j_before,
    }
}

/// **`H` on a set of positions, in bits a bit.** The same arithmetic `latent::bits_per_position` does on a
/// whole text, on the sample a gate reads, so a line that prints a sampled `H` and a line that prints the
/// whole text's are the same measurement on different rows.
pub fn bits(map: &Map, rows: &[(Vec<f64>, u8)], steps: usize) -> f64 {
    if rows.is_empty() {
        return 1.0;
    }
    let mut bits = 0.0;
    for (x, target) in rows.iter() {
        let trace = crate::latent::forward(map, x, steps, true);
        let p = if *target == 1 { trace.p } else { 1.0 - trace.p };
        bits += -p.max(1e-12).log2();
    }
    bits / rows.len() as f64
}

/// **The rows a gate reads**: every `stride`-th position of a text, with the stride made odd.
///
/// The stride is odd for the reason the map's own trainer has to be: a stride that is a multiple of the eight
/// bits in a byte reads the same bit offsets forever, so an even sample would price one bit position of the
/// byte and call it the text.
pub fn sample(text: &[u8], d: usize, want: usize) -> (Vec<(Vec<f64>, u8)>, usize) {
    let rows = crate::latent::positions(text, d);
    let mut stride = rows.len().div_ceil(want.max(1)).max(1);
    if stride % 2 == 0 {
        stride += 1;
    }
    (rows.into_iter().step_by(stride).collect(), stride)
}
