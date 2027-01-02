//! **The model: a latent chain, and every number in it a bit.**
//!
//! The state is `h`, `n = d·b` bits wide: `d` values of `b` bits each. The map is one matrix `W`, one bias
//! `b`, one readout row `u`, and one rate `η`, so the store is `d² + d + d + 1` bytes and `8V` bits. One
//! application moves `n` bits of state, so an orbit of `t` applications costs `t·n` bits, and the depth
//! is the orbit the map can afford: `(8V + log2 M)/n`, a division and not a choice.
//!
//! One application is
//!
//! ```text
//! h ← h + η·(tanh(W·h + b) − h)
//! ```
//!
//! and the read is attention over the chain's own trajectory, in the residual stream: the query is
//! `W·h_T`, the keys and values are `W·h_s` for every `s ≤ T`, and
//!
//! ```text
//! c = W·h_T + Σ_s A_s·(W·h_s),   A = softmax((W·h_T)·(W·h_s)/√d)
//! ```
//!
//! so a state the read does not need is a state it can leave out, and the last state is always read. The
//! chain is a transformer whose sequence is its own reasoning rather than the text, so depth costs `log2`
//! of the states read and not another layer of rows. Nothing here is counted: the only number that enters
//! the price is how many states the read chose among, and it enters as `log2` of it, in bits.
//!
//! **The rate is fixed and it is not learned.** `η = 0.1` keeps the window alive across eighteen
//! applications: at `η = 0.5` the chain reaches the map's own fixed point in a few applications and the
//! state stops depending on the text at all, which is a model that cannot predict and a gradient that
//! explodes. A learned rate was measured and removed: it is one number that decides the depth's meaning,
//! and a chain whose depth is derived cannot also have a learned rate that decides what a step is.
//!
//! The gradient is written out by hand and a test measures it against finite differences, because a
//! gradient that is only asserted is a number nothing checks.

use crate::BITS;

/// The bits a latent value is stored at. A value is a byte, the same width a weight is priced at.
pub const VALUE_BITS: usize = 8;

/// The grain a weight is written at: `1/8`, so a byte reaches to `±15.875` and a clipped weight is
/// printed as clipped rather than silently rounded.
pub const GRAIN: f64 = 8.0;

/// The rate of one application of the map. See the module page: a step that replaces the state is a step
/// that forgets the text, and the depth is what carries the text instead.
pub const ETA: f64 = 0.1;

/// **The map, and nothing else.** `w` is `d×d` row-major, `b` is the bias, `out` is the readout row,
/// and `eta` is the rate. Four things, and every other number in the model is derived from them.
#[derive(Clone, Debug)]
pub struct Map {
    pub d: usize,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub out: Vec<f64>,
    pub eta: f64,
}

/// The store in bytes: `d² + d + d + 1`.
pub fn bytes(d: usize) -> usize {
    d * d + d + d + 1
}

/// The state in bits: `d·b`, with `b` the bits a value.
pub fn state_bits(d: usize) -> usize {
    d * VALUE_BITS
}

/// The depth, in bits over bits: the fixed point of `(8V + log2 M)/n` with `M` the states the read chose
/// among. The fixed point is taken by iteration because the choice is one of the states the depth
/// produced, which is the only circularity in the model and it closes in two passes.
pub fn depth(d: usize) -> usize {
    let n = state_bits(d);
    let mut steps = 1usize;
    for _ in 0..8 {
        let m = steps + 1;
        let next = crate::depth_bits(bytes(d), n, m).floor() as usize;
        if next == steps {
            break;
        }
        steps = next.max(1);
    }
    steps
}

/// One number in `[-1, 1)` at an address, from the seed and the address alone, so a parameter keeps its
/// draw however many parameters come before it.
pub fn splitmix64(seed: u64, at: u64) -> u64 {
    let mut z = seed ^ at.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn draw(seed: u64, at: u64) -> f64 {
    (splitmix64(seed, at) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

impl Map {
    pub fn new(seed: u64, d: usize) -> Map {
        let w = (0..d * d).map(|at| draw(seed, 0x0100_0000_0000_0000 + at as u64) * 0.5).collect();
        let b = (0..d).map(|at| draw(seed, 0x0200_0000_0000_0000 + at as u64) * 0.1).collect();
        let out = (0..d).map(|at| draw(seed, 0x0300_0000_0000_0000 + at as u64) * 0.5).collect();
        Map { d, w, b, out, eta: ETA }
    }

    pub fn bytes(&self) -> usize {
        bytes(self.d)
    }

    pub fn state_bits(&self) -> usize {
        state_bits(self.d)
    }

    pub fn depth(&self) -> usize {
        depth(self.d)
    }

    /// The store in bits: `8V`.
    pub fn store_bits(&self) -> f64 {
        8.0 * self.bytes() as f64
    }

    /// **The map at the width it is written at.** A weight is a byte at `1/8` grain, so the number the run
    /// prices is the number the file holds and not the number training last touched.
    pub fn quantize(&mut self) {
        for value in self.w.iter_mut().chain(self.b.iter_mut()).chain(self.out.iter_mut()) {
            *value = (*value * GRAIN).round() / GRAIN;
        }
        self.eta = (self.eta * GRAIN).round() / GRAIN;
    }

    /// **The grain, as a number of levels.** The map's own grain is `1/8` - a weight at a byte over a range
    /// of sixteen - and `levels = 4` is two bits a weight: four values over the tensor's own range, the
    /// extremes kept and the middle coarse. The readout row and the rate are written at the same grain as
    /// the weights, because they are weights.
    pub fn quantize_levels(&mut self, levels: usize) {
        assert!(levels >= 2, "a grain of {levels} levels has no grain");
        let half = (levels - 1) as f64 / 2.0;
        for part in [&mut self.w, &mut self.b, &mut self.out] {
            let high = part.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if high == 0.0 {
                continue;
            }
            let step = 2.0 * high / (levels - 1) as f64;
            for value in part.iter_mut() {
                let index = (*value / step + half).round().clamp(0.0, (levels - 1) as f64);
                *value = (index - half) * step;
            }
        }
    }

    /// The store in bytes at a grain of `levels`: the weights and the rate at `log2(levels)` bits each.
    pub fn bytes_at(&self, levels: usize) -> usize {
        let bits = (levels as f64).log2().ceil() as usize;
        let values = self.w.len() + self.b.len() + self.out.len() + 1;
        (values * bits).div_ceil(8)
    }
}

/// The chain's trajectory and everything the backward pass reads off it.
#[derive(Clone, Debug)]
pub struct Trace {
    /// `h_0 .. h_T`.
    pub h: Vec<Vec<f64>>,
    /// The `tanh` outputs, `t = 1 ..= T`, so `a[t-1]` belongs to `h[t]`.
    pub a: Vec<Vec<f64>>,
    /// `W·h_s` for `s = 0 ..= T`.
    pub k: Vec<Vec<f64>>,
    /// The attention's shares, one per state read.
    pub attn: Vec<f64>,
    /// The residual sum the readout reads.
    pub c: Vec<f64>,
    /// The chance the model gave the bit that came.
    pub p: f64,
}

fn matvec(w: &[f64], d: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; d];
    for i in 0..d {
        let mut acc = 0.0;
        for j in 0..d {
            acc += w[i * d + j] * v[j];
        }
        out[i] = acc;
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// **One forward pass.** `attention` false reads the last state alone, which is the ablation the
/// attention declaration is measured against: same chain, same map, one thing removed.
/// **How the read weighs the chain's own states.** `Softmax` is the learned attention, `Uniform` gives every
/// state the same share `1/(T+1)` and so keeps the binding and drops the detection, and `Last` reads only the
/// state the chain ended on. The three are the same model with one step ablated, which is what makes the
/// difference between them a measurement of that step and not of a different model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shares {
    /// `A = softmax((W·h_T)·(W·h_s)/√d)`: the read learns which state to listen to.
    Softmax,
    /// `A_s = 1/(T+1)`: every state of the chain is listened to equally.
    Uniform,
    /// Only `h_T`: the chain is a fixed point and its history is not read.
    Last,
}

impl Shares {
    /// The name a line carries.
    pub fn name(self) -> &'static str {
        match self {
            Shares::Softmax => "softmax",
            Shares::Uniform => "uniform",
            Shares::Last => "last",
        }
    }
}

pub fn forward(map: &Map, x: &[f64], steps: usize, attention: bool) -> Trace {
    forward_shares(map, x, steps, if attention { Shares::Softmax } else { Shares::Last })
}

/// **One application of the chain and one read**, with the read's weights named.
pub fn forward_shares(map: &Map, x: &[f64], steps: usize, shares: Shares) -> Trace {
    let d = map.d;
    let mut h: Vec<Vec<f64>> = vec![x.to_vec()];
    let mut a: Vec<Vec<f64>> = Vec::with_capacity(steps);
    for t in 1..=steps {
        let prev = &h[t - 1];
        let mut s = vec![0.0; d];
        for i in 0..d {
            let mut acc = map.b[i];
            for j in 0..d {
                acc += map.w[i * d + j] * prev[j];
            }
            s[i] = acc;
        }
        let act: Vec<f64> = s.iter().map(|v| v.tanh()).collect();
        let next: Vec<f64> = (0..d).map(|i| prev[i] + map.eta * (act[i] - prev[i])).collect();
        h.push(next);
        a.push(act);
    }
    let k: Vec<Vec<f64>> = h.iter().map(|hs| matvec(&map.w, d, hs)).collect();
    let count = k.len();
    let mut attn = vec![0.0; count];
    let mut c = k[steps].clone();
    if shares == Shares::Uniform {
        // Every state the same share: `1/(T+1)` over `h_0..h_T`, and the read still sees all of them.
        let share = 1.0 / count as f64;
        for value in attn.iter_mut() {
            *value = share;
        }
        for s in 0..count {
            for i in 0..d {
                c[i] += share * k[s][i];
            }
        }
    } else if shares == Shares::Softmax {
        let scale = 1.0 / (d as f64).sqrt();
        let mut scores: Vec<f64> = k.iter().map(|ks| dot(&k[steps], ks) * scale).collect();
        let high = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for value in scores.iter_mut() {
            *value = (*value - high).exp();
            total += *value;
        }
        for (share, value) in attn.iter_mut().zip(scores.iter()) {
            *share = value / total;
        }
        for s in 0..count {
            for i in 0..d {
                c[i] += attn[s] * k[s][i];
            }
        }
    } else {
        attn[count - 1] = 1.0;
    }
    let z = dot(&map.out, &c);
    Trace { h, a, k, attn, c, p: sigmoid(z) }
}

/// The gradient of the cross-entropy in bits, with respect to the three rows the map learns.
#[derive(Clone, Debug)]
pub struct Grad {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub out: Vec<f64>,
    /// `-log2 p(bit)`, in bits.
    pub loss: f64,
}

/// **One backward pass, written as the derivation is written.**
///
/// The readout gives `dz = (p − y)/ln2`, because the loss is in bits and not in nats. The attention gives
/// each state's share and each key's gradient, and the residual adds the last key's own gradient. The
/// chain then gives the recurrence's gradient, and every state collects what the read added to it before
/// the chain walks back through it, which is why `dh` is filled for all `s` first.
pub fn backward(map: &Map, x: &[f64], bit: u8, steps: usize, attention: bool) -> Grad {
    let trace = forward(map, x, steps, attention);
    let y = bit as f64;
    let loss = -(if bit == 1 { trace.p } else { 1.0 - trace.p }).log2();

    // The readout: z = u·c, p = σ(z). The loss is in bits and not in nats, so `dz` carries `1/ln2`:
    // `d(−log2 p)/dz` is `(p − y)/ln2`, and a backward pass without it is a gradient off by 1.4427.
    let dz = (trace.p - y) / std::f64::consts::LN_2;
    let (w, b, out) = backprop(map, &trace, dz, attention);
    Grad { w, b, out, loss }
}

/// **The derivative of the read's logit with respect to the parameters**, `∂z/∂θ`, at the read the model
/// trains with. It is the same backward pass with `dz = 1`: the loss's own gradient is this vector times
/// `(p − y)/ln2`, so one pass over a position gives the gradient and the metric it is measured in.
pub fn grad_z(map: &Map, trace: &Trace) -> Grad {
    let (w, b, out) = backprop(map, trace, 1.0, true);
    Grad { w, b, out, loss: 0.0 }
}

/// The backward pass itself, with the readout's own derivative named.
fn backprop(map: &Map, trace: &Trace, dz: f64, attention: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let d = map.d;
    let steps = trace.h.len() - 1;
    let mut dw = vec![0.0; d * d];
    let mut db = vec![0.0; d];
    let mut dout = vec![0.0; d];
    let mut dh = vec![vec![0.0; d]; steps + 1];

    for i in 0..d {
        dout[i] += dz * trace.c[i];
    }
    let dc: Vec<f64> = (0..d).map(|i| dz * map.out[i]).collect();

    let count = steps + 1;
    let mut dk = vec![vec![0.0; d]; count];
    // The residual: the last key is read whatever the attention does.
    for i in 0..d {
        dk[steps][i] += dc[i];
    }
    if attention {
        let mut dattn = vec![0.0; count];
        for s in 0..count {
            for i in 0..d {
                dk[s][i] += trace.attn[s] * dc[i];
            }
            dattn[s] = dot(&dc, &trace.k[s]);
        }
        // The softmax: a share's gradient is its own share times the deviation from the mean.
        let mean: f64 = (0..count).map(|s| trace.attn[s] * dattn[s]).sum();
        let mut dscores = vec![0.0; count];
        for s in 0..count {
            dscores[s] = trace.attn[s] * (dattn[s] - mean);
        }
        let scale = 1.0 / (d as f64).sqrt();
        let q = &trace.k[steps];
        let mut dq = vec![0.0; d];
        for s in 0..count {
            let factor = dscores[s] * scale;
            for i in 0..d {
                dq[i] += factor * trace.k[s][i];
                dk[s][i] += factor * q[i];
            }
        }
        // The query is the last key, so its gradient joins the last key's.
        for i in 0..d {
            dk[steps][i] += dq[i];
        }
    }

    // Every key is `W·h_s`, so it spends `W` and hands `h_s` its share.
    for s in 0..count {
        for i in 0..d {
            for j in 0..d {
                dw[i * d + j] += dk[s][i] * trace.h[s][j];
                dh[s][j] += map.w[i * d + j] * dk[s][i];
            }
        }
    }

    // The chain: `h_t = (1 − η)·h_{t−1} + η·tanh(W·h_{t−1} + b)`.
    for t in (1..=steps).rev() {
        let mut ds = vec![0.0; d];
        for i in 0..d {
            let da = dh[t][i] * map.eta;
            ds[i] = da * (1.0 - trace.a[t - 1][i] * trace.a[t - 1][i]);
            dh[t - 1][i] += dh[t][i] * (1.0 - map.eta);
        }
        for i in 0..d {
            db[i] += ds[i];
            for j in 0..d {
                dw[i * d + j] += ds[i] * trace.h[t - 1][j];
                dh[t - 1][j] += map.w[i * d + j] * ds[i];
            }
        }
    }

    (dw, db, dout)
}

/// **The text as positions.** A byte is eight bits and a position is one of them; the context is the `d`
/// bits before it, as `±1`, so the state starts as the window and nothing is looked up in a table.
/// The bit at `at`, as `±1`: one byte is eight bits, most significant first.
pub fn bit_at(text: &[u8], at: usize) -> f64 {
    let byte = text[at / BITS];
    let shift = BITS - 1 - (at % BITS);
    if (byte >> shift) & 1 == 1 { 1.0 } else { -1.0 }
}

/// **One position**: the `d` bits before `at`, as `±1`, and the bit that came. The state starts as the
/// window and nothing is looked up in a table, so a position is a window and a bit and not a token.
pub fn position(text: &[u8], d: usize, at: usize) -> (Vec<f64>, u8) {
    let x: Vec<f64> = (at - d..at).map(|p| bit_at(text, p)).collect();
    let target = if bit_at(text, at) > 0.0 { 1u8 } else { 0u8 };
    (x, target)
}

pub fn positions(text: &[u8], d: usize) -> Vec<(Vec<f64>, u8)> {
    let total = text.len() * BITS;
    let mut out = Vec::with_capacity(total.saturating_sub(d));
    for at in d..total {
        out.push(position(text, d, at));
    }
    out
}

/// The first state of a text: the `d` bits before its first priceable position.
pub fn first_state(text: &[u8], d: usize) -> Option<Vec<f64>> {
    let total = text.len() * BITS;
    if total <= d {
        return None;
    }
    Some((0..d).map(|at| bit_at(text, at)).collect())
}

/// The bits a position the map pays on a text, in bits.
pub fn bits_per_position(map: &Map, text: &[u8], steps: usize, attention: bool) -> (f64, usize) {
    bits_per_position_shares(map, text, steps, if attention { Shares::Softmax } else { Shares::Last })
}

/// The same price with the read's weights named.
pub fn bits_per_position_shares(map: &Map, text: &[u8], steps: usize, shares: Shares) -> (f64, usize) {
    let rows = positions(text, map.d);
    if rows.is_empty() {
        return (1.0, 0);
    }
    let mut bits = 0.0;
    for (x, target) in rows.iter() {
        let trace = forward_shares(map, x, steps, shares);
        let p = if *target == 1 { trace.p } else { 1.0 - trace.p };
        bits += -p.max(1e-12).log2();
    }
    (bits / rows.len() as f64, rows.len())
}

/// **The stride a pass takes through the positions.** `ceil(rows/cap)` is the count that fits the cap, and
/// it is made odd because the positions are bits: a stride that is a multiple of four samples one residue of
/// a byte and never the other, so two of the eight bit positions are the only ones the descent ever sees and
/// the map learns a text with six of its eight bits missing. An odd stride is coprime with eight, so the
/// sampled positions walk through every offset, whatever the cap.
pub fn sample_stride(rows: usize, cap: usize) -> usize {
    let stride = rows.div_ceil(cap.max(1)).max(1);
    if stride.is_multiple_of(2) { stride + 1 } else { stride }
}

/// **Training: the weights move by the gradient, and the rate is the one the line prints.**
///
/// `cap` bounds the positions one epoch reads, because a full pass over a book is a clock and not a model
/// number; the positions are taken with a stride so an epoch sees the whole text and the count is printed
/// beside the price. The step is bounded: a chain of eighteen applications multiplies a gradient by its own
/// Jacobian eighteen times, so one epoch can ask for a step that erases the map, and the ceiling is what
/// keeps the run a descent instead of a collapse. It is a training constant and not a term in the price.
pub fn train(map: &mut Map, text: &[u8], epochs: usize, rate: f64, steps: usize, cap: usize, clip: f64) -> usize {
    let rows = positions(text, map.d);
    if rows.is_empty() || epochs == 0 {
        return 0;
    }
    let stride = sample_stride(rows.len(), cap);
    let d = map.d;
    for _ in 0..epochs {
        let mut gw = vec![0.0; d * d];
        let mut gb = vec![0.0; d];
        let mut go = vec![0.0; d];
        let mut seen = 0usize;
        for (x, target) in rows.iter().step_by(stride) {
            let grad = backward(map, x, *target, steps, true);
            for at in 0..d * d {
                gw[at] += grad.w[at];
            }
            for at in 0..d {
                gb[at] += grad.b[at];
                go[at] += grad.out[at];
            }
            seen += 1;
        }
        if seen == 0 {
            return 0;
        }
        let mean = 1.0 / seen as f64;
        let mut norm = 0.0;
        for value in gw.iter().chain(gb.iter()).chain(go.iter()) {
            norm += (value * mean) * (value * mean);
        }
        norm = norm.sqrt();
        let scale = if norm > clip { clip / norm } else { 1.0 };
        for at in 0..d * d {
            map.w[at] -= rate * scale * gw[at] * mean;
        }
        for at in 0..d {
            map.b[at] -= rate * scale * gb[at] * mean;
            map.out[at] -= rate * scale * go[at] * mean;
        }
    }
    stride
}

/// **One update's constants**, grouped because they are one thing: the rate, the positions an epoch reads, the
/// ceiling on the step's norm, and the floor under the Fisher diagonal. `train` takes the first three and
/// `train_natural` takes all four, and a struct is what keeps the two signatures from being a list of numbers a
/// reader has to match by position.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// The learning rate.
    pub rate: f64,
    /// The positions one epoch reads, taken with a stride.
    pub cap: usize,
    /// The ceiling on the gradient's norm.
    pub clip: f64,
    /// The floor under the Fisher diagonal, so a coordinate with no gradient is not a division by zero.
    pub eps: f64,
}

/// **The natural gradient: the same step with the metric the model's own likelihood carries.**
///
/// A plain descent moves every weight by its gradient, which assumes the parameters are measured in the same
/// units and are equally uncertain. They are not: a weight in a saturated `tanh` has a gradient near zero and
/// a weight at the readout has one that is large, and a step that is right for one is a step too small or too
/// large for the other. The natural gradient divides each coordinate by the Fisher information - the mean
/// square of that coordinate's gradient over the batch, `E[(dlogp/dw)^2]` - which is the metric the likelihood
/// itself puts on the parameter space, and the step becomes `-eta * g / (sqrt(F) + eps)`.
///
/// **The metric is not stored.** It is the batch's own second moment, computed in the same backward pass that
/// produces the gradient, so nothing is carried between steps and nothing is added to `V`; the price of it is
/// time and the run prints the time. A running estimate would be stored state and would have to be charged,
/// and it would also be a new constant; this is the batch and nothing else.
pub fn train_natural(map: &mut Map, text: &[u8], epochs: usize, steps: usize, step: Step) -> usize {
    let Step { rate, cap, clip, eps } = step;
    let rows = positions(text, map.d);
    if rows.is_empty() || epochs == 0 {
        return 0;
    }
    let stride = sample_stride(rows.len(), cap);
    let d = map.d;
    for _ in 0..epochs {
        let mut gw = vec![0.0; d * d];
        let mut gb = vec![0.0; d];
        let mut go = vec![0.0; d];
        let mut fw = vec![0.0; d * d];
        let mut fb = vec![0.0; d];
        let mut fo = vec![0.0; d];
        let mut seen = 0usize;
        for (x, target) in rows.iter().step_by(stride) {
            let grad = backward(map, x, *target, steps, true);
            for at in 0..d * d {
                gw[at] += grad.w[at];
                fw[at] += grad.w[at] * grad.w[at];
            }
            for at in 0..d {
                gb[at] += grad.b[at];
                go[at] += grad.out[at];
                fb[at] += grad.b[at] * grad.b[at];
                fo[at] += grad.out[at] * grad.out[at];
            }
            seen += 1;
        }
        if seen == 0 {
            return 0;
        }
        let mean = 1.0 / seen as f64;
        let mut norm = 0.0;
        for value in gw.iter().chain(gb.iter()).chain(go.iter()) {
            norm += (value * mean) * (value * mean);
        }
        norm = norm.sqrt();
        let scale = if norm > clip { clip / norm } else { 1.0 };
        // The Fisher's diagonal is the second moment of the same sum, so the two are measured on the batch
        // that produced them and not on a step that has already passed.
        for at in 0..d * d {
            let fisher = (fw[at] * mean).sqrt();
            map.w[at] -= rate * scale * gw[at] * mean / (fisher + eps);
        }
        for at in 0..d {
            let fisher = (fb[at] * mean).sqrt();
            map.b[at] -= rate * scale * gb[at] * mean / (fisher + eps);
            let fisher = (fo[at] * mean).sqrt();
            map.out[at] -= rate * scale * go[at] * mean / (fisher + eps);
        }
    }
    stride
}

/// **The orbit, on the states the store can hold.** A value is `b` bits, so the trajectory is quantized
/// at every application and the orbit is the orbit of the map the file actually holds. The first state
/// that repeats gives the tail and the cycle; a chain that does not close inside `cap` says so, and the
/// law's arithmetic then says the map is not the cheaper description of that orbit.
pub fn orbit(map: &Map, start: &[f64], cap: usize) -> (usize, usize, bool) {
    let d = map.d;
    let quantize = |v: &[f64]| -> Vec<i16> {
        v.iter().map(|x| (x * 128.0).round().clamp(-32768.0, 32767.0) as i16).collect()
    };
    let mut seen: Vec<(Vec<i16>, usize)> = Vec::new();
    let mut h = start.to_vec();
    for at in 0..cap {
        let key = quantize(&h);
        if let Some((_, first)) = seen.iter().find(|(k, _)| *k == key) {
            return (*first, at - *first, true);
        }
        seen.push((key, at));
        let mut s = vec![0.0; d];
        for i in 0..d {
            let mut acc = map.b[i];
            for j in 0..d {
                acc += map.w[i * d + j] * h[j];
            }
            s[i] = acc;
        }
        let next: Vec<f64> = (0..d).map(|i| h[i] + map.eta * (s[i].tanh() - h[i])).collect();
        h = next;
    }
    (0, cap, false)
}

/// What the chain pays: the map's own rows in bits, `8·(d² + d + 1)`. The readout's row is the readout's
/// declaration, and the attention adds no row at all, so the three declarations' pays add up to `8V` plus
/// the choice, which is `J`'s model term and not a fourth number.
pub fn pays_chain(map: &Map, _steps: usize) -> f64 {
    8.0 * (map.d * map.d + map.d + 1) as f64
}

/// What the attention pays: it adds no row, and it chooses among the states the chain produced, so its
/// price is `log2` of how many it chose among, in bits.
pub fn pays_attention(_map: &Map, steps: usize) -> f64 {
    ((steps + 1).max(1) as f64).log2()
}

/// What the readout pays: one row of `d` weights, eight bits each.
pub fn pays_readout(map: &Map, _steps: usize) -> f64 {
    8.0 * map.d as f64
}

/// What the chain earns: the bits the text costs without it, less the bits it costs with it, over `N`.
pub fn earn_chain(map: &Map, text: &[u8], steps: usize) -> f64 {
    let (without, n) = bits_per_position(map, text, 0, true);
    let (with, _) = bits_per_position(map, text, steps, true);
    n as f64 * (without - with)
}

/// What the attention earns: the same chain read at its last state against the chain read over all of it.
pub fn earn_attention(map: &Map, text: &[u8], steps: usize) -> f64 {
    let (without, n) = bits_per_position(map, text, steps, false);
    let (with, _) = bits_per_position(map, text, steps, true);
    n as f64 * (without - with)
}

/// What the readout earns: a coin costs one bit a position, and the readout's row is what is left of it.
pub fn earn_readout(map: &Map, text: &[u8], steps: usize) -> f64 {
    let (with, n) = bits_per_position(map, text, steps, true);
    n as f64 * (1.0 - with)
}
