//! The block: one tensor in three dimensions, the two-dimensional slices and the five-dimensional
//! extension it carries on the same points, the forward block built around them, and the backoff
//! mixture turned into a loss instead of a starting point.
//!
//! The tensor is `T[c][i][j]`: the cell, the output row and the input row. A cell is one distance of
//! the window, so cell `c` is the position `c` before the one being read and the third axis is the
//! neighbourhood itself. One tensor carries every weight the three modes use:
//!
//! * a **2D slice** is one cell, `T[c][..][..]`, a matrix over the width. It is the determination
//!   mode: one point of the neighbourhood, the nearest one.
//! * the **3D form** is the tensor contracted with the window, `y_i = (1/K) sum_k sum_j T[c_k][i][j]
//!   h[q-c_k]_j`. It is the home mode: every cell of the neighbourhood.
//! * the **4D form** composes the tensor with itself, `F[c][i][l][c'] = sum_j T[c][i][j] T[c'][j][l]`:
//!   four indices with the middle one summed, the second hop reading the first hop's vector.
//! * the **5D form** keeps the middle index, `O[c][i][j][l][c'] = T[c][j][l] T[c'][i][j]`: five
//!   indices, the middle one shared by the two appearances of the tensor and summed only where the
//!   state picks it out, and not one weight that `T` did not already hold.
//!
//! The cycle runs 3D, 2D, 4D, 5D and back to 3D, and `MODE=n` runs one of them alone so each
//! dimension's own contribution can be read without the others.
//!
//! The covering law sets the neighbourhoods and the ceiling of the fifth dimension. A neighbourhood of
//! reach `r` and cell size `h` in `n` dimensions holds `(2r/h + 1)^n` cells, so at a fixed reach the
//! count grows as `rho^-n`: reach one is 9 cells in 2D, 27 in 3D and 243 in 5D, which is why the fifth
//! dimension is the relation search and the second is the determination. At a fixed weight budget `B`
//! a tensor of order `n` over `D` points costs `D^n`, so the points per axis are `B^(1/n)`: at
//! `B = 16384` that is 6.9 at order five and 5.0 at order six, under the six values the ring's turn
//! needs to keep its six positions apart, so order five is the last one that still indexes the turn.
//!
//! The loss is the block's own cross-entropy plus the Kullback-Leibler divergence to the backoff
//! mixture at a weight that falls to zero over the run. The mixture is a distribution over the same
//! alphabet and it is a teacher here, not an initialisation: its own numbers are small, and a weight
//! that starts at zero would leave the block with nothing to move.

use std::collections::HashMap;

use crate::model::sha256;

/// The variance floor of the normalisation, so a constant row does not divide by zero.
const EPS: f64 = 1e-5;
/// The scale the deterministic starting weights are drawn at: small enough that the first price is
/// the uniform price, large enough that the feed-forward's second matrix has a gradient.
/// **Assumed, not measured.** What would measure it: the first price and the feed-forward's own gradient at three other
/// scales, which is a run of the initialisation alone and costs one pass a scale.
const SPARK: f64 = 0.05;
/// How far apart the head's rows start, each from its own salt. A head whose rows are one vector gives the block below a
/// gradient of exactly zero - softmax's derivative sums to zero over the alphabet, so `dstate = (sum of dz) v = 0` - and the
/// price before any training is `log2(alphabet)` exactly. The rows are moved apart by this much instead, and the exact rule
/// is given up on purpose because it was worth exactly zero gradient: at one, the derivative under the head is 0.127 where it
/// was 1e-6, and `INIT` reads 8.0283 against `log2(257)` 8.0056 - 0.023 bits for a gradient that exists.
/// **Assumed, not measured.** What would measure it: the price after the same steps at a spread of a half, one and two,
/// on the same ground, which is three runs of the initialisation and its first thousand steps.
const HEAD_SPREAD: f64 = 1.0;
/// The number of cell ranges the neighbourhood is cut into.
/// **Assumed, not measured.** What would measure it: two and eight bands on the same ground and the same steps, and the
/// price each one reaches.
const BANDS: usize = 4;
/// The claims: every named constant here whose value is a choice.
const CLAIMS: [&str; 6] = ["EPS", "SPARK", "BANDS", "ORDER", "SMOOTH", "DEFAULT_RATE"];
/// **The assumed.** Every name here is a value the model depends on that no run has picked: the doc at each one says so
/// and says what would measure it. Kept apart from `CLAIMS` so the counter can print how much of the model is believed
/// and how much is known. A name moves out of this list when a run picks its value.
const ASSUMED: [&str; 17] = [
    "SPARK", "BANDS", "ORDER", "SMOOTH", "DEFAULT_RATE", "LAMBDA", "FLOOR", "WARM", "BIAS_RATE", "CUT", "KEPT",
    "HEAD_SCALE", "HEAD_SPREAD", "D", "HIDDEN", "WINDOW", "CYCLES",
];
/// The knobs: every environment key this path reads, the fifty-six reads less the three that are claims with an
/// override - `RATE`, `ORDER` and `SMOOTH` - which are counted among the claims and not twice. A key read without a line
/// here, or a line for a key nothing reads, makes the counter's count a false claim.
const KNOBS: [&str; 56] = [
    "CORPUS", "EVAL", "SEED", "D", "HIDDEN", "WINDOW", "CYCLES", "SPLIT", "ORDINARY", "LAMBDA", "STEPS",
    "SAMPLE", "CAP", "FORWARD", "KEPT", "CLIP", "MODE", "CUT", "EVAL_OUT", "PAIRS", "TRAIN_OUT", "SQUASH",
    "SCHEDULE", "NORM", "WARM", "FLOOR", "EVAL_EVERY", "NORMSTATE", "DECAY", "SAVE", "LOAD", "PRIOR",
    "TEACHER_IN", "TEACHER_OUT", "EVAL_POSITIONS", "HEAD_SPREAD", "WRAP", "HEAD_SCALE", "STATE_PROBE", "INJECT",
    "PREHEAD", "EMB", "METRICS", "EVEN", "BRANCH", "BATCH", "CLEAN", "RANK", "GROUPNORM", "SQRTK",
    "BIAS_RATE", "BIAS_DECAY", "BIAS_CAP", "BIAS_FADE", "CLIP_AUTO", "RATE_AUTO",
];
/// The ranks of the backoff mixture the teacher is built from.
/// **Assumed, not measured.** The module's covering law argues the order from the index, not from the price. What would
/// measure it: the teacher's own price at orders three, five and seven on the same eval.
const ORDER: usize = 5;
/// The additive floor of the unigram rank.
/// **Assumed, not measured.** What would measure it: the mixture's price at 0.1 and at 2.0 on the same eval, which is a
/// run of the teacher alone.
const SMOOTH: f64 = 0.5;
/// The step the weights move by unless the environment names another.
/// **Assumed, not measured.** What would measure it: a rate sweep at the same steps against the price, with `SCHEDULE`
/// off so the sweep reads the rate and not the schedule's shape.
const DEFAULT_RATE: f64 = 0.01;

/// One tensor, three axes, and the weights of the block around it.
#[derive(Clone)]
struct Net {
    d: usize,
    cells: usize,
    hidden: usize,
    alphabet: usize,
    cycles: usize,
    split: bool,
    ordinary: bool,
    /// One mode alone, for measuring what each dimension adds; `None` runs the whole cycle.
    mode: Option<usize>,
    /// The embedding, `alphabet by d`.
    e: Vec<f64>,
    /// The positional encoding, `window by d`: fixed by the ring's turn, not learned.
    pe: Vec<f64>,
    /// The feed-forward's two layers, `hidden by d` and `d by hidden`.
    w1: Vec<f64>,
    w2: Vec<f64>,
    /// The value projection, `d by d`.
    wo: Vec<f64>,
    /// The head, `alphabet by d`.
    head: Vec<f64>,
    /// **The symbol's own way to the logits.** Everything the block knows travels from the row through the state and out
    /// of the head, and how often a symbol occurs is not something sixteen numbers carry well. These
    /// numbers put the symbol at the position straight onto its logit: one learned number a symbol, starting at zero and
    /// moved only by the gradient, so it is a bias and not a table of counts.
    bias: Vec<f64>,
    /// The normalisation's gain, `d`.
    gain: Vec<f64>,
    /// **What one cell of the tensor is worth.** The contraction divided by the number of cells the step read, so a
    /// cell's weight was decided by how wide its band is and not by the text: the four- and five-dimensional steps,
    /// which read more cells, added 0.2% and 0.05% of the state. Each cell carries its own weight now, started at one
    /// over its band's width so the first step is the one the division gave, and learned from there.
    wcell: Vec<f64>,
    /// The tensor, `cells by d by d`: the only place the three modes get a weight.
    t: Vec<f64>,
    /// The ordinary attention's two projections, `d by d` each; empty on the inter-dimensional arm.
    wq: Vec<f64>,
    wk: Vec<f64>,
    /// How much of a step's output is added to the state. At one the window's contribution is the whole of the step, and the
    /// state it is added to is the same size or larger, so the state barely moves with the window; above one the window can
    /// move it.
    inject: f64,
    /// Whether each branch is measured to the gain's scale before it is added. Off leaves the raw sum.
    branch: bool,
    /// Whether the head reads the state as it stands. Off puts a second measure back before the head.
    prehead: bool,
    /// Whether the state is normalised between two cycles, with the gain the block already holds.
    norm_state: bool,
    /// Where the nonlinearity stands in the cycle. 0: nowhere, so the cycle is a linear map of the window and n cycles
    /// are the same function class as one. 1: on the state between two cycles. 2: on each step's output, so the state
    /// keeps adding but every addition is bounded.
    squash: usize,
    /// The rank of the bigram on the symbol just read: `logits[a] += sum_k U[a][k] V[prev][k]`. Zero turns it off. The
    /// two tables are `alphabet by rank` each, so a symbol is described by `rank` numbers and the pair by their product,
    /// which is a relation and not a table of `alphabet by alphabet` counts.
    rank: usize,
    u: Vec<f64>,
    v: Vec<f64>,
    /// **The step's divisor, two ways.** On the learned arm a cell's weight is `wcell`; `SQRTK=1` puts one over the
    /// square root of the tap count in its place and `wcell` is not read at all. It is a field of the model and not a
    /// global read at every step, so a test can build one arm and the other and check that the arm which does not read
    /// `wcell` does not train it either.
    sqrtk: bool,
}

impl Net {
    /// **The weights, as one list.** Eleven lists of these fields used to be written out by hand in this file, and a
    /// field added to the struct and forgotten in one of them was silently outside that path: `wcell` fell out of the
    /// per-group budget and `GROUPNORM` panicked, and the bigram's `u` and `v` fell out of the batch's accumulation and
    /// never learned. There is one order now, written here once, and every path that walks the weights walks this.
    fn fields(&self) -> [&Vec<f64>; 13] {
        [
            &self.e, &self.w1, &self.w2, &self.wo, &self.head, &self.bias, &self.gain, &self.wcell,
            &self.t, &self.wq, &self.wk, &self.u, &self.v,
        ]
    }
    /// The same list, mutable. A field added to the struct stops this compiling until it is named here, and every path
    /// below reads its list from this one place, so it cannot be named here and forgotten there.
    fn fields_mut(&mut self) -> [&mut Vec<f64>; 13] {
        [
            &mut self.e,
            &mut self.w1,
            &mut self.w2,
            &mut self.wo,
            &mut self.head,
            &mut self.bias,
            &mut self.gain,
            &mut self.wcell,
            &mut self.t,
            &mut self.wq,
            &mut self.wk,
            &mut self.u,
            &mut self.v,
        ]
    }
    fn weights(&self) -> usize {
        self.fields().iter().map(|field| field.len()).sum()
    }
    /// The fingerprint of the weights as they stand, so a run's first line names the point it started
    /// from and two seeds can be told apart before a single step.
    fn fingerprint(&self) -> String {
        let mut bytes = Vec::new();
        for field in self.fields() {
            for w in field {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        sha256(&bytes)
    }
    /// The weights as one vector, in a fixed order, so a run can be written down and read back.
    fn flat(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for field in self.fields() {
            out.extend_from_slice(field);
        }
        out
    }
    /// The same order read back into the weights, or the reason the vector is not this model's.
    fn unflat(&mut self, flat: &[f64]) -> Result<(), String> {
        if flat.len() != self.weights() {
            return Err(format!(
                "{} weights against this model's {}",
                flat.len(),
                self.weights()
            ));
        }
        let mut at = 0usize;
        for field in self.fields_mut() {
            let end = at + field.len();
            field.copy_from_slice(&flat[at..end]);
            at = end;
        }
        Ok(())
    }
    fn nonzero(&self) -> usize {
        self.fields()
            .iter()
        .map(|v| v.iter().filter(|w| **w != 0.0).count())
        .sum()
    }
}

/// The gradient of the loss against every weight, in the same shapes.
struct Grads {
    e: Vec<f64>,
    w1: Vec<f64>,
    w2: Vec<f64>,
    wo: Vec<f64>,
    head: Vec<f64>,
    bias: Vec<f64>,
    gain: Vec<f64>,
    wcell: Vec<f64>,
    t: Vec<f64>,
    wq: Vec<f64>,
    wk: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
}

impl Grads {
    /// **One sample's gradient added at a weight.** A step is the mean of `BATCH` windows, so the loop adds each
    /// window's gradient here and divides once, instead of stepping on a single window and letting its noise be the step.
    fn add_scaled(&mut self, other: &Grads, by: f64) {
        for (mine, theirs) in self.fields_mut().into_iter().zip(other.fields()) {
            for (a, b) in mine.iter_mut().zip(theirs.iter()) {
                *a += b * by;
            }
        }
    }
    /// **The gradient, as one list.** The same rule as the weights: the batch's accumulation, its division, the clip's
    /// norm, the per-group budget and the step all walk these fields, and they walk them from here.
    fn fields(&self) -> [&Vec<f64>; 13] {
        [
            &self.e, &self.w1, &self.w2, &self.wo, &self.head, &self.bias, &self.gain, &self.wcell,
            &self.t, &self.wq, &self.wk, &self.u, &self.v,
        ]
    }
    fn fields_mut(&mut self) -> [&mut Vec<f64>; 13] {
        [
            &mut self.e,
            &mut self.w1,
            &mut self.w2,
            &mut self.wo,
            &mut self.head,
            &mut self.bias,
            &mut self.gain,
            &mut self.wcell,
            &mut self.t,
            &mut self.wq,
            &mut self.wk,
            &mut self.u,
            &mut self.v,
        ]
    }

    fn zeros(net: &Net) -> Grads {
        Grads {
            e: vec![0.0; net.e.len()],
            w1: vec![0.0; net.w1.len()],
            w2: vec![0.0; net.w2.len()],
            wo: vec![0.0; net.wo.len()],
            head: vec![0.0; net.head.len()],
            bias: vec![0.0; net.bias.len()],
            gain: vec![0.0; net.gain.len()],
            wcell: vec![0.0; net.wcell.len()],
            t: vec![0.0; net.t.len()],
            wq: vec![0.0; net.wq.len()],
            wk: vec![0.0; net.wk.len()],
            u: vec![0.0; net.u.len()],
            v: vec![0.0; net.v.len()],
        }
    }
}

/// Where a tap's vector came from, so the backward pass knows where its gradient goes.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    /// A row of the window, by distance.
    Window(usize),
    /// The state the cycle is building.
    State,
    /// The output of an earlier step of the same cycle, by its place in the step list.
    Local(usize),
}

/// One convolution step: the cells it read, the vectors it read, where each came from, and what it
/// wrote.
struct Step {
    cells: Vec<usize>,
    rows: Vec<Vec<f64>>,
    sources: Vec<Source>,
    out: Vec<f64>,
    /// Whether this step's output was added to the state. A hop that only feeds another step is not,
    /// and the state's gradient must not reach it.
    added: bool,
    /// Whether the step multiplies its taps together instead of contracting the tensor with them.
    product: bool,
}

impl Step {
    fn new() -> Step {
        Step {
            cells: Vec::new(),
            rows: Vec::new(),
            sources: Vec::new(),
            out: Vec::new(),
            added: true,
            product: false,
        }
    }
    fn push(&mut self, cell: usize, row: &[f64], source: Source) {
        self.cells.push(cell);
        self.rows.push(row.to_vec());
        self.sources.push(source);
    }
    fn len(&self) -> usize {
        self.cells.len()
    }
}

/// The four cell ranges: the second dimension's, the third's, the fourth's and the fifth's, each a
/// quarter of the neighbourhood.
fn ranges(cells: usize) -> [(usize, usize); BANDS] {
    let first = (cells / 4).max(1);
    let second = (cells / 2).max(first + 1).min(cells);
    let third = (cells * 3 / 4).max(second + 1).min(cells);
    [(0, first), (first, second), (second, third), (third, cells)]
}

/// The band a distance falls in: the nearest cell and the one before it are the second dimension's,
/// the far quarter the fifth's, and the third and fourth share the middle.
fn band_of(distance: usize, window: usize) -> usize {
    if distance <= 1 {
        0
    } else if distance * 3 <= window {
        1
    } else if distance * 3 <= 2 * window {
        2
    } else {
        3
    }
}

/// **The floor under the spread.** `EPS` in the environment overrides it, so the floor's own effect is a measurement and
/// not a number to be assumed; unset, it is the constant the run has always used.
fn eps() -> f64 {
    static FLOOR: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("EPS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(EPS)
    })
}

/// The normalisation: the row's mean and spread taken out and the gain put back. It hands back the row it produced, the
/// inverse spread it took, and the row the spread was taken on before the gain, which the backward pass needs and cannot
/// recover by dividing: at a gain of zero the gained row is zero and the division has nothing to give back.
fn norm_forward(x: &[f64], gain: &[f64]) -> (Vec<f64>, f64, Vec<f64>) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps()).sqrt();
    let row: Vec<f64> = x.iter().map(|v| (v - mean) * inv).collect();
    let z: Vec<f64> = row.iter().zip(gain.iter()).map(|(y, g)| g * y).collect();
    (z, inv, row)
}

/// The normalisation backwards, into the input's gradient and the gain's. `row` is the row the spread was taken on,
/// handed in by the forward pass; the gained row is `gain * row`, so recovering the row by dividing gives nothing back at
/// a gain of zero and the weight's own gradient would stop there for good.
fn norm_backward(dy: &[f64], row: &[f64], gain: &[f64], inv: f64, dx: &mut [f64], dgain: &mut [f64]) {
    let n = dy.len() as f64;
    let u = row;
    let du: Vec<f64> = dy.iter().zip(gain.iter()).map(|(d, g)| d * g).collect();
    for (dg, (ui, di)) in dgain.iter_mut().zip(u.iter().zip(dy.iter())) {
        *dg += ui * di;
    }
    let mean = du.iter().sum::<f64>() / n;
    let mean_u = du.iter().zip(u.iter()).map(|(d, ui)| d * ui).sum::<f64>() / n;
    for (i, dx_i) in dx.iter_mut().enumerate() {
        *dx_i += inv * (du[i] - mean - u[i] * mean_u);
    }
}

/// **The step's scale.** A step with `K` taps averages them, so a step that reads sixteen rows adds a sixteenth of what a
/// step that reads one row adds; `SQRTK=1` divides by the square root instead, which keeps the sum's variance the same
/// from one step to the next, the way the attention's own `1/sqrt(d)` does. One function for the forward and the backward,
/// so the derivative cannot be of a different function than the one the pass computes.
fn step_scale(taps: usize, root: bool) -> f64 {
    let taps = taps.max(1) as f64;
    if root { 1.0 / taps.sqrt() } else { 1.0 / taps }
}

/// The tensor contracted with its taps: `y_i = (1/K) sum_k sum_j T[c_k][i][j] v_k[j]`.
fn conv_forward(net: &Net, step: &Step) -> Vec<f64> {
    let d = net.d;
    if step.product {
        let mut y = step.rows[0].clone();
        for row in &step.rows[1..] {
            for (a, b) in y.iter_mut().zip(row.iter()) {
                *a *= b;
            }
        }
        return y;
    }
    let mut y = vec![0.0f64; d];
    for (k, row) in step.rows.iter().enumerate() {
        // **The divisor, two ways.** On this main the weight of a cell is learned (`wcell`); `SQRTK=1` puts the critic's
        // rule in its place, one over the square root of the tap count, so the two can be priced against each other.
        let scale = if net.sqrtk {
            step_scale(step.len(), true)
        } else {
            net.wcell[step.cells[k]]
        };
        let base = step.cells[k] * d * d;
        for (i, out) in y.iter_mut().enumerate() {
            let w = &net.t[base + i * d..base + i * d + d];
            let sum: f64 = w.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
            *out += sum * scale;
        }
    }
    if net.squash == 2 {
        for value in y.iter_mut() {
            *value = phi(*value);
        }
    }
    y
}

/// The same step backwards: the tensor's gradient and one gradient per tap.
fn conv_backward(
    net: &Net,
    step: &Step,
    dy: &[f64],
    dt: &mut [f64],
    dtaps: &mut [Vec<f64>],
    dwcell: &mut [f64],
) {
    let d = net.d;
    if step.product {
        for (k, tap) in dtaps.iter_mut().enumerate() {
            let mut others = vec![1.0f64; d];
            for (j, row) in step.rows.iter().enumerate() {
                if j != k {
                    for (a, b) in others.iter_mut().zip(row.iter()) {
                        *a *= b;
                    }
                }
            }
            for (j, slot) in tap.iter_mut().enumerate() {
                *slot += dy[j] * others[j];
            }
        }
        return;
    }
    for (k, row) in step.rows.iter().enumerate() {
        // **The divisor, two ways.** On this main the weight of a cell is learned (`wcell`); `SQRTK=1` puts the critic's
        // rule in its place, one over the square root of the tap count, so the two can be priced against each other.
        let scale = if net.sqrtk {
            step_scale(step.len(), true)
        } else {
            net.wcell[step.cells[k]]
        };
        let base = step.cells[k] * d * d;
        let tap = &mut dtaps[k];
        let mut dscale = 0.0f64;
        for (i, dyi) in dy.iter().enumerate() {
            // **The weight's own gradient, only where the forward read it.** `SQRTK=1` divides by the square root of the
            // tap count instead of by a cell's weight, so a gradient written into `wcell` on that arm is a gradient of a
            // function the forward pass did not compute: the weight would be walked by noise for the whole run.
            if !net.sqrtk {
                let raw: f64 = net.t[base + i * d..base + i * d + d]
                    .iter()
                    .zip(row.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                dscale += dyi * raw;
            }
            let moved = dyi * scale;
            if moved == 0.0 {
                continue;
            }
            for j in 0..d {
                dt[base + i * d + j] += moved * row[j];
                tap[j] += moved * net.t[base + i * d + j];
            }
        }
        if !net.sqrtk {
            dwcell[step.cells[k]] += dscale;
        }
    }
}

/// The state of one prediction, kept so the backward pass reads the numbers the forward wrote.
struct Cache {
    codes: Vec<u32>,
    z: Vec<f64>,
    /// The same rows before the gain was put back, which is the row the spread was taken on: the backward pass needs it
    /// and cannot recover it from the gained row at a gain of zero.
    rows: Vec<f64>,
    inv: Vec<f64>,
    alpha: Vec<f64>,
    o: Vec<f64>,
    ff: Vec<f64>,
    ff_row: Vec<f64>,
    ff_inv: f64,
    /// The attention's contribution per position as it was before the measure, and the inverse spread the measure took,
    /// so the backward goes through it instead of treating it as the identity.
    branch_row: Vec<f64>,
    branch_inv: Vec<f64>,
    /// The feed-forward's contribution the same way.
    feed_row: Vec<f64>,
    feed_inv: f64,
    u: Vec<f64>,
    steps: Vec<Step>,
    hn: Vec<f64>,
    hn_row: Vec<f64>,
    hn_inv: f64,
    /// The state's normalisation between two cycles: how many steps were recorded before it, the row it produced and the
    /// inverse spread it took, so the backward pass goes through it instead of treating it as the identity.
    norms: Vec<(usize, Vec<f64>, f64)>,
    /// **The squashing, kept.** `SQUASH=1` applies `tanh` to the state at the end of every cycle, and its derivative
    /// `1 - tanh(x)^2` is not the identity: a backward pass that does not carry it is the derivative of a linear cycle
    /// the forward pass never ran. Recorded as the state after the squashing and how many steps it followed.
    squashed: Vec<(usize, Vec<f64>)>,
    logits: Vec<f64>,
    /// The distance the state moved across each cycle, so a run says whether the repetition is settling, drifting or
    /// exploding instead of leaving it to be inferred from the price.
    drift: Vec<f64>,
}

/// The nonlinearity: the hyperbolic tangent, whose derivative is one minus its own square.
fn phi(x: f64) -> f64 {
    x.tanh()
}

/// `M v`.
fn mat_vec(m: &[f64], v: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d];
    for (i, slot) in out.iter_mut().enumerate() {
        let row = &m[i * d..i * d + d];
        *slot = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

/// `M^T v`.
fn mat_tvec(m: &[f64], v: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d];
    for (i, vi) in v.iter().enumerate() {
        let row = &m[i * d..i * d + d];
        for (slot, a) in out.iter_mut().zip(row.iter()) {
            *slot += a * vi;
        }
    }
    out
}

/// The slices of a band summed into one matrix, `M_b = sum_{c in b} T[c]`.
fn band_matrix(net: &Net, from: usize, to: usize) -> Vec<f64> {
    let d = net.d;
    let mut m = vec![0.0f64; d * d];
    for c in from..to {
        let base = c * d * d;
        for (cell, slot) in m.iter_mut().zip(net.t[base..base + d * d].iter()) {
            *cell += *slot;
        }
    }
    m
}

/// The cells a mode reads in the cycle: the shared arm's 3D and 5D modes read every cell, the split
/// arm's read only their own third.
fn mode_range(mode: usize, cells: usize, split: bool) -> (usize, usize) {
    if !split {
        return match mode {
            0 => (0, 1),
            _ => (0, cells),
        };
    }
    ranges(cells)[mode]
}

/// The forward pass: the block over the window, the cycle on the last position, and the head.
/// Whether a forward pass prints its stages. Read once, so a run that is not tracing does not pay for an environment
/// lookup on every price.
fn tracing() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("METRICS").is_ok())
}

/// **The windows the learning text already contains.** A held-out text is not a clean ground at the window level: a
/// common five- or sixteen-symbol window recurs in any text of a million symbols, and a position whose window was read
/// during learning is a position the model has seen. `CLEAN=1` prices only the positions whose window is absent from
/// the learning text, and the price line says how many were left out.
static CLEAN_WINDOWS: std::sync::OnceLock<std::collections::HashSet<u64>> = std::sync::OnceLock::new();

/// A window as one number, so the check is a lookup and not a comparison.
fn window_hash(win: &[u32]) -> u64 {
    let mut h = 1469598103934665603u64;
    for code in win {
        h ^= u64::from(*code).wrapping_add(0x9e3779b97f4a7c15);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// Whether the input row is built from two parts re-measured to one length each. Read once, so the backward reads the
/// same answer the forward did. Off by default: at one length each the state stops depending on the window at all,
/// which is the collapse the hundred-window probe reports as a mean distance of zero.
fn even_row() -> bool {
    static EVEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EVEN.get_or_init(|| std::env::var("EVEN").is_ok_and(|value| value != "0"))
}

/// The length of a row.
fn norm_of(row: &[f64]) -> f64 {
    row.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn forward(net: &Net, codes: &[u32], prior: Option<&[f64]>) -> Cache {
    // **The two parts of the input row, each at its own length.** The code's values reach a few hundredths and the
    // encoding's reach a few units, so adding them raw left the symbol a twentieth of the row: the row said where the
    // place was and almost nothing about the letter. Each part is re-measured to one length, so the row is half
    // symbol. `EVEN=0` puts the raw sum back, so the two can be priced against each other.
    let even = even_row();
    let d = net.d;
    let l = codes.len();
    let mut x = vec![0.0f64; l * d];
    let mut z = vec![0.0f64; l * d];
    let mut rows = vec![0.0f64; l * d];
    let mut inv = vec![0.0f64; l];
    for (q, code) in codes.iter().enumerate() {
        let e = &net.e[*code as usize * d..*code as usize * d + d];
        let p = &net.pe[q * d..q * d + d];
        let (en, pn) = if even {
            (norm_of(e).max(1e-12), norm_of(p).max(1e-12))
        } else {
            (1.0, 1.0)
        };
        let row = &mut x[q * d..q * d + d];
        for (slot, (a, b)) in row.iter_mut().zip(e.iter().zip(p.iter())) {
            *slot = a / en + b / pn;
        }
        let (zi, iv, yi) = norm_forward(row, &net.gain);
        z[q * d..q * d + d].copy_from_slice(&zi);
        rows[q * d..q * d + d].copy_from_slice(&yi);
        inv[q] = iv;
    }
    let r = ranges(net.cells);
    let bands = [
        band_matrix(net, r[0].0, r[0].1),
        band_matrix(net, r[1].0, r[1].1),
        band_matrix(net, r[2].0, r[2].1),
        band_matrix(net, r[3].0, r[3].1),
    ];
    let root = (d as f64).sqrt();
    let mut alpha = vec![0.0f64; l * l];
    let mut h = vec![0.0f64; l * d];
    let mut o = vec![0.0f64; l * d];
    let mut branch_row_all = vec![0.0f64; l * d];
    let mut branch_inv_all = vec![0.0f64; l];
    for q in 0..l {
        let gq = z[q * d..q * d + d].to_vec();
        let mut scores = vec![0.0f64; q + 1];
        if net.ordinary {
            let qq = mat_vec(&net.wq, &gq, d);
            for (r, score) in scores.iter_mut().enumerate() {
                let kk = mat_vec(&net.wk, &z[r * d..r * d + d], d);
                *score = qq.iter().zip(kk.iter()).map(|(a, b)| a * b).sum::<f64>() / root;
            }
        } else {
            let turned: Vec<Vec<f64>> = bands.iter().map(|m| mat_tvec(m, &gq, d)).collect();
            for (r, score) in scores.iter_mut().enumerate() {
                let band = band_of(q - r, l);
                *score = turned[band]
                    .iter()
                    .zip(z[r * d..r * d + d].iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / root;
            }
        }
        let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0f64;
        for score in scores.iter_mut() {
            *score = (*score - top).exp();
            total += *score;
        }
        for (r, score) in scores.iter().enumerate() {
            alpha[q * l + r] = *score / total;
        }
        for (r, weight) in alpha[q * l..q * l + q + 1].iter().enumerate() {
            for (slot, g) in o[q * d..q * d + d].iter_mut().zip(z[r * d..r * d + d].iter()) {
                *slot += weight * g;
            }
        }
        let oo = o[q * d..q * d + d].to_vec();
        let projected = mat_vec(&net.wo, &oo, d);
        // **The branch at the gain's scale before it is added.** The attention's contribution was 0.24% of the row's
        // energy and the feed-forward's 0.38%: the block was a raw sum with two branches along for the ride. Each is
        // measured to the scale the gain already sets, so it stands beside the residual instead of under it.
        let (branch, branch_inv, branch_row) = if net.branch {
            norm_forward(&projected, &net.gain)
        } else {
            (projected.clone(), 1.0, projected.clone())
        };
        branch_row_all[q * d..q * d + d].copy_from_slice(&branch_row);
        branch_inv_all[q] = branch_inv;
        for (slot, (a, b)) in h[q * d..q * d + d]
            .iter_mut()
            .zip(x[q * d..q * d + d].iter().zip(branch.iter()))
        {
            *slot = a + b;
        }
    }
    if tracing() {
        println!(
            "METRICS|the attention's own contribution|{} positions|mean length {:.4}|measured",
            l,
            o.chunks(d).map(|oo| norm_of(&mat_vec(&net.wo, oo, d))).sum::<f64>() / l as f64
        );
        println!(
            "METRICS|the rows after the attention|{} rows|mean length {:.4}|measured",
            l,
            h.chunks(d).map(norm_of).sum::<f64>() / l as f64
        );
    }
    // The feed-forward at the position being read: two layers with the nonlinearity between them.
    let last_in = h[(l - 1) * d..l * d].to_vec();
    let (ff, ff_inv, ff_row) = norm_forward(&last_in, &net.gain);
    let mut u = vec![0.0f64; net.hidden];
    for (k, slot) in u.iter_mut().enumerate() {
        let row = &net.w1[k * d..k * d + d];
        *slot = phi(row.iter().zip(ff.iter()).map(|(a, b)| a * b).sum());
    }
    if tracing() {
        let embedding: Vec<f64> = (0..l)
            .map(|q| norm_of(&net.e[codes[q] as usize * d..codes[q] as usize * d + d]))
            .collect();
        let position: Vec<f64> = (0..l).map(|q| norm_of(&net.pe[q * d..q * d + d])).collect();
        println!(
            "METRICS|the embedding alone|{} rows|mean length {:.4}|the shortest {:.4}|the longest {:.4}|measured",
            l,
            embedding.iter().sum::<f64>() / l as f64,
            embedding.iter().cloned().fold(f64::MAX, f64::min),
            embedding.iter().cloned().fold(f64::MIN, f64::max)
        );
        println!(
            "METRICS|the positional encoding alone|{} rows|mean length {:.4}|the shortest {:.4}|the longest {:.4}|measured",
            l,
            position.iter().sum::<f64>() / l as f64,
            position.iter().cloned().fold(f64::MAX, f64::min),
            position.iter().cloned().fold(f64::MIN, f64::max)
        );
        println!(
            "METRICS|the input rows, summed|{} rows of {d}|mean length {:.4}|the shortest {:.4}|the longest {:.4}|measured",
            l,
            x.chunks(d).map(norm_of).sum::<f64>() / l as f64,
            x.chunks(d).map(norm_of).fold(f64::MAX, f64::min),
            x.chunks(d).map(norm_of).fold(f64::MIN, f64::max)
        );
    }
    let mut state = last_in.clone();
    if tracing() {
        println!(
            "METRICS|the state at the start|{:.4}|before any step is added|measured",
            norm_of(&state)
        );
    }
    if tracing() {
        println!(
            "METRICS|the row the feed-forward reads|{:.4}|measured",
            norm_of(&last_in)
        );
        let feed: Vec<f64> = (0..d)
            .map(|i| {
                (0..net.hidden)
                    .map(|k| net.w2[i * net.hidden + k] * u[k])
                    .sum::<f64>()
            })
            .collect();
        println!(
            "METRICS|the feed-forward's own contribution|{:.4}|added to the row above|measured",
            norm_of(&feed)
        );
    }
    let feed: Vec<f64> = (0..d)
        .map(|i| {
            (0..net.hidden)
                .map(|k| net.w2[i * net.hidden + k] * u[k])
                .sum::<f64>()
        })
        .collect();
    let (feed_norm, feed_inv, feed_row) = if net.branch {
        norm_forward(&feed, &net.gain)
    } else {
        (feed.clone(), 1.0, feed.clone())
    };
    for (slot, v) in state.iter_mut().zip(feed_norm.iter()) {
        *slot += v;
    }
    // **The cycle: 3D, 2D, 4D, 5D, and back to 3D.** Every step reads the one tensor. The 3D step
    // contracts it with the window; the 2D step reads one cell of it as a matrix on the state itself;
    // the 4D step composes it with itself, `F[c][i][l][c'] = sum_j T[c][i][j] T[c'][j][l]`, four
    // indices with the middle one summed; the 5D step keeps the middle index, `O[c][i][j][l][c'] =
    // T[c][j][l] T[c'][i][j]`, five indices, and applies it as a matrix the state picks out: the hop
    // times the state, then the slice. The return to 3D reads the window again with the cell that is
    // the state itself updated.
    let mut steps: Vec<Step> = Vec::new();
    let mut drift: Vec<f64> = Vec::new();
    let mut norms: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    let mut squashed: Vec<(usize, Vec<f64>)> = Vec::new();
    for cycle in 0..net.cycles {
        let before = state.clone();
        let only = net.mode;
        // **The cycle is eight steps and the closing one is the fifth mode.** A cycle pushes eight steps, and the
        // closing 3D step is the last of the five modes; the condition below used to ask `steps.len() % 5 == 4`, which
        // is a position inside the cycle and not the end of it, so the step that was meant to read the state read the
        // window in the first cycle and the answer moved from cycle to cycle.
        for (place, mode) in [1usize, 0, 2, 3, 1].into_iter().enumerate() {
            if let Some(one) = only
                && mode != one
            {
                continue;
            }
            let (from, to) = mode_range(mode, net.cells, net.split);
            let back_to_three = mode == 1 && only.is_none() && place == 4;
            match mode {
                0 => {
                    let held = state.clone();
                    let mut two = Step::new();
                    for c in from..to {
                        two.push(c, &held, Source::State);
                    }
                    let y = conv_forward(net, &two);
                    let before_step = norm_of(&state);
                    let added = y.clone();
                    let injection = added
                        .iter()
                        .map(|b| (net.inject * b) * (net.inject * b))
                        .sum::<f64>()
                        .sqrt();
                    for (slot, b) in state.iter_mut().zip(added.iter()) {
                        *slot += net.inject * b;
                    }
                    if tracing() && cycle == 0 {
                        println!(
                            "METRICS|the 2D step|before {before_step:.4}|the injection alone {injection:.4}|after {:.4}|measured",
                            norm_of(&state)
                        );
                    }
                    two.out = y;
                    steps.push(two);
                }
                2 => {
                    let mut hop = Step::new();
                    for c in from..to {
                        if c < l {
                            hop.push(c, &h[(l - 1 - c) * d..(l - 1 - c) * d + d], Source::Window(c));
                        }
                    }
                    let mid = conv_forward(net, &hop);
                    hop.out = mid.clone();
                    hop.added = false;
                    steps.push(hop);
                    let at = steps.len() - 1;
                    let mut four = Step::new();
                    for c in from..to {
                        four.push(c, &mid, Source::Local(at));
                    }
                    let y = conv_forward(net, &four);
                    let before_step = norm_of(&state);
                    let added = y.clone();
                    let injection = added
                        .iter()
                        .map(|b| (net.inject * b) * (net.inject * b))
                        .sum::<f64>()
                        .sqrt();
                    for (slot, b) in state.iter_mut().zip(added.iter()) {
                        *slot += net.inject * b;
                    }
                    if tracing() && cycle == 0 {
                        println!(
                            "METRICS|the 4D step|before {before_step:.4}|the injection alone {injection:.4}|after {:.4}|measured",
                            norm_of(&state)
                        );
                    }
                    four.out = y;
                    steps.push(four);
                }
                3 => {
                    let mut hop = Step::new();
                    for c in from..to {
                        if c < l {
                            hop.push(c, &h[(l - 1 - c) * d..(l - 1 - c) * d + d], Source::Window(c));
                        }
                    }
                    let mid = conv_forward(net, &hop);
                    hop.out = mid.clone();
                    hop.added = false;
                    steps.push(hop);
                    let at = steps.len() - 1;
                    let held = state.clone();
                    let mut mix = Step::new();
                    mix.product = true;
                    mix.push(0, &mid, Source::Local(at));
                    mix.push(0, &held, Source::State);
                    let product = conv_forward(net, &mix);
                    mix.out = product.clone();
                    mix.added = false;
                    steps.push(mix);
                    let at = steps.len() - 1;
                    let mut five = Step::new();
                    for c in from..to {
                        five.push(c, &product, Source::Local(at));
                    }
                    let y = conv_forward(net, &five);
                    let before_step = norm_of(&state);
                    let added = y.clone();
                    let injection = added
                        .iter()
                        .map(|b| (net.inject * b) * (net.inject * b))
                        .sum::<f64>()
                        .sqrt();
                    for (slot, b) in state.iter_mut().zip(added.iter()) {
                        *slot += net.inject * b;
                    }
                    if tracing() && cycle == 0 {
                        println!(
                            "METRICS|the 5D step|before {before_step:.4}|the injection alone {injection:.4}|after {:.4}|measured",
                            norm_of(&state)
                        );
                    }
                    five.out = y;
                    steps.push(five);
                }
                _ => {
                    let held = state.clone();
                    let mut three = Step::new();
                    for c in from..to {
                        if back_to_three && c == 0 {
                            three.push(c, &held, Source::State);
                        } else if c < l {
                            three.push(c, &h[(l - 1 - c) * d..(l - 1 - c) * d + d], Source::Window(c));
                        }
                    }
                    let y = conv_forward(net, &three);
                    let before_step = norm_of(&state);
                    let added = y.clone();
                    let injection = added
                        .iter()
                        .map(|b| (net.inject * b) * (net.inject * b))
                        .sum::<f64>()
                        .sqrt();
                    for (slot, b) in state.iter_mut().zip(added.iter()) {
                        *slot += net.inject * b;
                    }
                    if tracing() && cycle == 0 {
                        println!(
                            "METRICS|the 3D step|before {before_step:.4}|the injection alone {injection:.4}|after {:.4}|measured",
                            norm_of(&state)
                        );
                    }
                    three.out = y;
                    steps.push(three);
                }
            }
        }
        drift.push(
            state
                .iter()
                .zip(before.iter())
                .map(|(now, then)| (now - then) * (now - then))
                .sum::<f64>()
                .sqrt(),
        );
        // The state's own scale put back between two cycles, with the gain the block already holds, so it costs no
        // weight: the squashing function bounded the value and lost; a scale does not bound anything, it re-measures.
        if net.norm_state {
            let (scaled, inv, row) = norm_forward(&state, &net.gain);
            norms.push((steps.len(), row, inv));
            state.copy_from_slice(&scaled);
        }
        // The one nonlinearity inside the cycle, and the only thing that can make two cycles a different function from
        // one: everything else in the loop is a contraction and an addition.
        if net.squash == 1 {
            for value in state.iter_mut() {
                *value = phi(*value);
            }
            squashed.push((steps.len(), state.clone()));
        }
    }
    if tracing() {
        println!(
            "METRICS|the state after the cycles|{:.4}|what the head reads before its normalisation|measured",
            norm_of(&state)
        );
    }
    // **The state as it stands, or measured once more.** The row is normalised on the way in, and the state before the
    // head is measured again. Skipping the second measure was the candidate: on 2,191 positions it prices 8.3926 after
    // 4,000 steps against 7.8905 with it, so the measure stays and `PREHEAD=1` is the arm that leaves it out.
    let (hn, hn_inv, hn_row) = if net.prehead {
        (state.clone(), 1.0, state.clone())
    } else {
        norm_forward(&state, &net.gain)
    };
    if tracing() {
        println!(
            "METRICS|after the normalisation before the head|{:.4}|measured",
            norm_of(&hn)
        );
    }
    let mut logits = vec![0.0f64; net.alphabet];
    for (a, slot) in logits.iter_mut().enumerate() {
        let row = &net.head[a * d..a * d + d];
        *slot = row.iter().zip(hn.iter()).map(|(x, y)| x * y).sum();
        // **The mixture starts the row.** The logits are `log(q) + f(state)`, so at a zero head the price is the
        // mixture's own price at that position and the block is a correction on it and not a model beside it.
        if let Some(q) = prior {
            *slot += q[a].max(1e-30).ln();
        }
    }
    if net.rank > 0 {
        let prev = codes[l - 1] as usize * net.rank;
        for (a, slot) in logits.iter_mut().enumerate() {
            let row = &net.u[a * net.rank..a * net.rank + net.rank];
            *slot += row
                .iter()
                .zip(net.v[prev..prev + net.rank].iter())
                .map(|(u, v)| u * v)
                .sum::<f64>();
        }
    }
    // **The symbol's own way out.** One learned number a symbol, added straight to its logit: not a table of counts, a
    // bias that starts at zero and is moved only by the gradient, so what a symbol is worth to the price is learned
    // rather than assumed.
    for (symbol, slot) in logits.iter_mut().enumerate() {
        *slot += net.bias[symbol];
    }
    if tracing() {
        let top = logits.iter().cloned().fold(f64::MIN, f64::max);
        let bottom = logits.iter().cloned().fold(f64::MAX, f64::min);
        let rows: Vec<f64> = (0..net.alphabet)
            .map(|a| norm_of(&net.head[a * d..a * d + d]))
            .collect();
        println!(
            "METRICS|the logits|max {top:.4}|min {bottom:.4}|range {:.4}|measured",
            top - bottom
        );
        println!(
            "METRICS|the head's rows|{} rows|mean length {:.4}|the longest {:.4}|the shortest {:.4}|measured",
            rows.len(),
            rows.iter().sum::<f64>() / rows.len() as f64,
            rows.iter().cloned().fold(f64::MIN, f64::max),
            rows.iter().cloned().fold(f64::MAX, f64::min)
        );
    }
    Cache {
        codes: codes.to_vec(),
        z,
        rows,
        inv,
        alpha,
        o,
        ff,
        ff_row,
        ff_inv,
        branch_row: branch_row_all,
        branch_inv: branch_inv_all,
        feed_row,
        feed_inv,
        u,
        steps,
        hn,
        hn_row,
        hn_inv,
        norms,
        squashed,
        logits,
        drift,
    }
}

/// The softmax of the logits.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = logits.iter().map(|z| (z - top).exp()).collect();
    let total: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= total;
    }
    p
}

/// The loss and its gradient: the cross-entropy of the next symbol plus the divergence to the
/// teacher at `lambda`, both read off the same logits.
fn loss_and_grads(
    net: &Net,
    codes: &[u32],
    target: usize,
    teacher: &[f64],
    lambda: f64,
    kept: usize,
    prior: Option<&[f64]>,
) -> (f64, Grads) {
    let d = net.d;
    let l = codes.len();
    let cache = forward(net, codes, prior);
    let p = softmax(&cache.logits);
    let mut loss = -p[target].max(1e-30).ln();
    let mut terms = vec![0.0f64; net.alphabet];
    if lambda > 0.0 {
        for (i, term) in terms.iter_mut().enumerate() {
            let pi = p[i].max(1e-30);
            *term = pi * (pi.ln() - teacher[i].max(1e-30).ln());
            loss += lambda * *term;
        }
    }
    let row: f64 = terms.iter().sum();
    let mut dz = vec![0.0f64; net.alphabet];
    for (i, slot) in dz.iter_mut().enumerate() {
        let ce = p[i] - if i == target { 1.0 } else { 0.0 };
        *slot = ce + lambda * (terms[i] - p[i] * row);
    }
    let mut g = Grads::zeros(net);
    // The two direct coefficients move the logits before the softmax, so their gradient is the loss's own gradient there:
    // the symbol just read takes one, every other symbol the other.
    for (symbol, slot) in dz.iter().enumerate() {
        g.bias[symbol] += slot;
    }
    for (a, slot) in dz.iter().enumerate() {
        for (gi, hn) in g.head[a * d..a * d + d].iter_mut().zip(cache.hn.iter()) {
            *gi += slot * hn;
        }
    }
    // The bigram backwards: `U[a][k]` takes `dz[a] V[prev][k]` and `V[prev][k]` takes `sum_a dz[a] U[a][k]`. The symbol
    // is a table index and not a continuous input, so nothing goes below it and nothing goes to `e`.
    if net.rank > 0 {
        let prev = cache.codes[l - 1] as usize * net.rank;
        for (a, dza) in dz.iter().enumerate() {
            let row = &net.u[a * net.rank..a * net.rank + net.rank];
            for k in 0..net.rank {
                g.u[a * net.rank + k] += dza * net.v[prev + k];
                g.v[prev + k] += dza * row[k];
            }
        }
    }
    let mut dstate = mat_tvec(&net.head, &dz, d);
    if !net.prehead {
        let mut dhn = vec![0.0f64; d];
        norm_backward(&dstate, &cache.hn_row, &net.gain, cache.hn_inv, &mut dhn, &mut g.gain);
        dstate = dhn;
    }
    // The cycle backwards, one step at a time.
    let mut dstep: Vec<Vec<f64>> = vec![vec![0.0f64; d]; cache.steps.len()];
    let mut dh = vec![0.0f64; l * d];
    // **The cut.** The backward pass reads at most `kept` steps of the cycle, so the memory and the
    // work of a step are bounded by that number and not by how many times the cycle was repeated: a
    // step further back than `kept` is a constant to this prediction and carries no gradient.
    let mut norm_at = cache.norms.len();
    let mut squash_at = cache.squashed.len();
    for (back, t) in (0..cache.steps.len()).rev().enumerate() {
        if back >= kept {
            break;
        }
        // **The squashing backwards.** `tanh` was applied to the whole state after this cycle's last step, so the
        // gradient that arrives at the state passes through its derivative `1 - tanh(x)^2` first, and only then through
        // the normalisation the forward pass took before it.
        while squash_at > 0 && cache.squashed[squash_at - 1].0 == t + 1 {
            let (_, after) = &cache.squashed[squash_at - 1];
            for (d, s) in dstate.iter_mut().zip(after.iter()) {
                *d *= 1.0 - s * s;
            }
            squash_at -= 1;
        }
        // The normalisation between two cycles is not the identity, so the gradient that arrives at the row it produced
        // is taken back through it: into the state before it and into the `gain` it used. Leaving it out would make the
        // analytic gradient the derivative of a different function than the one the forward pass computes.
        while norm_at > 0 && cache.norms[norm_at - 1].0 == t + 1 {
            let (_, row, inv) = &cache.norms[norm_at - 1];
            let mut through = vec![0.0f64; d];
            norm_backward(&dstate, row, &net.gain, *inv, &mut through, &mut g.gain);
            dstate = through;
            norm_at -= 1;
        }
        // The step's output went into the state at `inject`, so the gradient comes back at the same factor.
        let mut dy = if cache.steps[t].added {
            dstate.iter().map(|d| d * net.inject).collect()
        } else {
            vec![0.0f64; d]
        };
        for (slot, v) in dy.iter_mut().zip(dstep[t].iter()) {
            *slot += v;
        }
        // **The step's own squashing.** `SQUASH=2` puts `tanh` on the step's output inside `conv_forward`, so the
        // gradient of that output passes through `1 - y^2` before it reaches the tensor and the taps.
        if net.squash == 2 && !cache.steps[t].product {
            for (d, y) in dy.iter_mut().zip(cache.steps[t].out.iter()) {
                *d *= 1.0 - y * y;
            }
        }
        let mut dtaps = vec![vec![0.0f64; d]; cache.steps[t].len()];
        conv_backward(net, &cache.steps[t], &dy, &mut g.t, &mut dtaps, &mut g.wcell);
        for (k, source) in cache.steps[t].sources.iter().enumerate() {
            match source {
                Source::Window(c) => {
                    let at = (l - 1 - c) * d;
                    for (j, v) in dtaps[k].iter().enumerate() {
                        dh[at + j] += v;
                    }
                }
                Source::State => {
                    for (slot, v) in dstate.iter_mut().zip(dtaps[k].iter()) {
                        *slot += v;
                    }
                }
                Source::Local(u) => {
                    for (slot, v) in dstep[*u].iter_mut().zip(dtaps[k].iter()) {
                        *slot += v;
                    }
                }
            }
        }
    }
    // The feed-forward, from the state's gradient.
    let mut dlast = dstate.clone();
    let mut dfeed = vec![0.0f64; d];
    if net.branch {
        norm_backward(&dstate, &cache.feed_row, &net.gain, cache.feed_inv, &mut dfeed, &mut g.gain);
    } else {
        dfeed.copy_from_slice(&dstate);
    }
    for (k, uk) in cache.u.iter().enumerate() {
        for (i, db) in dfeed.iter().enumerate() {
            g.w2[i * net.hidden + k] += db * uk;
        }
    }
    let mut dpre = vec![0.0f64; net.hidden];
    for (k, slot) in dpre.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (i, db) in dfeed.iter().enumerate() {
            sum += db * net.w2[i * net.hidden + k];
        }
        *slot = sum * (1.0 - cache.u[k] * cache.u[k]);
    }
    let mut dff = vec![0.0f64; d];
    for (k, dk) in dpre.iter().enumerate() {
        for (i, f) in cache.ff.iter().enumerate() {
            g.w1[k * d + i] += dk * f;
            dff[i] += dk * net.w1[k * d + i];
        }
    }
    norm_backward(&dff, &cache.ff_row, &net.gain, cache.ff_inv, &mut dlast, &mut g.gain);
    // **The residual, added and not written over.** The cycle's first step reads the last row of the
    // window at distance zero, so `dh` already holds a contribution there and the head's path adds
    // to it instead of replacing it.
    for (i, value) in dlast.iter().enumerate() {
        dh[(l - 1) * d + i] += value;
    }
    // The block: attention, the value projection and the normalisation, position by position.
    let root = (d as f64).sqrt();
    let r = ranges(net.cells);
    let bands = [
        band_matrix(net, r[0].0, r[0].1),
        band_matrix(net, r[1].0, r[1].1),
        band_matrix(net, r[2].0, r[2].1),
        band_matrix(net, r[3].0, r[3].1),
    ];
    let mut dzq = vec![0.0f64; l * d];
    for q in 0..l {
        let dq = dh[q * d..q * d + d].to_vec();
        let oo = cache.o[q * d..q * d + d].to_vec();
        let mut dproj = vec![0.0f64; d];
        if net.branch {
            norm_backward(
                &dq,
                &cache.branch_row[q * d..q * d + d],
                &net.gain,
                cache.branch_inv[q],
                &mut dproj,
                &mut g.gain,
            );
        } else {
            dproj.copy_from_slice(&dq);
        }
        for (i, di) in dproj.iter().enumerate() {
            for (j, oj) in oo.iter().enumerate() {
                g.wo[i * d + j] += di * oj;
            }
        }
        let doo = mat_tvec(&net.wo, &dproj, d);
        let mut dscore = vec![0.0f64; q + 1];
        let mut mean = 0.0f64;
        for (rr, slot) in dscore.iter_mut().enumerate() {
            *slot = doo
                .iter()
                .zip(cache.z[rr * d..rr * d + d].iter())
                .map(|(a, b)| a * b)
                .sum();
            mean += cache.alpha[q * l + rr] * *slot;
        }
        for (rr, slot) in dscore.iter_mut().enumerate() {
            *slot = cache.alpha[q * l + rr] * (*slot - mean);
        }
        let gq = cache.z[q * d..q * d + d].to_vec();
        if net.ordinary {
            let qq = mat_vec(&net.wq, &gq, d);
            let mut dqq = vec![0.0f64; d];
            for (rr, ds) in dscore.iter().enumerate() {
                if *ds == 0.0 {
                    continue;
                }
                let gr = cache.z[rr * d..rr * d + d].to_vec();
                let kk = mat_vec(&net.wk, &gr, d);
                for (i, k) in kk.iter().enumerate() {
                    dqq[i] += ds * k / root;
                    for (j, gj) in gr.iter().enumerate() {
                        g.wk[i * d + j] += ds * qq[i] * gj / root;
                    }
                }
                // The query's own path: `score = (wq gq) . (wk gr) / root`, so the row being read
                // takes `wk gr` and the row being attended to takes `wq gq`, each once over root.
                for (j, slot) in dzq[q * d..q * d + d].iter_mut().enumerate() {
                    let mut sum = 0.0f64;
                    for (i, ki) in kk.iter().enumerate() {
                        sum += ds * ki * net.wq[i * d + j] / root;
                    }
                    *slot += sum;
                }
                for (j, grj) in gr.iter().enumerate() {
                    let mut sum = 0.0f64;
                    for (i, qv) in qq.iter().enumerate() {
                        sum += ds * qv * net.wk[i * d + j] / root;
                    }
                    dzq[rr * d + j] += sum;
                    let _ = grj;
                }
            }
            for (i, dqv) in dqq.iter().enumerate() {
                for (j, gj) in gq.iter().enumerate() {
                    g.wq[i * d + j] += dqv * gj;
                }
            }
        } else {
            for (rr, ds) in dscore.iter().enumerate() {
                if *ds == 0.0 {
                    continue;
                }
                let band = band_of(q - rr, l);
                let gr = cache.z[rr * d..rr * d + d].to_vec();
                for i in 0..d {
                    for j in 0..d {
                        let amount = ds * gq[i] * gr[j] / root;
                        if amount != 0.0 {
                            for c in r[band].0..r[band].1 {
                                g.t[c * d * d + i * d + j] += amount;
                            }
                        }
                    }
                }
                let mg = mat_vec(&bands[band], &gr, d);
                for (i, slot) in dzq[q * d..q * d + d].iter_mut().enumerate() {
                    *slot += ds * mg[i] / root;
                }
                let mtg = mat_tvec(&bands[band], &gq, d);
                for (j, slot) in dzq[rr * d..rr * d + d].iter_mut().enumerate() {
                    *slot += ds * mtg[j] / root;
                }
            }
        }
        for (rr, weight) in cache.alpha[q * l..q * l + q + 1].iter().enumerate() {
            for (j, dj) in doo.iter().enumerate() {
                dzq[rr * d + j] += weight * dj;
            }
        }
    }
    for q in 0..l {
        // **The residual.** `h = x + wo o` puts the row's own gradient on `x` with weight one, and the
        // normalisation's path is added to it: a row whose residual was dropped is a row the block
        // never learned from.
        let mut drow = dh[q * d..q * d + d].to_vec();
        norm_backward(
            &dzq[q * d..q * d + d],
            &cache.rows[q * d..q * d + d],
            &net.gain,
            cache.inv[q],
            &mut drow,
            &mut g.gain,
        );
        let code = cache.codes[q] as usize;
        if even_row() {
            // The row is `e/|e| + p/|p|`, so the gradient comes back through `(I - ehat ehat^T) / |e|`: the part along
            // the code's own direction changes its length and not its direction, and the row only sees the direction.
            let e = &net.e[code * d..code * d + d];
            let en = norm_of(e).max(1e-12);
            let along: f64 = drow.iter().zip(e.iter()).map(|(g, v)| g * (v / en)).sum();
            for (i, value) in drow.iter().enumerate() {
                g.e[code * d + i] += (value - (e[i] / en) * along) / en;
            }
        } else {
            for (i, value) in drow.iter().enumerate() {
                g.e[code * d + i] += value;
            }
        }
    }
    (loss, g)
}

/// The positional encoding: the ring's turn at each place of the window, its three numbers written
/// across the width. Fixed, so it costs no weight and the first price is still the uniform one.
fn positional(window: usize, d: usize) -> Vec<f64> {
    let mut pe = vec![0.0f64; window * d];
    for p in 0..window {
        let (a, b) = match p % 6 {
            0 => (1.0, 0.0),
            1 => (0.0, -1.0),
            2 => (-1.0, -1.0),
            3 => (-1.0, 0.0),
            4 => (0.0, 1.0),
            _ => (1.0, 1.0),
        };
        let decay = 1.0 + (p as f64) / (window as f64);
        for i in 0..d {
            let value = match i % 3 {
                0 => a,
                1 => b,
                _ => -a - b,
            };
            pe[p * d + i] = value / decay;
        }
    }
    pe
}

/// A deterministic small pattern, so the first step of the feed-forward is not dead: at a zero first
/// layer the nonlinearity is zero, the second layer's gradient is zero, and the block never starts.
fn spark(seed: u64, salt: u64, at: usize) -> f64 {
    let mut x = seed
        .wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (at as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 29;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 32;
    let unit = ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    SPARK * unit
}

/// The backoff mixture the teacher is: the ranks and the floor the price path uses, as a whole
/// distribution over the alphabet at one position.
struct Backoff {
    alphabet: usize,
    order: usize,
    smoothing: f64,
    unigrams: Vec<u32>,
    total: f64,
    ranks: Vec<HashMap<u64, u32>>,
    weights: Vec<f64>,
    base: u64,
}

impl Backoff {
    /// The number of distinct contexts a rank reads, which is the rank below's keys: rank 2 reads one symbol of context, so
    /// its count is `ranks[1]`, and the number of distinct *sequences* of `r` symbols is `ranks[r]`, which is the rank's
    /// cells and not its contexts.
    fn contexts(&self, rank: usize) -> usize {
        if rank < 2 {
            self.alphabet
        } else {
            self.ranks[rank - 1].len()
        }
    }

    fn new(train: &[u32], alphabet: usize, order: usize, smoothing: f64, sample: usize) -> Backoff {
        // **The weights are fitted on text the counts did not see.** `lambda` was fitted by the likelihood of the same
        // text the n-gram tables were counted from, so a context that occurs once pulls its own weight up: the fit always
        // walked toward the highest rank and the mixture was priced as if every context had been seen twice. The tables
        // are counted from the first nine tenths of the learning text, the weights are fitted on the last tenth, and the
        // tables are then counted again over the whole text with the fitted weights kept.
        let cut = if train.len() > order * 8 {
            train.len() * 9 / 10
        } else {
            train.len()
        };
        let mut backoff = Backoff::counts(&train[..cut], alphabet, order, smoothing);
        let mut fitting: Vec<(Vec<f64>, usize)> = Vec::new();
        let span = train.len().saturating_sub(cut).max(1);
        let step = (span / sample.max(1)).max(1);
        let mut at = cut.max(order);
        while at < train.len() && fitting.len() < sample {
            fitting.push((backoff.components(train, at), train[at] as usize));
            at += step;
        }
        backoff.fit(&fitting);
        let fitted = backoff.weights.clone();
        let mut full = Backoff::counts(train, alphabet, order, smoothing);
        full.weights = fitted;
        full
    }

    /// The counts, and no weights: the tables a price reads, built from a text.
    fn counts(train: &[u32], alphabet: usize, order: usize, smoothing: f64) -> Backoff {
        let base = (alphabet + 1) as u64;
        let mut unigrams = vec![0u32; alphabet];
        for code in train {
            unigrams[*code as usize] += 1;
        }
        let key = |window: &[u32]| -> u64 {
            let mut packed = 0u64;
            for code in window {
                packed = packed * base + *code as u64;
            }
            packed
        };
        let mut ranks: Vec<HashMap<u64, u32>> = vec![HashMap::new(); order + 1];
        // **The rank below the first.** Rank `r`'s context is the rank `r-1` window, and rank 2's context is one symbol, so
        // `ranks[1]` is the count of every symbol standing as a context. It was never filled: rank 2 read a context count of
        // zero at every position, fell back to the unigram at every position, and the mixture the block was trained against
        // was missing its bigram.
        for at in 0..train.len() {
            *ranks[1].entry(key(&train[at..at + 1])).or_insert(0) += 1;
        }
        for rank in 2..=order {
            for at in rank - 1..train.len() {
                *ranks[rank]
                    .entry(key(&train[at + 1 - rank..at + 1]))
                    .or_insert(0) += 1;
            }
        }
        Backoff {
            alphabet,
            order,
            smoothing,
            unigrams,
            total: train.len() as f64,
            ranks,
            weights: vec![1.0 / order as f64; order],
            base,
        }
    }

    /// The weights, fitted the way the price path fits them: the gradient of the mixture's own price, one step at a
    /// time, renormalised after each. The samples are handed in, so what they were counted from is the caller's choice.
    fn fit(&mut self, fitting: &[(Vec<f64>, usize)]) {
        let order = self.order;
        for _ in 0..60 {
            let mut gradient = vec![0.0f64; order];
            for (rows, target) in fitting {
                let mix: f64 = (0..order).map(|r| self.weights[r] * rows[r]).sum();
                let mix = mix.max(1e-12);
                for (r, grad) in gradient.iter_mut().enumerate() {
                    *grad -= rows[r] / mix;
                }
                let _ = target;
            }
            for (r, weight) in self.weights.iter_mut().enumerate() {
                *weight -= 0.02 * gradient[r] / fitting.len().max(1) as f64;
                if *weight < 1e-9 {
                    *weight = 1e-9;
                }
            }
            let sum: f64 = self.weights.iter().sum();
            for weight in self.weights.iter_mut() {
                *weight /= sum;
            }
        }
    }

    /// The price of the symbol that came next at each rank: a whole distribution per rank, backed off
    /// inside itself, so a context the corpus never showed falls to the rank below instead of zero.
    fn components(&self, buffer: &[u32], at: usize) -> Vec<f64> {
        let a = self.alphabet;
        let target = buffer[at] as usize;
        let mut out = Vec::with_capacity(self.order);
        let mut carried = 0.0f64;
        for rank in 1..=self.order {
            if at + 1 < rank {
                out.push(carried);
                continue;
            }
            let price = if rank == 1 {
                let denom = self.total + self.smoothing * a as f64;
                (self.unigrams[target] as f64 + self.smoothing) / denom
            } else {
                let mut packed = 0u64;
                for code in &buffer[at + 1 - rank..at] {
                    packed = packed * self.base + *code as u64;
                }
                let context = self.ranks[rank - 1].get(&packed).copied().unwrap_or(0);
                let cell = self.ranks[rank]
                    .get(&(packed * self.base + target as u64))
                    .copied()
                    .unwrap_or(0);
                // **The rank below is the smoothing, not a fallback.** Handing the lower rank's probability over whole for
                // a symbol this context never showed leaves the rank's own probabilities summing to one over the symbols it
                // did show *and* the lower rank's mass for the rest: `p_2` summed to 1.53 over the alphabet on the audit's
                // own text, and `lambda` was then fitted on components that were not distributions. `(count + p_lower) /
                // (context + 1)` is a distribution whenever the rank below is one, and a context with no count falls back
                // to the lower rank exactly as before.
                if context > 0 {
                    (cell as f64 + carried) / (context as f64 + 1.0)
                } else {
                    carried
                }
            };
            out.push(price);
            carried = price;
        }
        out
    }

    /// The mixture as bytes, sorted by key so the same counts write the same file: a state that is the same state has to
    /// have the same fingerprint, and a hash map's own order is not a fact about the mixture.
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            format!(
                "MIX1 {} {} {} {} {} {}\n",
                self.alphabet,
                self.order,
                self.smoothing,
                self.base,
                self.total,
                self.unigrams.len()
            )
            .as_bytes(),
        );
        for count in &self.unigrams {
            out.extend_from_slice(&count.to_le_bytes());
        }
        for weight in &self.weights {
            out.extend_from_slice(&weight.to_le_bytes());
        }
        for table in self.ranks.iter().skip(1) {
            let mut keys: Vec<&u64> = table.keys().collect();
            keys.sort_unstable();
            out.extend_from_slice(&(keys.len() as u64).to_le_bytes());
            for key in keys {
                out.extend_from_slice(&key.to_le_bytes());
                out.extend_from_slice(&table[key].to_le_bytes());
            }
        }
        out
    }

    /// The same mixture read back, or the reason the bytes are not one.
    fn from_bytes(bytes: &[u8]) -> Result<Backoff, String> {
        let end = bytes
            .iter()
            .position(|byte| *byte == b'\n')
            .ok_or_else(|| "the mixture has no header line".to_string())?;
        let header = String::from_utf8_lossy(&bytes[..end]).to_string();
        let parts: Vec<&str> = header.split(' ').collect();
        if parts.len() != 7 || parts[0] != "MIX1" {
            return Err(format!("{header:?} is not a MIX1 header of seven fields"));
        }
        let number = |at: usize| -> Result<f64, String> {
            parts[at]
                .parse()
                .map_err(|error| format!("the mixture header {header:?}: {error}"))
        };
        let alphabet = number(1)? as usize;
        let order = number(2)? as usize;
        let smoothing = number(3)?;
        let base = number(4)? as u64;
        let total = number(5)?;
        let unigrams_length = number(6)? as usize;
        if alphabet == 0 || order == 0 || unigrams_length != alphabet {
            return Err(format!(
                "the mixture header {header:?} names {alphabet} symbols, {order} ranks and {unigrams_length} counts"
            ));
        }
        let mut at = end + 1;
        let mut take = |size: usize| -> Result<&[u8], String> {
            if at + size > bytes.len() {
                return Err(format!(
                    "the mixture wants {size} bytes at {at} and holds {}",
                    bytes.len()
                ));
            }
            let slice = &bytes[at..at + size];
            at += size;
            Ok(slice)
        };
        let mut unigrams = Vec::with_capacity(alphabet);
        for _ in 0..alphabet {
            let word = take(4)?;
            unigrams.push(u32::from_le_bytes([word[0], word[1], word[2], word[3]]));
        }
        let mut weights = Vec::with_capacity(order);
        for _ in 0..order {
            let word = take(8)?;
            let mut eight = [0u8; 8];
            eight.copy_from_slice(word);
            weights.push(f64::from_le_bytes(eight));
        }
        let mut ranks: Vec<HashMap<u64, u32>> = vec![HashMap::new(); order + 1];
        for slot in ranks.iter_mut().skip(1) {
            let word = take(8)?;
            let mut eight = [0u8; 8];
            eight.copy_from_slice(word);
            let count = u64::from_le_bytes(eight);
            let mut table: HashMap<u64, u32> = HashMap::with_capacity(count as usize);
            for _ in 0..count {
                let word = take(8)?;
                let mut eight = [0u8; 8];
                eight.copy_from_slice(word);
                let key = u64::from_le_bytes(eight);
                let value = take(4)?;
                table.insert(
                    key,
                    u32::from_le_bytes([value[0], value[1], value[2], value[3]]),
                );
            }
            *slot = table;
        }
        if at != bytes.len() {
            return Err(format!("{} bytes are left over after the mixture", bytes.len() - at));
        }
        Ok(Backoff {
            alphabet,
            order,
            smoothing,
            unigrams,
            total,
            ranks,
            weights,
            base,
        })
    }

    /// The mixture at one position, as a distribution over the whole alphabet.
    fn distribution(&self, buffer: &[u32], at: usize) -> Vec<f64> {
        let a = self.alphabet;
        let mut mix = vec![0.0f64; a];
        let mut carried = vec![0.0f64; a];
        for rank in 1..=self.order {
            let mut here = vec![0.0f64; a];
            if at + 1 < rank {
                continue;
            }
            if rank == 1 {
                let denom = self.total + self.smoothing * a as f64;
                for (s, slot) in here.iter_mut().enumerate() {
                    *slot = (self.unigrams[s] as f64 + self.smoothing) / denom;
                }
            } else {
                let mut packed = 0u64;
                for code in &buffer[at + 1 - rank..at] {
                    packed = packed * self.base + *code as u64;
                }
                let context = self.ranks[rank - 1].get(&packed).copied().unwrap_or(0);
                if context > 0 {
                    let denom = context as f64;
                    for (s, slot) in here.iter_mut().enumerate() {
                        let seen = self.ranks[rank]
                            .get(&(packed * self.base + s as u64))
                            .copied()
                            .unwrap_or(0);
                        // The same rule as `components`, so the mixture the weights are fitted on and the mixture a
                        // price is read from are one function and not two.
                        *slot = (seen as f64 + carried[s]) / (denom + 1.0);
                    }
                } else {
                    here.copy_from_slice(&carried);
                }
            }
            for (slot, v) in mix.iter_mut().zip(here.iter()) {
                *slot += self.weights[rank - 1] * v;
            }
            carried = here;
        }
        let mass: f64 = mix.iter().sum();
        if mass > 0.0 {
            for slot in mix.iter_mut() {
                *slot /= mass;
            }
        }
        mix
    }
}

/// The alphabet of the training text and both texts in it: a symbol the training never showed is
/// `None`, and a window that holds one is skipped rather than priced on a symbol the model cannot see.
fn encode(train: &[u8], eval: &[u8]) -> (Vec<char>, Vec<u32>, Vec<Option<u32>>) {
    let train_text: Vec<char> = String::from_utf8_lossy(train).chars().collect();
    let eval_text: Vec<char> = String::from_utf8_lossy(eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &train_text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            let next = symbols.len() as u32;
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let train_codes: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    let eval_codes: Vec<Option<u32>> = eval_text.iter().map(|c| index.get(c).copied()).collect();
    (symbols, train_codes, eval_codes)
}

/// The price of the eval's positions, every `sample`th of them, with the block as it stands: bits a
/// symbol, the positions it was read on, the picks, and the seconds.
fn price(
    net: &Net,
    codes: &[Option<u32>],
    flat: &[u32],
    teacher: &Backoff,
    sample: usize,
    window: usize,
) -> (f64, usize, usize, usize, f64) {
    let began = std::time::Instant::now();
    let mut bits = 0.0f64;
    let mut measured = 0usize;
    let mut picks = 0usize;
    let mut skipped = 0usize;
    let mut at = window;
    while at + 1 < codes.len() {
        let mut win: Vec<u32> = Vec::with_capacity(window);
        let mut whole = true;
        for code in &codes[at + 1 - window..=at] {
            match code {
                Some(code) => win.push(*code),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        // **The same window the model never saw.** `CLEAN=1` was checked in `price_without_prior` and not here, so a
        // run priced with the prior on counted every position including the ones the model was trained on, and its
        // `skipped` was zero however much of the eval the training text covered.
        let seen = CLEAN_WINDOWS
            .get()
            .is_some_and(|windows| windows.contains(&window_hash(&win)));
        if !whole || seen {
            skipped += 1;
        } else if let Some(target) = codes[at + 1] {
            let prior = teacher.distribution(flat, at + 1);
            let cache = forward(net, &win, Some(&prior));
            let p = softmax(&cache.logits);
            bits += -p[target as usize].max(1e-30).log2();
            measured += 1;
            let mut better = 0usize;
            for (symbol, chance) in p.iter().enumerate() {
                if beaten(symbol, *chance, target as usize, p[target as usize]) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
        }
        at += sample.max(1);
    }
    (bits, measured, picks, skipped, began.elapsed().as_secs_f64())
}

/// **A tie is not a win.** `top-1` counted a symbol as beaten only when it was strictly less likely, so a uniform
/// distribution scored a hundred per cent on every position. The pick is the most likely symbol and the smaller index
/// when two are equally likely, which is how `rutrix.rs` breaks the same tie, so the two files count the same thing.
fn beaten(symbol: usize, chance: f64, target: usize, at_target: f64) -> bool {
    symbol != target && (chance > at_target || (chance == at_target && symbol < target))
}

/// The mixture's own price on the same eval positions, so the block's number stands beside the baseline it is measured
/// against instead of in another entry. A position is priced only when the window and the target are symbols the learning
/// text showed, which is the block's own rule, so the two numbers count the same positions.
fn teacher_price(
    teacher: &Backoff,
    codes: &[Option<u32>],
    sample: usize,
    window: usize,
) -> (f64, usize, usize) {
    let mut plain = vec![0u32; codes.len()];
    let mut shown = vec![false; codes.len()];
    for (at, code) in codes.iter().enumerate() {
        if let Some(code) = code {
            plain[at] = *code;
            shown[at] = true;
        }
    }
    let reach = window.max(teacher.order);
    let mut bits = 0.0f64;
    let mut measured = 0usize;
    let mut picks = 0usize;
    let mut at = window;
    while at + 1 < codes.len() {
        let from = (at + 1).saturating_sub(reach);
        // **The mixture is priced on the block's own positions.** Its window is the block's window, and a position the
        // block skipped is a position the mixture is not measured on: two numbers over two position sets are not a
        // comparison, and `CLEAN=1` was only skipping them on one side.
        let seen = CLEAN_WINDOWS.get().is_some_and(|windows| {
            windows.contains(&window_hash(&plain[at + 1 - window..=at]))
        });
        if (from..=at + 1).all(|i| shown[i]) && !seen {
            let mix = teacher.distribution(&plain, at + 1);
            let target = plain[at + 1] as usize;
            bits += -mix[target].max(1e-30).log2();
            measured += 1;
            let better = mix
                .iter()
                .enumerate()
                .filter(|(symbol, chance)| beaten(*symbol, **chance, target, mix[target]))
                .count();
            if better == 0 {
                picks += 1;
            }
        }
        at += sample.max(1);
    }
    (bits, measured, picks)
}

/// The corpus: the pairs file cut into the two texts the measurements run on. `CUT` pairs in a
/// hundred go to the learning and the rest to the price, each pair's two sides on their own line, and
/// the two files' shas are printed so a number measured on them names the text it was measured on.
pub fn corpus() {
    let pairs_path = crate::model::required("PAIRS");
    let train_out = crate::model::required("TRAIN_OUT");
    let eval_out = crate::model::required("EVAL_OUT");
    // **Assumed, not measured.** The evaluation's cut. What would measure it: the price at two cuts on the same eval, which
    // says whether the number is the ground's or the cut's.
    let cut: usize = std::env::var("CUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(90)
        .min(100);
    let bytes = std::fs::read(&pairs_path).unwrap_or_else(|e| {
        eprintln!("{pairs_path}: {e}");
        std::process::exit(2);
    });
    let text = String::from_utf8_lossy(&bytes);
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        if let (Some(english), Some(portuguese)) = (fields.next(), fields.next())
            && !english.is_empty()
            && !portuguese.is_empty()
        {
            pairs.push((english, portuguese));
        }
    }
    let split = pairs.len() * cut / 100;
    let mut train = String::new();
    let mut eval = String::new();
    for (at, (english, portuguese)) in pairs.iter().enumerate() {
        let out = if at < split { &mut train } else { &mut eval };
        out.push_str(english);
        out.push('\n');
        out.push_str(portuguese);
        out.push('\n');
    }
    for (path, body) in [(&train_out, &train), (&eval_out, &eval)] {
        if let Err(error) = std::fs::write(path, body.as_bytes()) {
            eprintln!("{path}: {error}");
            std::process::exit(2);
        }
    }
    println!(
        "CORPUS|{pairs_path} sha {} {} bytes|{} pairs|{cut} in a hundred to the learning, {} pairs, {} bytes, sha {}|the rest to the price, {} pairs, {} bytes, sha {}|measured",
        sha256(&bytes),
        bytes.len(),
        pairs.len(),
        split,
        train.len(),
        sha256(train.as_bytes()),
        pairs.len() - split,
        eval.len(),
        sha256(eval.as_bytes())
    );
}

/// **The state probe.** Does the state carry the window at all? Three numbers: how far apart the states of a hundred
/// different windows are, how far the state and the logits move when one symbol of a window changes, and whether the
/// cycle sends two different windows to the same point when it is repeated.
fn state_probe(net: &Net, codes: &[Option<u32>], window: usize) {
    let mut windows: Vec<Vec<u32>> = Vec::new();
    let mut at = window;
    while at + 1 < codes.len() && windows.len() < 100 {
        match codes[at + 1 - window..=at]
            .iter()
            .copied()
            .collect::<Option<Vec<u32>>>()
        {
            Some(one) => {
                windows.push(one);
                at += 7;
            }
            None => at += 1,
        }
    }
    let states: Vec<Vec<f64>> = windows.iter().map(|win| forward(net, win, None).hn).collect();
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let mut far = 0.0f64;
    let mut near = f64::MAX;
    for i in 0..states.len() {
        for j in i + 1..states.len() {
            let dist = states[i]
                .iter()
                .zip(states[j].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            sum += dist;
            count += 1;
            far = far.max(dist);
            near = near.min(dist);
        }
    }
    println!(
        "STATE|{} windows|mean distance {:.4}|closest {near:.4}|farthest {far:.4}|how far apart the states of a hundred windows are|measured",
        states.len(),
        sum / count.max(1) as f64
    );
    if let Some(first) = windows.first() {
        let one = forward(net, first, None);
        let mut changed = first.clone();
        let last = changed.len() - 1;
        changed[last] = (changed[last] + 1) % net.alphabet as u32;
        let other = forward(net, &changed, None);
        let moved: f64 = one
            .hn
            .iter()
            .zip(other.hn.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let turned: f64 = one
            .logits
            .iter()
            .zip(other.logits.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        println!(
            "STATE|one symbol changed|the state moved {moved:.6}|the logits moved {turned:.6}|measured"
        );
        // **The symbol at each end of the window, as a fraction of the state it produces.** A distance alone does not say
        // whether the head can see the symbol: the state's own length is the scale everything after it reads at, so the
        // ratio is the share of the state that a single symbol at that place moves.
        let length = norm_of(&one.hn).max(1e-12);
        println!(
            "STATE|the last symbol of the window|the state moves {:.6} of its own length|the logits move {:.6}|measured",
            moved / length,
            turned / norm_of(&one.logits).max(1e-12)
        );
        let mut first_changed = first.clone();
        first_changed[0] = (first_changed[0] + 1) % net.alphabet as u32;
        let from_first = forward(net, &first_changed, None);
        let moved_first: f64 = one
            .hn
            .iter()
            .zip(from_first.hn.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let turned_first: f64 = one
            .logits
            .iter()
            .zip(from_first.logits.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        println!(
            "STATE|the first symbol of the window|the state moves {:.6} of its own length|the logits move {:.6}|measured",
            moved_first / length,
            turned_first / norm_of(&one.logits).max(1e-12)
        );
        let mut long = net.clone();
        long.cycles = 7;
        let a = forward(&long, first, None).hn;
        let b = forward(&long, &changed, None).hn;
        let apart: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        println!(
            "STATE|seven cycles|the two windows are {apart:.6} apart|a cycle that pulls them together erases the input|measured"
        );
    }
}

/// The price on the arm that does not start its row from the mixture: the same block, the same positions, the head
/// alone.
fn price_without_prior(
    net: &Net,
    codes: &[Option<u32>],
    sample: usize,
    window: usize,
) -> (f64, usize, usize, usize, f64) {
    let began = std::time::Instant::now();
    let mut bits = 0.0f64;
    let mut measured = 0usize;
    let mut picks = 0usize;
    let mut skipped = 0usize;
    let mut at = window;
    while at + 1 < codes.len() {
        let mut win: Vec<u32> = Vec::with_capacity(window);
        let mut whole = true;
        for code in &codes[at + 1 - window..=at] {
            match code {
                Some(code) => win.push(*code),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        if !whole || CLEAN_WINDOWS.get().is_some_and(|seen| seen.contains(&window_hash(&win))) {
            skipped += 1;
        } else if let Some(target) = codes[at + 1] {
            let cache = forward(net, &win, None);
            let p = softmax(&cache.logits);
            bits += -p[target as usize].max(1e-30).log2();
            measured += 1;
            let mut better = 0usize;
            for (symbol, chance) in p.iter().enumerate() {
                if beaten(symbol, *chance, target as usize, p[target as usize]) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
        }
        at += sample.max(1);
    }
    (bits, measured, picks, skipped, began.elapsed().as_secs_f64())
}

/// The whole run: the settings, the price before any learning, the learning, and the price after.
pub fn run() {
    let corpus_path = crate::model::required("CORPUS");
    let eval_path = crate::model::required("EVAL");
    let number = |key: &str, fallback: usize| -> usize {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(fallback)
    };
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    // **Assumed, not measured.** What would measure it: the price at 16, 32 and 64 on the same ground, which the log has
    // for 16 and 32 on one arm only.
    let d = number("D", 32);
    // **Assumed, not measured.** What would measure it: the price at two window lengths at the same weight count.
    let window = number("WINDOW", 16);
    // **Assumed, not measured.** What would measure it: the price at two widths of the feed-forward at the same steps.
    let hidden = number("HIDDEN", 64);
    // **Assumed, not measured.** What would measure it: the price at one cycle and at two, which is the only way to say
    // whether the second pass of the tensor buys anything.
    let cycles = number("CYCLES", 1);
    let split = std::env::var("SPLIT").is_ok();
    let ordinary = std::env::var("ORDINARY").is_ok();
    let squash: usize = std::env::var("SQUASH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let forward_only = std::env::var("FORWARD").is_ok();
    let mut rate: f64 = std::env::var("RATE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_RATE);
    // **Assumed, not measured.** The weight of the KL term against the block's own cross-entropy. What would measure it:
    // the price at three weights on the same ground, with the same steps.
    let lambda: f64 = std::env::var("LAMBDA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5);
    let steps = number("STEPS", 20000);
    let sample = number("SAMPLE", 200);
    let order = number("ORDER", ORDER).max(2);
    let smoothing: f64 = std::env::var("SMOOTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(SMOOTH);
    // The cap is the last position this sitting reads; a resumed run adds the positions already learned,
    // so a corpus larger than one sitting is learned in pieces that join without a seam.
    // **The step is the mean of a batch.** At one window a step the gradient was 6% signal and 94% the noise of the
    // single window it read; at sixty-four the signal is 56% of the step, and the rate did not move.
    let batch: usize = number("BATCH", 64).max(1);
    // **Assumed, not measured.** The symbol bias's own step. What would measure it: the price at two rates for the bias
    // alone, the rest of the weights held.
    let bias_rate: f64 = std::env::var("BIAS_RATE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1.0);
    let cap_setting = number("CAP", 0);
    // **The cut.** How many steps of the cycle the backward pass reads, so a step's memory and work
    // are bounded by this number and not by how many times the cycle is repeated.
    // **A cycle is eight steps.** The five modes push eight: the 2D, 4D and 5D steps push a hop and a second step each.
    // `kept` is counted in steps and the backward pass stops after it, so a cycle counted as five cut the first cycle's
    // gradient short by three steps at `CYCLES=2`, which is the cut this line exists to prevent.
    let per_cycle = if std::env::var("MODE").is_ok() { 1 } else { 8 };
    // **Assumed, not measured.** How many steps of the cycle the backward pass reads. What would measure it: the price at
    // two depths at the same steps, which the gradient test does not answer because it holds the depth fixed.
    let kept = number("KEPT", 8).max(1).max(per_cycle * cycles);
    // **The clip.** The gradient's norm is cut at this value before the step, so one position cannot
    // move the weights by more than the clip allows.
    // **The schedule and the norm.** A fixed rate on thirty thousand weights walks the model off the price it started
    // from: the run reads worse at 20,000 steps than at 10,000. `SCHEDULE=1` warms the rate up over `WARM` steps and
    // decays it to `FLOOR` of itself by the end; `NORM=1` makes the step `rate * g / |g|` instead of `rate * g` clipped,
    // so a position with a large gradient cannot move the weights by more than the rate allows.
    let schedule = std::env::var("SCHEDULE").is_ok();
    let norm_state = std::env::var("NORMSTATE").is_ok();
    let decay: f64 = std::env::var("DECAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.0);
    let normed = std::env::var("NORM").is_ok();
    // **Assumed, not measured.** The warm-up's length. What would measure it: the price at two warm-ups with `SCHEDULE` on.
    let warm: usize = number("WARM", 500).max(1);
    // **Assumed, not measured.** Where the rate decays to. What would measure it: the price at two floors with `SCHEDULE`
    // on, at the same steps.
    let floor: f64 = std::env::var("FLOOR")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.1);
    let eval_every: usize = number("EVAL_EVERY", 0);
    // **The rank of the bigram on the symbol just read.** Zero is off; `r` costs `2*alphabet*r` weights.
    let rank: usize = number("RANK", 0);
    // **A budget per group.** Every field's gradient is scaled to one length before the step, so a group whose gradient is
    // a thousandth of the head's moves as far as the head does. One clip on the whole gradient gives the largest group
    // the whole of the step and the others their share of it, which is how a new path is born dead.
    let groupnorm = std::env::var("GROUPNORM").is_ok();
    let clip: f64 = std::env::var("CLIP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    // **`CLIP=0` is no clip and not a zero step.** The comparison `norm > clip` held for every clip of zero, so
    // `shrink = 0` and the run moved nothing while printing a normal number: a trap for anyone who reads zero as "off".
    let mut clip = if clip <= 0.0 { f64::INFINITY } else { clip };
    // **The clip from the gradient's own distribution.** A fixed one is a number picked before the run; the gradients of
    // the first thousand steps say what this text and this arm produce, and the ninety-ninth percentile of their norms
    // is a clip that cuts the tail and leaves the rest alone. `CLIP_AUTO=1` takes it; the derivative does not change,
    // only the number the step is divided by.
    let clip_auto = std::env::var("CLIP_AUTO").is_ok();
    let rate_auto = std::env::var("RATE_AUTO").is_ok();
    let mut seen_norms: Vec<f64> = Vec::new();
    let spread: f64 = std::env::var("HEAD_SPREAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(HEAD_SPREAD);
    // **The walk can go round.** A capacity test needs many steps on a few positions, and the loop walks the corpus once:
    // `WRAP=1` sends the position back to the first window after the cap instead of stopping, so a run of two thousand
    // steps over sixteen positions is sixteen positions seen a hundred and twenty-five times.
    let wrap = std::env::var("WRAP").is_ok();
    // **The scale of the head.** The head's entries start at 0.025 and the row entering it is normalised, so the logits
    // start at a tenth of a nat: the softmax is nearly flat and the price sits at `log2(alphabet)` however right the
    // ranking is. `HEAD_SCALE` multiplies the initialisation, and the run prints the logits it produced.
    let prehead: bool = std::env::var("PREHEAD").is_ok_and(|value| value != "0");
    let branch: bool = std::env::var("BRANCH").map_or(true, |value| value != "0");
    let inject: f64 = std::env::var("INJECT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    // **Assumed, not measured.** What would measure it: the price at 0.5 and at 2.0, which is the block's own share of the
    // logits against the mixture's, and that share is already known to be about a twentieth.
    let head_scale: f64 = std::env::var("HEAD_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    // The ordinary arm pays for its two projections with two cells of the tensor, so the two arms
    // carry the same number of weights to the last one.
    let cells = if ordinary { window.saturating_sub(2).max(4) } else { window };
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    let (symbols, train_codes, eval_codes) = encode(&corpus, &eval);
    let alphabet = symbols.len();
    let mut net = Net {
        d,
        cells,
        hidden,
        alphabet,
        cycles: if forward_only { 0 } else { cycles },
        split,
        ordinary,
        mode: std::env::var("MODE").ok().and_then(|v| v.parse().ok()),
        e: vec![0.0f64; alphabet * d],
        pe: positional(window, d),
        w1: (0..hidden * d).map(|i| spark(seed, 1, i)).collect(),
        w2: (0..d * hidden).map(|i| spark(seed, 2, i)).collect(),
        wo: (0..d * d).map(|i| spark(seed, 3, i)).collect(),
        // **The head's rows start apart.** They were one vector for every row, so the price before any training was
        // `log2(alphabet)` exactly - and the block below the head had a gradient of exactly zero, because the derivative of
        // a softmax over the alphabet sums to zero and every row was the same vector. `HEAD_SPREAD` is what the exact rule
        // costs: each row carries its own offset at that scale, `INIT` is `log2(alphabet)` to a thousandth, and the
        // derivative through the head is real from the first step.
        bias: vec![0.0; alphabet],
        head: (0..alphabet * d)
            .map(|i| head_scale * (spark(seed, 4, i % d) + spread * spark(seed, 7, i)))
            .collect(),
        gain: (0..d).map(|i| 1.0 + spark(seed, 5, i)).collect(),
        wcell: {
            let mut w = vec![0.0f64; cells];
            for (from, to) in ranges(cells) {
                let one = 1.0 / (to - from).max(1) as f64;
                for slot in w.iter_mut().take(to).skip(from) {
                    *slot = one;
                }
            }
            w
        },
        t: (0..cells * d * d).map(|i| spark(seed, 6, i)).collect(),
        wq: if ordinary { vec![0.0f64; d * d] } else { Vec::new() },
        wk: if ordinary { vec![0.0f64; d * d] } else { Vec::new() },
        inject,
        prehead,
        branch,
        norm_state,
        squash,
        rank,
        u: (0..alphabet * rank).map(|i| spark(seed, 8, i)).collect(),
        v: (0..alphabet * rank).map(|i| spark(seed, 9, i)).collect(),
        sqrtk: std::env::var("SQRTK").is_ok(),
    };
    // **How much of the row the symbol is.** The code's numbers reach a few hundredths and the positional encoding's
    // reach a few units, so at one the symbol was a twentieth of the row and the model read the place and not the
    // letter. The factor multiplies the code and leaves the encoding alone, so the direction each part carries is the
    // direction it carried before: re-measuring the row instead erases the encoding's, and the states of a hundred
    // windows come out the same.
    let emb: f64 = std::env::var("EMB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4.0);
    for (code, symbol) in symbols.iter().enumerate() {
        let (value, coefficient, _, dual, ones, _) = crate::representation::symbol_point(*symbol as u32);
        for i in 0..d {
            let scale = match i % 3 {
                0 => 1.0,
                1 => 0.5,
                _ => 0.25,
            };
            net.e[code * d + i] = emb
                * scale
                * (value as f64 + coefficient as f64 * 0.5 + dual as f64 * 0.125 + ones as f64 * 0.0625)
                / 512.0;
        }
    }
    // **A checkpoint, so a corpus larger than one sitting can be learned in pieces.** The state is the
    // weights, the positions already learned and the rate they were learned at; a step reads it back
    // and carries on from the position it names instead of starting again.
    let mut already = 0usize;
    let mut saved_teacher: Option<Backoff> = None;
    if let Ok(path) = std::env::var("LOAD") {
        let (saved, positions, saved_rate, extra) = match crate::model::load_state_extra(&path) {
            Ok(state) => state,
            Err(reason) => {
                eprintln!("STATE|the saved state is refused|{reason}");
                std::process::exit(2);
            }
        };
        if let Err(reason) = net.unflat(&saved) {
            eprintln!("STATE|the saved state is refused|{path}: {reason}");
            std::process::exit(2);
        }
        already = positions;
        // A state written before the mixture moved out of it still carries one; a state written now does not, and the
        // mixture is read from `TEACHER_IN`.
        if !extra.is_empty() {
            match Backoff::from_bytes(&extra) {
                Ok(mixture) => saved_teacher = Some(mixture),
                Err(reason) => {
                    eprintln!("STATE|the saved state is refused|{path}: {reason}");
                    std::process::exit(2);
                }
            }
        }
        println!(
            "RESUME|{positions} positions carried in from the saved state|learned at rate {saved_rate}|weights sha {}|mixture {}|measured",
            net.fingerprint(),
            if extra.is_empty() { "absent".to_string() } else { format!("{} bytes", extra.len()) }
        );
    }
    // **The mixture, whether or not there is a state beside it.** `TEACHER_IN` was read inside the `LOAD` branch, so a run
    // that named a mixture and no state was trained against the one it built for itself and said nothing about it.
    if let Ok(teacher_path) = std::env::var("TEACHER_IN") {
        let bytes = match std::fs::read(&teacher_path) {
            Ok(bytes) => bytes,
            Err(reason) => {
                eprintln!("STATE|the teacher is refused|{teacher_path}: {reason}");
                std::process::exit(2);
            }
        };
        match Backoff::from_bytes(&bytes) {
            Ok(mixture) => {
                println!(
                    "TEACHER|{teacher_path}|{} bytes|the mixture this run is taught by|measured",
                    bytes.len()
                );
                saved_teacher = Some(mixture);
            }
            Err(reason) => {
                eprintln!("STATE|the teacher is refused|{teacher_path}: {reason}");
                std::process::exit(2);
            }
        }
    }
    // **The cap counts the positions the run will read.** A step reads `batch` positions now, so the walk's reach is
    // `steps * batch` and not `steps`: with a batch of sixty-four the old count stopped the walk after a sixty-fourth of
    // the steps it said it would take, and the line printed the steps it asked for.
    // **The ground, cleaned at the window the model reads.** Built once from the learning text, so a price can say how
    // many of its positions are windows the model never saw.
    if std::env::var("CLEAN").is_ok() {
        let mut seen = std::collections::HashSet::new();
        if train_codes.len() >= window {
            for start in 0..=train_codes.len() - window {
                let win: Vec<u32> = train_codes[start..start + window].to_vec();
                seen.insert(window_hash(&win));
            }
        }
        let _ = CLEAN_WINDOWS.set(seen);
    }
    let cap = if cap_setting == 0 {
        already + steps * batch + window
    } else {
        cap_setting
    };
    let weights = net.weights();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|width {d}|cells {cells}|hidden {hidden}|window {window}|cycles {}|one tensor|attention {}|backoff order {order} smoothing {smoothing}|rate {rate}|lambda {lambda}|steps {steps}|sample {sample}|cap {cap}|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len(),
        net.cycles,
        if ordinary { "ordinary" } else { "inter-dimensional" }
    );
    println!(
        "CYCLE|nonlinearity {}|kept {kept}|clip {clip}|the arm this run is",
        match squash {
            1 => "tanh on the state between cycles",
            2 => "tanh on every step's output",
            _ => "none, the cycle is linear",
        }
    );
    let limit = cap.min(train_codes.len().saturating_sub(1));
    // **The mixture is built from the whole training text**, because it is the ground the block is measured against and
    // not a property of the slice this sitting happens to read.
    let teacher = Backoff::new(&train_codes, alphabet, order, smoothing, 40000);
    // **How many contexts each rank actually holds.** A rank whose contexts explode is a table and not a model, and the
    // number is the one that says whether the next rank is memory or information.
    let counted: Vec<String> = (2..=order)
        .map(|rank| format!("{rank} {}", teacher.contexts(rank)))
        .collect();
    println!(
        "RANKS|{} symbols of context|distinct contexts by rank {}|measured",
        order,
        counted.join("|")
    );
    // The price text as the mixture reads it: a symbol the training never showed is one index the mixture treats as a
    // word it does not know, and the window around it is skipped by the price.
    let eval_flat: Vec<u32> = eval_codes.iter().map(|code| code.unwrap_or(0)).collect();
    let prior_on = !std::env::var("PRIOR").is_ok_and(|v| v == "0");
    // **One stride for every eval line.** `INIT`, the curve, `TEACHER`, `REFERENCE` and the final price read the same
    // positions at the same stride, so a curve is the same measurement as the number it is compared with: a curve priced
    // on the first five hundred positions and a final number on sixty-eight spread over the file are two measurements,
    // and their difference is not the training.
    let eval_positions = number("EVAL_POSITIONS", 5000).max(2);
    let stride = (eval_codes.len() / eval_positions).max(1);
    if let Some(window_at) = (0..eval_codes.len()).find(|at| {
        *at >= window && *at + 1 < eval_codes.len() && eval_codes[*at + 1 - window..=*at].iter().all(|c| c.is_some())
    }) {
        let mut first: Vec<u32> = Vec::with_capacity(window);
        for code in &eval_codes[window_at + 1 - window..=window_at] {
            first.push(code.unwrap_or(0));
        }
        let cache = forward(&net, &first, None);
        let top = cache.logits.iter().cloned().fold(f64::MIN, f64::max);
        let bottom = cache.logits.iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "LOGITS|head scale {head_scale}|max {top:.4}|min {bottom:.4}|range {:.4}|the logits the initialisation produced at one position|measured",
            top - bottom
        );
    }
    if std::env::var("STATE_PROBE").is_ok() {
        state_probe(&net, &eval_codes, window);
        std::process::exit(0);
    }
    let (init_bits, init_positions, _, _, init_seconds) = if prior_on {
        price(&net, &eval_codes, &eval_flat, &teacher, stride, window)
    } else {
        price_without_prior(&net, &eval_codes, stride, window)
    };
    println!(
        "INIT|bits per symbol {:.4}|log2({alphabet}) {:.4}|positions {init_positions}|seconds {init_seconds:.3}|weights sha {}|the price before any training|measured",
        init_bits / init_positions.max(1) as f64,
        (alphabet as f64).log2(),
        net.fingerprint()
    );
    let began = std::time::Instant::now();
    let mut teacher = teacher;
    if let Some(mixture) = saved_teacher {
        if mixture.alphabet != alphabet || mixture.order != order {
            eprintln!(
                "STATE|the saved state is refused|the mixture is {} symbols and {order_was} ranks against this run's {alphabet} and {order}",
                mixture.alphabet,
                order_was = mixture.order
            );
            std::process::exit(2);
        }
        println!(
            "RESUME|the mixture carried in from the saved state|{} symbols|{order} ranks|weights {}|measured",
            mixture.alphabet,
            mixture
                .weights
                .iter()
                .map(|weight| format!("{weight:.4}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        teacher = mixture;
    }
    let mut done = 0usize;
    let mut last_lambda = 0.0f64;
    // The positions whose gradient is largest, kept so a spike can be named instead of described: a spike that lands on
    // the same step under three seeds is a property of the text and not of the weights.
    let mut worst: Vec<(f64, usize, f64)> = Vec::new();
    for step in 0..steps {
        let span = limit.saturating_sub(window).max(1);
        let first = already + step * batch;
        let at = if wrap {
            window - 1 + first % span
        } else {
            window - 1 + first
        };
        if at + 1 >= limit {
            break;
        }
        let mut here_loss = 0.0f64;
        let mut g = Grads::zeros(&net);
        let mut taken = 0usize;
        for b in 0..batch {
            let at_b = if wrap {
                window - 1 + (first + b) % span
            } else {
                window - 1 + first + b
            };
            if at_b + 1 >= limit {
                break;
            }
            let codes = &train_codes[at_b + 1 - window..=at_b];
            let target = train_codes[at_b + 1] as usize;
            // **The teacher's weight falls over the corpus and not over the sitting**, so a corpus learned
            // in pieces sees the same schedule as one learned in a single pass.
            let lambda_t = lambda * (1.0 - at_b as f64 / train_codes.len().max(1) as f64);
            // The mixture's distribution for the symbol at `at_b + 1` is the one with the context ending at `at_b`, so
            // the index is the target's and not the last symbol read: at `at_b` it taught the symbol it had seen.
            let mix = teacher.distribution(&train_codes[..=at_b + 1], at_b + 1);
            // **The prior, only on the arm that has one.** `PRIOR=0` was checked at the init, at every `AT` line and at
            // both final prices, and not here: the training pass put `log(q)` on the logits anyway and the run was then
            // priced on the block alone, so every `PRIOR=0` arm was trained on one function and measured on another.
            let prior = if prior_on { Some(mix.as_slice()) } else { None };
            let (one_loss, one) = loss_and_grads(&net, codes, target, &mix, lambda_t, kept, prior);
            here_loss += one_loss;
            g.add_scaled(&one, 1.0);
            last_lambda = lambda_t;
            taken += 1;
        }
        if taken == 0 {
            break;
        }
        here_loss /= taken as f64;
        let by = 1.0 / taken as f64;
        for field in g.fields_mut() {
            for value in field.iter_mut() {
                *value *= by;
            }
        }
        // **The gradient reaches every weight.** Once, on the first step, each field's gradient is
        // printed by its length, so a weight that is never moved is a number in the open and not a
        // thing to be assumed.
        if done == 1 {
            let lengths = [
                ("e", &g.e),
                ("wcell", &g.wcell),
                ("w1", &g.w1),
                ("w2", &g.w2),
                ("wo", &g.wo),
                ("head", &g.head),
                ("bias", &g.bias),
                ("gain", &g.gain),
                ("t", &g.t),
                ("wq", &g.wq),
                ("wk", &g.wk),
                ("bigram u", &g.u),
                ("bigram v", &g.v),
            ];
            let named: Vec<String> = lengths
                .iter()
                .map(|(name, field)| {
                    let norm = field.iter().map(|d| d * d).sum::<f64>().sqrt();
                    format!("{name} {norm:.6}")
                })
                .collect();
            println!("GRAD|step {done}|{}|measured", named.join("|"));
        }
        // The clip: the norm of the whole gradient, cut at `clip` before anything moves.
        let mut norm = 0.0f64;
        for field in g.fields() {
            norm += field.iter().map(|d| d * d).sum::<f64>();
        }
        let norm = norm.sqrt();
        worst.push((norm, at, here_loss));
        if worst.len() > 5 {
            worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            worst.truncate(5);
        }
        if (clip_auto || rate_auto) && seen_norms.len() < 1000 {
            seen_norms.push(norm);
            if seen_norms.len() == 1000 {
                let mut sorted = seen_norms.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let median = sorted[sorted.len() / 2];
                // **The percentile is not usable and the median is.** The norm of the whole gradient has a tail that
                // reaches 1e31 in the first thousand steps, so its ninety-ninth percentile is 2e11 and cuts nothing; the
                // median is 56. `CLIP_AUTO=median` takes three times the median, `CLIP_AUTO=1` the percentile, and both
                // print the three numbers they were chosen from.
                let by_median = std::env::var("CLIP_AUTO").is_ok_and(|value| value == "median");
                // **The rate from the gradient's own size.** With the clip at one, the step is `rate / |g|` of the
                // gradient, so the rate is the number that carries the whole scale and the clip is only a safety. Taking
                // the rate as one over the median norm makes that explicit and leaves the step where it was.
                if rate_auto {
                    rate = 1.0 / median.max(1e-9);
                    println!(
                        "RATE|one over the median norm of the first thousand steps|{rate:.6}|the median {median:.6}|the clip one|measured"
                    );
                }
                let at = ((sorted.len() as f64 - 1.0) * 0.99).round() as usize;
                clip = if by_median {
                    (3.0 * median).max(1e-9)
                } else {
                    sorted[at].max(1e-9)
                };
                println!(
                    "CLIP|{} of the first thousand steps|{clip:.6}|the median {median:.6}|the ninety-ninth percentile {:.6}|the largest {:.6}|measured",
                    if by_median { "three times the median" } else { "the ninety-ninth percentile" },
                    sorted[at],
                    sorted[sorted.len() - 1]
                );
            }
        }
        let shrink = if normed {
            if norm > 0.0 { 1.0 / norm } else { 0.0 }
        } else if norm > clip {
            clip / norm
        } else {
            1.0
        };
        let walked = if schedule {
            let up = ((step + 1) as f64 / warm as f64).min(1.0);
            let down = 1.0 - (1.0 - floor) * (step as f64 / steps.max(1) as f64);
            up * down
        } else {
            1.0
        };
        let step_size = rate * shrink * walked;
        let mut per_group: Vec<f64> = if groupnorm {
            g.fields()
            .iter()
            .map(|field| {
                let length = field.iter().map(|d| d * d).sum::<f64>().sqrt();
                if length > 0.0 { 1.0 / length } else { 0.0 }
            })
            .collect()
        } else {
            Vec::new()
        };
        // **The head is not in the budget while the prior is on.** The head's logits carry the mixture's price, which is
        // already calibrated; normalising the head's step to a whole rate moves that price off its own scale, and the
        // measurement says so: 2.6338 without the budget, 2.9570 with it. The correction's groups keep their budget.
        if groupnorm && prior_on && !per_group.is_empty() {
            per_group[4] = 1.0;
        }
        for (group, (w, grad)) in net
            .fields_mut()
            .into_iter()
            .zip(g.fields())
            .enumerate()
        {
            let share = if groupnorm { per_group[group] } else { 1.0 };
            for (weight, d) in w.iter_mut().zip(grad.iter()) {
                *weight -= step_size * share * d;
                // Weight decay: the weight is pulled toward zero at `DECAY` of the rate every step, so a weight that
                // does not pay for itself in the price shrinks instead of being carried.
                *weight *= 1.0 - rate * decay;
            }
        }
        // **The bias, kept from running.** Its gradient is bounded but nothing pulls it back, so over a long sitting it
        // drifts: the price at 500,000 positions was worse than at 250,000. Three ways to hold it: a decay of its own,
        // a cap on its size, and a step that fades as the corpus is read.
        let bias_decay: f64 = std::env::var("BIAS_DECAY")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0.0);
        let bias_cap: f64 = std::env::var("BIAS_CAP")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0.0);
        let bias_fade = std::env::var("BIAS_FADE").is_ok();
        if bias_decay != 0.0 || bias_cap != 0.0 || bias_fade {
            let mut at_cap = 0usize;
            let fade = if bias_fade {
                1.0 / (1.0 + (already + done * batch) as f64 / 100_000.0)
            } else {
                1.0
            };
            for (weight, d) in net.bias.iter_mut().zip(g.bias.iter()) {
                if bias_fade {
                    *weight -= step_size * fade * d;
                }
                if bias_decay != 0.0 {
                    *weight *= 1.0 - rate * bias_decay;
                }
                if bias_cap != 0.0 {
                    if *weight > bias_cap {
                        *weight = bias_cap;
                        at_cap += 1;
                    } else if *weight < -bias_cap {
                        *weight = -bias_cap;
                        at_cap += 1;
                    }
                }
            }
            if bias_cap != 0.0 && done.is_multiple_of(1560) {
                println!(
                    "BIAS|step {done}|{at_cap} of {} coefficients at the cap of {bias_cap}|measured",
                    net.bias.len()
                );
            }
        }
        // **The bias at its own rate.** Its gradient shrinks as the distribution it carries approaches the counts, so at
        // the rate the other weights use it is still moving when they have settled. `BIAS_RATE` multiplies its step alone.
        if bias_rate != 1.0 {
            for (weight, d) in net.bias.iter_mut().zip(g.bias.iter()) {
                *weight -= (bias_rate - 1.0) * step_size * d;
            }
        }
        done += 1;
        // The curve, not a point: the price at this step on a fixed slice of the eval, so a run says where the walk
        // turned instead of leaving it to be found by re-running with a different `STEPS`.
        if eval_every > 0 && done.is_multiple_of(eval_every) {
            // The curve is the same arm as the number it is compared with: `PRIOR=0` reads the head alone here too.
            let (curve_bits, curve_positions, _, _, _) = if prior_on {
                price(&net, &eval_codes, &eval_flat, &teacher, stride, window)
            } else {
                price_without_prior(&net, &eval_codes, stride, window)
            };
            println!(
                "AT|step {done}|bits per symbol {:.4}|positions {curve_positions}|measured",
                curve_bits / curve_positions.max(1) as f64
            );
        }
    }
    let trained = began.elapsed().as_secs_f64();
    if let Ok(path) = std::env::var("SAVE") {
        match crate::model::save_state(&path, &net.flat(), already + done * batch, rate) {
            Ok(bytes) => println!(
                "SAVE|{} positions and {weights} weights written|{bytes} bytes on disk|sha256 {}|measured",
                already + done * batch,
                net.fingerprint()
            ),
            Err(reason) => {
                eprintln!("STATE|the saved state is refused|{reason}");
                std::process::exit(2);
            }
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (norm, at, loss) in worst.iter() {
        let from = (at + 1).saturating_sub(8);
        let text: String = train_codes[from..=at + 1]
            .iter()
            .map(|code| {
                let c = symbols[*code as usize];
                if c == '\n' { '|' } else { c }
            })
            .collect();
        println!(
            "SPIKE|gradient {norm:.4}|at {at}|loss {loss:.4}|the text `{text}`|measured"
        );
    }
    // **The mixture is a teacher and not a weight.** It is written to its own file when a run asks for it, so a corpus
    // learned in pieces can carry the same mixture from sitting to sitting without the mixture becoming part of the model
    // that is delivered: `V` is the weights, and the teacher's bytes are not counted in it.
    if let Ok(path) = std::env::var("TEACHER_OUT") {
        let mixture = teacher.to_bytes();
        match std::fs::write(&path, &mixture) {
            Ok(()) => println!(
                "TEACHER_OUT|{} bytes of mixture written|{path}|not counted in the model's variables|measured",
                mixture.len()
            ),
            Err(reason) => {
                eprintln!("STATE|the teacher is refused|{path}: {reason}");
                std::process::exit(2);
            }
        }
    }
    let (bits, measured, picks, skipped, seconds) = if prior_on {
        price(&net, &eval_codes, &eval_flat, &teacher, stride, window)
    } else {
        price_without_prior(&net, &eval_codes, stride, window)
    };
    let per = bits / measured.max(1) as f64;
    // **The same price on the text it learned.** One number on the eval cannot tell learning from memorising: a block that
    // reads 4.5 a symbol on a corpus of repeated pairs may be reading 0.4 on its own positions and 4.5 on new ones, and
    // the two are different objects. The training side is priced over the positions the run actually read, at the same
    // stride, so the pair is read on the same rule.
    let learned: Vec<Option<u32>> = train_codes[..limit].iter().map(|code| Some(*code)).collect();
    let learned_flat: Vec<u32> = learned.iter().map(|code| code.unwrap_or(0)).collect();
    let (train_bits, train_measured, _, _, _) = if prior_on {
        price(&net, &learned, &learned_flat, &teacher, sample, window)
    } else {
        price_without_prior(&net, &learned, sample, window)
    };
    let uniform = (alphabet as f64).log2();
    let knowledge = (uniform - per) * measured as f64;
    let tensor_mean = if net.t.is_empty() {
        0.0
    } else {
        net.t.iter().map(|w| w.abs()).sum::<f64>() / net.t.len() as f64
    };
    println!(
        "BLOCK|bits per symbol {per:.4}|top-1 {picks} of {measured}|positions {measured} skipped {skipped}|seconds {seconds:.3}|weights {weights}|tensor {} cells {cells} mean |w| {tensor_mean:.6}|last lambda {last_lambda:.4}|train bits per symbol {:.4} on {} positions|measured",
        net.t.len(),
        train_bits / train_measured.max(1) as f64,
        train_measured
    );
    // The state's move across each cycle, averaged over the first 64 whole eval windows: a repetition that settles, one
    // that drifts and one that explodes read differently here and the same on the price.
    let mut moved = vec![0.0f64; net.cycles];
    let mut windows = 0usize;
    let mut at = window;
    while at + 1 < eval_codes.len() && windows < 64 {
        let mut win: Vec<u32> = Vec::with_capacity(window);
        let mut whole = true;
        for code in &eval_codes[at + 1 - window..=at] {
            match code {
                Some(code) => win.push(*code),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        if whole {
            let cache = forward(&net, &win, None);
            for (slot, distance) in moved.iter_mut().zip(cache.drift.iter()) {
                *slot += distance;
            }
            windows += 1;
        }
        at += sample.max(1);
    }
    let drift: Vec<String> = moved
        .iter()
        .map(|total| format!("{:.4}", total / windows.max(1) as f64))
        .collect();
    println!(
        "DRIFT|cycles {}|mean distance a cycle {}|{windows} windows|how far the state moves across each cycle|measured",
        net.cycles,
        if drift.is_empty() { "none".to_string() } else { drift.join(",") }
    );
    println!(
        "TRAIN|{done} positions|{trained:.3} s|{} positions a second|rate {rate}|measured",
        (done as f64 / trained.max(1e-9)) as u64
    );
    // The baseline in the same line of sight: the teacher mixture's own price on the same positions, and the same mixture
    // fitted on the whole learning text. A block's number without these says nothing about whether the block was worth
    // building; the teacher alone is the weaker of the two, because it is fitted on the first `cap` symbols and the block
    // trains on those same symbols.
    let (teacher_bits, teacher_positions, teacher_picks) =
        teacher_price(&teacher, &eval_codes, stride, window);
    println!(
        "TEACHER|bits per symbol {:.4}|top-1 {teacher_picks} of {teacher_positions}|positions {teacher_positions}|the mixture the block is trained against, fitted on the whole learning text|measured",
        teacher_bits / teacher_positions.max(1) as f64
    );
    let reference = Backoff::new(
        &train_codes[..train_codes.len().saturating_sub(1)],
        alphabet,
        order,
        smoothing,
        4000,
    );
    let (reference_bits, reference_positions, reference_picks) =
        teacher_price(&reference, &eval_codes, stride, window);
    println!(
        "REFERENCE|bits per symbol {:.4}|top-1 {reference_picks} of {reference_positions}|positions {reference_positions}|the same mixture fitted on the whole learning text, the number the block has to beat|measured",
        reference_bits / reference_positions.max(1) as f64
    );
    println!(
        "COUNTER|alphabet {alphabet}|free variables {}|named constants {}|assumed {}|env knobs {}|steps {done}|positions {measured}|bits per symbol {per:.4}|log2({alphabet}) {uniform:.4}|knowledge {knowledge:.0}|knowledge per 1000 variables {:.4}",
        net.nonzero(),
        CLAIMS.len(),
        ASSUMED.len(),
        KNOBS.len(),
        knowledge / (net.nonzero().max(1) as f64 / 1000.0)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network small enough to differentiate by hand and varied enough that the loss moves with
    /// every weight: a head whose rows differ, and a first layer whose rows differ, because a head
    /// with equal rows makes the price uniform whatever the rest does, and then the derivative is zero
    /// everywhere and a test that compares it to itself passes on any code.
    fn tiny(ordinary: bool) -> Net {
        let d = 4;
        let cells = 4;
        let hidden = 3;
        let alphabet = 3;
        let window = 4;
        Net {
            d,
            cells,
            hidden,
            alphabet,
            cycles: 1,
            split: false,
            ordinary,
            mode: None,
            e: (0..alphabet * d)
                .map(|i| 0.31 * ((i % 5) as f64 - 2.0) + 0.07 * (i as f64))
                .collect(),
            pe: positional(window, d),
            w1: (0..hidden * d)
                .map(|i| 0.23 * ((i % 3) as f64 - 1.0) + 0.05 * (i as f64))
                .collect(),
            w2: (0..d * hidden)
                .map(|i| 0.17 * ((i % 2) as f64 * 2.0 - 1.0) + 0.03 * (i as f64))
                .collect(),
            wo: (0..d * d)
                .map(|i| 0.11 * ((i % 5) as f64 - 2.0) + 0.02 * (i as f64))
                .collect(),
            bias: vec![0.0; alphabet],
            head: (0..alphabet * d)
                .map(|i| 0.19 * ((i % 7) as f64 - 3.0) + 0.13 * (i as f64))
                .collect(),
            gain: (0..d).map(|i| 0.9 + 0.1 * i as f64).collect(),
            wcell: vec![1.0; cells],
            t: (0..cells * d * d)
                .map(|i| 0.07 * ((i % 11) as f64 - 5.0) + 0.01 * (i as f64))
                .collect(),
            wq: if ordinary {
                (0..d * d).map(|i| 0.09 * ((i % 5) as f64 - 2.0)).collect()
            } else {
                Vec::new()
            },
            wk: if ordinary {
                (0..d * d).map(|i| 0.13 * ((i % 3) as f64 - 1.0)).collect()
            } else {
                Vec::new()
            },
            inject: 1.0,
            prehead: false,
            branch: false,
            norm_state: false,
            squash: 0,
            rank: 0,
            u: Vec::new(),
            v: Vec::new(),
            sqrtk: false,
        }
    }

    /// **A field the accumulation forgets.** `add_scaled` sums one window's gradient into the batch's, and the list of
    /// fields it walks is written by hand: the bigram's `u` and `v` were missing from it, so their gradient was built at
    /// every window and dropped before the step, and the two tables were a fixed random projection wearing the name of a
    /// learned relation. This test fills every field with a known number, accumulates it, and asks each field whether it
    /// arrived. The destructuring names every field without `..`, so a field added to `Grads` stops this compiling until
    /// it is named here, and a field named here and forgotten in `add_scaled` fails the assert.
    #[test]
    fn every_gradient_field_is_accumulated() {
        let mut net = tiny(true);
        net.rank = 2;
        net.u = vec![0.0; net.alphabet * net.rank];
        net.v = vec![0.0; net.alphabet * net.rank];
        let mut one = Grads::zeros(&net);
        {
            let Grads { e, w1, w2, wo, head, bias, gain, wcell, t, wq, wk, u, v } = &mut one;
            for field in [e, w1, w2, wo, head, bias, gain, wcell, t, wq, wk, u, v] {
                for value in field.iter_mut() {
                    *value = 1.0;
                }
            }
        }
        let mut sum = Grads::zeros(&net);
        sum.add_scaled(&one, 2.0);
        let Grads { e, w1, w2, wo, head, bias, gain, wcell, t, wq, wk, u, v } = &sum;
        for (name, field) in [
            ("e", e),
            ("w1", w1),
            ("w2", w2),
            ("wo", wo),
            ("head", head),
            ("bias", bias),
            ("gain", gain),
            ("wcell", wcell),
            ("t", t),
            ("wq", wq),
            ("wk", wk),
            ("u", u),
            ("v", v),
        ] {
            assert!(
                !field.is_empty(),
                "{name} has no length in this model, so the test proves nothing about it"
            );
            assert!(
                field.iter().all(|value| *value == 2.0),
                "{name} was not added by add_scaled"
            );
        }
    }

    /// The weights written down and read back: the flat vector is the model's own length, the order is the same one, a
    /// round trip lands on the same fingerprint, and a vector of the wrong length is refused without touching a weight.
    #[test]
    fn the_weights_come_back_from_the_flat_vector() {
        let net = tiny(false);
        let mut back = tiny(false);
        let flat = net.flat();
        assert_eq!(flat.len(), net.weights());
        assert!(back.unflat(&flat).is_ok());
        assert_eq!(back.fingerprint(), net.fingerprint());
        let before = back.fingerprint();
        let short = &flat[..flat.len() - 1];
        assert!(
            back.unflat(short).is_err(),
            "a vector of the wrong length has to be refused"
        );
        assert_eq!(
            back.fingerprint(),
            before,
            "a refused vector must leave the weights as they were"
        );
    }

    /// The mixture written down and read back: the bytes are the same bytes twice (the ranks are sorted, so a hash map's
    /// own order is not in the file), the counts and the weights come back equal, and a run that resumes against it learns
    /// against the mixture the writing run learned against.
    #[test]
    fn the_mixture_comes_back_from_its_bytes() {
        let train: Vec<u32> = (0..400).map(|i| ((i * 7) % 5) as u32).collect();
        let mixture = Backoff::new(&train, 5, 4, 0.5, 64);
        let bytes = mixture.to_bytes();
        assert_eq!(bytes, mixture.to_bytes(), "the same mixture has to write the same bytes");
        let back = Backoff::from_bytes(&bytes).expect("its own bytes are a mixture");
        assert_eq!(back.alphabet, mixture.alphabet);
        assert_eq!(back.order, mixture.order);
        assert_eq!(back.unigrams, mixture.unigrams);
        assert_eq!(back.weights, mixture.weights);
        for rank in 1..=mixture.order {
            assert_eq!(
                back.ranks[rank], mixture.ranks[rank],
                "rank {rank} came back with different counts"
            );
            assert!(
                !mixture.ranks[rank].is_empty(),
                "rank {rank} is empty, so the round trip is not testing a count"
            );
        }
        assert_eq!(back.to_bytes(), bytes);
        assert!(
            Backoff::from_bytes(&bytes[..bytes.len() - 4]).is_err(),
            "a truncated mixture has to be refused"
        );
    }

    fn loss_of(net: &Net) -> f64 {
        let codes = [0u32, 1, 2, 0];
        let teacher = [0.5, 0.3, 0.2];
        let (loss, _) = loss_and_grads(net, &codes, 1, &teacher, 0.3, usize::MAX, None);
        loss
    }

    /// The numeric gradient of one field against the analytic one, with the length of both printed and
    /// a zero length treated as a failure: a comparison of zero with zero is not a test.
    fn probe<F>(net: &Net, name: &str, analytic: &[f64], mut touch: F) -> f64
    where
        F: FnMut(&mut Net, usize, f64),
    {
        let h = 1e-6;
        let mut worst = 0.0f64;
        let mut numeric_norm = 0.0f64;
        let mut analytic_norm = 0.0f64;
        for (i, slot) in analytic.iter().enumerate() {
            let mut up = net.clone();
            touch(&mut up, i, h);
            let mut down = net.clone();
            touch(&mut down, i, -h);
            let numeric = (loss_of(&up) - loss_of(&down)) / (2.0 * h);
            numeric_norm += numeric * numeric;
            analytic_norm += slot * slot;
            let gap = (numeric - slot).abs() / (1.0 + numeric.abs());
            if gap > worst {
                worst = gap;
            }
        }
        let numeric_norm = numeric_norm.sqrt();
        let analytic_norm = analytic_norm.sqrt();
        println!(
            "PROBE|{name}|numeric norm {numeric_norm:.6}|analytic norm {analytic_norm:.6}|worst gap {worst:.3e}"
        );
        assert!(
            numeric_norm > 1e-3,
            "{name}: the numeric gradient is {numeric_norm}, and a gradient of zero is a loss that does not move"
        );
        assert!(
            analytic_norm > 1e-3,
            "{name}: the analytic gradient is {analytic_norm}, and a gradient of zero is a loss that does not move"
        );
        worst
    }

    fn check_arm(ordinary: bool) {
        check_net(&tiny(ordinary), ordinary);
    }

    /// The same probe on a net the caller built, so an arm with a cycle count or a normalisation the default does not
    /// carry is differentiated as it stands.
    fn check_net(net: &Net, ordinary: bool) {
        let codes = [0u32, 1, 2, 0];
        let teacher = [0.5, 0.3, 0.2];
        let (_, g) = loss_and_grads(net, &codes, 1, &teacher, 0.3, usize::MAX, None);
        let mut worst: f64 = 0.0;
        worst = worst.max(probe(net, "e", &g.e, |n, i, d| n.e[i] += d));
        worst = worst.max(probe(net, "w1", &g.w1, |n, i, d| n.w1[i] += d));
        worst = worst.max(probe(net, "w2", &g.w2, |n, i, d| n.w2[i] += d));
        worst = worst.max(probe(net, "wo", &g.wo, |n, i, d| n.wo[i] += d));
        worst = worst.max(probe(net, "head", &g.head, |n, i, d| n.head[i] += d));
        worst = worst.max(probe(net, "bias", &g.bias, |n, i, d| n.bias[i] += d));
        worst = worst.max(probe(net, "gain", &g.gain, |n, i, d| n.gain[i] += d));
        worst = worst.max(probe(net, "tensor", &g.t, |n, i, d| n.t[i] += d));
        if !net.sqrtk {
            worst = worst.max(probe(net, "cell weight", &g.wcell, |n, i, d| n.wcell[i] += d));
        }
        if net.rank > 0 {
            worst = worst.max(probe(net, "bigram u", &g.u, |n, i, d| n.u[i] += d));
            worst = worst.max(probe(net, "bigram v", &g.v, |n, i, d| n.v[i] += d));
        }
        if ordinary {
            worst = worst.max(probe(net, "wq", &g.wq, |n, i, d| n.wq[i] += d));
            worst = worst.max(probe(net, "wk", &g.wk, |n, i, d| n.wk[i] += d));
        }
        assert!(worst < 1e-5, "the worst relative gap is {worst:.3e}");
    }

    /// The derivative of the loss against every weight, on the arm the tensor carries the attention
    /// of, and on the arm with the ordinary projections.
    #[test]
    fn the_gradient_is_the_derivative_of_the_loss() {
        check_arm(false);
        check_arm(true);
    }

    /// **The squashing is a function, so its derivative is too.** `SQUASH=1` puts `tanh` on the state at the end of a
    /// cycle and `SQUASH=2` on each step's output; a backward pass that treats either as the identity is the derivative
    /// of a linear model the forward pass did not run, and the numeric probe says so on every weight below it.
    #[test]
    fn the_gradient_holds_through_the_squash() {
        for squash in [1usize, 2] {
            let mut net = tiny(false);
            net.squash = squash;
            net.cycles = 2;
            // The state is kept small enough that `tanh` is not on its flat top: at saturation `1 - y^2` is a thousandth
            // of the gradient and a probe of either derivative would compare two numbers that are both noise.
            net.inject = 0.1;
            check_net(&net, false);
        }
    }

    /// **The arm that does not read a cell's weight does not train it.** `SQRTK=1` divides a step by the square root of
    /// its tap count and never reads `wcell`; a backward pass that writes into `wcell` anyway walks a weight that the
    /// forward pass does not use, which is a gradient of another function and, with the group budget on, a step taken on
    /// noise.
    #[test]
    fn the_arm_that_does_not_read_a_cell_weight_does_not_train_it() {
        let codes = [0u32, 1, 2, 0];
        let teacher = [0.5, 0.3, 0.2];
        let mut rooted = tiny(false);
        rooted.sqrtk = true;
        let (_, g) = loss_and_grads(&rooted, &codes, 1, &teacher, 0.3, usize::MAX, None);
        assert!(
            g.wcell.iter().all(|d| *d == 0.0),
            "the square-root arm wrote a gradient into a weight it never reads: {:?}",
            g.wcell
        );
        let mut learned = tiny(false);
        learned.sqrtk = false;
        let (_, g) = loss_and_grads(&learned, &codes, 1, &teacher, 0.3, usize::MAX, None);
        assert!(
            g.wcell.iter().any(|d| *d != 0.0),
            "the arm that reads the cell's weight wrote no gradient into it"
        );
    }

    /// **A gain of zero is a weight the backward pass must still see.** The row the spread was taken on used to be
    /// recovered by dividing the gained row by the gain, and at a gain of zero that division has nothing to give back:
    /// the weight's own gradient is zero at every step after it, so the weight can never leave zero. The forward pass
    /// hands the row over instead, and the numeric probe asks for it.
    #[test]
    fn the_normalisation_keeps_its_gradient_at_a_zero_gain() {
        let mut net = tiny(false);
        net.gain[1] = 0.0;
        check_net(&net, false);
    }

    /// The state normalised between two cycles: the backward pass has to go through it. A straight-through identity
    /// here leaves the analytic gradient short of the numeric one on every field the normalisation touches, so this
    /// fails on the code that does not carry it.
    #[test]
    fn the_gradient_holds_through_the_state_normalisation() {
        let mut net = tiny(false);
        net.cycles = 2;
        net.norm_state = true;
        check_net(&net, false);
    }

    /// The same check with the cycle switched off, so the tensor's path through the attention alone is
    /// differentiated on its own.
    #[test]
    fn the_gradient_holds_with_no_cycle() {
        let mut net = tiny(false);
        net.cycles = 0;
        let codes = [0u32, 1, 2, 0];
        let teacher = [0.5, 0.3, 0.2];
        let (_, g) = loss_and_grads(&net, &codes, 1, &teacher, 0.3, usize::MAX, None);
        let worst = probe(&net, "tensor no cycle", &g.t, |n, i, d| n.t[i] += d);
        assert!(worst < 1e-5, "the worst relative gap is {worst:.3e}");
        let worst = probe(&net, "e no cycle", &g.e, |n, i, d| n.e[i] += d);
        assert!(worst < 1e-5, "the worst relative gap is {worst:.3e}");
        let worst = probe(&net, "wo no cycle", &g.wo, |n, i, d| n.wo[i] += d);
        assert!(worst < 1e-5, "the worst relative gap is {worst:.3e}");
        let worst = probe(&net, "gain no cycle", &g.gain, |n, i, d| n.gain[i] += d);
        assert!(worst < 1e-5, "the worst relative gap is {worst:.3e}");
    }

    /// Each mode on its own, because the fourth and the fifth are the ones the product step and the
    /// composition carry, and a mode that is never differentiated is a mode that is not known to work.
    #[test]
    fn the_gradient_holds_for_each_mode_alone() {
        for mode in [0usize, 1, 2, 3] {
            let mut net = tiny(false);
            net.mode = Some(mode);
            let codes = [0u32, 1, 2, 0];
            let teacher = [0.5, 0.3, 0.2];
            let (_, g) = loss_and_grads(&net, &codes, 1, &teacher, 0.3, usize::MAX, None);
            let name = format!("tensor mode {mode} alone");
            let worst = probe(&net, &name, &g.t, |n, i, d| n.t[i] += d);
            assert!(worst < 1e-5, "mode {mode}: the worst relative gap is {worst:.3e}");
            let name = format!("e mode {mode} alone");
            let worst = probe(&net, &name, &g.e, |n, i, d| n.e[i] += d);
            assert!(worst < 1e-5, "mode {mode}: the worst relative gap is {worst:.3e}");
        }
    }

    /// **A tie is not a win.** The top-1 count asked whether any symbol was strictly more likely than the target, so a
    /// distribution with no favourite scored a hundred per cent on every position. The pick is the most likely symbol and
    /// the smaller index when two are equal, which is `rutrix.rs`'s rule, so a uniform alphabet over five symbols picks
    /// the target on the one position where it is the first and not on the other four.
    #[test]
    fn a_tie_is_not_a_win() {
        let uniform = [0.2f64; 5];
        let picks = (0..5)
            .filter(|target| {
                !(0..5).any(|symbol| beaten(symbol, uniform[symbol], *target, uniform[*target]))
            })
            .count();
        assert_eq!(picks, 1, "a uniform alphabet over five symbols picks the target once, not five times");
        assert!(beaten(0, 0.5, 1, 0.5), "a tie at the smaller index beats the target");
        assert!(!beaten(3, 0.5, 1, 0.5), "a tie at the larger index does not");
        assert!(beaten(2, 0.51, 1, 0.5), "a strictly more likely symbol beats the target");
        assert!(!beaten(1, 0.9, 1, 0.5), "the target is not its own rival");
    }

    /// **The mixture of ranks is a distribution.** A rank handed the lower rank's probability over whole for a symbol it
    /// never showed, so its own probabilities summed to one over the symbols it did show and kept the lower rank's mass for
    /// the rest: on the audit's text the second rank summed to 1.53 over the alphabet, and `lambda` was fitted on
    /// components that were not distributions. Every symbol is asked for its price at every rank here, and the mixture has
    /// to come to one.
    #[test]
    fn the_mixture_of_ranks_is_a_distribution() {
        // `a` is followed by `b` and by nothing else; `c` and `d` stand alone, so the second rank has a context with one
        // continuation and three symbols it never showed.
        let mut text: Vec<u32> = Vec::new();
        for _ in 0..50 {
            text.extend([0u32, 1]);
        }
        text.extend([2u32, 3]);
        let backoff = Backoff::new(&text, 4, 3, 0.5, 64);
        let weight: f64 = backoff.weights.iter().sum();
        assert!((weight - 1.0).abs() < 1e-9, "the weights sum to {weight}");
        let context = [0u32];
        let mut total = 0.0f64;
        for symbol in 0..4u32 {
            let mut buffer = context.to_vec();
            buffer.push(symbol);
            let at = buffer.len() - 1;
            let parts = backoff.components(&buffer, at);
            total += parts
                .iter()
                .zip(backoff.weights.iter())
                .map(|(p, w)| p * w)
                .sum::<f64>();
        }
        assert!(
            (total - 1.0).abs() < 1e-9,
            "the mixture over the alphabet sums to {total}, not one"
        );
    }

    /// **The counts cover the whole text, and the weights are fitted on its end.** `lambda` was fitted by the likelihood
    /// of the same text the tables were counted from, which pulls the weight toward the highest rank for every context
    /// that occurs once. The tables are counted twice here: once from the first nine tenths to fit the weights, and once
    /// over everything for the price. The symbols of the last tenth must be counted, and the weights must not be the
    /// uniform ones the fit starts from.
    #[test]
    fn the_weights_are_fitted_on_text_the_counts_did_not_see() {
        // `a b` for the first nine tenths and `c d` for the last, so a fit that saw the suffix would put its weight where
        // the prefix never reaches.
        let mut text: Vec<u32> = Vec::new();
        for _ in 0..90 {
            text.extend([0u32, 1]);
        }
        for _ in 0..10 {
            text.extend([2u32, 3]);
        }
        let backoff = Backoff::new(&text, 4, 2, 0.5, 64);
        assert!(backoff.unigrams[2] > 0 && backoff.unigrams[3] > 0, "the tables cover the whole text");
        let uniform = 1.0 / backoff.order as f64;
        assert!(
            backoff.weights.iter().any(|w| (w - uniform).abs() > 1e-6),
            "the weights are the uniform ones, so nothing was fitted: {:?}",
            backoff.weights
        );
        let sum: f64 = backoff.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "the weights sum to {sum}");
    }

    /// The price before any learning is the uniform price exactly, which is what the first line of
    /// every run has to print.
    #[test]
    fn the_price_starts_at_the_uniform_price() {
        let mut net = tiny(false);
        for w in [
            &mut net.w1,
            &mut net.w2,
            &mut net.wo,
            &mut net.head,
            &mut net.t,
            &mut net.u,
            &mut net.v,
        ] {
            for v in w.iter_mut() {
                *v = 0.0;
            }
        }
        let codes = [0u32, 1, 2, 0];
        let cache = forward(&net, &codes, None);
        let p = softmax(&cache.logits);
        for chance in p.iter() {
            assert!((chance - 1.0 / 3.0).abs() < 1e-12, "every symbol starts at one third");
        }
    }

    /// The comparison, and the floor under it: a group whose numeric derivative is zero is not a match, so it fails here
    /// instead of passing on a difference of `1e-17` against `0`.
    fn same(field: &str, analytic: &[f64], numeric: &[f64]) {
        let length = numeric.iter().map(|x| x * x).sum::<f64>().sqrt();
        let analytic_length = analytic.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut worst = 0.0f64;
        for (a, n) in analytic.iter().zip(numeric.iter()) {
            let gap = (a - n).abs() / (1.0 + n.abs());
            if gap > worst {
                worst = gap;
            }
        }
        println!(
            "PROBE|{field}|numeric norm {length:.6}|analytic norm {analytic_length:.6}|worst gap {worst:.3e}"
        );
        assert!(length > 1e-3, "{field}: the numeric gradient is zero, and zero is not a match");
        assert!(worst < 1e-5, "{field}: the worst relative gap is {worst:.3e}");
    }

    /// The ordinary arm's two projections are weights like any other, and no test had ever priced them: `tiny()` carries
    /// `wq` and `wk` empty, so the arm that was reported as losing by 0.690 bits in entry 120 had a gradient nothing
    /// compared. This one prices them the same way the other seven groups are priced.
    #[test]
    fn the_ordinary_attention_is_differentiated() {
        let mut net = tiny(false);
        net.ordinary = true;
        net.cells = 2;
        net.t.truncate(net.cells * net.d * net.d);
        net.wq = (0..net.d * net.d).map(|i| 0.11 * ((i % 4) as f64 - 1.5)).collect();
        net.wk = (0..net.d * net.d).map(|i| 0.09 * ((i % 3) as f64 - 1.0)).collect();
        let codes = [0u32, 1, 2, 0];
        let teacher = [0.5, 0.3, 0.2];
        let (_, g) = loss_and_grads(&net, &codes, 1, &teacher, 0.3, usize::MAX, None);
        let h = 1e-6;
        let mut numeric = vec![0.0f64; net.wq.len()];
        for (i, slot) in numeric.iter_mut().enumerate() {
            let mut up = net.clone();
            up.wq[i] += h;
            let mut down = net.clone();
            down.wq[i] -= h;
            *slot = (loss_of(&up) - loss_of(&down)) / (2.0 * h);
        }
        same("wq", &g.wq, &numeric);
        let mut numeric = vec![0.0f64; net.wk.len()];
        for (i, slot) in numeric.iter_mut().enumerate() {
            let mut up = net.clone();
            up.wk[i] += h;
            let mut down = net.clone();
            down.wk[i] -= h;
            *slot = (loss_of(&up) - loss_of(&down)) / (2.0 * h);
        }
        same("wk", &g.wk, &numeric);
    }
}
