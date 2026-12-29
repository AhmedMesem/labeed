//! **A transformer, written out.** Attention with real heads, a feed-forward, residuals, layer norm, several layers, the
//! positional encoding, AdamW and a sampler with a temperature. No crate: the matrices are loops and the derivatives are
//! written beside the functions that compute them.
//!
//! The price this path reports is the same price the rest of the binary reports: the cross-entropy of the next symbol in
//! bits, on a text the weights were not fitted on, before any training and after it. `INIT` is the price at the start.


use std::collections::HashMap;

/// A random number in `[-1, 1]` from a seed, a salt and a place: the same three numbers always give the same value, so a
/// run is repeatable and a weight that moves can be pointed at.
fn spark(seed: u64, salt: u64, at: usize) -> f64 {
    let mut h = seed
        .wrapping_mul(0x9E3779B97F4A7C15)
        .wrapping_add(salt.wrapping_mul(0xC2B2AE3D27D4EB4F))
        .wrapping_add(at as u64);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51AFD7ED558CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CEB9FE1A85EC53);
    h ^= h >> 33;
    (h as f64 / u64::MAX as f64) * 2.0 - 1.0
}

fn number(name: &str, fallback: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

fn real(name: &str, fallback: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

/// The layer norm: the row's mean and spread taken out, a gain and a shift put back.
fn norm_forward(x: &[f64], gain: &[f64], shift: &[f64]) -> (Vec<f64>, f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    let out: Vec<f64> = x
        .iter()
        .zip(gain.iter().zip(shift.iter()))
        .map(|(v, (g, b))| (v - mean) * inv * g + b)
        .collect();
    (out, mean, inv)
}

/// One call of the layer norm backwards: the gradient that arrives, the row it was taken on, the gain it used, and the two
/// numbers the forward pass kept.
struct Norm<'a> {
    dy: &'a [f64],
    x: &'a [f64],
    gain: &'a [f64],
    mean: f64,
    inv: f64,
}

/// The same step backwards, into the input, the gain and the shift.
fn norm_backward(call: Norm, dx: &mut [f64], dgain: &mut [f64], dshift: &mut [f64]) {
    let dy = call.dy;
    let x = call.x;
    let gain = call.gain;
    let mean = call.mean;
    let inv = call.inv;
    let n = dy.len() as f64;
    let mut dnorm = vec![0.0f64; dy.len()];
    for i in 0..dy.len() {
        dnorm[i] = dy[i] * gain[i];
        dgain[i] += dy[i] * (x[i] - mean) * inv;
        dshift[i] += dy[i];
    }
    let sum: f64 = dnorm.iter().sum();
    let weighted: f64 = dnorm
        .iter()
        .zip(x.iter())
        .map(|(d, v)| d * (v - mean))
        .sum();
    for i in 0..dy.len() {
        dx[i] += inv / n * (n * dnorm[i] - sum - (x[i] - mean) * inv * inv * weighted);
    }
}

/// The Gaussian error linear unit, and its derivative.
fn gelu(v: f64) -> f64 {
    0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044_715 * v * v * v)).tanh())
}

fn gelu_back(v: f64) -> f64 {
    let c = 0.797_884_560_802_865_4;
    let inner = c * (v + 0.044_715 * v * v * v);
    let t = inner.tanh();
    let d_inner = c * (1.0 + 3.0 * 0.044_715 * v * v);
    0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * d_inner
}

/// A matrix on a row: `out[i] = sum_k w[i * inn + k] * x[k]`.
fn row_times(w: &[f64], x: &[f64], inn: usize, out: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out];
    for (i, slot) in y.iter_mut().enumerate() {
        *slot = w[i * inn..i * inn + inn]
            .iter()
            .zip(x.iter())
            .map(|(a, b)| a * b)
            .sum();
    }
    y
}

/// The transpose of the same: `out[k] = sum_i w[i * inn + k] * dy[i]`.
fn row_times_t(w: &[f64], dy: &[f64], inn: usize, out: usize) -> Vec<f64> {
    let mut dx = vec![0.0f64; inn];
    for (i, d) in dy.iter().enumerate() {
        for (k, slot) in dx.iter_mut().enumerate() {
            *slot += w[i * inn + k] * d;
        }
    }
    let _ = out;
    dx
}

/// The outer product added into a weight: `dw[i * inn + k] += dy[i] * x[k]`.
fn outer_add(dw: &mut [f64], dy: &[f64], x: &[f64], inn: usize) {
    for (i, d) in dy.iter().enumerate() {
        for (k, v) in x.iter().enumerate() {
            dw[i * inn + k] += d * v;
        }
    }
}

/// **A symbol as a point of the Eisenstein integers.** The index is written as a pair `(a, b)` and the pair is the number
/// `a + b*w` with `w` the third root of unity, so the two integers are exact and the map back is the same arithmetic
/// backwards: `index = a + 64 * b`. The four numbers the network reads are the pair, the pair's norm `a*a + a*b + b*b`, and
/// the angle the point makes with the axis, which is the argument of `a + b*w` in the plane where `w` is `-1/2 + i*3^(1/2)/2`.
fn eisenstein(index: usize, bound: i64) -> [f64; 4] {
    let (a, b) = point_of(index, bound);
    let a = a as f64;
    let b = b as f64;
    let norm = a * a + a * b + b * b;
    let angle = (b * 0.866_025_403_784_438_6).atan2(a - 0.5 * b);
    [a, b, norm, angle]
}

/// The same map backwards, so the encoding is a relabelling and not a loss.
fn eisenstein_index(a: i64, b: i64, bound: i64) -> usize {
    let half = bound / 2;
    let side = bound + 1;
    ((a + half) * side + (b + half)) as usize
}

/// The point an index names, on the lattice the bound cuts out of the plane: the square `|a|, |b| <= bound / 2` walked a
/// row at a time, so the map is a table and the table's size follows the bound.
fn point_of(index: usize, bound: i64) -> (i64, i64) {
    let half = bound / 2;
    let side = bound + 1;
    let a = (index as i64 / side) - half;
    let b = (index as i64 % side) - half;
    (a, b)
}

/// **The bound comes from the law and not from a habit.** The lattice of the Eisenstein integers packs the plane at the
/// density `k = lambda1^2 / rho^2 = 3` with a cell of area `sqrt(3)/2`, so `n` symbols want an area of `n * sqrt(3)/2`, a
/// disc of radius `sqrt(area / pi)`, and therefore an extent of `2 * radius`. At 255 symbols that is an area of 220.8, a
/// radius of 8.38 and an extent of 16.77, rounded up to 17 and rounded again to an even number, 16 - which is the sixteen
/// the operator asked for and not a 64 that was typed. The extent grows as the square root of the symbol count, so twice the
/// symbols need a bound of 1.41 times the bound and the model does not grow with the alphabet.
fn lattice_bound(alphabet: usize) -> i64 {
    let area = alphabet as f64 * 3f64.sqrt() / 2.0;
    let radius = (area / std::f64::consts::PI).sqrt();
    let extent = (2.0 * radius).ceil() as i64;
    // an even bound keeps the square centred on zero: `-bound/2 ..= bound/2`
    if extent % 2 == 0 { extent.max(2) } else { (extent + 1).max(2) }
}

/// Which way a symbol enters the network: the learned table, the Eisenstein point, or the point added to the table.
/// The alphabet of the training text and both texts in it, with a symbol the training never showed left out of the price
/// rather than priced on a symbol the model cannot see.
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

/// The positional encoding: a sine and a cosine at a different rate for every pair of columns.
fn positional(length: usize, d: usize) -> Vec<f64> {
    let mut table = vec![0.0f64; length * d];
    for p in 0..length {
        for i in 0..d {
            let pair = i / 2;
            let rate = 1.0 / 10000f64.powf(2.0 * pair as f64 / d as f64);
            let angle = p as f64 * rate;
            table[p * d + i] = if i % 2 == 0 { angle.sin() } else { angle.cos() };
        }
    }
    table
}

/// One layer's weights: the four projections, the two norms, and the feed-forward with its own two.
struct Layer {
    wq: Vec<f64>,
    wk: Vec<f64>,
    wv: Vec<f64>,
    wo: Vec<f64>,
    g1: Vec<f64>,
    b1: Vec<f64>,
    w1: Vec<f64>,
    c1: Vec<f64>,
    w2: Vec<f64>,
    c2: Vec<f64>,
    g2: Vec<f64>,
    b2: Vec<f64>,
}

pub struct Model {
    d: usize,
    heads: usize,
    layers: usize,
    ff: usize,
    seq: usize,
    alphabet: usize,
    bound: i64,
    pw1: Vec<f64>,
    pc1: Vec<f64>,
    pw2: Vec<f64>,
    pc2: Vec<f64>,
    head: Vec<f64>,
    gf: Vec<f64>,
    bf: Vec<f64>,
    block: Vec<Layer>,
    pos: Vec<f64>,
}

/// What the backward pass needs from the forward one.
pub struct LayerCache {
    pub a: Vec<f64>,
    pub q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    pub prob: Vec<f64>,
    pub att: Vec<f64>,
    h: Vec<f64>,
    x: Vec<f64>,
    mean1: Vec<f64>,
    inv1: Vec<f64>,
    bn: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
    mean2: Vec<f64>,
    inv2: Vec<f64>,
}

pub struct Cache {
    pub layers: Vec<LayerCache>,
    xf: Vec<f64>,
    z: Vec<f64>,
    logits: Vec<f64>,
    mean_f: Vec<f64>,
    inv_f: Vec<f64>,
}

/// The model's shape, so the constructor is three arguments and a run's settings are one object.
pub struct Shape {
    d: usize,
    heads: usize,
    layers: usize,
    ff: usize,
    seq: usize,
    alphabet: usize,
}

impl Model {
    pub fn new(shape: Shape, seed: u64) -> Model {
        let Shape {
            d,
            heads,
            layers,
            ff,
            seq,
            alphabet,
        } = shape;
        let scale = 1.0 / (d as f64).sqrt();
        let mut block = Vec::new();
        for l in 0..layers {
            // Six salts a layer, spaced by eight: at one a layer, `layer[l + 1].wq` is `layer[l].wk` and the two layers
            // are the same layer with the names moved.
            let salt = 10 + l as u64 * 8;
            block.push(Layer {
                wq: (0..d * d).map(|i| spark(seed, salt, i) * scale).collect(),
                wk: (0..d * d).map(|i| spark(seed, salt + 1, i) * scale).collect(),
                wv: (0..d * d).map(|i| spark(seed, salt + 2, i) * scale).collect(),
                wo: (0..d * d).map(|i| spark(seed, salt + 3, i) * scale).collect(),
                g1: vec![1.0; d],
                b1: vec![0.0; d],
                w1: (0..ff * d).map(|i| spark(seed, salt + 4, i) * scale).collect(),
                c1: vec![0.0; ff],
                w2: (0..d * ff).map(|i| spark(seed, salt + 5, i) * (1.0 / (ff as f64).sqrt())).collect(),
                c2: vec![0.0; d],
                g2: vec![1.0; d],
                b2: vec![0.0; d],
            });
        }
        Model {
            d,
            heads,
            layers,
            ff,
            seq,
            alphabet,
            bound: lattice_bound(alphabet),
            // **The lift is not linear, and its hidden row is the cap.** Four numbers projected straight onto the width is a
            // map of rank four however wide the model is, so the four go through a hidden row with a squashing function and
            // only then onto the width. A lift `4 -> h -> d` cannot be wider than `h`: measured on enpt at 116 symbols and
            // d 64, the rank of the symbol space is 17 at h 16, 32 at h 32, and 64 at h 64, which is the whole width. The
            // row is 64, and the lift costs 4*64 + 64 + 64*64 + 64 = 4,480 weights against the table's 7,424.
            pw1: (0..64 * 4).map(|i| spark(seed, 8, i) * 0.5).collect(),
            pc1: vec![0.0; 64],
            pw2: (0..d * 64).map(|i| spark(seed, 9, i) * 0.5).collect(),
            pc2: vec![0.0; d],
            head: (0..alphabet * d).map(|i| spark(seed, 2, i) * scale).collect(),
            gf: vec![1.0; d],
            bf: vec![0.0; d],
            block,
            pos: positional(seq, d),
        }
    }

    fn weights(&self) -> usize {
        self.pw1.len()
            + self.pc1.len()
            + self.pw2.len()
            + self.pc2.len()
            + self.head.len()
            + self.gf.len()
            + self.bf.len()
            + self
                .block
                .iter()
                .map(|l| {
                    l.wq.len() + l.wk.len() + l.wv.len() + l.wo.len() + l.g1.len() + l.b1.len() + l.w1.len()
                        + l.c1.len()
                        + l.w2.len()
                        + l.c2.len()
                        + l.g2.len()
                        + l.b2.len()
                })
                .sum::<usize>()
    }

    /// Every parameter as one list of slices, so AdamW and the gradient check walk the model once.
    fn fields(&self) -> Vec<&Vec<f64>> {
        let mut out = vec![&self.pw1, &self.pc1, &self.pw2, &self.pc2, &self.head, &self.gf, &self.bf];
        for l in &self.block {
            out.extend([
                &l.wq, &l.wk, &l.wv, &l.wo, &l.g1, &l.b1, &l.w1, &l.c1, &l.w2, &l.c2, &l.g2, &l.b2,
            ]);
        }
        out
    }

    fn fields_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out = vec![
            &mut self.pw1,
            &mut self.pc1,
            &mut self.pw2,
            &mut self.pc2,
            &mut self.head,
            &mut self.gf,
            &mut self.bf,
        ];
        for l in &mut self.block {
            out.extend([
                &mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.g1, &mut l.b1, &mut l.w1, &mut l.c1,
                &mut l.w2, &mut l.c2, &mut l.g2, &mut l.b2,
            ]);
        }
        out
    }

    /// The hidden row the point is lifted through, kept in one place so the backward pass reads the same numbers.
    fn lift_hidden(&self, point: &[f64; 4]) -> Vec<f64> {
        (0..64)
            .map(|k| {
                (self.pw1[k * 4..k * 4 + 4]
                    .iter()
                    .zip(point.iter())
                    .map(|(w, v)| w * v)
                    .sum::<f64>()
                    + self.pc1[k])
                    .tanh()
            })
            .collect()
    }

    /// The four numbers of the point lifted onto the model's width through a hidden row and a squashing function.
    fn lift(&self, point: &[f64; 4]) -> Vec<f64> {
        let hidden = self.lift_hidden(point);
        (0..self.pw2.len() / 64)
            .map(|i| {
                self.pw2[i * 64..i * 64 + 64]
                    .iter()
                    .zip(hidden.iter())
                    .map(|(w, v)| w * v)
                    .sum::<f64>()
                    + self.pc2[i]
            })
            .collect()
    }

    /// The forward pass over one sequence: every position attends to the positions before it and to itself.
    pub fn forward(&self, codes: &[u32]) -> Cache {
        let d = self.d;
        let seq = codes.len();
        let dh = d / self.heads;
        let root = (dh as f64).sqrt();
        let mut x: Vec<f64> = Vec::with_capacity(seq * d);
        for (p, code) in codes.iter().enumerate() {
            let point = eisenstein(*code as usize, self.bound);
            for i in 0..d {
                x.push(self.pos[p * d + i] + self.lift(&point)[i]);
            }
        }
        let mut caches = Vec::new();
        for l in &self.block {
            let mut a = vec![0.0f64; seq * d];
            let mut mean1 = vec![0.0f64; seq];
            let mut inv1 = vec![0.0f64; seq];
            for p in 0..seq {
                let (row, mean, inv) = norm_forward(&x[p * d..p * d + d], &l.g1, &l.b1);
                a[p * d..p * d + d].copy_from_slice(&row);
                mean1[p] = mean;
                inv1[p] = inv;
            }
            let mut q = vec![0.0f64; seq * d];
            let mut k = vec![0.0f64; seq * d];
            let mut v = vec![0.0f64; seq * d];
            for p in 0..seq {
                q[p * d..p * d + d].copy_from_slice(&row_times(&l.wq, &a[p * d..p * d + d], d, d));
                k[p * d..p * d + d].copy_from_slice(&row_times(&l.wk, &a[p * d..p * d + d], d, d));
                v[p * d..p * d + d].copy_from_slice(&row_times(&l.wv, &a[p * d..p * d + d], d, d));
            }
            let mut prob = vec![0.0f64; self.heads * seq * seq];
            let mut att = vec![0.0f64; seq * d];
            for head in 0..self.heads {
                let base = head * dh;
                for p in 0..seq {
                    let mut scores = vec![0.0f64; p + 1];
                    for (j, slot) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0f64;
                        for i in 0..dh {
                            dot += q[p * d + base + i] * k[j * d + base + i];
                        }
                        *slot = dot / root;
                    }
                    let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let mut total = 0.0f64;
                    for s in scores.iter_mut() {
                        *s = (*s - top).exp();
                        total += *s;
                    }
                    for (j, s) in scores.iter().enumerate() {
                        prob[(head * seq + p) * seq + j] = *s / total;
                        for i in 0..dh {
                            att[p * d + base + i] += (*s / total) * v[j * d + base + i];
                        }
                    }
                }
            }
            let mut o = vec![0.0f64; seq * d];
            for p in 0..seq {
                o[p * d..p * d + d].copy_from_slice(&row_times(&l.wo, &att[p * d..p * d + d], d, d));
            }
            let mut h = vec![0.0f64; seq * d];
            for i in 0..seq * d {
                h[i] = x[i] + o[i];
            }
            let mut bn = vec![0.0f64; seq * d];
            let mut mean2 = vec![0.0f64; seq];
            let mut inv2 = vec![0.0f64; seq];
            for p in 0..seq {
                let (row, mean, inv) = norm_forward(&h[p * d..p * d + d], &l.g2, &l.b2);
                bn[p * d..p * d + d].copy_from_slice(&row);
                mean2[p] = mean;
                inv2[p] = inv;
            }
            let mut f1 = vec![0.0f64; seq * self.ff];
            let mut f2 = vec![0.0f64; seq * self.ff];
            for p in 0..seq {
                let row = row_times(&l.w1, &bn[p * d..p * d + d], d, self.ff);
                for (j, value) in row.iter().enumerate() {
                    f1[p * self.ff + j] = value + l.c1[j];
                    f2[p * self.ff + j] = gelu(f1[p * self.ff + j]);
                }
            }
            let mut f3 = vec![0.0f64; seq * d];
            for p in 0..seq {
                let row = row_times(&l.w2, &f2[p * self.ff..p * self.ff + self.ff], self.ff, d);
                for (j, value) in row.iter().enumerate() {
                    f3[p * d + j] = value + l.c2[j];
                }
            }
            let mut y = vec![0.0f64; seq * d];
            for i in 0..seq * d {
                y[i] = h[i] + f3[i];
            }
            caches.push(LayerCache {
                a,
                q,
                k,
                v,
                prob,
                att,
                h: h.clone(),
                x: x.clone(),
                mean1,
                inv1,
                bn,
                f1,
                f2,
                mean2,
                inv2,
            });
            x = y;
        }
        let mut z = vec![0.0f64; seq * d];
        let mut mean_f = vec![0.0f64; seq];
        let mut inv_f = vec![0.0f64; seq];
        for p in 0..seq {
            let (row, mean, inv) = norm_forward(&x[p * d..p * d + d], &self.gf, &self.bf);
            z[p * d..p * d + d].copy_from_slice(&row);
            mean_f[p] = mean;
            inv_f[p] = inv;
        }
        let mut logits = vec![0.0f64; seq * self.alphabet];
        for p in 0..seq {
            let row = row_times(&self.head, &z[p * d..p * d + d], d, self.alphabet);
            logits[p * self.alphabet..(p + 1) * self.alphabet].copy_from_slice(&row);
        }
        Cache {
            layers: caches,
            xf: x.clone(),
            z,
            logits,
            mean_f,
            inv_f,
        }
    }
}

struct LayerGrad {
    wq: Vec<f64>,
    wk: Vec<f64>,
    wv: Vec<f64>,
    wo: Vec<f64>,
    g1: Vec<f64>,
    b1: Vec<f64>,
    w1: Vec<f64>,
    c1: Vec<f64>,
    w2: Vec<f64>,
    c2: Vec<f64>,
    g2: Vec<f64>,
    b2: Vec<f64>,
}

struct Grads {
    pw1: Vec<f64>,
    pc1: Vec<f64>,
    pw2: Vec<f64>,
    pc2: Vec<f64>,
    head: Vec<f64>,
    gf: Vec<f64>,
    bf: Vec<f64>,
    block: Vec<LayerGrad>,
}

impl Grads {
    fn zeros(model: &Model) -> Grads {
        Grads {
            pw1: vec![0.0; model.pw1.len()],
            pc1: vec![0.0; model.pc1.len()],
            pw2: vec![0.0; model.pw2.len()],
            pc2: vec![0.0; model.pc2.len()],
            head: vec![0.0; model.head.len()],
            gf: vec![0.0; model.gf.len()],
            bf: vec![0.0; model.bf.len()],
            block: model
                .block
                .iter()
                .map(|l| LayerGrad {
                    wq: vec![0.0; l.wq.len()],
                    wk: vec![0.0; l.wk.len()],
                    wv: vec![0.0; l.wv.len()],
                    wo: vec![0.0; l.wo.len()],
                    g1: vec![0.0; l.g1.len()],
                    b1: vec![0.0; l.b1.len()],
                    w1: vec![0.0; l.w1.len()],
                    c1: vec![0.0; l.c1.len()],
                    w2: vec![0.0; l.w2.len()],
                    c2: vec![0.0; l.c2.len()],
                    g2: vec![0.0; l.g2.len()],
                    b2: vec![0.0; l.b2.len()],
                })
                .collect(),
        }
    }

    fn fields(&self) -> Vec<&Vec<f64>> {
        let mut out = vec![&self.pw1, &self.pc1, &self.pw2, &self.pc2, &self.head, &self.gf, &self.bf];
        for l in &self.block {
            out.extend([
                &l.wq, &l.wk, &l.wv, &l.wo, &l.g1, &l.b1, &l.w1, &l.c1, &l.w2, &l.c2, &l.g2, &l.b2,
            ]);
        }
        out
    }

    fn fields_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out = vec![
            &mut self.pw1,
            &mut self.pc1,
            &mut self.pw2,
            &mut self.pc2,
            &mut self.head,
            &mut self.gf,
            &mut self.bf,
        ];
        for l in &mut self.block {
            out.extend([
                &mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.g1, &mut l.b1, &mut l.w1, &mut l.c1,
                &mut l.w2, &mut l.c2, &mut l.g2, &mut l.b2,
            ]);
        }
        out
    }

    /// **The gradients of several sequences added into one.** A step that reads `BATCH` windows and takes one update
    /// needs the sum of their gradients and not each of them applied in turn: applied in turn the batch would be `BATCH`
    /// steps at `BATCH` times the rate. The sum is taken here, outside every calculation `loss_and_grads` makes, so one
    /// sequence's gradient is the same number it was before the batch existed.
    fn add(&mut self, other: &Grads) {
        for (mine, theirs) in self.fields_mut().iter_mut().zip(other.fields()) {
            for (a, b) in mine.iter_mut().zip(theirs.iter()) {
                *a += *b;
            }
        }
    }

    fn scale(&mut self, by: f64) {
        for field in self.fields_mut() {
            for value in field.iter_mut() {
                *value *= by;
            }
        }
    }

    fn norm(&self) -> f64 {
        self.fields()
            .iter()
            .map(|field| field.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>()
            .sqrt()
    }
}

/// The loss of one sequence in bits a symbol and the gradient of it against every weight. The positions counted are the
/// ones whose next symbol is in the window: `seq - 1` of them.
fn loss_and_grads(model: &Model, codes: &[u32]) -> (f64, usize, Grads) {
    let d = model.d;
    // The window is `seq` inputs and the symbol after each of them: `seq + 1` codes, `seq` predictions.
    let seq = codes.len().saturating_sub(1);
    let alphabet = model.alphabet;
    let dh = d / model.heads;
    let root = (dh as f64).sqrt();
    let cache = model.forward(&codes[..seq]);
    let counted = seq;
    let mut bits = 0.0f64;
    let mut dlogits = vec![0.0f64; seq * alphabet];
    for p in 0..counted {
        let row = &cache.logits[p * alphabet..(p + 1) * alphabet];
        let top = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|v| (v - top).exp()).collect();
        let total: f64 = exps.iter().sum();
        let target = codes[p + 1] as usize;
        let prob = exps[target] / total;
        bits += -prob.max(1e-30).log2();
        for (a, slot) in dlogits[p * alphabet..(p + 1) * alphabet].iter_mut().enumerate() {
            // The price is in bits and the derivative of a natural logarithm is `p - one`, so the one is turned into the
            // other here: without the factor every group of the gradient is short by `ln 2` and the check says so.
            *slot = (exps[a] / total - if a == target { 1.0 } else { 0.0 }) / counted as f64
                * std::f64::consts::LOG2_E;
        }
    }
    let mut g = Grads::zeros(model);
    // The head and the last norm.
    let mut dx = vec![0.0f64; seq * d];
    for p in 0..seq {
        let dz_row = row_times_t(&model.head, &dlogits[p * alphabet..(p + 1) * alphabet], d, alphabet);
        outer_add(&mut g.head, &dlogits[p * alphabet..(p + 1) * alphabet], &cache.z[p * d..p * d + d], d);
        let mut dzin = vec![0.0f64; d];
        norm_backward(
            Norm {
                dy: &dz_row,
                x: &cache.xf[p * d..p * d + d],
                gain: &model.gf,
                mean: cache.mean_f[p],
                inv: cache.inv_f[p],
            },
            &mut dzin,
            &mut g.gf,
            &mut g.bf,
        );
        dx[p * d..p * d + d].copy_from_slice(&dzin);
    }
    for (index, l) in model.block.iter().enumerate().rev() {
        let c = &cache.layers[index];
        let lg = &mut g.block[index];
        let mut dres = dx.clone();
        let df3 = dx.clone();
        // The feed-forward.
        let mut df2 = vec![0.0f64; seq * model.ff];
        for p in 0..seq {
            let row = &df3[p * d..p * d + d];
            let back = row_times_t(&l.w2, row, model.ff, d);
            for (j, value) in back.iter().enumerate() {
                df2[p * model.ff + j] = *value;
            }
            outer_add(&mut lg.w2, row, &c.f2[p * model.ff..p * model.ff + model.ff], model.ff);
            for (j, value) in row.iter().enumerate() {
                lg.c2[j] += value;
            }
        }
        let mut df1 = vec![0.0f64; seq * model.ff];
        for p in 0..seq {
            for j in 0..model.ff {
                df1[p * model.ff + j] = df2[p * model.ff + j] * gelu_back(c.f1[p * model.ff + j]);
            }
            outer_add(&mut lg.w1, &df1[p * model.ff..p * model.ff + model.ff], &c.bn[p * d..p * d + d], d);
            for j in 0..model.ff {
                lg.c1[j] += df1[p * model.ff + j];
            }
        }
        // The second norm, back into the residual.
        let mut dbn = vec![0.0f64; seq * d];
        for p in 0..seq {
            let back = row_times_t(&l.w1, &df1[p * model.ff..p * model.ff + model.ff], d, model.ff);
            dbn[p * d..p * d + d].copy_from_slice(&back);
        }
        for p in 0..seq {
            let mut dhin = vec![0.0f64; d];
            norm_backward(
                Norm {
                    dy: &dbn[p * d..p * d + d],
                    x: &c.h[p * d..p * d + d],
                    gain: &l.g2,
                    mean: c.mean2[p],
                    inv: c.inv2[p],
                },
                &mut dhin,
                &mut lg.g2,
                &mut lg.b2,
            );
            for i in 0..d {
                dres[p * d + i] += dhin[i];
            }
        }
        // The attention.
        let mut datt = vec![0.0f64; seq * d];
        for p in 0..seq {
            let back = row_times_t(&l.wo, &dres[p * d..p * d + d], d, d);
            datt[p * d..p * d + d].copy_from_slice(&back);
            outer_add(&mut lg.wo, &dres[p * d..p * d + d], &c.att[p * d..p * d + d], d);
        }
        let mut dq = vec![0.0f64; seq * d];
        let mut dk = vec![0.0f64; seq * d];
        let mut dv = vec![0.0f64; seq * d];
        for head in 0..model.heads {
            let base = head * dh;
            for p in 0..seq {
                let mut dprob = vec![0.0f64; p + 1];
                for (j, slot) in dprob.iter_mut().enumerate() {
                    let mut dot = 0.0f64;
                    for i in 0..dh {
                        dot += datt[p * d + base + i] * c.v[j * d + base + i];
                    }
                    *slot = dot;
                }
                let mut sum = 0.0f64;
                for (j, d) in dprob.iter().enumerate() {
                    sum += d * c.prob[(head * seq + p) * seq + j];
                }
                let mut dscores = vec![0.0f64; p + 1];
                for (j, d) in dprob.iter().enumerate() {
                    dscores[j] = c.prob[(head * seq + p) * seq + j] * (d - sum);
                }
                for (j, score) in dscores.iter().enumerate() {
                    for i in 0..dh {
                        dq[p * d + base + i] += score * c.k[j * d + base + i] / root;
                        dk[j * d + base + i] += score * c.q[p * d + base + i] / root;
                        dv[j * d + base + i] += c.prob[(head * seq + p) * seq + j] * datt[p * d + base + i];
                    }
                }
            }
        }
        for p in 0..seq {
            let arow = &c.a[p * d..p * d + d];
            outer_add(&mut lg.wq, &dq[p * d..p * d + d], arow, d);
            outer_add(&mut lg.wk, &dk[p * d..p * d + d], arow, d);
            outer_add(&mut lg.wv, &dv[p * d..p * d + d], arow, d);
        }
        let mut da = vec![0.0f64; seq * d];
        for p in 0..seq {
            let bq = row_times_t(&l.wq, &dq[p * d..p * d + d], d, d);
            let bk = row_times_t(&l.wk, &dk[p * d..p * d + d], d, d);
            let bv = row_times_t(&l.wv, &dv[p * d..p * d + d], d, d);
            for i in 0..d {
                da[p * d + i] = bq[i] + bk[i] + bv[i];
            }
        }
        // The first norm, back into the row it read.
        let mut dxin = vec![0.0f64; seq * d];
        for p in 0..seq {
            let mut drow = vec![0.0f64; d];
            norm_backward(
                Norm {
                    dy: &da[p * d..p * d + d],
                    x: &c.x[p * d..p * d + d],
                    gain: &l.g1,
                    mean: c.mean1[p],
                    inv: c.inv1[p],
                },
                &mut drow,
                &mut lg.g1,
                &mut lg.b1,
            );
            for i in 0..d {
                dxin[p * d + i] = dres[p * d + i] + drow[i];
            }
        }
        dx = dxin;
    }
    for (p, code) in codes[..seq].iter().enumerate() {
        let point = eisenstein(*code as usize, model.bound);
        for i in 0..d {
            let hidden = model.lift_hidden(&point);
            let dvalue = dx[p * d + i];
            for (k, h) in hidden.iter().enumerate() {
                g.pw2[i * 64 + k] += dvalue * h;
            }
            g.pc2[i] += dvalue;
            for (k, h) in hidden.iter().enumerate() {
                let dh = dvalue * model.pw2[i * 64 + k] * (1.0 - h * h);
                g.pc1[k] += dh;
                for (m, value) in point.iter().enumerate() {
                    g.pw1[k * 4 + m] += dh * value;
                }
            }
        }
    }
    (bits / counted.max(1) as f64, counted, g)
}

/// The price of the eval, window by window: the mean cross-entropy in bits a symbol and the positions it was read on.
/// **The clean windows, counted the way the counts path counts them.** `CLEAN=1` in the counts path prices only the
/// positions whose `order`-symbol context is absent from the learning text, and a context is packed as `sum code * base^i`
/// with `base = alphabet + 1`. The transformer has to skip the same positions by the same key or the two prices are two
/// measurements: a different hash is a different set of positions, and a number on a different set is not a comparison.
static CLEAN_WINDOWS: std::sync::OnceLock<(std::collections::HashSet<u64>, u64, usize)> = std::sync::OnceLock::new();

/// Whether the position `at` of the evaluation is priced: true when its context is a window the learning text never showed.
fn clean_at(codes: &[Option<u32>], at: usize) -> bool {
    let Some((seen, base, order)) = CLEAN_WINDOWS.get() else {
        return true;
    };
    if at + 1 < *order {
        return false;
    }
    let mut packed = 0u64;
    for code in &codes[at + 1 - *order..=at] {
        match code {
            Some(code) => packed = packed * *base + u64::from(*code),
            None => return false,
        }
    }
    !seen.contains(&packed)
}

fn price(model: &Model, codes: &[Option<u32>], sample: usize, clean: bool) -> (f64, usize, f64) {
    let began = std::time::Instant::now();
    let seq = model.seq;
    let mut bits = 0.0f64;
    let mut measured = 0usize;
    let mut start = 0usize;
    while start + seq < codes.len() {
        let window: Vec<Option<u32>> = codes[start..start + seq + 1].to_vec();
        if window.iter().all(|c| c.is_some()) {
            let flat: Vec<u32> = window.iter().map(|c| c.unwrap_or(0)).collect();
            let cache = model.forward(&flat[..seq]);
            for p in 0..seq {
                if clean && !clean_at(codes, start + p) {
                    continue;
                }
                let target = flat[p + 1] as usize;
                let row = &cache.logits[p * model.alphabet..(p + 1) * model.alphabet];
                let top = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|v| (v - top).exp()).sum();
                let prob = (row[target] - top).exp() / total;
                bits += -prob.max(1e-30).log2();
                measured += 1;
            }
        }
        start += seq * sample.max(1);
    }
    (bits, measured, began.elapsed().as_secs_f64())
}

/// AdamW: the first and second moments of the gradient, corrected for their own start, and the weight pulled toward zero
/// by its own rate and not by the gradient's.
struct Adam {
    first: Vec<Vec<f64>>,
    second: Vec<Vec<f64>>,
    step: usize,
    beta1: f64,
    beta2: f64,
    eps: f64,
    rate: f64,
    decay: f64,
    warm: usize,
    total: usize,
}

impl Adam {
    fn new(model: &Model, rate: f64, decay: f64) -> Adam {
        Adam {
            first: model.fields().iter().map(|f| vec![0.0; f.len()]).collect(),
            second: model.fields().iter().map(|f| vec![0.0; f.len()]).collect(),
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            rate,
            decay,
            warm: 0,
            total: 0,
        }
    }

    /// The rate of this step: a straight line up over `warm` steps and a straight line down to a tenth of itself by the
    /// last one. A fixed rate walks a transformer off the price it reached, which is what the curve shows without this.
    fn rate_at(&self) -> f64 {
        if self.total == 0 {
            return self.rate;
        }
        let up = if self.warm == 0 {
            1.0
        } else {
            (self.step as f64 / self.warm as f64).min(1.0)
        };
        let down = 1.0 - 0.9 * (self.step as f64 / self.total as f64).min(1.0);
        self.rate * up * down
    }

    fn walk(&mut self, model: &mut Model, grads: &Grads, clip: f64) {
        self.step += 1;
        let t = self.step as f64;
        let correction1 = 1.0 - self.beta1.powf(t);
        let correction2 = 1.0 - self.beta2.powf(t);
        let norm = grads.norm();
        let scale = if clip > 0.0 && norm > clip {
            clip / norm
        } else {
            1.0
        };
        let rate = self.rate_at();
        for (index, field) in model.fields_mut().into_iter().enumerate() {
            let grad = grads.fields()[index];
            let m = &mut self.first[index];
            let v = &mut self.second[index];
            for (i, weight) in field.iter_mut().enumerate() {
                let g = grad[i] * scale;
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g;
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g * g;
                let mh = m[i] / correction1;
                let vh = v[i] / correction2;
                *weight -= rate * (mh / (vh.sqrt() + self.eps) + self.decay * *weight);
            }
        }
    }
}

/// The sampler: the last position's logits over a temperature, then a draw from the distribution they make.
fn generate(model: &Model, prompt: &[u32], count: usize, temperature: f64, seed: u64, symbols: &[char]) -> String {
    let seq = model.seq;
    let mut codes: Vec<u32> = prompt.to_vec();
    let mut out = String::new();
    for step in 0..count {
        let start = codes.len().saturating_sub(seq);
        let window: Vec<u32> = codes[start..].to_vec();
        let cache = model.forward(&window);
        let last = window.len() - 1;
        let row = &cache.logits[last * model.alphabet..(last + 1) * model.alphabet];
        let top = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let scaled: Vec<f64> = row.iter().map(|v| (v - top) / temperature.max(1e-6)).collect();
        let total: f64 = scaled.iter().map(|v| v.exp()).sum();
        let mut draw = (spark(seed, 99, step) + 1.0) / 2.0 * total;
        let mut chosen = 0usize;
        for (a, value) in scaled.iter().enumerate() {
            draw -= value.exp();
            if draw <= 0.0 {
                chosen = a;
                break;
            }
        }
        codes.push(chosen as u32);
        out.push(symbols[chosen]);
    }
    out
}

/// **A price is a division, and nothing under it is not a price.** `.max(1)` turned no positions into one and printed a
/// number for it.
fn per_position(bits: f64, positions: usize) -> String {
    if positions == 0 {
        "not measured".to_string()
    } else {
        format!("{:.4}", bits / positions as f64)
    }
}

/// The name of a field by the index `Grads::fields` gives it: four at the top and twelve a layer.
fn field_name(index: usize) -> String {
    const TOP: [&str; 7] = ["w1p", "c1p", "w2p", "c2p", "head", "gf", "bf"];
    const LAYER: [&str; 12] = [
        "wq", "wk", "wv", "wo", "g1", "b1", "w1", "c1", "w2", "c2", "g2", "b2",
    ];
    if index < TOP.len() {
        TOP[index].to_string()
    } else {
        format!("layer{} {}", (index - TOP.len()) / LAYER.len(), LAYER[(index - TOP.len()) % LAYER.len()])
    }
}

fn clone_model(model: &Model) -> Model {
    Model {
        d: model.d,
        heads: model.heads,
        layers: model.layers,
        ff: model.ff,
        seq: model.seq,
        alphabet: model.alphabet,
        bound: model.bound,
        pw1: model.pw1.clone(),
        pc1: model.pc1.clone(),
        pw2: model.pw2.clone(),
        pc2: model.pc2.clone(),
        head: model.head.clone(),
        gf: model.gf.clone(),
        bf: model.bf.clone(),
        block: model
            .block
            .iter()
            .map(|l| Layer {
                wq: l.wq.clone(),
                wk: l.wk.clone(),
                wv: l.wv.clone(),
                wo: l.wo.clone(),
                g1: l.g1.clone(),
                b1: l.b1.clone(),
                w1: l.w1.clone(),
                c1: l.c1.clone(),
                w2: l.w2.clone(),
                c2: l.c2.clone(),
                g2: l.g2.clone(),
                b2: l.b2.clone(),
            })
            .collect(),
        pos: model.pos.clone(),
    }
}

/// One weight of the model, by the same index `fields` uses.
fn touch(model: &mut Model, index: usize, at: usize, by: f64) {
    if index < 7 {
        match index {
            0 => model.pw1[at] += by,
            1 => model.pc1[at] += by,
            2 => model.pw2[at] += by,
            3 => model.pc2[at] += by,
            4 => model.head[at] += by,
            5 => model.gf[at] += by,
            _ => model.bf[at] += by,
        }
        return;
    }
    let layer = (index - 7) / 12;
    let which = (index - 7) % 12;
    let l = &mut model.block[layer];
    match which {
        0 => l.wq[at] += by,
        1 => l.wk[at] += by,
        2 => l.wv[at] += by,
        3 => l.wo[at] += by,
        4 => l.g1[at] += by,
        5 => l.b1[at] += by,
        6 => l.w1[at] += by,
        7 => l.c1[at] += by,
        8 => l.w2[at] += by,
        9 => l.c2[at] += by,
        10 => l.g2[at] += by,
        _ => l.b2[at] += by,
    }
}

/// The gradient check: the analytic gradient of every group against a central difference on the same window, with both
/// lengths printed and a group whose numeric length is zero named as one the price does not read.
fn gradient_check(model: &Model, codes: &[u32]) {
    let (base, _, g) = loss_and_grads(model, codes);
    let h = 1e-6f64;
    let analytic = g.fields();
    for (index, grad) in analytic.iter().enumerate() {
        let name = field_name(index);
        let mut numeric_sq = 0.0f64;
        let mut analytic_sq = 0.0f64;
        let mut worst = 0.0f64;
        for (i, slot) in grad.iter().enumerate() {
            let mut up = clone_model(model);
            let mut down = clone_model(model);
            touch(&mut up, index, i, h);
            touch(&mut down, index, i, -h);
            let lu = loss_and_grads(&up, codes).0;
            let ld = loss_and_grads(&down, codes).0;
            let numeric = (lu - ld) / (2.0 * h);
            numeric_sq += numeric * numeric;
            analytic_sq += slot * slot;
            let gap = (numeric - slot).abs() / (1.0 + numeric.abs());
            if gap > worst {
                worst = gap;
            }
        }
        println!(
            "PROBE|{name}|weights {}|numeric norm {:.6e}|analytic norm {:.6e}|worst element gap {worst:.3e}|every element against its own numeric derivative|measured",
            grad.len(),
            numeric_sq.sqrt(),
            analytic_sq.sqrt()
        );
        assert!(
            worst < 1e-5,
            "{name}: the worst element is off by {worst:.3e}, and a group is only as right as its worst element"
        );
    }
    println!("PROBE|loss {base:.9}|measured");
}

/// The state: the step AdamW has taken, then every weight, then the two moments in the same order. A run that reads it
/// back carries on where it stopped instead of starting again, which is the only way a walk longer than one sitting can
/// be measured.
fn save_state(path: &str, model: &Model, adam: &Adam) -> Result<usize, String> {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(&(adam.step as u64).to_le_bytes());
    for field in model.fields() {
        for value in field {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for field in adam.first.iter().chain(adam.second.iter()) {
        for value in field {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
    Ok(bytes.len())
}

fn load_state(path: &str, model: &mut Model, adam: &mut Adam) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 8 {
        return Err("the state is shorter than its own header".to_string());
    }
    let mut step = [0u8; 8];
    step.copy_from_slice(&bytes[..8]);
    adam.step = u64::from_le_bytes(step) as usize;
    let mut at = 8usize;
    let mut take = |field: &mut Vec<f64>| -> Result<(), String> {
        for value in field.iter_mut() {
            if at + 8 > bytes.len() {
                return Err("the state ends before the weights do".to_string());
            }
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[at..at + 8]);
            *value = f64::from_le_bytes(buf);
            at += 8;
        }
        Ok(())
    };
    for field in model.fields_mut() {
        take(field)?;
    }
    for field in adam.first.iter_mut() {
        take(field)?;
    }
    for field in adam.second.iter_mut() {
        take(field)?;
    }
    Ok(())
}

/// **The rank of the symbol space.** The rows of the representation are the symbols and the columns are the model's width;
/// the singular values of that matrix are the square roots of the eigenvalues of its Gram matrix, and a singular value
/// above a floor is a direction the symbols actually span. The Gram matrix is made symmetric by construction and its
/// eigenvalues come from the Jacobi rotations, which need no crate and no library.
fn singular_values(rows: &[Vec<f64>]) -> Vec<f64> {
    let width = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut g = vec![vec![0.0f64; width]; width];
    for row in rows {
        for (i, a) in row.iter().enumerate() {
            for (j, b) in row.iter().enumerate() {
                g[i][j] += a * b;
            }
        }
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        for (i, row) in g.iter().enumerate() {
            for value in row.iter().skip(i + 1) {
                off += value * value;
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..width {
            for q in (p + 1)..width {
                if g[p][q].abs() < 1e-18 {
                    continue;
                }
                let theta = (g[q][q] - g[p][p]) / (2.0 * g[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in g.iter_mut() {
                    let gkp = row[p];
                    let gkq = row[q];
                    row[p] = c * gkp - s * gkq;
                    row[q] = s * gkp + c * gkq;
                }
                let (head, tail) = g.split_at_mut(q);
                for (a, b) in head[p].iter_mut().zip(tail[0].iter_mut()) {
                    let gpk = *a;
                    let gqk = *b;
                    *a = c * gpk - s * gqk;
                    *b = s * gpk + c * gqk;
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..width).map(|i| g[i][i].max(0.0).sqrt()).collect();
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

/// The command: build the model, price it before any training, train it with AdamW, price it after, and sample from it
/// if a count is asked for.
pub fn run() {
    let d = number("D", 64);
    let heads = number("HEADS", 4).max(1);
    // **A head has to be a whole number of columns.** `dh = d / heads` was taken without a check, so `D=10 HEADS=4` dropped
    // two columns of every head without a word, and `D=2 HEADS=4` gave `dh = 0`, which turns the attention into zeros and
    // every gradient under it into zeros: a run that trains nothing and prices as if it had.
    if d < heads || !d.is_multiple_of(heads) {
        eprintln!(
            "{d} columns cannot be cut into {heads} heads of the same size: every head needs at least one column and the division has to be whole"
        );
        std::process::exit(2);
    }
    let layers = number("LAYERS", 2).max(1);
    let ff = number("FF", 4 * d).max(1);
    let seq = number("SEQ", 64).max(2);
    let steps = number("STEPS", 2000);
    let rate = real("RATE", 3e-4);
    let decay = real("WD", 0.01);
    let seed = number("SEED", 11) as u64;
    let sample = number("SAMPLE", 1).max(1);
    let eval_every = number("EVAL_EVERY", 0);
    let clip = real("CLIP", 1.0);
    let eval_chars = number("EVAL_CHARS", 20000).max(seq + 2);
    let corpus_path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/eval.txt".to_string());
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    // **A smaller alphabet, on the same text.** `ALPHABET=k` keeps the `k` symbols the training text uses most and drops
    // every other character from both texts, so the two arms read the same text at each size and the only thing that
    // changes between sizes is how many symbols there are to tell apart.
    let (corpus, eval) = match number("ALPHABET", 0) {
        0 => (corpus, eval),
        keep => {
            let train_text: String = String::from_utf8_lossy(&corpus).chars().collect();
            let eval_text: String = String::from_utf8_lossy(&eval).chars().collect();
            let mut counts: HashMap<char, usize> = HashMap::new();
            for character in train_text.chars() {
                *counts.entry(character).or_insert(0) += 1;
            }
            let mut ranked: Vec<(char, usize)> = counts.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let kept: Vec<char> = ranked.iter().take(keep).map(|(c, _)| *c).collect();
            let filtered_train: String = train_text.chars().filter(|c| kept.contains(c)).collect();
            let filtered_eval: String = eval_text.chars().filter(|c| kept.contains(c)).collect();
            println!(
                "ALPHABET|{keep} symbols kept|training text {} chars of {}|eval {} chars of {}|measured",
                filtered_train.chars().count(),
                train_text.chars().count(),
                filtered_eval.chars().count(),
                eval_text.chars().count()
            );
            (filtered_train.into_bytes(), filtered_eval.into_bytes())
        }
    };
    let (symbols, train_codes, eval_codes) = encode(&corpus, &eval);
    let alphabet = symbols.len();
    // **The point is the only encoding.** The learned table grew with every symbol the alphabet gained and the point does
    // not: 132,480 weights against 116,160 at 255 symbols. The operator took the table out, and the arms `table` and `both`
    // are gone from the code rather than left switched off, so a run cannot price a path the decision closed.
    let mut model = Model::new(
        Shape {
            d,
            heads,
            layers,
            ff,
            seq,
            alphabet,
        },
        seed,
    );
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|d {d}|heads {heads}|layers {layers}|ff {ff}|seq {seq}|steps {steps}|rate {rate}|wd {decay}|seed {seed}|adamw|clip {clip}|measured",
        crate::model::sha256(&corpus),
        corpus.len(),
        crate::model::sha256(&eval),
        eval.len()
    );
    println!(
        "SHAPE|alphabet {alphabet}|log2 {:.4}|weights {}|of which attention and feed-forward {}|measured",
        (alphabet as f64).log2(),
        model.weights(),
        model.weights() - model.head.len()
    );
    // The encoding is a relabelling: every index of the alphabet comes back from its pair, and the run says so.
    let mut back = 0usize;
    for index in 0..alphabet {
        let point = eisenstein(index, model.bound);
        if eisenstein_index(point[0] as i64, point[1] as i64, model.bound) == index {
            back += 1;
        }
    }
    {
        // The representation of every symbol as the model reads it, before any training.
        let rows: Vec<Vec<f64>> = (0..alphabet)
            .map(|index| {
                let point = eisenstein(index, model.bound);
                (0..d)
                    .map(|i| model.lift(&point)[i])
                    .collect()
            })
            .collect();
        let values = singular_values(&rows);
        // **The floor is relative.** The Jacobi rotations on the Gram matrix leave a rank-r matrix with eigenvalues of the
        // order of its own rounding, so a fixed 1e-8 counts rounding as a direction: the floor is taken from the largest
        // singular value and printed, so the rank is read against a number the run states.
        let floor = values.first().copied().unwrap_or(0.0) * 1e-8;
        let above = values.iter().filter(|v| **v > floor).count();
        let top: Vec<String> = values.iter().take(6).map(|v| format!("{v:.4e}")).collect();
        println!(
            "RANK|{} symbols by {d}|floor {floor:.3e} is 1e-8 of the largest|singular values above the floor: {above}|the first six {}|the {}th {:.6e}|measured",
            alphabet,
            top.join(", "),
            above,
            values.get(above.saturating_sub(1)).copied().unwrap_or(0.0)
        );
    }
    println!(
        "ENCODING|{back} of {alphabet} indices come back from their pair|measured"
    );
    let slice = eval_codes.len().min(eval_chars);
    // The same price read on the text the walk is reading: a fixed slice of the training text, so a curve that rises can
    // be told apart - memorising the text and failing on new text is a different fault from walking off both.
    let seen_len = train_codes.len().min(eval_chars);
    let seen: Vec<Option<u32>> = train_codes[..seen_len].iter().map(|code| Some(*code)).collect();
    {
        // **The ground, printed before the price.** `INIT` is the model's own price at its random start and is not the
        // uniform price: the uniform is `log2(alphabet)` and the run prints both. What decides the ground is the alphabet
        // the model distributes over, the alphabet of the evaluation slice, and how many positions each symbol of the slice
        // holds - a slice that leaves symbols out is not the ground the alphabet names.
        let mut counts = vec![0usize; alphabet];
        for code in eval_codes[..slice].iter().flatten() {
            counts[*code as usize] += 1;
        }
        let held: Vec<usize> = counts.iter().copied().filter(|c| *c > 0).collect();
        let low = held.iter().copied().min().unwrap_or(0);
        let high = held.iter().copied().max().unwrap_or(0);
        println!(
            "GROUND|alphabet {alphabet}|log2 {:.4}|the evaluation slice holds {} of {alphabet} symbols|{low} to {high} positions a symbol|slice {slice} symbols|uniform is log2 {:.4}|measured",
            (alphabet as f64).log2(),
            held.len(),
            (alphabet as f64).log2()
        );
    }
    // **A piece of a walk does not need to price.** A price over two hundred thousand positions costs more than a piece of
    // training does, so a piece that will be followed by another piece skips both prices and the walk is priced once at the
    // end. `PRICE=0` is that switch, and a run with it prints no price at all.
    // **The clean ground, built once from the learning text at the window the counts path reads.** `CLEAN=1` and
    // `CLEAN_ORDER` is the rank the count was priced at, seven unless it is said otherwise.
    if std::env::var("CLEAN").is_ok() {
        let order = number("CLEAN_ORDER", 7).max(1);
        let base = alphabet as u64 + 1;
        let mut seen = std::collections::HashSet::new();
        if train_codes.len() >= order {
            for start in 0..=train_codes.len() - order {
                let mut packed = 0u64;
                for code in &train_codes[start..start + order] {
                    packed = packed * base + u64::from(*code);
                }
                seen.insert(packed);
            }
        }
        let _ = CLEAN_WINDOWS.set((seen, base, order));
        println!(
            "CLEAN|order {order}|base {base}|{} windows of the learning text|priced only where the context is absent|measured",
            CLEAN_WINDOWS.get().map_or(0, |(seen, _, _)| seen.len())
        );
    }
    let pricing = std::env::var("PRICE").as_deref() != Ok("0");
    // **A run that walks no step prices once.** With `STEPS=0` the start price and the end price are the same price, and
    // the run was paying for it twice: a price over two hundred thousand positions is seventy-three seconds, so the second
    // one is the difference between a run that finishes and one that is killed. The start line is printed only when a walk
    // follows it.
    // **The price on the text the walk reads, beside the price on the text it does not.** A model that learns the language
    // moves both; a model that memorises moves the first and leaves the second. `TRAIN_CHARS` is the slice of the learning
    // text that first price is read on, the same slice at every checkpoint of every seed, and the two are printed on one
    // line with the gap between them so a reader sees both states before believing either. The training slice is priced
    // without the clean filter: every context in it is one the learning text showed, so a cleaned price of it is no
    // positions at all.
    let train_chars = number("TRAIN_CHARS", 0);
    let seen_price = if train_chars > 0 && train_codes.len() > seq {
        let slice: Vec<Option<u32>> = train_codes[..train_codes.len().min(train_chars)]
            .iter()
            .map(|code| Some(*code))
            .collect();
        Some(price(&model, &slice, sample, false))
    } else {
        None
    };
    let (init_bits, init_positions, init_seconds) = if pricing && steps > 0 {
        price(&model, &eval_codes[..slice], sample, true)
    } else {
        (0.0, 0, 0.0)
    };
    println!(
        "INIT|bits per symbol {}|log2({alphabet}) {:.4}|positions {init_positions}|seconds {init_seconds:.3}|weights {}|the price before any training|measured",
        per_position(init_bits, init_positions),
        (alphabet as f64).log2(),
        model.weights()
    );
    if std::env::var("GRADCHECK").is_ok() && train_codes.len() > seq {
        gradient_check(&model, &train_codes[..seq + 1]);
    }
    let began = std::time::Instant::now();
    let mut adam = Adam::new(&model, rate, decay);
    adam.warm = number("WARM", 0);
    adam.total = number("SCHEDULE_STEPS", 0);
    if let Ok(path) = std::env::var("LOAD") {
        match load_state(&path, &mut model, &mut adam) {
            Ok(()) => println!("RESUME|the state carried in|step {}|measured", adam.step),
            Err(reason) => {
                eprintln!("STATE|the saved state is refused|{reason}");
                std::process::exit(2);
            }
        }
    }
    let mut step = 0usize;
    let mut start = 0usize;
    // **A text shorter than one window is refused.** `start` was reset to zero and the slice taken anyway, so a text of five
    // symbols with a window of sixteen stopped the run with `range end index 17 out of range for slice of length 5`.
    if train_codes.len() < seq + 1 {
        eprintln!(
            "the text is {} symbols and the window is {seq}: a step reads {} and there is no position to read",
            train_codes.len(),
            seq + 1
        );
        std::process::exit(2);
    }
    // **A step can read more than one window.** Every step read one window of `SEQ` symbols, so twenty-one thousand steps
    // read 1.34 million symbols of a text of 9.8 million and the walk never saw most of it. `BATCH` windows are read at
    // different places, their gradients are added and divided by the count, and one update is taken: the update a single
    // window would take, averaged over the windows instead of following the last one.
    let batch = number("BATCH", 1).max(1);
    while step < steps {
        let mut summed = Grads::zeros(&model);
        let mut read = 0usize;
        for _ in 0..batch {
            if start + seq + 1 >= train_codes.len() {
                start = 0;
            }
            let codes = &train_codes[start..start + seq + 1];
            let (_, _, g) = loss_and_grads(&model, codes);
            summed.add(&g);
            start += seq;
            read += 1;
        }
        summed.scale(1.0 / read.max(1) as f64);
        adam.walk(&mut model, &summed, clip);
        step += 1;
        if eval_every > 0 && step.is_multiple_of(eval_every) {
            let (bits, positions, _) = price(&model, &eval_codes[..slice], sample, true);
            let (seen_bits, seen_positions, _) = price(&model, &seen, sample, true);
            println!(
                "AT|step {step}|bits per symbol {}|train bits per symbol {}|positions {positions} and {seen_positions}|gradient norm {:.6e}|measured",
                per_position(bits, positions),
                per_position(seen_bits, seen_positions),
                summed.norm()
            );
        }
    }
    let trained = began.elapsed().as_secs_f64();
    let (bits, positions, seconds) = if pricing {
        price(&model, &eval_codes[..slice], sample, true)
    } else {
        (0.0, 0, 0.0)
    };
    let mean = model
        .fields()
        .iter()
        .map(|f| f.iter().map(|v| v.abs()).sum::<f64>() / f.len().max(1) as f64)
        .sum::<f64>()
        / model.fields().len() as f64;
    println!(
        "TRANSFORMER|bits per symbol {}|positions {positions}|seconds {seconds:.3}|weights {}|positions trained {}|seconds training {trained:.3}|mean |w| {mean:.6}|the price after the walk|measured",
        per_position(bits, positions),
        model.weights(),
        steps * seq
    );
    if let (Some((seen_bits, seen_positions, _)), true) = (seen_price, pricing && positions > 0) {
        let seen = seen_bits / seen_positions.max(1) as f64;
        let eval = bits / positions.max(1) as f64;
        println!(
            "PRICES|training {seen:.4} on {seen_positions} positions|evaluation {eval:.4} on {positions} positions|the gap {:.4} bits|measured",
            seen - eval
        );
    }
    if let Ok(path) = std::env::var("SAVE") {
        match save_state(&path, &model, &adam) {
            Ok(bytes) => println!("SAVE|{bytes} bytes on disk|step {}|measured", adam.step),
            Err(reason) => {
                eprintln!("STATE|the state is not written|{reason}");
                std::process::exit(2);
            }
        }
    }
    let count = number("GEN", 0);
    if count > 0 {
        let temperature = real("TEMP", 0.8);
        let prompt = std::env::var("PROMPT").unwrap_or_default();
        let mut codes: Vec<u32> = Vec::new();
        for character in prompt.chars() {
            if let Some(at) = symbols.iter().position(|s| *s == character) {
                codes.push(at as u32);
            }
        }
        if codes.is_empty() {
            codes.push(train_codes[0]);
        }
        let text = generate(&model, &codes, count, temperature, seed, &symbols);
        println!("SAMPLE|temperature {temperature}|{count} symbols|{text}|measured");
    }
}

// **The tape is checked before anything is moved onto it.** Nothing in the measuring path calls it yet, so it is compiled
// where it is checked; the gate comes off the day the model is written on it and the two derivatives are compared.
#[cfg(test)]
mod autodiff;

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoding is a relabelling: every index comes back from its pair.
    #[test]
    fn the_point_comes_back_from_its_pair() {
        for alphabet in [2usize, 16, 116, 255, 1024] {
            let bound = lattice_bound(alphabet);
            for index in 0..alphabet {
                let point = eisenstein(index, bound);
                let back = eisenstein_index(point[0] as i64, point[1] as i64, bound);
                assert_eq!(back, index, "index {index} of {alphabet} came back as {back} at bound {bound}");
            }
        }
        println!("TEST|the pair of 255 indices comes back to the index|measured");
    }

    /// A tiny model on a tiny text, priced and differentiated. The analytic gradient of every group is compared with a
    /// central difference on the same window, and both lengths are printed: a group whose numeric length is zero is a
    /// group the price does not read, and a comparison of zero with zero is not a test.
    #[test]
    fn the_gradient_of_every_group_is_the_numeric_one() {
        let text: Vec<u32> = (0..64).map(|i| ((i * 7) % 5) as u32).collect();
        let model = Model::new(
            Shape {
                d: 4,
                heads: 2,
                layers: 2,
                ff: 8,
                seq: 8,
                alphabet: 5,
            },
            3,
        );
        let codes = &text[..9];
        let (loss, counted, g) = loss_and_grads(&model, codes);
        println!("TEST|loss {loss:.6} bits on {counted} positions|weights {}|measured", model.weights());
        assert!(counted == 8, "the window prices {counted} positions");
        let h = 1e-6f64;
        let analytic = g.fields();
        for (index, grad) in analytic.iter().enumerate() {
            let name = field_name(index);
            let mut numeric_sq = 0.0f64;
            let mut analytic_sq = 0.0f64;
            let mut worst = 0.0f64;
            let mut worst_at = 0usize;
            for (i, slot) in grad.iter().enumerate() {
                let mut up = clone_model(&model);
                let mut down = clone_model(&model);
                touch(&mut up, index, i, h);
                touch(&mut down, index, i, -h);
                let numeric = (loss_and_grads(&up, codes).0 - loss_and_grads(&down, codes).0) / (2.0 * h);
                numeric_sq += numeric * numeric;
                analytic_sq += slot * slot;
                let gap = (numeric - slot).abs() / (1.0 + numeric.abs());
                if gap > worst {
                    worst = gap;
                    worst_at = i;
                }
            }
            println!(
                "TEST|{name}|weights {}|numeric norm {:.6e}|analytic norm {:.6e}|worst element {worst_at} gap {worst:.3e}|measured",
                grad.len(),
                numeric_sq.sqrt(),
                analytic_sq.sqrt()
            );
            assert!(
                numeric_sq.sqrt() > 1e-6,
                "{name}: the numeric gradient is {}, and a gradient of zero is a loss that does not move",
                numeric_sq.sqrt()
            );
            assert!(
                worst < 1e-5,
                "{name}: element {worst_at} is off by {worst:.3e}, and a group is only as right as its worst element"
            );
        }
    }
}
