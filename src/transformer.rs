//! **The transformer: a tokenizer, a stack of blocks, and the same price.**
//!
//! The map in `latent.rs` is one matrix applied eighteen times; this is the model that model was standing
//! in for. A token is a byte, a token becomes a vector, and the vector walks a stack of blocks:
//!
//! ```text
//! x_t   = tok[t] + pos[t]
//! a     = LN1(x)                         per position
//! q,k,v = W_qkv·a + b_qkv                split into heads
//! o_t   = Σ_h Σ_{s≤t} A_{t,s}·v_s        A = softmax(q_t·k_s/√d_k), causal
//! x     = x + W_o·o + b_o
//! m     = LN2(x)
//! x     = x + W_2·gelu(W_1·m + b_1) + b_2
//! p(token) = softmax(E·LN_f(x))          E is the token table, tied
//! ```
//!
//! Every one of those lines is a declaration in this file, and the declarations' pays add up to
//! `8V + log2(256)`, which is the model term of `J`. Nothing is counted: `V` is the bytes every tensor
//! and its scale takes, `M` is the vocabulary the read chooses among, and `H` is the cross-entropy in
//! bits divided by the eight bits a token carries, so the number is bits a bit and it is comparable with
//! the map's and the bigram's on the same text.
//!
//! **The grain is the tensor's own, and the scale is store.** A transformer weight is `0.02` and the map's
//! weights are `0.5`; a fixed `1/8` grain, which is what the map is written at, rounds every weight here
//! to zero. So a tensor is written as one byte a weight at a scale it carries, `scale = max|w|/127`, and
//! the scale is eight bytes of the store: `V` counts it and the `STORE` line prints both halves. The
//! quantisation is measured the way the map's is - `H trained` before the grain and `H after` on the
//! store the file holds - so the cost of the grain is a line and not a claim.
//!
//! **Depth is bought here and it is not derived.** In the latent model one map is applied `T` times and
//! the depth is `(8V + log2 M)/n`, a division. A block here carries its own rows, so a layer is store and
//! the law asks the question the other way round: what `N` does this layer have to be measured on to pay
//! for itself. The run prints that threshold, and the answer is why the shape is chosen by the corpus
//! rather than by taste.

#![allow(clippy::type_complexity)]

use crate::latent::splitmix64;
use crate::token::{Tokenizer, VOCAB};
use crate::BITS;

/// The variance floor of a layer norm. It is a constant of the arithmetic and not a number the model
/// learns: a position whose values are all equal has no direction, and the floor is what keeps the
/// division finite instead of the run.
pub const EPS: f64 = 1e-5;

/// The bytes a tensor's scale takes: one `f64`, and it is store the price counts.
pub const SCALE: usize = 8;

/// **The bytes a store file spends before its first weight.** The magic, the six words of shape, and the word
/// that counts the tensors - the header `src/int8.rs` writes, counted in `V` because a store that leaves its
/// own header out of its price is a store that is cheaper on paper than on disk.
pub const STORE_HEADER: usize = 70;

/// **The bytes a container spends around one section**: its magic, its count, and the section's name length,
/// name and length. `V` is the container's length, so these are part of the price of every model that ships.
pub const CONTAINER_HEADER: usize = 15 + 8 + 8 + 7 + 8;

/// The width of the draw a fresh weight is initialised from.
pub const INIT_STD: f64 = 0.02;

/// Adam's first moment's decay.
pub const ADAM_BETA1: f64 = 0.9;
/// Adam's second moment's decay.
pub const ADAM_BETA2: f64 = 0.999;
/// The floor inside Adam's square root.
pub const ADAM_EPS: f64 = 1e-8;
/// The share of the peak rate the cosine schedule ends at.
pub const RATE_FLOOR: f64 = 0.1;

/// The address space one tensor owns. A parameter keeps the draw its own address gives it, so a change of
/// shape does not shift the numbers a comparison is standing on.
const TENSOR_STRIDE: u64 = 1 << 32;

/// **The shape of the model.** Width, depth, heads, the feed-forward's width and the context the
/// attention reads, and the vocabulary the tokenizer fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ff: usize,
    pub ctx: usize,
    /// How a position is told apart from another one.
    pub pos: Pos,
}

/// **Where the position information comes from.** `Learned` is a table the walk fits, `ctx·d` weights of the
/// store. `SixthRoot` generates it: the entry for position `p` and dimension pair `j` is `omega^((j+1)·p)` with
/// `omega` a sixth root of unity, so the table costs no stored bits at all - both ends compute it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pos {
    Learned,
    SixthRoot,
}

impl Pos {
    pub fn name(self) -> &'static str {
        match self {
            Pos::Learned => "learned",
            Pos::SixthRoot => "sixth root",
        }
    }

    /// The weight a generated table puts at `row · d + col`, or `None` when the table is learned.
    pub fn value(self, row: usize, col: usize) -> Option<f64> {
        match self {
            Pos::Learned => None,
            Pos::SixthRoot => {
                let angle = std::f64::consts::PI / 3.0 * ((col / 2 + 1) * row) as f64;
                Some(if col % 2 == 0 { angle.cos() } else { angle.sin() })
            }
        }
    }
}

impl Config {
    /// A shape, refused if a head does not divide the width or a dimension is zero: a shape that cannot be
    /// built is a red at the constructor rather than a panic inside a matmul.
    pub fn new(d: usize, layers: usize, heads: usize, ff: usize, ctx: usize) -> Config {
        assert!(d > 0 && layers > 0 && heads > 0 && ff > 0 && ctx > 1, "a shape with a zero is not a shape");
        assert!(d.is_multiple_of(heads), "d {d} is not divisible by {heads} heads");
        Config { vocab: VOCAB, d, layers, heads, ff, ctx, pos: Pos::Learned }
    }

    /// The width one head reads: `d/heads`.
    pub fn dk(&self) -> usize {
        self.d / self.heads
    }

    /// The weights the shape carries that the store has to write down: everything, but not a table the two
    /// ends can generate.
    pub fn stored_weights(&self) -> usize {
        self.weights() - if self.pos == Pos::Learned { 0 } else { self.ctx * self.d }
    }

    /// The weights the shape carries, without the scales.
    pub fn weights(&self) -> usize {
        self.vocab * self.d
            + self.ctx * self.d
            + self.layers * (9 * self.d + 4 * self.d * self.d + self.ff + 2 * self.ff * self.d)
            + 2 * self.d
    }

    /// The tensors the shape carries: the two tables, twelve a block, and the final norm's two.
    pub fn tensors(&self) -> usize {
        4 + 12 * self.layers
    }

    /// The payload in bytes: every weight, and eight bytes of scale for every tensor.
    pub fn payload(&self) -> usize {
        self.stored_weights() + SCALE * self.stored_tensors()
    }

    /// The tensors the store writes: a generated position table is not one of them.
    pub fn stored_tensors(&self) -> usize {
        self.tensors() - if self.pos == Pos::Learned { 0 } else { 1 }
    }

    /// **`V`: the length of what ships.** The weights are a section of a shipped file: the container's own
    /// header, and then the smaller of the store's file and its order-0 Huffman form - a store that can be
    /// written shorter is written shorter, so the shorter one is what is carried and what is priced. Pricing
    /// the payload alone was the same error as pricing a parameter count, one order smaller; pricing the store
    /// without the container it ships in was that error again.
    ///
    /// **The decoder is not in `V`.** The program that reads the code is the same program for every model in a
    /// comparison, so it is a constant that cancels in every difference and is not part of any single model's
    /// description. Its table is charged - it is in the file - and the code is not.
    pub fn bytes(&self) -> usize {
        CONTAINER_HEADER + STORE_HEADER + self.payload()
    }
}

/// **One block.** Two norms, the attention's four rows and the feed-forward's four, and nothing else.
#[derive(Clone, Debug)]
pub struct Block {
    pub ln1_g: Vec<f64>,
    pub ln1_b: Vec<f64>,
    pub wqkv: Vec<f64>,
    pub bqkv: Vec<f64>,
    pub wo: Vec<f64>,
    pub bo: Vec<f64>,
    pub ln2_g: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
}

/// **The model: the tables, the blocks, and the last norm.** Nothing else is a parameter.
#[derive(Clone, Debug)]
pub struct Net {
    pub cfg: Config,
    pub tok: Vec<f64>,
    pub pos: Vec<f64>,
    pub blocks: Vec<Block>,
    pub lnf_g: Vec<f64>,
    pub lnf_b: Vec<f64>,
}

/// One number in `[0, 1)` at an address, from the seed and the address alone.
fn uniform(seed: u64, at: u64) -> f64 {
    (splitmix64(seed, at) >> 11) as f64 / (1u64 << 53) as f64
}

/// One draw from a standard normal at an address, by the Box-Muller transform of two uniforms at two
/// addresses in the same tensor's space.
fn gauss(seed: u64, at: u64) -> f64 {
    let u1 = uniform(seed, at).max(1e-12);
    let u2 = uniform(seed, at + (TENSOR_STRIDE / 2));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Fill a tensor from the normal at its own address, scaled by `std`.
fn fill(values: &mut [f64], seed: u64, id: usize, std: f64) {
    let base = id as u64 * TENSOR_STRIDE;
    for (i, value) in values.iter_mut().enumerate() {
        *value = gauss(seed, base + i as u64) * std;
    }
}

/// One tensor, drawn at its own address and in the order the tensors are listed.
fn tensor(len: usize, seed: u64, id: &mut usize, std: f64) -> Vec<f64> {
    let mut values = vec![0.0; len];
    fill(&mut values, seed, *id, std);
    *id += 1;
    values
}

/// One tensor that starts at one, for a norm's gain.
fn ones(len: usize, seed: u64, id: &mut usize) -> Vec<f64> {
    let mut values = tensor(len, seed, id, 0.0);
    values.fill(1.0);
    values
}

impl Net {
    /// **A fresh model.** The tables and the attention's rows are `0.02` wide, the projections that write
    /// into the residual stream are divided by `√(2·layers)` so the stream does not grow with depth, the
    /// norms start at gain one and bias zero, and every bias starts at zero.
    pub fn new(cfg: Config, seed: u64) -> Net {
        let d = cfg.d;
        let ff = cfg.ff;
        let residual = INIT_STD / ((2 * cfg.layers) as f64).sqrt();
        let mut id = 0usize;
        let tok = tensor(cfg.vocab * d, seed, &mut id, INIT_STD);
        let mut pos = tensor(cfg.ctx * d, seed, &mut id, INIT_STD);
        if cfg.pos == Pos::SixthRoot {
            for row in 0..cfg.ctx {
                for col in 0..d {
                    pos[row * d + col] = cfg.pos.value(row, col).unwrap_or(0.0);
                }
            }
        }
        let mut blocks = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            let ln1_g = ones(d, seed, &mut id);
            let ln1_b = tensor(d, seed, &mut id, 0.0);
            let wqkv = tensor(3 * d * d, seed, &mut id, INIT_STD);
            let bqkv = tensor(3 * d, seed, &mut id, 0.0);
            let wo = tensor(d * d, seed, &mut id, residual);
            let bo = tensor(d, seed, &mut id, 0.0);
            let ln2_g = ones(d, seed, &mut id);
            let ln2_b = tensor(d, seed, &mut id, 0.0);
            let w1 = tensor(ff * d, seed, &mut id, INIT_STD);
            let b1 = tensor(ff, seed, &mut id, 0.0);
            let w2 = tensor(d * ff, seed, &mut id, residual);
            let b2 = tensor(d, seed, &mut id, 0.0);
            blocks.push(Block { ln1_g, ln1_b, wqkv, bqkv, wo, bo, ln2_g, ln2_b, w1, b1, w2, b2 });
        }
        let lnf_g = ones(d, seed, &mut id);
        let lnf_b = tensor(d, seed, &mut id, 0.0);
        Net { cfg, tok, pos, blocks, lnf_g, lnf_b }
    }

    /// The store in bytes: the weights the shape carries plus the scales.
    pub fn bytes(&self) -> usize {
        let store = crate::int8::Int8Store::from_net(self);
        let file = store.encode();
        let packed = crate::int8::huffman_encode(&file);
        CONTAINER_HEADER + file.len().min(packed.len())
    }

    /// The payload in bytes: the weights and their scales, without the header the file carries.
    pub fn payload(&self) -> usize {
        self.cfg.payload()
    }

    /// The store in bits: `8V`.
    pub fn store_bits(&self) -> f64 {
        8.0 * self.bytes() as f64
    }

    /// **Every tensor, in one order.** The order is the order the model was built in, and the optimiser
    /// and the file both read it: a tensor that moved in the list would be a checkpoint that loads into
    /// the wrong shape and a gradient that lands on the wrong row.
    pub fn tensors(&self) -> Vec<&Vec<f64>> {
        let mut out: Vec<&Vec<f64>> = Vec::with_capacity(self.cfg.tensors());
        out.push(&self.tok);
        out.push(&self.pos);
        for b in self.blocks.iter() {
            out.push(&b.ln1_g);
            out.push(&b.ln1_b);
            out.push(&b.wqkv);
            out.push(&b.bqkv);
            out.push(&b.wo);
            out.push(&b.bo);
            out.push(&b.ln2_g);
            out.push(&b.ln2_b);
            out.push(&b.w1);
            out.push(&b.b1);
            out.push(&b.w2);
            out.push(&b.b2);
        }
        out.push(&self.lnf_g);
        out.push(&self.lnf_b);
        out
    }

    /// The same tensors, writable, in the same order.
    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out: Vec<&mut Vec<f64>> = Vec::with_capacity(self.cfg.tensors());
        out.push(&mut self.tok);
        out.push(&mut self.pos);
        for b in self.blocks.iter_mut() {
            out.push(&mut b.ln1_g);
            out.push(&mut b.ln1_b);
            out.push(&mut b.wqkv);
            out.push(&mut b.bqkv);
            out.push(&mut b.wo);
            out.push(&mut b.bo);
            out.push(&mut b.ln2_g);
            out.push(&mut b.ln2_b);
            out.push(&mut b.w1);
            out.push(&mut b.b1);
            out.push(&mut b.w2);
            out.push(&mut b.b2);
        }
        out.push(&mut self.lnf_g);
        out.push(&mut self.lnf_b);
        out
    }

    /// **The store the file holds.** One byte a weight at the tensor's own scale, `max|w|/127`, and the
    /// scale is what the price counts. The weights are written back as the numbers that byte decodes to,
    /// so `H after` is the model the file would run and not the model training last touched.
    /// **The grain, as a number of levels.** `levels = 256` is the byte this tree has always written: a
    /// weight at `max|w|/127`. `levels = 4` is two bits a weight, four values spread over the tensor's own
    /// range at `2·max/(levels-1)`, so the extremes are kept and the middle is coarse. The store is
    /// `ceil(values·log2(levels)/8)` bytes and `store_bits_at` prices it, so the question "does the saving
    /// beat the accuracy" is `J`'s and not an opinion.
    pub fn quantize_levels(&mut self, levels: usize) {
        assert!(levels >= 2, "a grain of {levels} levels has no grain");
        if levels >= 256 {
            self.quantize();
            return;
        }
        let half = (levels - 1) as f64 / 2.0;
        for tensor in self.tensors_mut() {
            let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if high == 0.0 {
                continue;
            }
            let step = 2.0 * high / (levels - 1) as f64;
            for value in tensor.iter_mut() {
                let index = (*value / step + half).round().clamp(0.0, (levels - 1) as f64);
                *value = (index - half) * step;
            }
        }
    }

    /// The store in bytes at a grain of `levels`: `ceil(values·log2(levels)/8)`, the scales, and the header.
    pub fn bytes_at(&self, levels: usize) -> usize {
        let bits = (levels as f64).log2().ceil() as usize;
        let values: usize = self.tensors().iter().map(|tensor| tensor.len()).sum();
        CONTAINER_HEADER + STORE_HEADER + (values * bits).div_ceil(8) + SCALE * self.tensors().len()
    }

    pub fn quantize(&mut self) {
        for tensor in self.tensors_mut() {
            let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if high == 0.0 {
                continue;
            }
            let scale = high / 127.0;
            for value in tensor.iter_mut() {
                *value = (*value / scale).round().clamp(-127.0, 127.0) * scale;
            }
        }
    }

    /// **Write the model to a text file**: the shape, the step the walk is on, every tensor in the order
    /// `tensors` names, and the optimiser's two moments. `{:?}` is the shortest decimal that reads back as
    /// the same `f64`, so a resumed run is the same run and not a rounded one.
    pub fn save(&self, path: &str, step: usize, adam: &Adam) -> std::io::Result<usize> {
        let mut out = String::new();
        out.push_str("labeed-transformer 1\n");
        out.push_str(&format!(
            "d {}\nlayers {}\nheads {}\nff {}\nctx {}\nvocab {}\nstep {}\n",
            self.cfg.d, self.cfg.layers, self.cfg.heads, self.cfg.ff, self.cfg.ctx, self.cfg.vocab, step
        ));
        let names = tensor_names(self.cfg.layers);
        for (name, tensor) in names.iter().zip(self.tensors().iter()) {
            out.push_str(&format!("tensor {name} {}\n", tensor.len()));
            for value in tensor.iter() {
                out.push_str(&format!("{value:?} "));
            }
            out.push('\n');
        }
        for (prefix, moments) in [("m", &adam.m), ("v", &adam.v)] {
            for (name, tensor) in names.iter().zip(moments.iter()) {
                out.push_str(&format!("adam {prefix}.{name} {}\n", tensor.len()));
                for value in tensor.iter() {
                    out.push_str(&format!("{value:?} "));
                }
                out.push('\n');
            }
        }
        out.push_str(&format!("adam t {}\n", adam.t));
        std::fs::write(path, &out)?;
        Ok(out.len())
    }

    /// Read a model back: the shape, the step, the tensors, and the optimiser the walk was using.
    pub fn load(path: &str) -> std::io::Result<(Net, usize, Adam)> {
        let text = std::fs::read_to_string(path)?;
        let mut fields = text.split_whitespace();
        if fields.next() != Some("labeed-transformer") || fields.next() != Some("1") {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a labeed transformer file"));
        }
        let mut header = [0usize; 7];
        let mut names: Vec<String> = Vec::new();
        let mut tensors: Vec<Vec<f64>> = Vec::new();
        let mut moments_m: Vec<Vec<f64>> = Vec::new();
        let mut moments_v: Vec<Vec<f64>> = Vec::new();
        let mut adam_t = 0usize;
        let read = |fields: &mut std::str::SplitWhitespace, len: usize| -> Vec<f64> {
            let mut values = vec![0.0; len];
            for value in values.iter_mut() {
                *value = fields.next().unwrap_or("0").parse().unwrap_or(0.0);
            }
            values
        };
        while let Some(key) = fields.next() {
            match key {
                "d" => header[0] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "layers" => header[1] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "heads" => header[2] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "ff" => header[3] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "ctx" => header[4] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "vocab" => header[5] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "step" => header[6] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "tensor" => {
                    let name = fields.next().unwrap_or("").to_string();
                    let len: usize = fields.next().unwrap_or("0").parse().unwrap_or(0);
                    names.push(name);
                    tensors.push(read(&mut fields, len));
                }
                "adam" => {
                    let name = fields.next().unwrap_or("").to_string();
                    if name == "t" {
                        adam_t = fields.next().unwrap_or("0").parse().unwrap_or(0);
                    } else {
                        let len: usize = fields.next().unwrap_or("0").parse().unwrap_or(0);
                        let values = read(&mut fields, len);
                        if name.starts_with("m.") {
                            moments_m.push(values);
                        } else {
                            moments_v.push(values);
                        }
                    }
                }
                _ => {}
            }
        }
        let expected = tensor_names(header[1]);
        if names != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("the file names {} tensors and the shape needs {}", names.len(), expected.len()),
            ));
        }
        let cfg = Config::new(header[0], header[1], header[2], header[3], header[4]);
        if cfg.vocab != header[5] {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "the vocabulary moved"));
        }
        let mut net = Net::new(cfg, 0);
        {
            let mut targets = net.tensors_mut();
            for (at, values) in tensors.into_iter().enumerate() {
                if targets[at].len() != values.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("tensor {at} is {} numbers in the file and {} in the shape", values.len(), targets[at].len()),
                    ));
                }
                *targets[at] = values;
            }
        }
        let mut adam = Adam::new(&net.tensors());
        if moments_m.len() == adam.m.len() && moments_v.len() == adam.v.len() {
            adam.m = moments_m;
            adam.v = moments_v;
        }
        adam.t = adam_t;
        Ok((net, header[6], adam))
    }
}

/// The tensors' names, in the order `tensors` returns them: the two tables, twelve a block, the last norm.
pub fn tensor_names(layers: usize) -> Vec<String> {
    let mut names = vec!["tok".to_string(), "pos".to_string()];
    for layer in 0..layers {
        for part in [
            "ln1_g", "ln1_b", "wqkv", "bqkv", "wo", "bo", "ln2_g", "ln2_b", "w1", "b1", "w2", "b2",
        ] {
            names.push(format!("l{layer}.{part}"));
        }
    }
    names.push("lnf_g".to_string());
    names.push("lnf_b".to_string());
    names
}

/// A layer norm's output, the direction it read, and the inverse deviation it read it at.
pub fn norm(x: &[f64], g: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + EPS).sqrt();
    let hat: Vec<f64> = x.iter().map(|v| (v - mean) * inv).collect();
    let y = (0..x.len()).map(|i| g[i] * hat[i] + b[i]).collect();
    (y, hat, inv)
}

/// The backward pass of a layer norm, added into `dx`, with the gain's and the bias's gradients collected.
pub fn norm_back(dy: &[f64], hat: &[f64], inv: f64, g: &[f64], dg: &mut [f64], db: &mut [f64], dx: &mut [f64]) {
    let n = hat.len() as f64;
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    let mut dxhat = vec![0.0; hat.len()];
    for i in 0..hat.len() {
        dxhat[i] = dy[i] * g[i];
        sum += dxhat[i];
        sum2 += dxhat[i] * hat[i];
        dg[i] += dy[i] * hat[i];
        db[i] += dy[i];
    }
    for i in 0..hat.len() {
        dx[i] += inv / n * (n * dxhat[i] - sum - hat[i] * sum2);
    }
}

/// The gelu, in the tanh form: `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
pub fn gelu(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// The gelu's derivative, written out rather than differenced.
pub fn gelu_grad(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let t = (c * (x + 0.044715 * x * x * x)).tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)
}

/// One row of `w` times `v`, plus `b`, written into `out`.
pub fn row_into(w: &[f64], rows: usize, cols: usize, v: &[f64], b: &[f64], out: &mut [f64]) {
    for i in 0..rows {
        let mut acc = b[i];
        for j in 0..cols {
            acc += w[i * cols + j] * v[j];
        }
        out[i] = acc;
    }
}

/// **What is left out, for the balance to be measured.** A step's earn is the model with the step and the
/// model without it, so the ablation is the step removed and everything else the same model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ablate {
    None,
    Token,
    Attention,
    Ffn,
    Norm,
    /// **The activation replaced by the identity**, so the feed-forward is `W_2·W_1·LN2(m) + b` and the block
    /// is linear. The nonlinearity costs no bits to describe - it is a function, not a store - so `H` and `J`
    /// price the linear part, and this arm is what says how much of the read the nonlinearity was carrying.
    ActIdentity,
    /// **The attention's shares held at the first layer's.** `A = softmax(QK^T/scale)` is computed once, from
    /// the input the first layer reads, and every later layer reuses it, so each layer is exactly linear in `V`
    /// and the input-dependence of the mixing is separated from the mixing itself.
    FrozenAttention,
    /// **Both of the above in one model**: the activation is the identity and the shares are held. It removes
    /// two nonlinearities and not all of them - the normalisation is still there - so it is not a linear model.
    Both,
    /// **Everything that bends removed**: the normalisation, the activation and the input-dependence of the
    /// shares, so the forward pass is linear in its input and `J·dx` is exactly `f(x+dx)-f(x)` for any `dx`.
    Linear,
}

/// **Which arm replaces the activation with the identity.**
fn act_identity(ablate: Ablate) -> bool {
    matches!(ablate, Ablate::ActIdentity | Ablate::Both | Ablate::Linear)
}

/// **Which arm holds the attention's shares at the first layer's.**
fn frozen_shares(ablate: Ablate) -> bool {
    matches!(ablate, Ablate::FrozenAttention | Ablate::Both | Ablate::Linear)
}

/// **Which arm takes the normalisation out.** A norm is a division by the row's own scale, so it is the one
/// nonlinearity left when the other two are removed, and `Linear` is the only arm that removes it.
fn no_norm(ablate: Ablate) -> bool {
    matches!(ablate, Ablate::Norm | Ablate::Linear)
}

/// One block's forward state, everything the backward pass reads back.
#[derive(Clone, Debug)]
pub struct LayerTrace {
    pub ln1: Vec<Vec<f64>>,
    pub hat1: Vec<Vec<f64>>,
    pub inv1: Vec<f64>,
    pub qkv: Vec<Vec<f64>>,
    /// `attn[t][h][s]`: the share position `t` gave position `s` in head `h`, zero where the mask is.
    pub attn: Vec<Vec<Vec<f64>>>,
    pub o: Vec<Vec<f64>>,
    pub mid: Vec<Vec<f64>>,
    pub ln2: Vec<Vec<f64>>,
    pub hat2: Vec<Vec<f64>>,
    pub inv2: Vec<f64>,
    pub pre: Vec<Vec<f64>>,
    pub act: Vec<Vec<f64>>,
}

/// The forward pass, kept.
#[derive(Clone, Debug)]
pub struct Trace {
    pub x: Vec<Vec<f64>>,
    pub xf: Vec<Vec<f64>>,
    pub hatf: Vec<Vec<f64>>,
    pub invf: Vec<f64>,
    pub logits: Vec<Vec<f64>>,
    pub p: Vec<Vec<f64>>,
    pub layers: Vec<LayerTrace>,
}

/// **One forward pass.** `tokens` is at most `ctx` long, `ablate` removes one step and leaves the rest of
/// the model where it was.
pub fn forward_with(net: &Net, tokens: &[u16], ablate: Ablate) -> Trace {
    forward_seq(net, &[], tokens, ablate)
}

/// **One forward pass over a memory and a run of tokens.** The memory rows come first and carry no position
/// from the table: they are the pyramid's latents, and a latent is not a place in the text. The tokens carry
/// their positions, the attention is causal over the whole sequence, so a token reads the memory and every
/// token before it, and the memory reads only itself.
pub fn forward_seq(net: &Net, mem: &[Vec<f64>], tokens: &[u16], ablate: Ablate) -> Trace {
    forward_seq_alpha(net, mem, tokens, ablate, 1.0)
}

/// **The blend: `A = (1 - alpha)·uniform + alpha·softmax`.** `alpha = 1` is the model this tree has always
/// had and `alpha = 0` is a read that gives every state it attends the same share, which is what the dimension
/// law's scale drives the softmax to and what the map's own ablation measured as better than the learned
/// shares. The blend is one number between the two, and the run that sweeps it is the one that says where the
/// middle is.
pub fn forward_blend(net: &Net, tokens: &[u16], ablate: Ablate, alpha: f64) -> Trace {
    forward_seq_alpha(net, &[], tokens, ablate, alpha)
}

pub fn forward_seq_alpha(net: &Net, mem: &[Vec<f64>], tokens: &[u16], ablate: Ablate, alpha: f64) -> Trace {
    assert!(
        !tokens.is_empty() && tokens.len() <= net.cfg.ctx,
        "a sequence of {} tokens does not fit a context of {}",
        tokens.len(),
        net.cfg.ctx
    );
    let x = inputs(net, mem, tokens, ablate);
    forward_x(net, x, ablate, alpha)
}

/// **The input the stack reads**: the memory rows, then the tokens' embeddings and their positions.
pub fn inputs(net: &Net, mem: &[Vec<f64>], tokens: &[u16], ablate: Ablate) -> Vec<Vec<f64>> {
    let d = net.cfg.d;
    let t_len = mem.len() + tokens.len();
    let mut x: Vec<Vec<f64>> = Vec::with_capacity(t_len);
    for row in mem.iter() {
        assert_eq!(row.len(), d, "a memory row of {} values is not a state of {d}", row.len());
        x.push(row.clone());
    }
    for t in 0..tokens.len() {
        let mut row = vec![0.0; d];
        if ablate != Ablate::Token {
            let at = tokens[t] as usize * d;
            row[..d].copy_from_slice(&net.tok[at..at + d]);
        }
        for i in 0..d {
            row[i] += net.pos[t * d + i];
        }
        x.push(row);
    }

    x
}

/// **A forward pass from an input already built**, so a caller can perturb it.
pub fn forward_x(net: &Net, mut x: Vec<Vec<f64>>, ablate: Ablate, alpha: f64) -> Trace {
    let cfg = net.cfg;
    let d = cfg.d;
    let heads = cfg.heads;
    let dk = cfg.dk();
    let scale = 1.0 / (dk as f64).sqrt();
    let t_len = x.len();
    let mut layers: Vec<LayerTrace> = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let blk = &net.blocks[l];
        let mut ln1 = vec![vec![0.0; d]; t_len];
        let mut hat1 = vec![vec![0.0; d]; t_len];
        let mut inv1 = vec![0.0; t_len];
        for t in 0..t_len {
            if no_norm(ablate) {
                ln1[t] = x[t].clone();
                hat1[t] = x[t].clone();
                inv1[t] = 1.0;
            } else {
                let (y, hat, inv) = norm(&x[t], &blk.ln1_g, &blk.ln1_b);
                ln1[t] = y;
                hat1[t] = hat;
                inv1[t] = inv;
            }
        }
        let mut qkv = vec![vec![0.0; 3 * d]; t_len];
        for t in 0..t_len {
            row_into(&blk.wqkv, 3 * d, d, &ln1[t], &blk.bqkv, &mut qkv[t]);
        }
        let mut attn = vec![vec![vec![0.0; t_len]; heads]; t_len];
        let mut o = vec![vec![0.0; d]; t_len];
        if frozen_shares(ablate) && !layers.is_empty() {
            // **The shares of the first layer, held.** The values are the current layer's, so the layer is a
            // fixed linear mix of them and not a mix that depends on the input it is reading.
            attn = layers[0].attn.clone();
            for t in 0..t_len {
                for h in 0..heads {
                    let off = h * dk;
                    for s in 0..=t {
                        let share = attn[t][h][s];
                        for i in 0..dk {
                            o[t][off + i] += share * qkv[s][2 * d + off + i];
                        }
                    }
                }
            }
        } else if ablate != Ablate::Attention {
            for t in 0..t_len {
                for h in 0..heads {
                    let off = h * dk;
                    let mut scores = vec![f64::NEG_INFINITY; t_len];
                    let mut high = f64::NEG_INFINITY;
                    for s in 0..=t {
                        let mut acc = 0.0;
                        for i in 0..dk {
                            acc += qkv[t][off + i] * qkv[s][d + off + i];
                        }
                        let score = acc * scale;
                        scores[s] = score;
                        if score > high {
                            high = score;
                        }
                    }
                    let mut total = 0.0;
                    for s in 0..=t {
                        scores[s] = (scores[s] - high).exp();
                        total += scores[s];
                    }
                    // The blend: the softmax's share against the share every attended state gets when the read
                    // does not choose. `alpha = 1` is the softmax alone and the line above is the same number.
                    let uniform = 1.0 / (t + 1) as f64;
                    for s in 0..=t {
                        attn[t][h][s] = alpha * (scores[s] / total) + (1.0 - alpha) * uniform;
                    }
                    for s in 0..=t {
                        let share = attn[t][h][s];
                        for i in 0..dk {
                            o[t][off + i] += share * qkv[s][2 * d + off + i];
                        }
                    }
                }
            }
        }
        let mut mid = vec![vec![0.0; d]; t_len];
        for t in 0..t_len {
            let mut row = x[t].clone();
            if ablate != Ablate::Attention {
                for i in 0..d {
                    let mut acc = blk.bo[i];
                    for j in 0..d {
                        acc += blk.wo[i * d + j] * o[t][j];
                    }
                    row[i] += acc;
                }
            }
            mid[t] = row;
        }
        let mut ln2 = vec![vec![0.0; d]; t_len];
        let mut hat2 = vec![vec![0.0; d]; t_len];
        let mut inv2 = vec![0.0; t_len];
        for t in 0..t_len {
            if no_norm(ablate) {
                ln2[t] = mid[t].clone();
                hat2[t] = mid[t].clone();
                inv2[t] = 1.0;
            } else {
                let (y, hat, inv) = norm(&mid[t], &blk.ln2_g, &blk.ln2_b);
                ln2[t] = y;
                hat2[t] = hat;
                inv2[t] = inv;
            }
        }
        let mut pre = vec![vec![0.0; cfg.ff]; t_len];
        let mut act = vec![vec![0.0; cfg.ff]; t_len];
        if ablate != Ablate::Ffn {
            for t in 0..t_len {
                row_into(&blk.w1, cfg.ff, d, &ln2[t], &blk.b1, &mut pre[t]);
                for f in 0..cfg.ff {
                    act[t][f] = if act_identity(ablate) { pre[t][f] } else { gelu(pre[t][f]) };
                }
            }
        }
        // The block's output is `mid` plus the feed-forward's write into the residual stream, and `mid`
        // is what the trace keeps: the norm's backward needs the vector the norm read, not the one the
        // block wrote after it.
        let mut out = mid.clone();
        for t in 0..t_len {
            if ablate != Ablate::Ffn {
                for i in 0..d {
                    let mut acc = blk.b2[i];
                    for f in 0..cfg.ff {
                        acc += blk.w2[i * cfg.ff + f] * act[t][f];
                    }
                    out[t][i] += acc;
                }
            }
        }
        x = out;
        layers.push(LayerTrace { ln1, hat1, inv1, qkv, attn, o, mid, ln2, hat2, inv2, pre, act });
    }

    let mut xf = vec![vec![0.0; d]; t_len];
    let mut hatf = vec![vec![0.0; d]; t_len];
    let mut invf = vec![0.0; t_len];
    for t in 0..t_len {
        if no_norm(ablate) {
            xf[t] = x[t].clone();
            hatf[t] = x[t].clone();
            invf[t] = 1.0;
        } else {
            let (y, hat, inv) = norm(&x[t], &net.lnf_g, &net.lnf_b);
            xf[t] = y;
            hatf[t] = hat;
            invf[t] = inv;
        }
    }
    let mut logits = vec![vec![0.0; cfg.vocab]; t_len];
    for t in 0..t_len {
        for v in 0..cfg.vocab {
            let mut acc = 0.0;
            for i in 0..d {
                acc += xf[t][i] * net.tok[v * d + i];
            }
            logits[t][v] = acc;
        }
    }
    let mut p = vec![vec![0.0; cfg.vocab]; t_len];
    for t in 0..t_len {
        let high = logits[t].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for v in 0..cfg.vocab {
            p[t][v] = (logits[t][v] - high).exp();
            total += p[t][v];
        }
        for v in 0..cfg.vocab {
            p[t][v] /= total;
        }
    }
    Trace { x, xf, hatf, invf, logits, p, layers }
}

/// A forward pass with nothing left out.
pub fn forward(net: &Net, tokens: &[u16]) -> Trace {
    forward_with(net, tokens, Ablate::None)
}

/// The bits one position costs, in bits a token: `-log2 p(target)`.
pub fn bits_at(trace: &Trace, t: usize, target: u16) -> f64 {
    let at = target as usize;
    assert!(at < trace.p[t].len(), "a target of {at} is outside a vocabulary of {}", trace.p[t].len());
    -trace.p[t][at].max(1e-12).log2()
}

/// One block's gradients, the same twelve tensors in the same order.
#[derive(Clone, Debug)]
pub struct BlockGrad {
    pub ln1_g: Vec<f64>,
    pub ln1_b: Vec<f64>,
    pub wqkv: Vec<f64>,
    pub bqkv: Vec<f64>,
    pub wo: Vec<f64>,
    pub bo: Vec<f64>,
    pub ln2_g: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
}

/// The gradient of the cross-entropy in bits, with respect to every tensor the model carries.
#[derive(Clone, Debug)]
pub struct Grad {
    pub tok: Vec<f64>,
    pub pos: Vec<f64>,
    pub blocks: Vec<BlockGrad>,
    pub lnf_g: Vec<f64>,
    pub lnf_b: Vec<f64>,
    /// `-log2 p`, averaged over the positions the pass read.
    pub loss: f64,
}

impl Grad {
    pub fn zeroed(net: &Net) -> Grad {
        let cfg = net.cfg;
        let d = cfg.d;
        let ff = cfg.ff;
        Grad {
            tok: vec![0.0; cfg.vocab * d],
            pos: vec![0.0; cfg.ctx * d],
            blocks: (0..cfg.layers)
                .map(|_| BlockGrad {
                    ln1_g: vec![0.0; d],
                    ln1_b: vec![0.0; d],
                    wqkv: vec![0.0; 3 * d * d],
                    bqkv: vec![0.0; 3 * d],
                    wo: vec![0.0; d * d],
                    bo: vec![0.0; d],
                    ln2_g: vec![0.0; d],
                    ln2_b: vec![0.0; d],
                    w1: vec![0.0; ff * d],
                    b1: vec![0.0; ff],
                    w2: vec![0.0; d * ff],
                    b2: vec![0.0; d],
                })
                .collect(),
            lnf_g: vec![0.0; d],
            lnf_b: vec![0.0; d],
            loss: 0.0,
        }
    }

    pub fn tensors(&self) -> Vec<&Vec<f64>> {
        let mut out: Vec<&Vec<f64>> = Vec::with_capacity(4 + 12 * self.blocks.len());
        out.push(&self.tok);
        out.push(&self.pos);
        for b in self.blocks.iter() {
            out.push(&b.ln1_g);
            out.push(&b.ln1_b);
            out.push(&b.wqkv);
            out.push(&b.bqkv);
            out.push(&b.wo);
            out.push(&b.bo);
            out.push(&b.ln2_g);
            out.push(&b.ln2_b);
            out.push(&b.w1);
            out.push(&b.b1);
            out.push(&b.w2);
            out.push(&b.b2);
        }
        out.push(&self.lnf_g);
        out.push(&self.lnf_b);
        out
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out: Vec<&mut Vec<f64>> = Vec::with_capacity(4 + 12 * self.blocks.len());
        out.push(&mut self.tok);
        out.push(&mut self.pos);
        for b in self.blocks.iter_mut() {
            out.push(&mut b.ln1_g);
            out.push(&mut b.ln1_b);
            out.push(&mut b.wqkv);
            out.push(&mut b.bqkv);
            out.push(&mut b.wo);
            out.push(&mut b.bo);
            out.push(&mut b.ln2_g);
            out.push(&mut b.ln2_b);
            out.push(&mut b.w1);
            out.push(&mut b.b1);
            out.push(&mut b.w2);
            out.push(&mut b.b2);
        }
        out.push(&mut self.lnf_g);
        out.push(&mut self.lnf_b);
        out
    }

    /// Add another pass's gradient into this one, tensor by tensor.
    pub fn add(&mut self, other: &Grad) {
        for (dst, src) in self.tensors_mut().into_iter().zip(other.tensors()) {
            for i in 0..dst.len() {
                dst[i] += src[i];
            }
        }
        self.loss += other.loss;
    }

    /// Divide every tensor by `n`, the batch the pass was accumulated over.
    pub fn scale(&mut self, n: f64) {
        for tensor in self.tensors_mut() {
            for value in tensor.iter_mut() {
                *value /= n;
            }
        }
        self.loss /= n;
    }
}

/// **One backward pass, written as the derivation is written.**
///
/// The readout's gradient carries `1/ln2` because the loss is in bits and not in nats, and it carries
/// `1/T` because the loss is the mean over the positions. Every layer is walked back in the order it was
/// walked forward: the residual adds the sublayer's gradient to the stream's, the norm's backward takes
/// the direction it kept, and the attention's softmax takes the share's deviation from the mean share.
pub fn backward(net: &Net, tokens: &[u16], targets: &[u16]) -> Grad {
    backward_seq(net, &[], tokens, targets).0
}

/// **One backward pass over a memory and a run of tokens.** The loss is the tokens', so the memory rows carry
/// no target; what they carry is the gradient the tokens' attention hands them, which is returned because the
/// encoder that produced them is the thing a joint walk would train.
pub fn backward_seq(net: &Net, mem: &[Vec<f64>], tokens: &[u16], targets: &[u16]) -> (Grad, Vec<Vec<f64>>) {
    let cfg = net.cfg;
    let d = cfg.d;
    let ff = cfg.ff;
    let heads = cfg.heads;
    let dk = cfg.dk();
    let scale = 1.0 / (dk as f64).sqrt();
    let m = mem.len();
    let t_len = m + tokens.len();
    assert_eq!(targets.len(), tokens.len(), "a pass has one target a token");
    let trace = forward_seq(net, mem, tokens, Ablate::None);
    let mut grad = Grad::zeroed(net);

    let inv_t = 1.0 / tokens.len() as f64;
    let mut loss = 0.0;
    let mut dlogits = vec![vec![0.0; cfg.vocab]; t_len];
    for t in 0..tokens.len() {
        let at = m + t;
        let target = targets[t] as usize;
        loss += bits_at(&trace, at, targets[t]);
        for v in 0..cfg.vocab {
            let y = if v == target { 1.0 } else { 0.0 };
            dlogits[at][v] = (trace.p[at][v] - y) * (inv_t / std::f64::consts::LN_2);
        }
    }
    grad.loss = loss * inv_t;

    // The readout, tied to the token table: the same tensor is read twice, once as the rows that make the
    // logits and once as the embedding the positions started from.
    let mut dxf = vec![vec![0.0; d]; t_len];
    for t in 0..t_len {
        for v in 0..cfg.vocab {
            let g = dlogits[t][v];
            if g == 0.0 {
                continue;
            }
            for i in 0..d {
                dxf[t][i] += g * net.tok[v * d + i];
                grad.tok[v * d + i] += g * trace.xf[t][i];
            }
        }
    }

    let mut dx = vec![vec![0.0; d]; t_len];
    for t in 0..t_len {
        norm_back(&dxf[t], &trace.hatf[t], trace.invf[t], &net.lnf_g, &mut grad.lnf_g, &mut grad.lnf_b, &mut dx[t]);
    }

    for l in (0..cfg.layers).rev() {
        let blk = &net.blocks[l];
        let lt = &trace.layers[l];
        let bg = &mut grad.blocks[l];

        // The feed-forward: `x = mid + W_2·gelu(W_1·LN2(mid) + b_1) + b_2`.
        let mut dmid = dx.clone();
        let mut dact = vec![vec![0.0; ff]; t_len];
        for t in 0..t_len {
            for i in 0..d {
                let g = dx[t][i];
                bg.b2[i] += g;
                for f in 0..ff {
                    bg.w2[i * ff + f] += g * lt.act[t][f];
                }
            }
            for f in 0..ff {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += dx[t][i] * blk.w2[i * ff + f];
                }
                dact[t][f] = acc;
            }
        }
        let mut dpre = vec![vec![0.0; ff]; t_len];
        for t in 0..t_len {
            for f in 0..ff {
                dpre[t][f] = dact[t][f] * gelu_grad(lt.pre[t][f]);
            }
        }
        let mut dln2 = vec![vec![0.0; d]; t_len];
        for t in 0..t_len {
            for f in 0..ff {
                bg.b1[f] += dpre[t][f];
                for i in 0..d {
                    bg.w1[f * d + i] += dpre[t][f] * lt.ln2[t][i];
                }
            }
            for i in 0..d {
                let mut acc = 0.0;
                for f in 0..ff {
                    acc += dpre[t][f] * blk.w1[f * d + i];
                }
                dln2[t][i] = acc;
            }
        }
        for t in 0..t_len {
            norm_back(&dln2[t], &lt.hat2[t], lt.inv2[t], &blk.ln2_g, &mut bg.ln2_g, &mut bg.ln2_b, &mut dmid[t]);
        }

        // The attention: `mid = x + W_o·o + b_o`, and `o` is the heads' shares of the values.
        let mut dxin = dmid.clone();
        let mut d_o = vec![vec![0.0; d]; t_len];
        for t in 0..t_len {
            for i in 0..d {
                let g = dmid[t][i];
                bg.bo[i] += g;
                for j in 0..d {
                    bg.wo[i * d + j] += g * lt.o[t][j];
                }
            }
            for j in 0..d {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += dmid[t][i] * blk.wo[i * d + j];
                }
                d_o[t][j] = acc;
            }
        }
        let mut dqkv = vec![vec![0.0; 3 * d]; t_len];
        for t in 0..t_len {
            for h in 0..heads {
                let off = h * dk;
                let mut dattn = vec![0.0; t_len];
                for s in 0..=t {
                    let mut acc = 0.0;
                    for i in 0..dk {
                        acc += d_o[t][off + i] * lt.qkv[s][2 * d + off + i];
                    }
                    dattn[s] = acc;
                    let share = lt.attn[t][h][s];
                    for i in 0..dk {
                        dqkv[s][2 * d + off + i] += share * d_o[t][off + i];
                    }
                }
                // The softmax: a share's gradient is the share times its deviation from the mean.
                let mut mean = 0.0;
                for s in 0..=t {
                    mean += lt.attn[t][h][s] * dattn[s];
                }
                for s in 0..=t {
                    let ds = lt.attn[t][h][s] * (dattn[s] - mean) * scale;
                    for i in 0..dk {
                        dqkv[t][off + i] += ds * lt.qkv[s][d + off + i];
                        dqkv[s][d + off + i] += ds * lt.qkv[t][off + i];
                    }
                }
            }
        }
        let mut dln1 = vec![vec![0.0; d]; t_len];
        for t in 0..t_len {
            for o in 0..3 * d {
                bg.bqkv[o] += dqkv[t][o];
                for i in 0..d {
                    bg.wqkv[o * d + i] += dqkv[t][o] * lt.ln1[t][i];
                }
            }
            for i in 0..d {
                let mut acc = 0.0;
                for o in 0..3 * d {
                    acc += dqkv[t][o] * blk.wqkv[o * d + i];
                }
                dln1[t][i] = acc;
            }
        }
        for t in 0..t_len {
            norm_back(&dln1[t], &lt.hat1[t], lt.inv1[t], &blk.ln1_g, &mut bg.ln1_g, &mut bg.ln1_b, &mut dxin[t]);
        }
        dx = dxin;
    }

    for t in 0..tokens.len() {
        let at = tokens[t] as usize * d;
        for i in 0..d {
            grad.tok[at + i] += dx[m + t][i];
            grad.pos[t * d + i] += dx[m + t][i];
        }
    }
    let dmem: Vec<Vec<f64>> = dx[..m].to_vec();
    (grad, dmem)
}

/// **`H` on a token stream, in bits a bit.** The stream is read in windows of `ctx`, each window predicting
/// the token after each of its positions, so every position is priced once and no position is priced twice.
pub fn bits_per_bit(net: &Net, tokens: &[u16], ablate: Ablate) -> (f64, usize) {
    let ctx = net.cfg.ctx;
    if tokens.len() < ctx + 1 {
        return (1.0, 0);
    }
    let mut bits = 0.0;
    let mut count = 0usize;
    let mut at = 0usize;
    while at + ctx < tokens.len() {
        let trace = forward_with(net, &tokens[at..at + ctx], ablate);
        for t in 0..ctx {
            bits += bits_at(&trace, t, tokens[at + t + 1]);
            count += 1;
        }
        at += ctx;
    }
    (bits / (count as f64 * BITS as f64), count)
}

/// **One draw from a distribution at a temperature**, which is what generation is: `temperature` below one
/// sharpens the distribution and above one flattens it, the weights are `p^(1/T)`, and the draw walks their
/// cumulative sum with a uniform from the seed. `temperature = 0` is the argmax, which is the limit of that
/// walk and not a second rule: the same seed is the same sample, at every temperature.
pub fn draw(p: &[f64], temperature: f64, seed: u64, at: u64) -> usize {
    let uniform = |at: u64| (crate::latent::splitmix64(seed, at) >> 11) as f64 / (1u64 << 53) as f64;
    if temperature <= 0.0 {
        let mut best = 0usize;
        for (id, chance) in p.iter().enumerate() {
            if *chance > p[best] {
                best = id;
            }
        }
        return best;
    }
    let weights: Vec<f64> = p.iter().map(|chance| chance.max(1e-12).powf(1.0 / temperature)).collect();
    let total: f64 = weights.iter().sum();
    let mut point = uniform(at) * total;
    for (id, weight) in weights.iter().enumerate() {
        point -= weight;
        if point <= 0.0 {
            return id;
        }
    }
    weights.len() - 1
}

/// `H` on a text, in bits a bit, with the tokenizer the model is read out over.
pub fn price_text(net: &Net, text: &[u8], ablate: Ablate) -> (f64, usize) {
    let tokens = Tokenizer.encode(text);
    bits_per_bit(net, &tokens, ablate)
}

/// The positions a price was taken over, in bits: eight a token.
pub fn positions(count: usize) -> usize {
    count * BITS
}

/// **The optimiser: AdamW, and it is a training constant and not a term in the price.** The first moment
/// smooths the step, the second scales it, the weight decay is decoupled from the gradient so it shrinks a
/// weight without pretending the text asked for it, and the global norm is clipped because a stack of
/// blocks multiplies a gradient by its own Jacobian at every layer.
#[derive(Clone, Debug)]
pub struct Adam {
    pub m: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    pub t: usize,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl Adam {
    /// The moments, one per tensor, in the order the model lists them. The optimiser is shape-agnostic:
    /// the transformer's tensors and the pyramid's are the same kind of thing to it.
    pub fn new(tensors: &[&Vec<f64>]) -> Adam {
        Adam {
            m: tensors.iter().map(|t| vec![0.0; t.len()]).collect(),
            v: tensors.iter().map(|t| vec![0.0; t.len()]).collect(),
            t: 0,
            beta1: ADAM_BETA1,
            beta2: ADAM_BETA2,
            eps: ADAM_EPS,
        }
    }

    /// One step, after the gradient has been accumulated over a batch.
    pub fn apply(&mut self, tensors: Vec<&mut Vec<f64>>, grad: &[&Vec<f64>], rate: f64, weight_decay: f64, clip: f64) {
        let mut norm = 0.0;
        for tensor in grad.iter() {
            for value in tensor.iter() {
                norm += value * value;
            }
        }
        norm = norm.sqrt();
        let scale = if norm > clip && norm > 0.0 { clip / norm } else { 1.0 };
        self.t += 1;
        let c1 = 1.0 - self.beta1.powi(self.t as i32);
        let c2 = 1.0 - self.beta2.powi(self.t as i32);
        for (k, tensor) in tensors.into_iter().enumerate() {
            for i in 0..tensor.len() {
                let g = grad[k][i] * scale;
                self.m[k][i] = self.beta1 * self.m[k][i] + (1.0 - self.beta1) * g;
                self.v[k][i] = self.beta2 * self.v[k][i] + (1.0 - self.beta2) * g * g;
                let mh = self.m[k][i] / c1;
                let vh = self.v[k][i] / c2;
                tensor[i] -= rate * (mh / (vh.sqrt() + self.eps) + weight_decay * tensor[i]);
            }
        }
    }
}

/// **The walk's schedule.** `total` is the length the rate's cosine is drawn over, `start` is the step the
/// checkpoint is on, and `warmup` is the steps the rate climbs before it starts to fall.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub steps: usize,
    pub batch: usize,
    pub rate: f64,
    pub warmup: usize,
    pub total: usize,
    pub start: usize,
    pub seed: u64,
    pub clip: f64,
    pub weight_decay: f64,
}

/// What one walk measured: the mean loss of its first and its last steps, in bits a token.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub first: f64,
    pub last: f64,
}

impl Schedule {
    /// The rate at a step: a line up to `warmup`, then a cosine down to a tenth of the peak.
    pub fn rate_at(&self, at: usize) -> f64 {
        if at < self.warmup {
            return self.rate * (at + 1) as f64 / self.warmup.max(1) as f64;
        }
        let span = (self.total.saturating_sub(self.warmup)).max(1) as f64;
        let phase = ((at - self.warmup) as f64 / span).min(1.0);
        self.rate * (RATE_FLOOR + (1.0 - RATE_FLOOR) * 0.5 * (1.0 + (std::f64::consts::PI * phase).cos()))
    }
}

/// **One walk: `steps` steps of `batch` windows, each window a random `ctx` of the text.** The offsets come
/// from the seed and the step's index, so a walk is the same walk twice and a resumed walk is the same walk
/// continued rather than a new one.
pub fn train(net: &mut Net, tokens: &[u16], schedule: &Schedule, adam: &mut Adam) -> Report {
    let ctx = net.cfg.ctx;
    let mut first = 0.0;
    let mut last = 0.0;
    let span = tokens.len().saturating_sub(ctx + 1);
    assert!(span > 0, "a text of {} tokens has no window of {ctx}", tokens.len());
    for step in 0..schedule.steps {
        let at = schedule.start + step;
        let mut grad = Grad::zeroed(net);
        for b in 0..schedule.batch {
            let offset = (splitmix64(schedule.seed, (at as u64) * 0x1_0000 + b as u64) % span as u64) as usize;
            let window = &tokens[offset..offset + ctx];
            let targets = &tokens[offset + 1..offset + ctx + 1];
            grad.add(&backward(net, window, targets));
        }
        grad.scale(schedule.batch as f64);
        let loss = grad.loss;
        adam.apply(net.tensors_mut(), &grad.tensors(), schedule.rate_at(at), schedule.weight_decay, schedule.clip);
        // **A generated position table is not trained.** Both ends compute it from the shape, so a step that
        // moved it would be a step the store could not reproduce; it is put back after every update.
        if net.cfg.pos != Pos::Learned {
            let cfg = net.cfg;
            let table = &mut net.tensors_mut()[1];
            for row in 0..cfg.ctx {
                for col in 0..cfg.d {
                    table[row * cfg.d + col] = cfg.pos.value(row, col).unwrap_or(0.0);
                }
            }
        }
        if step < 20 {
            first += loss;
        }
        if step + 20 >= schedule.steps {
            last += loss;
        }
    }
    let head = 20.min(schedule.steps) as f64;
    Report { first: first / head, last: last / head }
}

// **The declarations.** Every one names what it pays and what it earns, and the pays are the tensors the
// step owns: `8·(weights + 8)` a tensor, with the eight bytes the tensor's scale takes counted with it.

/// What the embedding step pays: the two tables and their scales.
pub fn pays_embed(net: &Net, _steps: usize) -> f64 {
    8.0 * (net.tok.len() + SCALE + net.pos.len() + SCALE) as f64
}

/// What the attention pays: the four rows a block, and their scales.
pub fn pays_attention(net: &Net, _steps: usize) -> f64 {
    let mut bytes = 0usize;
    for b in net.blocks.iter() {
        bytes += b.wqkv.len() + SCALE + b.bqkv.len() + SCALE + b.wo.len() + SCALE + b.bo.len() + SCALE;
    }
    8.0 * bytes as f64
}

/// What the feed-forward pays: the four rows a block, and their scales.
pub fn pays_ffn(net: &Net, _steps: usize) -> f64 {
    let mut bytes = 0usize;
    for b in net.blocks.iter() {
        bytes += b.w1.len() + SCALE + b.b1.len() + SCALE + b.w2.len() + SCALE + b.b2.len() + SCALE;
    }
    8.0 * bytes as f64
}

/// What the norms pay: six rows a block and the last norm's two, and their scales.
pub fn pays_norm(net: &Net, _steps: usize) -> f64 {
    let mut bytes = net.lnf_g.len() + SCALE + net.lnf_b.len() + SCALE;
    for b in net.blocks.iter() {
        bytes += b.ln1_g.len() + SCALE + b.ln1_b.len() + SCALE + b.ln2_g.len() + SCALE + b.ln2_b.len() + SCALE;
    }
    8.0 * bytes as f64
}

/// What the readout pays: the table is tied, so it adds no row, and the choice among the vocabulary is
/// `log2(256)` bits. It is the `M` of the price and not a fourth number.
pub fn pays_readout(net: &Net, _steps: usize) -> f64 {
    (net.cfg.vocab.max(1) as f64).log2()
}

/// What the embedding earns: the bits the text costs with the token table removed, less the bits it costs.
pub fn earn_embed(net: &Net, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = price_text(net, text, Ablate::Token);
    let (with, _) = price_text(net, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the attention earns: the model with the attention sublayer removed, less the model with it.
pub fn earn_attention(net: &Net, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = price_text(net, text, Ablate::Attention);
    let (with, _) = price_text(net, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the feed-forward earns: the model with the feed-forward removed, less the model with it.
pub fn earn_ffn(net: &Net, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = price_text(net, text, Ablate::Ffn);
    let (with, _) = price_text(net, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the norms earn: the model with every norm replaced by the identity, less the model with them.
pub fn earn_norm(net: &Net, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = price_text(net, text, Ablate::Norm);
    let (with, _) = price_text(net, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the readout earns: a coin costs one bit a position, and the readout is what is left of it.
pub fn earn_readout(net: &Net, text: &[u8], _steps: usize) -> f64 {
    let (with, n) = price_text(net, text, Ablate::None);
    positions(n) as f64 * (1.0 - with)
}

crate::step! {
    name: embed,
    model: crate::transformer::Net,
    formula: "x_t = tok[t] + pos[t]",
    reads: ["tok", "pos"],
    law: "fewest",
    pays: crate::transformer::pays_embed,
    earns: crate::transformer::earn_embed,
}

crate::step! {
    name: attention,
    model: crate::transformer::Net,
    formula: "o_t = sum_h sum_{s<=t} A_{t,s}*v_s, A = softmax(q_t.k_s/sqrt(d_k))",
    reads: ["W_qkv", "b_qkv", "W_o", "b_o", "x"],
    law: "state",
    pays: crate::transformer::pays_attention,
    earns: crate::transformer::earn_attention,
}

crate::step! {
    name: ffn,
    model: crate::transformer::Net,
    formula: "x = x + W_2*gelu(W_1*LN2(x) + b_1) + b_2",
    reads: ["W_1", "b_1", "W_2", "b_2"],
    law: "state",
    pays: crate::transformer::pays_ffn,
    earns: crate::transformer::earn_ffn,
}

crate::step! {
    name: norm,
    model: crate::transformer::Net,
    formula: "LN(x) = g*(x - mean(x))/sqrt(var(x) + eps) + b",
    reads: ["g", "b", "x"],
    law: "fewest",
    pays: crate::transformer::pays_norm,
    earns: crate::transformer::earn_norm,
}

crate::step! {
    name: readout,
    model: crate::transformer::Net,
    formula: "p(token) = softmax(E*LN_f(x)), E tied to the token table",
    reads: ["E", "x"],
    law: "state",
    pays: crate::transformer::pays_readout,
    earns: crate::transformer::earn_readout,
}

/// The five `STEP` lines, in the order the model runs them.
pub fn lines(net: &Net, text: &[u8]) -> Vec<String> {
    let ctx = net.cfg.ctx;
    vec![
        embed::line(net, text, ctx),
        attention::line(net, text, ctx),
        ffn::line(net, text, ctx),
        norm::line(net, text, ctx),
        readout::line(net, text, ctx),
    ]
}

/// The five balances, measured.
pub fn checks(net: &Net, text: &[u8]) -> Vec<crate::Balance> {
    let ctx = net.cfg.ctx;
    vec![
        embed::check(net, text, ctx),
        attention::check(net, text, ctx),
        ffn::check(net, text, ctx),
        norm::check(net, text, ctx),
        readout::check(net, text, ctx),
    ]
}
