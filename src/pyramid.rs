//! **The pyramid: a window read at fewer and fewer positions, and the decoder that reads it back.**
//!
//! A long input does not reach the transformer as a million raw bits. It reaches it as a small set of coarse
//! representations, and each level of the pyramid holds fewer positions than the one below it:
//!
//! ```text
//! level 0      the raw window, T bytes:            x_t = tok[b_t] + pos0[t]
//! level l      sizes[l] = ceil(sizes[l-1]/shrink): z_l = Cross(q_l, z_{l-1})
//! ...
//! level m      the context a transformer reads:    z_m, sizes[m] positions
//! ```
//!
//! and the decoder runs the same blocks backwards, from `z_m` to a reconstruction of the window:
//!
//! ```text
//! y_m = z_m
//! y_{l-1} = Cross(r_{l-1}, y_l)        for l = m .. 1
//! p(byte_t) = softmax(E·LN_f(y_0)[t])  E is the token table, tied
//! ```
//!
//! A `Cross` block is a query set and a source set: layer norm on each, `Q = W_q·LN(q) + b_q`,
//! `K = W_k·LN(src) + b_k`, `V = W_v·LN(src) + b_v`, multi-head attention from every query to every source
//! (no mask: the source is a memory, not a prefix), a residual write, then a norm and a feed-forward with
//! another residual write. Self-attention is the case where the queries are the source, and the transformer
//! in `transformer.rs` is the case where they are the tokens.
//!
//! **Every size is derived.** `sizes()` is the only place a level's position count is computed, from `ctx`
//! and `shrink`; the level count is `levels`; the widths come from `Config`. There is no literal shape in
//! the body of the model, and a run prints the sizes it walked.
//!
//! **The price is the same price.** `V` is every tensor and its scale, `8V` is bits, `M` is the vocabulary
//! the read chooses among, and the five declarations below pay for the whole store between them. What the
//! pyramid buys is a smaller `N` for the same text: the transformer reads `sizes[m]` positions instead of
//! `ctx`, and the run prints both.

#![allow(clippy::type_complexity)]

use crate::latent::splitmix64;
use crate::token::VOCAB;
use crate::transformer::{gelu, gelu_grad, norm, norm_back, row_into};
use crate::BITS;

/// The variance floor of a layer norm, the same number the transformer's norm uses.
pub const EPS: f64 = 1e-5;

/// The bytes a tensor's scale takes, the same accounting as the transformer's.
pub const SCALE: usize = 8;

/// The width of the draw a fresh weight is initialised from.
pub const INIT_STD: f64 = 0.02;

/// **The variance a fresh attention score is given.** A query and a key drawn at `INIT_STD` give a score of
/// `0.1` at `d = 64`, so the softmax is uniform and every latent is the mean of the whole level: a pool with
/// no position in it, which the decoder then answers from the position query alone. The projections that make
/// the scores are drawn at `SCORE_INIT/√d` instead, so the scores start with unit variance and the attention
/// is selective from the first step.
pub const SCORE_INIT: f64 = 1.0;

/// The address space one tensor owns.
const TENSOR_STRIDE: u64 = 1 << 32;

/// The tensors one `Cross` block carries: four norms' worth of gain and bias, four projections with their
/// biases, and the feed-forward's four rows.
pub const BLOCK_TENSORS: usize = 18;

/// **What pools between two levels.** `Mean` is the average of the `shrink` rows below a level's row, which is
/// content from the first step and has no store; `Attention` is a learned query table reading the level below,
/// which is a table the price counts and a symmetry the walk has to break.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Mean,
    Attention,
}

/// **The shape of the pyramid.** `ctx` is the window at level zero, `shrink` is how much shorter each level
/// is than the one below it, and `levels` is the most steps the pyramid may take; `sizes()` stops early if a
/// level would hold a single position, because a level above that holds nothing new.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    pub d: usize,
    pub heads: usize,
    pub ff: usize,
    pub ctx: usize,
    pub shrink: usize,
    pub levels: usize,
    pub pool: Pool,
    /// Whether the level-zero embedding is added to the decoder's output. It makes the copy one hop long,
    /// and it also hands the decoder the whole window, so a reconstruction measured with it on is not a
    /// measurement of what the latents carry.
    pub skip: bool,
    /// Whether a decoder row reads only the rows of the level above that it came from.
    pub route: bool,
}

impl Config {
    /// A shape, refused where it cannot be built: a head must divide the width, and a shrink of zero has no
    /// level above it. A shrink of one is the flat model: one level, the same number of positions.
    // The arguments are the shape's fields, one each: a struct of the same fields passed in and taken apart
    // again would be a second spelling of `Config`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(d: usize, heads: usize, ff: usize, ctx: usize, shrink: usize, levels: usize, pool: Pool, skip: bool, route: bool) -> Config {
        assert!(d > 0 && heads > 0 && ff > 0 && ctx > 1, "a shape with a zero is not a shape");
        assert!(d.is_multiple_of(heads), "d {d} is not divisible by {heads} heads");
        assert!(shrink > 0, "a shrink of zero is not a pyramid");
        assert!(levels > 0, "a pyramid of no levels is the flat model");
        Config { vocab: VOCAB, d, heads, ff, ctx, shrink, levels, pool, skip, route }
    }

    /// The width one head reads: `d/heads`.
    pub fn dk(&self) -> usize {
        self.d / self.heads
    }

    /// **The position count of every level, derived and not written.** Level 0 is the window; each level
    /// above it is the one below divided by `shrink` and rounded up, and the list stops at one position
    /// because a level above a single position holds nothing the level below does not.
    pub fn sizes(&self) -> Vec<usize> {
        let mut sizes = vec![self.ctx];
        for _ in 0..self.levels {
            let below = *sizes.last().expect("level zero is the window");
            let next = below.div_ceil(self.shrink).max(1);
            sizes.push(next);
            if next == 1 {
                break;
            }
        }
        sizes
    }

    /// The steps the pyramid takes: one fewer than the levels it walked.
    pub fn steps(&self) -> usize {
        self.sizes().len() - 1
    }

    /// The query tables the encoder carries: one a step under `Pool::Attention`, none under `Pool::Mean`.
    pub fn query_tables(&self) -> usize {
        match self.pool {
            Pool::Mean => 0,
            Pool::Attention => self.steps(),
        }
    }

    /// The weights of one `Cross` block, without its scales.
    pub fn block_weights(&self) -> usize {
        11 * self.d + 4 * self.d * self.d + self.ff + 2 * self.ff * self.d
    }

    /// The weights the shape carries, without the scales.
    pub fn weights(&self) -> usize {
        let mut weights = self.vocab * self.d + self.ctx * self.d;
        let sizes = self.sizes();
        for l in 1..sizes.len() {
            weights += self.block_weights();
            if self.pool == Pool::Attention {
                weights += sizes[l] * self.d;
            }
        }
        for l in 0..sizes.len() - 1 {
            weights += sizes[l] * self.d + self.block_weights();
        }
        weights + 2 * self.d + self.vocab * self.d
    }

    /// The tensors the shape carries: the two tables, a query table and a block a step in each direction,
    /// and the last norm's two.
    pub fn tensors(&self) -> usize {
        4 + 2 * self.steps() * BLOCK_TENSORS + self.query_tables() + self.steps() + 1
    }

    /// The store in bytes: every weight, and eight bytes of scale for every tensor.
    pub fn bytes(&self) -> usize {
        self.weights() + SCALE * self.tensors()
    }
}

/// **One cross-attention block.** The query side and the source side have their own norms, the four
/// projections are the block's, and the feed-forward is the transformer's.
#[derive(Clone, Debug)]
pub struct Block {
    pub ln_q_g: Vec<f64>,
    pub ln_q_b: Vec<f64>,
    pub ln_kv_g: Vec<f64>,
    pub ln_kv_b: Vec<f64>,
    pub wq: Vec<f64>,
    pub bq: Vec<f64>,
    pub wk: Vec<f64>,
    pub bk: Vec<f64>,
    pub wv: Vec<f64>,
    pub bv: Vec<f64>,
    pub wo: Vec<f64>,
    pub bo: Vec<f64>,
    pub ln2_g: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
}

/// One number in `[0, 1)` at an address, from the seed and the address alone.
fn uniform(seed: u64, at: u64) -> f64 {
    (splitmix64(seed, at) >> 11) as f64 / (1u64 << 53) as f64
}

/// One draw from a standard normal at an address.
fn gauss(seed: u64, at: u64) -> f64 {
    let u1 = uniform(seed, at).max(1e-12);
    let u2 = uniform(seed, at + TENSOR_STRIDE / 2);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn tensor(len: usize, seed: u64, id: &mut usize, std: f64) -> Vec<f64> {
    let base = *id as u64 * TENSOR_STRIDE;
    let mut values = vec![0.0; len];
    for (i, value) in values.iter_mut().enumerate() {
        *value = gauss(seed, base + i as u64) * std;
    }
    *id += 1;
    values
}

fn ones(len: usize, seed: u64, id: &mut usize) -> Vec<f64> {
    let mut values = tensor(len, seed, id, 0.0);
    values.fill(1.0);
    values
}

impl Block {
    fn new(cfg: &Config, seed: u64, id: &mut usize) -> Block {
        let d = cfg.d;
        let ff = cfg.ff;
        let residual = INIT_STD / ((2 * cfg.steps()) as f64).sqrt();
        Block {
            ln_q_g: ones(d, seed, id),
            ln_q_b: tensor(d, seed, id, 0.0),
            ln_kv_g: ones(d, seed, id),
            ln_kv_b: tensor(d, seed, id, 0.0),
            wq: tensor(d * d, seed, id, SCORE_INIT / (d as f64).sqrt()),
            bq: tensor(d, seed, id, 0.0),
            wk: tensor(d * d, seed, id, SCORE_INIT / (d as f64).sqrt()),
            bk: tensor(d, seed, id, 0.0),
            wv: tensor(d * d, seed, id, INIT_STD),
            bv: tensor(d, seed, id, 0.0),
            wo: tensor(d * d, seed, id, residual),
            bo: tensor(d, seed, id, 0.0),
            ln2_g: ones(d, seed, id),
            ln2_b: tensor(d, seed, id, 0.0),
            w1: tensor(ff * d, seed, id, INIT_STD),
            b1: tensor(ff, seed, id, 0.0),
            w2: tensor(d * ff, seed, id, residual),
            b2: tensor(d, seed, id, 0.0),
        }
    }

    /// The block's tensors, in the order the optimiser, the file and the gradient all use.
    fn tensors(&self) -> Vec<&Vec<f64>> {
        vec![
            &self.ln_q_g, &self.ln_q_b, &self.ln_kv_g, &self.ln_kv_b, &self.wq, &self.bq, &self.wk,
            &self.bk, &self.wv, &self.bv, &self.wo, &self.bo, &self.ln2_g, &self.ln2_b, &self.w1, &self.b1,
            &self.w2, &self.b2,
        ]
    }

    fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        vec![
            &mut self.ln_q_g, &mut self.ln_q_b, &mut self.ln_kv_g, &mut self.ln_kv_b, &mut self.wq,
            &mut self.bq, &mut self.wk, &mut self.bk, &mut self.wv, &mut self.bv, &mut self.wo, &mut self.bo,
            &mut self.ln2_g, &mut self.ln2_b, &mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2,
        ]
    }
}

/// **The pyramid, and nothing else.** The token table, level zero's positions, a query table for every step
/// in each direction, the blocks, and the last norm.
#[derive(Clone, Debug)]
pub struct Pyramid {
    pub cfg: Config,
    pub tok: Vec<f64>,
    pub pos0: Vec<f64>,
    /// `q[l]` for `l = 1..=steps`: the latents the encoder level reads.
    pub q: Vec<Vec<f64>>,
    /// `enc[l]` for `l = 1..=steps`.
    pub enc: Vec<Block>,
    /// `r[l]` for `l = 0..steps`: the queries the decoder level writes.
    pub r: Vec<Vec<f64>>,
    /// `dec[l]` for `l = 0..steps`.
    pub dec: Vec<Block>,
    /// The readout's own rows. A reconstruction wants an output projection of its own: a table tied to the
    /// input has to be a good embedding and a good readout at once, and the copy is the first thing that
    /// loses.
    pub out: Vec<f64>,
    pub lnf_g: Vec<f64>,
    pub lnf_b: Vec<f64>,
}

impl Pyramid {
    /// **A fresh pyramid.** Every table is `0.02` wide, every residual projection is divided by
    /// `√(2·steps)`, every norm starts at gain one and bias zero, and every bias starts at zero.
    pub fn new(cfg: Config, seed: u64) -> Pyramid {
        let d = cfg.d;
        let sizes = cfg.sizes();
        let steps = cfg.steps();
        let mut id = 0usize;
        let tok = tensor(cfg.vocab * d, seed, &mut id, INIT_STD);
        let pos0 = tensor(cfg.ctx * d, seed, &mut id, INIT_STD);
        let mut q = vec![Vec::new()];
        let mut enc: Vec<Block> = Vec::new();
        for l in 1..=steps {
            if cfg.pool == Pool::Attention {
                q.push(tensor(sizes[l] * d, seed, &mut id, INIT_STD));
            }
            enc.push(Block::new(&cfg, seed, &mut id));
        }
        let mut r = Vec::with_capacity(steps);
        let mut dec = Vec::with_capacity(steps);
        for l in 0..steps {
            r.push(tensor(sizes[l] * d, seed, &mut id, INIT_STD));
            dec.push(Block::new(&cfg, seed, &mut id));
        }
        let out = tensor(cfg.vocab * d, seed, &mut id, INIT_STD);
        let lnf_g = ones(d, seed, &mut id);
        let lnf_b = tensor(d, seed, &mut id, 0.0);
        Pyramid { cfg, tok, pos0, q, enc, r, dec, out, lnf_g, lnf_b }
    }

    /// The store in bytes.
    pub fn bytes(&self) -> usize {
        self.cfg.bytes()
    }

    /// The store in bits: `8V`.
    pub fn store_bits(&self) -> f64 {
        8.0 * self.bytes() as f64
    }

    /// Every tensor, in the order the model was built in.
    pub fn tensors(&self) -> Vec<&Vec<f64>> {
        let mut out: Vec<&Vec<f64>> = Vec::with_capacity(self.cfg.tensors());
        out.push(&self.tok);
        out.push(&self.pos0);
        if self.q.len() > 1 {
            for (queries, block) in self.q.iter().skip(1).zip(self.enc.iter()) {
                out.push(queries);
                out.extend(block.tensors());
            }
        } else {
            for block in self.enc.iter() {
                out.extend(block.tensors());
            }
        }
        for (queries, block) in self.r.iter().zip(self.dec.iter()) {
            out.push(queries);
            out.extend(block.tensors());
        }
        out.push(&self.out);
        out.push(&self.lnf_g);
        out.push(&self.lnf_b);
        out
    }

    /// The same tensors, writable, in the same order.
    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out: Vec<&mut Vec<f64>> = Vec::with_capacity(self.cfg.tensors());
        out.push(&mut self.tok);
        out.push(&mut self.pos0);
        if self.q.len() > 1 {
            for (queries, block) in self.q.iter_mut().skip(1).zip(self.enc.iter_mut()) {
                out.push(queries);
                out.extend(block.tensors_mut());
            }
        } else {
            for block in self.enc.iter_mut() {
                out.extend(block.tensors_mut());
            }
        }
        for (queries, block) in self.r.iter_mut().zip(self.dec.iter_mut()) {
            out.push(queries);
            out.extend(block.tensors_mut());
        }
        out.push(&mut self.out);
        out.push(&mut self.lnf_g);
        out.push(&mut self.lnf_b);
        out
    }

    /// **Write the pyramid to a text file**: the shape, the step the walk is on, every tensor in the order
    /// `tensors` names, and the optimiser's two moments. `{:?}` reads back as the same `f64`.
    pub fn save(&self, path: &str, step: usize, adam: &crate::transformer::Adam) -> std::io::Result<usize> {
        let cfg = self.cfg;
        let mut out = String::new();
        out.push_str("labeed-pyramid 1\n");
        out.push_str(&format!(
            "d {}\nheads {}\nff {}\nctx {}\nshrink {}\nlevels {}\npool {}\nskip {}\nroute {}\nvocab {}\nstep {}\n",
            cfg.d, cfg.heads, cfg.ff, cfg.ctx, cfg.shrink, cfg.levels,
            match cfg.pool { Pool::Mean => "mean", Pool::Attention => "attention" }, if cfg.skip { "yes" } else { "no" }, if cfg.route { "yes" } else { "no" }, cfg.vocab, step
        ));
        let names = tensor_names(&cfg);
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

    /// Read a pyramid back: the shape, the step, the tensors, and the optimiser the walk was using.
    pub fn load(path: &str) -> std::io::Result<(Pyramid, usize, crate::transformer::Adam)> {
        let text = std::fs::read_to_string(path)?;
        let mut fields = text.split_whitespace();
        if fields.next() != Some("labeed-pyramid") || fields.next() != Some("1") {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a labeed pyramid file"));
        }
        let mut header = [0usize; 8];
        let mut pool = Pool::Mean;
        let mut skip = true;
        let mut route = false;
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
                "heads" => header[1] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "ff" => header[2] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "ctx" => header[3] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "shrink" => header[4] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "levels" => header[5] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "pool" => {
                    pool = match fields.next().unwrap_or("mean") {
                        "attention" => Pool::Attention,
                        _ => Pool::Mean,
                    }
                }
                "skip" => skip = fields.next().unwrap_or("yes") == "yes",
                "route" => route = fields.next().unwrap_or("no") == "yes",
                "vocab" => header[6] = fields.next().unwrap_or("0").parse().unwrap_or(0),
                "step" => header[7] = fields.next().unwrap_or("0").parse().unwrap_or(0),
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
        let cfg = Config::new(header[0], header[1], header[2], header[3], header[4], header[5], pool, skip, route);
        if cfg.vocab != header[6] {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "the vocabulary moved"));
        }
        let expected = tensor_names(&cfg);
        if names != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("the file names {} tensors and the shape needs {}", names.len(), expected.len()),
            ));
        }
        let mut pyr = Pyramid::new(cfg, 0);
        {
            let mut targets = pyr.tensors_mut();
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
        let mut adam = crate::transformer::Adam::new(&pyr.tensors());
        if moments_m.len() == adam.m.len() && moments_v.len() == adam.v.len() {
            adam.m = moments_m;
            adam.v = moments_v;
        }
        adam.t = adam_t;
        Ok((pyr, header[7], adam))
    }

    /// The store the file holds: one byte a weight at the tensor's own scale.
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
}

/// The tensors' names, in the order `tensors` returns them.
pub fn tensor_names(cfg: &Config) -> Vec<String> {
    let parts = [
        "ln_q_g", "ln_q_b", "ln_kv_g", "ln_kv_b", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo", "ln2_g",
        "ln2_b", "w1", "b1", "w2", "b2",
    ];
    let mut names = vec!["tok".to_string(), "pos0".to_string()];
    for l in 1..=cfg.steps() {
        if cfg.pool == Pool::Attention {
            names.push(format!("q{l}"));
        }
        for part in parts {
            names.push(format!("e{}.{part}", l - 1));
        }
    }
    for l in 0..cfg.steps() {
        names.push(format!("r{l}"));
        for part in parts {
            names.push(format!("d{l}.{part}"));
        }
    }
    names.push("out".to_string());
    names.push("lnf_g".to_string());
    names.push("lnf_b".to_string());
    names
}

/// **The mean of the `shrink` rows below a level's row**, which is the pool that carries content from the
/// first step: a row of the level above is the average of the rows under it, and the block that follows
/// refines it by reading the level below.
fn mean_pool(rows: &[Vec<f64>], shrink: usize, d: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(rows.len().div_ceil(shrink));
    for group in rows.chunks(shrink) {
        let mut row = vec![0.0; d];
        for source in group {
            for i in 0..d {
                row[i] += source[i];
            }
        }
        let n = group.len() as f64;
        for value in row.iter_mut() {
            *value /= n;
        }
        out.push(row);
    }
    out
}

/// The backward pass of the mean pool: a pooled row's gradient is shared by the rows it averaged.
fn mean_pool_back(dpooled: &[Vec<f64>], shrink: usize, d: usize, dsource: &mut [Vec<f64>]) {
    for (j, group) in dsource.chunks_mut(shrink).enumerate() {
        let n = group.len() as f64;
        for row in group.iter_mut() {
            for i in 0..d {
                row[i] += dpooled[j][i] / n;
            }
        }
    }
}

/// A flat table read as rows of `d`: the query tables are store as one vector a level, and a block reads
/// them as the rows they are.
fn rows(table: &[f64], d: usize) -> Vec<Vec<f64>> {
    table.chunks(d).map(|row| row.to_vec()).collect()
}

/// **What is left out, for the balance to be measured.** A step's earn is the pyramid with the step and the
/// pyramid without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ablate {
    None,
    Token,
    Encode,
    Decode,
    Norm,
}

/// One block's forward state, everything the backward pass reads back.
#[derive(Clone, Debug)]
pub struct BlockTrace {
    pub a: Vec<Vec<f64>>,
    pub hat_q: Vec<Vec<f64>>,
    pub inv_q: Vec<f64>,
    pub m: Vec<Vec<f64>>,
    pub hat_kv: Vec<Vec<f64>>,
    pub inv_kv: Vec<f64>,
    pub q: Vec<Vec<f64>>,
    pub k: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    pub attn: Vec<Vec<Vec<f64>>>,
    pub o: Vec<Vec<f64>>,
    pub q1: Vec<Vec<f64>>,
    pub u: Vec<Vec<f64>>,
    pub hat2: Vec<Vec<f64>>,
    pub inv2: Vec<f64>,
    pub pre: Vec<Vec<f64>>,
    pub act: Vec<Vec<f64>>,
}

/// **One cross-attention block forward.** `queries` is `Tq × d`, `source` is `Tk × d`; `read` false removes
/// the attention's write and leaves the block a feed-forward on the queries, which is the ablation the
/// decode declaration is measured against.
fn block_forward(blk: &Block, cfg: &Config, queries: &[Vec<f64>], source: &[Vec<f64>], read: bool, residual: bool, route: usize) -> (Vec<Vec<f64>>, BlockTrace) {
    let d = cfg.d;
    let tq = queries.len();
    let tk = source.len();
    let heads = cfg.heads;
    let dk = cfg.dk();
    let scale = 1.0 / (dk as f64).sqrt();

    let mut a = vec![vec![0.0; d]; tq];
    let mut hat_q = vec![vec![0.0; d]; tq];
    let mut inv_q = vec![0.0; tq];
    for t in 0..tq {
        let (y, hat, inv) = norm(&queries[t], &blk.ln_q_g, &blk.ln_q_b);
        a[t] = y;
        hat_q[t] = hat;
        inv_q[t] = inv;
    }
    let mut m = vec![vec![0.0; d]; tk];
    let mut hat_kv = vec![vec![0.0; d]; tk];
    let mut inv_kv = vec![0.0; tk];
    for s in 0..tk {
        let (y, hat, inv) = norm(&source[s], &blk.ln_kv_g, &blk.ln_kv_b);
        m[s] = y;
        hat_kv[s] = hat;
        inv_kv[s] = inv;
    }
    let mut q = vec![vec![0.0; d]; tq];
    for t in 0..tq {
        row_into(&blk.wq, d, d, &a[t], &blk.bq, &mut q[t]);
    }
    let mut k = vec![vec![0.0; d]; tk];
    let mut v = vec![vec![0.0; d]; tk];
    for s in 0..tk {
        row_into(&blk.wk, d, d, &m[s], &blk.bk, &mut k[s]);
        row_into(&blk.wv, d, d, &m[s], &blk.bv, &mut v[s]);
    }
    let mut attn = vec![vec![vec![0.0; tk]; heads]; tq];
    let mut o = vec![vec![0.0; d]; tq];
    if read {
        for t in 0..tq {
            // **The route.** A decoder row may read only the rows of the level above that it came from:
            // `route` of them, starting at `t*route`. A row that may read everything can answer from the
            // marginal, and the marginal is what the reconstruction kept settling on.
            // A routed row reads the one row of the level above that covers it: `span` queries share a
            // source row, and `span = ceil(tq/tk)`, so a byte reads the group it is in and nothing else.
            let span = tq.div_ceil(tk).max(1);
            let (first, last) = if route == 0 { (0, tk) } else { ((t / span).min(tk - 1), (t / span).min(tk - 1) + 1) };
            for h in 0..heads {
                let off = h * dk;
                let mut scores = vec![0.0; tk];
                let mut high = f64::NEG_INFINITY;
                for s in first..last {
                    let mut acc = 0.0;
                    for i in 0..dk {
                        acc += q[t][off + i] * k[s][off + i];
                    }
                    let score = acc * scale;
                    scores[s] = score;
                    if score > high {
                        high = score;
                    }
                }
                let mut total = 0.0;
                for s in first..last {
                    scores[s] = (scores[s] - high).exp();
                    total += scores[s];
                }
                for s in first..last {
                    attn[t][h][s] = scores[s] / total;
                }
                for s in first..last {
                    let share = attn[t][h][s];
                    for i in 0..dk {
                        o[t][off + i] += share * v[s][off + i];
                    }
                }
            }
        }
    }
    let mut q1 = vec![vec![0.0; d]; tq];
    for t in 0..tq {
        // **A decoder block keeps no copy of its queries.** The encoder's latents start as their query and
        // are refined by the source; a decoder's query is only a position, and a residual copy of it would
        // let the block answer from the position alone. With the copy gone, the write into the stream is the
        // attention's and the reconstruction has to come through the source.
        let mut row = if residual { queries[t].clone() } else { vec![0.0; d] };
        if read {
            for i in 0..d {
                let mut acc = blk.bo[i];
                for j in 0..d {
                    acc += blk.wo[i * d + j] * o[t][j];
                }
                row[i] += acc;
            }
        }
        q1[t] = row;
    }
    let mut u = vec![vec![0.0; d]; tq];
    let mut hat2 = vec![vec![0.0; d]; tq];
    let mut inv2 = vec![0.0; tq];
    for t in 0..tq {
        let (y, hat, inv) = norm(&q1[t], &blk.ln2_g, &blk.ln2_b);
        u[t] = y;
        hat2[t] = hat;
        inv2[t] = inv;
    }
    let mut pre = vec![vec![0.0; cfg.ff]; tq];
    let mut act = vec![vec![0.0; cfg.ff]; tq];
    for t in 0..tq {
        row_into(&blk.w1, cfg.ff, d, &u[t], &blk.b1, &mut pre[t]);
        for f in 0..cfg.ff {
            act[t][f] = gelu(pre[t][f]);
        }
    }
    let mut out = q1.clone();
    for t in 0..tq {
        for i in 0..d {
            let mut acc = blk.b2[i];
            for f in 0..cfg.ff {
                acc += blk.w2[i * cfg.ff + f] * act[t][f];
            }
            out[t][i] += acc;
        }
    }
    (out, BlockTrace { a, hat_q, inv_q, m, hat_kv, inv_kv, q, k, v, attn, o, q1, u, hat2, inv2, pre, act })
}

/// One block's gradients, the same eighteen tensors in the same order.
#[derive(Clone, Debug)]
pub struct BlockGrad {
    pub ln_q_g: Vec<f64>,
    pub ln_q_b: Vec<f64>,
    pub ln_kv_g: Vec<f64>,
    pub ln_kv_b: Vec<f64>,
    pub wq: Vec<f64>,
    pub bq: Vec<f64>,
    pub wk: Vec<f64>,
    pub bk: Vec<f64>,
    pub wv: Vec<f64>,
    pub bv: Vec<f64>,
    pub wo: Vec<f64>,
    pub bo: Vec<f64>,
    pub ln2_g: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
}

impl BlockGrad {
    fn zeroed(cfg: &Config) -> BlockGrad {
        let d = cfg.d;
        let ff = cfg.ff;
        BlockGrad {
            ln_q_g: vec![0.0; d],
            ln_q_b: vec![0.0; d],
            ln_kv_g: vec![0.0; d],
            ln_kv_b: vec![0.0; d],
            wq: vec![0.0; d * d],
            bq: vec![0.0; d],
            wk: vec![0.0; d * d],
            bk: vec![0.0; d],
            wv: vec![0.0; d * d],
            bv: vec![0.0; d],
            wo: vec![0.0; d * d],
            bo: vec![0.0; d],
            ln2_g: vec![0.0; d],
            ln2_b: vec![0.0; d],
            w1: vec![0.0; ff * d],
            b1: vec![0.0; ff],
            w2: vec![0.0; d * ff],
            b2: vec![0.0; d],
        }
    }

    fn tensors(&self) -> Vec<&Vec<f64>> {
        vec![
            &self.ln_q_g, &self.ln_q_b, &self.ln_kv_g, &self.ln_kv_b, &self.wq, &self.bq, &self.wk,
            &self.bk, &self.wv, &self.bv, &self.wo, &self.bo, &self.ln2_g, &self.ln2_b, &self.w1, &self.b1,
            &self.w2, &self.b2,
        ]
    }

    fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        vec![
            &mut self.ln_q_g, &mut self.ln_q_b, &mut self.ln_kv_g, &mut self.ln_kv_b, &mut self.wq,
            &mut self.bq, &mut self.wk, &mut self.bk, &mut self.wv, &mut self.bv, &mut self.wo, &mut self.bo,
            &mut self.ln2_g, &mut self.ln2_b, &mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2,
        ]
    }
}

/// **One block backward**: the gradient of the block's output, and what it hands back to the queries and to
/// the source. The source's gradient is what makes the pyramid a stack rather than a single block: a level's
/// error walks down to the level below it.
// The arguments are the block, the shape, what it read, what came back, and the four switches the two
// directions share: a struct for them would be the same list with a name.
#[allow(clippy::too_many_arguments)]
fn block_backward(blk: &Block, cfg: &Config, queries: &[Vec<f64>], trace: &BlockTrace, dout: &[Vec<f64>], read: bool, residual: bool, route: usize, grad: &mut BlockGrad) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let d = cfg.d;
    let ff = cfg.ff;
    let heads = cfg.heads;
    let dk = cfg.dk();
    let scale = 1.0 / (dk as f64).sqrt();
    let tq = queries.len();
    let tk = trace.m.len();

    let mut dq1 = dout.to_vec();
    let mut dact = vec![vec![0.0; ff]; tq];
    for t in 0..tq {
        for i in 0..d {
            let g = dout[t][i];
            grad.b2[i] += g;
            for f in 0..ff {
                grad.w2[i * ff + f] += g * trace.act[t][f];
            }
        }
        for f in 0..ff {
            let mut acc = 0.0;
            for i in 0..d {
                acc += dout[t][i] * blk.w2[i * ff + f];
            }
            dact[t][f] = acc;
        }
    }
    let mut dpre = vec![vec![0.0; ff]; tq];
    for t in 0..tq {
        for f in 0..ff {
            dpre[t][f] = dact[t][f] * gelu_grad(trace.pre[t][f]);
        }
    }
    let mut du = vec![vec![0.0; d]; tq];
    for t in 0..tq {
        for f in 0..ff {
            grad.b1[f] += dpre[t][f];
            for i in 0..d {
                grad.w1[f * d + i] += dpre[t][f] * trace.u[t][i];
            }
        }
        for i in 0..d {
            let mut acc = 0.0;
            for f in 0..ff {
                acc += dpre[t][f] * blk.w1[f * d + i];
            }
            du[t][i] = acc;
        }
    }
    for t in 0..tq {
        norm_back(&du[t], &trace.hat2[t], trace.inv2[t], &blk.ln2_g, &mut grad.ln2_g, &mut grad.ln2_b, &mut dq1[t]);
    }

    let mut dquery = if residual { dq1.clone() } else { vec![vec![0.0; d]; tq] };
    let mut do_ = vec![vec![0.0; d]; tq];
    for t in 0..tq {
        for i in 0..d {
            let g = dq1[t][i];
            grad.bo[i] += g;
            for j in 0..d {
                grad.wo[i * d + j] += g * trace.o[t][j];
            }
        }
        for j in 0..d {
            let mut acc = 0.0;
            for i in 0..d {
                acc += dq1[t][i] * blk.wo[i * d + j];
            }
            do_[t][j] = acc;
        }
    }
    let mut dq = vec![vec![0.0; d]; tq];
    let mut dk_ = vec![vec![0.0; d]; tk];
    let mut dv = vec![vec![0.0; d]; tk];
    if read {
        for t in 0..tq {
            // A routed row reads the one row of the level above that covers it: `span` queries share a
            // source row, and `span = ceil(tq/tk)`, so a byte reads the group it is in and nothing else.
            let span = tq.div_ceil(tk).max(1);
            let (first, last) = if route == 0 { (0, tk) } else { ((t / span).min(tk - 1), (t / span).min(tk - 1) + 1) };
            for h in 0..heads {
                let off = h * dk;
                let mut dattn = vec![0.0; tk];
                for s in first..last {
                    let mut acc = 0.0;
                    for i in 0..dk {
                        acc += do_[t][off + i] * trace.v[s][off + i];
                    }
                    dattn[s] = acc;
                    let share = trace.attn[t][h][s];
                    for i in 0..dk {
                        dv[s][off + i] += share * do_[t][off + i];
                    }
                }
                let mut mean = 0.0;
                for s in first..last {
                    mean += trace.attn[t][h][s] * dattn[s];
                }
                for s in first..last {
                    let ds = trace.attn[t][h][s] * (dattn[s] - mean) * scale;
                    for i in 0..dk {
                        dq[t][off + i] += ds * trace.k[s][off + i];
                        dk_[s][off + i] += ds * trace.q[t][off + i];
                    }
                }
            }
        }
    }

    let mut da = vec![vec![0.0; d]; tq];
    for t in 0..tq {
        for i in 0..d {
            grad.bq[i] += dq[t][i];
            for j in 0..d {
                grad.wq[i * d + j] += dq[t][i] * trace.a[t][j];
            }
        }
        for j in 0..d {
            let mut acc = 0.0;
            for i in 0..d {
                acc += dq[t][i] * blk.wq[i * d + j];
            }
            da[t][j] = acc;
        }
    }
    let mut dm = vec![vec![0.0; d]; tk];
    for s in 0..tk {
        for i in 0..d {
            grad.bk[i] += dk_[s][i];
            grad.bv[i] += dv[s][i];
            for j in 0..d {
                grad.wk[i * d + j] += dk_[s][i] * trace.m[s][j];
                grad.wv[i * d + j] += dv[s][i] * trace.m[s][j];
            }
        }
        for j in 0..d {
            let mut acc = 0.0;
            for i in 0..d {
                acc += dk_[s][i] * blk.wk[i * d + j] + dv[s][i] * blk.wv[i * d + j];
            }
            dm[s][j] = acc;
        }
    }
    for t in 0..tq {
        norm_back(&da[t], &trace.hat_q[t], trace.inv_q[t], &blk.ln_q_g, &mut grad.ln_q_g, &mut grad.ln_q_b, &mut dquery[t]);
    }
    let mut dsource = vec![vec![0.0; d]; tk];
    for s in 0..tk {
        norm_back(&dm[s], &trace.hat_kv[s], trace.inv_kv[s], &blk.ln_kv_g, &mut grad.ln_kv_g, &mut grad.ln_kv_b, &mut dsource[s]);
    }
    (dquery, dsource)
}

/// The forward pass, kept.
#[derive(Clone, Debug)]
pub struct Trace {
    /// `features[l]` for `l = 0..=steps`.
    pub features: Vec<Vec<Vec<f64>>>,
    /// `blocks[l]` for the encoder step that produced level `l`, `l = 1..=steps`.
    pub blocks: Vec<BlockTrace>,
    /// `rec[l]` for `l = 0..=steps`, the decoder's levels.
    pub rec: Vec<Vec<Vec<f64>>>,
    /// `dec[l]` for the decoder step that produced level `l`, `l = 0..steps`.
    pub dec_blocks: Vec<BlockTrace>,
    pub xf: Vec<Vec<f64>>,
    pub hatf: Vec<Vec<f64>>,
    pub invf: Vec<f64>,
    pub logits: Vec<Vec<f64>>,
    pub p: Vec<Vec<f64>>,
}

/// **One forward pass** of the pyramid: up the levels, down the levels, and the readout at level zero.
pub fn forward_with(pyr: &Pyramid, bytes: &[u8], ablate: Ablate) -> Trace {
    let cfg = pyr.cfg;
    let d = cfg.d;
    let steps = cfg.steps();
    // **One window rule for the whole tree.** A window is at most `ctx` bytes and it is not silently cut to
    // fit: `transformer::forward_with` refuses a sequence longer than its context and this refuses the same
    // thing, so a caller that hands a model more than it reads is a caller that finds out, once, in the same
    // words. A window of no bytes has nothing to read and is refused for the same reason.
    assert!(
        !bytes.is_empty() && bytes.len() <= cfg.ctx,
        "a window of {} bytes does not fit a context of {}",
        bytes.len(),
        cfg.ctx
    );
    let t_len = bytes.len();

    let mut x0 = vec![vec![0.0; d]; t_len];
    for t in 0..t_len {
        if ablate != Ablate::Token {
            let at = bytes[t] as usize * d;
            x0[t][..d].copy_from_slice(&pyr.tok[at..at + d]);
        }
        for i in 0..d {
            x0[t][i] += pyr.pos0[t * d + i];
        }
    }
    let mut features: Vec<Vec<Vec<f64>>> = vec![x0.clone()];
    let mut blocks = Vec::with_capacity(steps);
    for l in 1..=steps {
        let queries = match cfg.pool {
            Pool::Attention => rows(&pyr.q[l], d),
            Pool::Mean => mean_pool(&features[l - 1], cfg.shrink, d),
        };
        let (mut out, trace) = block_forward(&pyr.enc[l - 1], &cfg, &queries, &features[l - 1], true, true, 0);
        if ablate == Ablate::Encode {
            for row in out.iter_mut() {
                row.fill(0.0);
            }
        }
        features.push(out);
        blocks.push(trace);
    }
    let mut rec: Vec<Vec<Vec<f64>>> = vec![Vec::new(); steps + 1];
    rec[steps] = features[steps].clone();
    let mut dec_blocks = Vec::with_capacity(steps);
    for l in (0..steps).rev() {
        let read = ablate != Ablate::Decode;
        let (out, trace) = block_forward(&pyr.dec[l], &cfg, &rows(&pyr.r[l], d), &rec[l + 1], read, true, if cfg.route { 1 } else { 0 });
        rec[l] = out;
        dec_blocks.push(trace);
    }
    dec_blocks.reverse();

    // **The skip.** The level-zero embedding goes into the decoder's output before the last norm, so the
    // copy has a path one hop long: a reconstruction that has to travel through every level to reach a byte
    // is a reconstruction that starts at the unigram.
    if cfg.skip {
        for t in 0..t_len {
            for i in 0..d {
                rec[0][t][i] += x0[t][i];
            }
        }
    }
    let mut xf = vec![vec![0.0; d]; t_len];
    let mut hatf = vec![vec![0.0; d]; t_len];
    let mut invf = vec![0.0; t_len];
    for t in 0..t_len {
        if ablate == Ablate::Norm {
            xf[t] = rec[0][t].clone();
            hatf[t] = rec[0][t].clone();
            invf[t] = 1.0;
        } else {
            let (y, hat, inv) = norm(&rec[0][t], &pyr.lnf_g, &pyr.lnf_b);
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
                acc += xf[t][i] * pyr.out[v * d + i];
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
    Trace { features, blocks, rec, dec_blocks, xf, hatf, invf, logits, p }
}

/// A forward pass with nothing left out.
pub fn forward(pyr: &Pyramid, bytes: &[u8]) -> Trace {
    forward_with(pyr, bytes, Ablate::None)
}

/// The bits one position costs, in bits a byte.
pub fn bits_at(trace: &Trace, t: usize, byte: u8) -> f64 {
    let at = byte as usize;
    assert!(at < trace.p[t].len(), "a byte of {at} is outside a vocabulary of {}", trace.p[t].len());
    -trace.p[t][at].max(1e-12).log2()
}

/// The pyramid's gradient, with respect to every tensor it carries.
#[derive(Clone, Debug)]
pub struct Grad {
    pub tok: Vec<f64>,
    pub pos0: Vec<f64>,
    pub q: Vec<Vec<f64>>,
    pub enc: Vec<BlockGrad>,
    pub r: Vec<Vec<f64>>,
    pub dec: Vec<BlockGrad>,
    pub out: Vec<f64>,
    pub lnf_g: Vec<f64>,
    pub lnf_b: Vec<f64>,
    /// `-log2 p`, averaged over the bytes the pass read.
    pub loss: f64,
}

impl Grad {
    pub fn zeroed(pyr: &Pyramid) -> Grad {
        let cfg = pyr.cfg;
        let sizes = cfg.sizes();
        let steps = cfg.steps();
        let mut q = vec![Vec::new()];
        for l in 1..=steps {
            if cfg.pool == Pool::Attention {
                q.push(vec![0.0; sizes[l] * cfg.d]);
            }
        }
        let mut r = Vec::with_capacity(steps);
        for l in 0..steps {
            r.push(vec![0.0; sizes[l] * cfg.d]);
        }
        Grad {
            tok: vec![0.0; cfg.vocab * cfg.d],
            pos0: vec![0.0; cfg.ctx * cfg.d],
            q,
            enc: (0..steps).map(|_| BlockGrad::zeroed(&cfg)).collect(),
            r,
            dec: (0..steps).map(|_| BlockGrad::zeroed(&cfg)).collect(),
            out: vec![0.0; cfg.vocab * cfg.d],
            lnf_g: vec![0.0; cfg.d],
            lnf_b: vec![0.0; cfg.d],
            loss: 0.0,
        }
    }

    pub fn tensors(&self) -> Vec<&Vec<f64>> {
        let mut out: Vec<&Vec<f64>> = Vec::with_capacity(4 + 2 * self.r.len() * (1 + BLOCK_TENSORS));
        out.push(&self.tok);
        out.push(&self.pos0);
        if self.q.len() > 1 {
            for (queries, block) in self.q.iter().skip(1).zip(self.enc.iter()) {
                out.push(queries);
                out.extend(block.tensors());
            }
        } else {
            for block in self.enc.iter() {
                out.extend(block.tensors());
            }
        }
        for (queries, block) in self.r.iter().zip(self.dec.iter()) {
            out.push(queries);
            out.extend(block.tensors());
        }
        out.push(&self.out);
        out.push(&self.lnf_g);
        out.push(&self.lnf_b);
        out
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f64>> {
        let mut out: Vec<&mut Vec<f64>> = Vec::with_capacity(4 + 2 * self.r.len() * (1 + BLOCK_TENSORS));
        out.push(&mut self.tok);
        out.push(&mut self.pos0);
        if self.q.len() > 1 {
            for (queries, block) in self.q.iter_mut().skip(1).zip(self.enc.iter_mut()) {
                out.push(queries);
                out.extend(block.tensors_mut());
            }
        } else {
            for block in self.enc.iter_mut() {
                out.extend(block.tensors_mut());
            }
        }
        for (queries, block) in self.r.iter_mut().zip(self.dec.iter_mut()) {
            out.push(queries);
            out.extend(block.tensors_mut());
        }
        out.push(&mut self.out);
        out.push(&mut self.lnf_g);
        out.push(&mut self.lnf_b);
        out
    }

    pub fn add(&mut self, other: &Grad) {
        for (dst, src) in self.tensors_mut().into_iter().zip(other.tensors()) {
            for i in 0..dst.len() {
                dst[i] += src[i];
            }
        }
        self.loss += other.loss;
    }

    pub fn scale(&mut self, n: f64) {
        for tensor in self.tensors_mut() {
            for value in tensor.iter_mut() {
                *value /= n;
            }
        }
        self.loss /= n;
    }
}

/// **One backward pass.** The readout's gradient carries `1/ln2` and `1/T`; the decoder walks down from
/// level zero to the top, handing each block the gradient of its source; the encoder then walks down from
/// the top to level zero, and level zero hands the two tables their gradient.
pub fn backward(pyr: &Pyramid, bytes: &[u8]) -> Grad {
    let cfg = pyr.cfg;
    let d = cfg.d;
    let steps = cfg.steps();
    let trace = forward(pyr, bytes);
    let t_len = trace.p.len();
    let mut grad = Grad::zeroed(pyr);

    let inv_t = 1.0 / t_len as f64;
    let mut loss = 0.0;
    let mut dlogits = vec![vec![0.0; cfg.vocab]; t_len];
    for t in 0..t_len {
        loss += bits_at(&trace, t, bytes[t]);
        for v in 0..cfg.vocab {
            let y = if v == bytes[t] as usize { 1.0 } else { 0.0 };
            dlogits[t][v] = (trace.p[t][v] - y) * (inv_t / std::f64::consts::LN_2);
        }
    }
    grad.loss = loss * inv_t;

    let mut dxf = vec![vec![0.0; d]; t_len];
    for t in 0..t_len {
        for v in 0..cfg.vocab {
            let g = dlogits[t][v];
            if g == 0.0 {
                continue;
            }
            for i in 0..d {
                dxf[t][i] += g * pyr.out[v * d + i];
                grad.out[v * d + i] += g * trace.xf[t][i];
            }
        }
    }
    let mut drec = vec![Vec::new(); steps + 1];
    drec[0] = vec![vec![0.0; d]; t_len];
    for t in 0..t_len {
        norm_back(&dxf[t], &trace.hatf[t], trace.invf[t], &pyr.lnf_g, &mut grad.lnf_g, &mut grad.lnf_b, &mut drec[0][t]);
    }

    // Down the decoder: level l reads level l+1, so the source's gradient becomes the next level's.
    for l in 0..steps {
        let (dquery, dsource) = block_backward(&pyr.dec[l], &cfg, &rows(&pyr.r[l], d), &trace.dec_blocks[l], &drec[l], true, true, if cfg.route { 1 } else { 0 }, &mut grad.dec[l]);
        for i in 0..grad.r[l].len() {
            grad.r[l][i] += dquery[i / d][i % d];
        }
        drec[l + 1] = dsource;
    }

    // Down the encoder: level l's features are the source of the block that produced level l+1.
    let mut dfeature = drec[steps].clone();
    for l in (1..=steps).rev() {
        let queries = match cfg.pool {
            Pool::Attention => rows(&pyr.q[l], d),
            Pool::Mean => mean_pool(&trace.features[l - 1], cfg.shrink, d),
        };
        let (dquery, dsource) = block_backward(&pyr.enc[l - 1], &cfg, &queries, &trace.blocks[l - 1], &dfeature, true, true, 0, &mut grad.enc[l - 1]);
        let mut below = dsource;
        match cfg.pool {
            Pool::Attention => {
                for i in 0..grad.q[l].len() {
                    grad.q[l][i] += dquery[i / d][i % d];
                }
            }
            Pool::Mean => mean_pool_back(&dquery, cfg.shrink, d, &mut below),
        }
        dfeature = below;
    }

    for t in 0..t_len {
        let at = bytes[t] as usize * d;
        for i in 0..d {
            // The skip's gradient joins the two tables': the level-zero embedding is read twice.
            let g = if cfg.skip { dfeature[t][i] + drec[0][t][i] } else { dfeature[t][i] };
            grad.tok[at + i] += g;
            grad.pos0[t * d + i] += g;
        }
    }
    grad
}

/// **One walk: `steps` steps of `batch` windows, each window a random `ctx` of the text.** The offsets come
/// from the seed and the step's index, so a walk is the same walk twice and a resumed walk continues it.
pub fn train(pyr: &mut Pyramid, bytes: &[u8], schedule: &crate::transformer::Schedule, adam: &mut crate::transformer::Adam) -> crate::transformer::Report {
    let ctx = pyr.cfg.ctx;
    let mut first = 0.0;
    let mut last = 0.0;
    let span = bytes.len().saturating_sub(ctx);
    assert!(span > 0, "a text of {} bytes has no window of {ctx}", bytes.len());
    for step in 0..schedule.steps {
        let at = schedule.start + step;
        let mut grad = Grad::zeroed(pyr);
        for b in 0..schedule.batch {
            let offset = (splitmix64(schedule.seed, (at as u64) * 0x1_0000 + b as u64) % span as u64) as usize;
            grad.add(&backward(pyr, &bytes[offset..offset + ctx]));
        }
        grad.scale(schedule.batch as f64);
        let loss = grad.loss;
        adam.apply(pyr.tensors_mut(), &grad.tensors(), schedule.rate_at(at), schedule.weight_decay, schedule.clip);
        if step < 20 {
            first += loss;
        }
        if step + 20 >= schedule.steps {
            last += loss;
        }
    }
    let head = 20.min(schedule.steps) as f64;
    crate::transformer::Report { first: first / head, last: last / head }
}

/// **The reconstruction, in bits a bit.** The text is read in windows of `ctx`, each window reconstructed
/// from its own pyramid, and every byte is priced once.
pub fn bits_per_bit(pyr: &Pyramid, bytes: &[u8], ablate: Ablate) -> (f64, usize) {
    let ctx = pyr.cfg.ctx;
    if bytes.len() < ctx {
        return (1.0, 0);
    }
    let mut bits = 0.0;
    let mut count = 0usize;
    let mut at = 0usize;
    while at + ctx <= bytes.len() {
        let trace = forward_with(pyr, &bytes[at..at + ctx], ablate);
        for t in 0..ctx {
            bits += bits_at(&trace, t, bytes[at + t]);
            count += 1;
        }
        at += ctx;
    }
    (bits / (count as f64 * BITS as f64), count)
}

/// The positions a price was taken over, in bits: eight a byte.
pub fn positions(count: usize) -> usize {
    count * BITS
}

/// **The latents a transformer reads**: the top level of the pyramid, as `sizes[steps]` rows of `d`.
pub fn latents(pyr: &Pyramid, bytes: &[u8]) -> Vec<Vec<f64>> {
    forward(pyr, bytes).features[pyr.cfg.steps()].clone()
}

/// What the embedding step pays: the two tables and their scales.
pub fn pays_embed(pyr: &Pyramid, _steps: usize) -> f64 {
    8.0 * (pyr.tok.len() + SCALE + pyr.pos0.len() + SCALE) as f64
}

/// What the encoder pays: every query table and every block on the way up.
pub fn pays_encode(pyr: &Pyramid, _steps: usize) -> f64 {
    let mut bytes = 0usize;
    for l in 1..=pyr.cfg.steps() {
        if pyr.cfg.pool == Pool::Attention {
            bytes += pyr.q[l].len() + SCALE;
        }
        for tensor in pyr.enc[l - 1].tensors() {
            bytes += tensor.len() + SCALE;
        }
    }
    8.0 * bytes as f64
}

/// What the decoder pays: every query table and every block on the way down.
pub fn pays_decode(pyr: &Pyramid, _steps: usize) -> f64 {
    let mut bytes = 0usize;
    for l in 0..pyr.cfg.steps() {
        bytes += pyr.r[l].len() + SCALE;
        for tensor in pyr.dec[l].tensors() {
            bytes += tensor.len() + SCALE;
        }
    }
    8.0 * bytes as f64
}

/// What the last norm pays: its two rows and their scales.
pub fn pays_norm(pyr: &Pyramid, _steps: usize) -> f64 {
    8.0 * (pyr.lnf_g.len() + SCALE + pyr.lnf_b.len() + SCALE) as f64
}

/// What the readout pays: the table is tied, so it adds no row, and the choice among the vocabulary is
/// `log2(256)` bits.
pub fn pays_readout(pyr: &Pyramid, _steps: usize) -> f64 {
    8.0 * (pyr.out.len() + SCALE) as f64 + (pyr.cfg.vocab.max(1) as f64).log2()
}

/// What the embedding earns: the bits the text costs with the token table removed, less the bits it costs.
pub fn earn_embed(pyr: &Pyramid, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = bits_per_bit(pyr, text, Ablate::Token);
    let (with, _) = bits_per_bit(pyr, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the encoder earns: the pyramid with the top level zeroed, less the pyramid with it.
pub fn earn_encode(pyr: &Pyramid, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = bits_per_bit(pyr, text, Ablate::Encode);
    let (with, _) = bits_per_bit(pyr, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the decoder earns: the decoder with its attention removed, less the decoder with it.
pub fn earn_decode(pyr: &Pyramid, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = bits_per_bit(pyr, text, Ablate::Decode);
    let (with, _) = bits_per_bit(pyr, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the last norm earns: the model with the norm replaced by the identity, less the model with it.
pub fn earn_norm(pyr: &Pyramid, text: &[u8], _steps: usize) -> f64 {
    let (without, n) = bits_per_bit(pyr, text, Ablate::Norm);
    let (with, _) = bits_per_bit(pyr, text, Ablate::None);
    positions(n) as f64 * (without - with)
}

/// What the readout earns: a coin costs one bit a position, and the readout is what is left of it.
pub fn earn_readout(pyr: &Pyramid, text: &[u8], _steps: usize) -> f64 {
    let (with, n) = bits_per_bit(pyr, text, Ablate::None);
    positions(n) as f64 * (1.0 - with)
}

crate::step! {
    name: p_embed,
    model: crate::pyramid::Pyramid,
    formula: "x_t = tok[b_t] + pos0[t]",
    reads: ["tok", "pos0"],
    law: "fewest",
    pays: crate::pyramid::pays_embed,
    earns: crate::pyramid::earn_embed,
}

crate::step! {
    name: encode,
    model: crate::pyramid::Pyramid,
    formula: "z_l = Cross(q_l, z_{l-1}), sizes[l] = ceil(sizes[l-1]/shrink)",
    reads: ["q", "W_q", "W_k", "W_v", "W_o", "z"],
    law: "state",
    pays: crate::pyramid::pays_encode,
    earns: crate::pyramid::earn_encode,
}

crate::step! {
    name: decode,
    model: crate::pyramid::Pyramid,
    formula: "y_{l-1} = Cross(r_{l-1}, y_l), p(byte) = softmax(E*LN_f(y_0))",
    reads: ["r", "W_q", "W_k", "W_v", "W_o", "E"],
    law: "state",
    pays: crate::pyramid::pays_decode,
    earns: crate::pyramid::earn_decode,
}

crate::step! {
    name: p_norm,
    model: crate::pyramid::Pyramid,
    formula: "LN(x) = g*(x - mean(x))/sqrt(var(x) + eps) + b",
    reads: ["g", "b", "x"],
    law: "fewest",
    pays: crate::pyramid::pays_norm,
    earns: crate::pyramid::earn_norm,
}

crate::step! {
    name: p_readout,
    model: crate::pyramid::Pyramid,
    formula: "p(byte) = softmax(E*LN_f(y_0)), E tied to the token table",
    reads: ["E", "y_0"],
    law: "state",
    pays: crate::pyramid::pays_readout,
    earns: crate::pyramid::earn_readout,
}

/// The five `STEP` lines, in the order the model runs them.
pub fn lines(pyr: &Pyramid, text: &[u8]) -> Vec<String> {
    let steps = pyr.cfg.steps();
    vec![
        p_embed::line(pyr, text, steps),
        encode::line(pyr, text, steps),
        decode::line(pyr, text, steps),
        p_norm::line(pyr, text, steps),
        p_readout::line(pyr, text, steps),
    ]
}

/// The five balances, measured.
pub fn checks(pyr: &Pyramid, text: &[u8]) -> Vec<crate::Balance> {
    let steps = pyr.cfg.steps();
    vec![
        p_embed::check(pyr, text, steps),
        encode::check(pyr, text, steps),
        decode::check(pyr, text, steps),
        p_norm::check(pyr, text, steps),
        p_readout::check(pyr, text, steps),
    ]
}
