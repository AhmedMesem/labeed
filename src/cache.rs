//! **The cache: the keys and values of every position written once, so a token costs its own window no more.**
//!
//! Without a cache, predicting the next token recomputes the attention over the whole window: every position
//! builds its keys and values again, and the cost of one token grows with the context. With the cache, a
//! position's keys and values are computed when it arrives and kept, so a token attends over what is already
//! there and the cost of one token is its own row.
//!
//! **The memory rows are in the cache and are computed once.** A pyramid's latents are a sequence like any
//! other: they are run through the blocks when the cache is made, their keys and values are written, and the
//! tokens that follow read them without recomputing them.
//!
//! **It changes no `J`.** The store the law prices is the weights, and a cache is a runtime of the same
//! weights: `V`, `8V`, `M`, `H` and `J` are the numbers they were. What it changes is the clock, and the proof
//! is two numbers: the logits bit for bit against `forward_seq` over the same sequence, and the time a token
//! takes at a context the uncached model has to recompute.

use crate::transformer::{gelu, norm, Net};
use crate::BITS;

/// One layer's keys and values, a row a position.
#[derive(Clone, Debug)]
pub struct LayerCache {
    pub k: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
}

/// The positions written so far, and where the memory ends.
#[derive(Clone, Debug)]
pub struct Cache {
    /// The positions the memory rows took at the front of the cache.
    pub mem: usize,
    pub layers: Vec<LayerCache>,
}

impl Cache {
    /// The positions written: the memory rows and the tokens since.
    pub fn len(&self) -> usize {
        self.layers.first().map(|l| l.k.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// **A cache with the memory rows already in it.** The rows are run through the blocks as a sequence -
    /// causal among themselves, no positions from the table - and their keys and values are kept.
    pub fn new(net: &Net, mem: &[Vec<f64>]) -> Cache {
        let cfg = net.cfg;
        let d = cfg.d;
        let heads = cfg.heads;
        let dk = cfg.dk();
        let scale = 1.0 / (dk as f64).sqrt();
        let mut x: Vec<Vec<f64>> = mem.to_vec();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let blk = &net.blocks[l];
            let t_len = x.len();
            let mut ln1 = vec![vec![0.0; d]; t_len];
            for t in 0..t_len {
                ln1[t] = norm(&x[t], &blk.ln1_g, &blk.ln1_b).0;
            }
            let mut qkv = vec![vec![0.0; 3 * d]; t_len];
            for t in 0..t_len {
                crate::transformer::row_into(&blk.wqkv, 3 * d, d, &ln1[t], &blk.bqkv, &mut qkv[t]);
            }
            let mut k = vec![vec![0.0; d]; t_len];
            let mut v = vec![vec![0.0; d]; t_len];
            for t in 0..t_len {
                k[t].copy_from_slice(&qkv[t][d..2 * d]);
                v[t].copy_from_slice(&qkv[t][2 * d..3 * d]);
            }
            let mut mid = x.clone();
            for t in 0..t_len {
                let mut o = vec![0.0; d];
                for h in 0..heads {
                    let off = h * dk;
                    let mut scores = vec![f64::NEG_INFINITY; t_len];
                    let mut high = f64::NEG_INFINITY;
                    for s in 0..=t {
                        let mut acc = 0.0;
                        for i in 0..dk {
                            acc += qkv[t][off + i] * k[s][off + i];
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
                    for s in 0..=t {
                        let share = scores[s] / total;
                        for i in 0..dk {
                            o[off + i] += share * v[s][off + i];
                        }
                    }
                }
                for i in 0..d {
                    let mut acc = blk.bo[i];
                    for j in 0..d {
                        acc += blk.wo[i * d + j] * o[j];
                    }
                    mid[t][i] += acc;
                }
            }
            for t in 0..t_len {
                let (u, _, _) = norm(&mid[t], &blk.ln2_g, &blk.ln2_b);
                let mut pre = vec![0.0; cfg.ff];
                crate::transformer::row_into(&blk.w1, cfg.ff, d, &u, &blk.b1, &mut pre);
                for i in 0..d {
                    let mut acc = blk.b2[i];
                    for f in 0..cfg.ff {
                        acc += blk.w2[i * cfg.ff + f] * gelu(pre[f]);
                    }
                    mid[t][i] += acc;
                }
            }
            x = mid;
            layers.push(LayerCache { k, v });
        }
        Cache { mem: mem.len(), layers }
    }
}

/// **One token through the blocks, reading the cache and writing to it.** The logits come back; the position's
/// keys and values stay. The order of every sum is the order `forward_seq` uses, which is why the two agree to
/// the bit and not to a tolerance.
pub fn forward_cached(net: &Net, cache: &mut Cache, token: u16, pos: usize) -> Vec<f64> {
    let cfg = net.cfg;
    let d = cfg.d;
    let heads = cfg.heads;
    let dk = cfg.dk();
    let scale = 1.0 / (dk as f64).sqrt();
    let mut x = vec![0.0; d];
    let at = token as usize * d;
    x.copy_from_slice(&net.tok[at..at + d]);
    for i in 0..d {
        x[i] += net.pos[pos * d + i];
    }
    for l in 0..cfg.layers {
        let blk = &net.blocks[l];
        let (a, _, _) = norm(&x, &blk.ln1_g, &blk.ln1_b);
        let mut qkv = vec![0.0; 3 * d];
        crate::transformer::row_into(&blk.wqkv, 3 * d, d, &a, &blk.bqkv, &mut qkv);
        let mut k = vec![0.0; d];
        let mut v = vec![0.0; d];
        k.copy_from_slice(&qkv[d..2 * d]);
        v.copy_from_slice(&qkv[2 * d..3 * d]);
        let layer = &mut cache.layers[l];
        layer.k.push(k);
        layer.v.push(v);
        let t_len = layer.k.len();
        let mut o = vec![0.0; d];
        for h in 0..heads {
            let off = h * dk;
            let mut scores = vec![0.0; t_len];
            let mut high = f64::NEG_INFINITY;
            for s in 0..t_len {
                let mut acc = 0.0;
                for i in 0..dk {
                    acc += qkv[off + i] * layer.k[s][off + i];
                }
                let score = acc * scale;
                scores[s] = score;
                if score > high {
                    high = score;
                }
            }
            let mut total = 0.0;
            for s in 0..t_len {
                scores[s] = (scores[s] - high).exp();
                total += scores[s];
            }
            for s in 0..t_len {
                let share = scores[s] / total;
                for i in 0..dk {
                    o[off + i] += share * layer.v[s][off + i];
                }
            }
        }
        for i in 0..d {
            let mut acc = blk.bo[i];
            for j in 0..d {
                acc += blk.wo[i * d + j] * o[j];
            }
            x[i] += acc;
        }
        let (u, _, _) = norm(&x, &blk.ln2_g, &blk.ln2_b);
        let mut pre = vec![0.0; cfg.ff];
        crate::transformer::row_into(&blk.w1, cfg.ff, d, &u, &blk.b1, &mut pre);
        for i in 0..d {
            let mut acc = blk.b2[i];
            for f in 0..cfg.ff {
                acc += blk.w2[i * cfg.ff + f] * gelu(pre[f]);
            }
            x[i] += acc;
        }
    }
    let (xf, _, _) = norm(&x, &net.lnf_g, &net.lnf_b);
    let mut logits = vec![0.0; cfg.vocab];
    for v in 0..cfg.vocab {
        let mut acc = 0.0;
        for i in 0..d {
            acc += xf[i] * net.tok[v * d + i];
        }
        logits[v] = acc;
    }
    let _ = BITS;
    logits
}
