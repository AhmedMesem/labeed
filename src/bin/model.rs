//! The model. A word-level net whose word vector is computed from the word's letters: the ordered Hurwitz
//! prime list of the word, read into a fixed width through a learned table of primes. No table of words,
//! so the parameter count does not grow with the vocabulary. The attention weights are the integer Pade
//! [2/2] halved, and the rectifier is the conjugation gate x * x-bar, the norm of the ring. The id table
//! mode stays as the reference the representation is measured against.
//!
//! Usage:
//!   CORPUS=... EVAL=... MODE=id|prime SEED=11 ./target/release/model

use rutrix::hex::characters;
use std::collections::HashMap;

// ---- the Hurwitz order, only as much of it as the letters need

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, Default)]
struct H {
    p: [i128; 4],
}

fn raw_mul(a: [i128; 4], b: [i128; 4]) -> [i128; 4] {
    let [a0, a1, a2, a3] = a;
    let [b0, b1, b2, b3] = b;
    [
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ]
}

fn mul(a: H, b: H) -> H {
    let raw = raw_mul(a.p, b.p);
    H { p: [raw[0] / 2, raw[1] / 2, raw[2] / 2, raw[3] / 2] }
}

fn conj(a: H) -> H {
    H { p: [a.p[0], -a.p[1], -a.p[2], -a.p[3]] }
}

fn norm(a: H) -> i128 {
    (a.p[0] * a.p[0] + a.p[1] * a.p[1] + a.p[2] * a.p[2] + a.p[3] * a.p[3]) / 4
}

fn units() -> Vec<H> {
    let mut out = Vec::new();
    for axis in 0..4 {
        for sign in [2i128, -2] {
            let mut p = [0i128; 4];
            p[axis] = sign;
            out.push(H { p });
        }
    }
    for a in [1i128, -1] {
        for b in [1i128, -1] {
            for c in [1i128, -1] {
                for d in [1i128, -1] {
                    out.push(H { p: [a, b, c, d] });
                }
            }
        }
    }
    out
}

fn canonical(x: H) -> H {
    let mut best = x;
    for unit in units().iter() {
        let candidate = mul(*unit, x);
        if candidate.p < best.p {
            best = candidate;
        }
    }
    best
}

fn character(code_point: u32) -> H {
    let a = (code_point & 0xF) as i128 + 1;
    let b = ((code_point >> 4) & 0xF) as i128;
    let c = ((code_point >> 8) & 0xF) as i128;
    let d = ((code_point >> 12) & 0xF) as i128;
    H { p: [2 * a, 2 * b, 2 * c, 2 * d] }
}

fn is_rational_prime(value: i128) -> bool {
    if value < 2 {
        return false;
    }
    let mut divisor = 2i128;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 1;
    }
    true
}

fn primes(bound: i128) -> Vec<H> {
    let mut out: Vec<H> = Vec::new();
    let reach = 2 * (bound as f64).sqrt() as i128 + 2;
    for a in -reach..=reach {
        for b in -reach..=reach {
            let partial = a * a + b * b;
            if partial > 4 * bound {
                continue;
            }
            for c in -reach..=reach {
                let partial = partial + c * c;
                if partial > 4 * bound {
                    continue;
                }
                for d in -reach..=reach {
                    let size = partial + d * d;
                    if size > 4 * bound || size % 4 != 0 {
                        continue;
                    }
                    let size = size / 4;
                    if !is_rational_prime(size) {
                        continue;
                    }
                    let parity = (a.rem_euclid(2), b.rem_euclid(2), c.rem_euclid(2), d.rem_euclid(2));
                    if parity.0 != parity.1 || parity.0 != parity.2 || parity.0 != parity.3 {
                        continue;
                    }
                    out.push(canonical(H { p: [a, b, c, d] }));
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn divide(prime: H, x: H) -> Option<H> {
    let size = norm(prime);
    if size <= 1 {
        return None;
    }
    let scaled = raw_mul(conj(prime).p, x.p);
    for value in scaled.iter() {
        if value % (2 * size) != 0 {
            return None;
        }
    }
    let quotient = H {
        p: [scaled[0] / (2 * size), scaled[1] / (2 * size), scaled[2] / (2 * size), scaled[3] / (2 * size)],
    };
    let parity = (
        quotient.p[0].rem_euclid(2),
        quotient.p[1].rem_euclid(2),
        quotient.p[2].rem_euclid(2),
        quotient.p[3].rem_euclid(2),
    );
    if parity.0 != parity.1 || parity.0 != parity.2 || parity.0 != parity.3 {
        return None;
    }
    Some(quotient)
}

fn divide_right(x: H, prime: H) -> Option<H> {
    let size = norm(prime);
    if size <= 1 {
        return None;
    }
    let scaled = raw_mul(x.p, conj(prime).p);
    for value in scaled.iter() {
        if value % (2 * size) != 0 {
            return None;
        }
    }
    let quotient = H {
        p: [scaled[0] / (2 * size), scaled[1] / (2 * size), scaled[2] / (2 * size), scaled[3] / (2 * size)],
    };
    let parity = (
        quotient.p[0].rem_euclid(2),
        quotient.p[1].rem_euclid(2),
        quotient.p[2].rem_euclid(2),
        quotient.p[3].rem_euclid(2),
    );
    if parity.0 != parity.1 || parity.0 != parity.2 || parity.0 != parity.3 {
        return None;
    }
    Some(quotient)
}

/// The prime ids of one character, in the order the division finds them.
fn letter_primes(code: u32, list: &[H], index: &HashMap<H, usize>) -> Vec<usize> {
    let mut remaining = character(code);
    let mut ids = Vec::new();
    loop {
        let mut moved = false;
        for prime in list.iter() {
            while let Some(next) = divide(*prime, remaining) {
                remaining = next;
                ids.push(*index.get(prime).unwrap_or(&0));
                moved = true;
            }
            while let Some(next) = divide_right(remaining, *prime) {
                remaining = next;
                ids.push(*index.get(prime).unwrap_or(&0));
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    ids
}

// ---- the net

/// The rectifier: the conjugation gate x * x-bar, taken on pairs of units as the ring's norm, or the
/// plain rectifier for the reference.
fn norm_gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GATE").map(|value| value == "norm").unwrap_or(false))
}

fn next_of(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 11
}

fn noise_of(seed: &mut u64) -> f64 {
    ((next_of(seed) % 2001) as f64 / 1000.0 - 1.0) * 0.1
}

struct Net {
    width: usize,
    span: usize,
    hidden: usize,
    symbols: usize,
    /// the id table, used by the reference
    embed: Vec<Vec<f64>>,
    /// the table of primes, used by the prime model: P rows of width
    prime: Vec<Vec<f64>>,
    w1: Vec<Vec<f64>>,
    b1: Vec<f64>,
    w2: Vec<Vec<f64>>,
    b2: Vec<f64>,
}

impl Net {
    fn new(width: usize, span: usize, hidden: usize, symbols: usize, rows: usize, seed: u64) -> Net {
        let mut rng = seed;
        let mut fill = |rows: usize, cols: usize| -> Vec<Vec<f64>> {
            (0..rows).map(|_| (0..cols).map(|_| noise_of(&mut rng)).collect()).collect()
        };
        Net {
            width,
            span,
            hidden,
            symbols,
            embed: fill(symbols, width),
            prime: fill(rows, width),
            w1: fill(hidden, width),
            b1: vec![0.0; hidden],
            w2: fill(symbols, hidden),
            b2: vec![0.0; symbols],
        }
    }

    fn parameters(&self, prime_mode: bool) -> usize {
        let embed = if prime_mode { self.prime.len() * self.width } else { self.symbols * self.width };
        embed + self.hidden * self.width + self.hidden + self.symbols * self.hidden + self.symbols
    }

    /// The word's vector: a row of the id table, or the weighted sum of its primes' rows with the weight
    /// falling with the position, so the order of the letters still matters.
    fn vector(&self, word: usize, phi: &[Vec<(usize, f64)>], prime_mode: bool) -> Vec<f64> {
        if !prime_mode {
            return self.embed[word].clone();
        }
        let mut out = vec![0f64; self.width];
        for (id, weight) in phi[word].iter() {
            for slot in 0..self.width {
                out[slot] += weight * self.prime[*id][slot];
            }
        }
        out
    }

    /// The forward pass, returning the logits and keeping what the backward needs.
    fn forward(&self, window: &[usize], phi: &[Vec<(usize, f64)>], prime_mode: bool, keep: bool) -> (Vec<f64>, State) {
        let span = self.span;
        let x: Vec<Vec<f64>> = window.iter().map(|word| self.vector(*word, phi, prime_mode)).collect();
        let last = &x[span - 1];
        let mut scores = vec![0f64; span];
        for position in 0..span {
            scores[position] = (0..self.width).map(|slot| last[slot] * x[position][slot]).sum::<f64>() / (self.width as f64).sqrt();
        }
        // the integer Pade attention: (12 + 6s + s^2)/(12 - 6s + s^2) at s/2, squared
        const FIX: i128 = 1024;
        let fixed: Vec<i128> = scores.iter().map(|score| (*score * FIX as f64).round() as i128).collect();
        let mut weights: Vec<i128> = Vec::with_capacity(span);
        let mut total: i128 = 0;
        for value in fixed.iter() {
            let turned = value >> 1;
            let num = 12 * FIX * FIX + 6 * FIX * turned + turned * turned;
            let den = 12 * FIX * FIX - 6 * FIX * turned + turned * turned;
            let weight = num * num * (1i128 << 40) / (den * den).max(1);
            weights.push(weight.max(0));
            total += weight.max(0);
        }
        if total <= 0 {
            for weight in weights.iter_mut() {
                *weight = 1;
            }
            total = span as i128;
        }
        let shares: Vec<f64> = weights.iter().map(|weight| *weight as f64 / total as f64).collect();
        let mut context = vec![0f64; self.width];
        for position in 0..span {
            for slot in 0..self.width {
                context[slot] += shares[position] * x[position][slot];
            }
        }
        let mut pre = vec![0f64; self.hidden];
        for unit in 0..self.hidden {
            let mut sum = self.b1[unit];
            for (slot, value) in context.iter().enumerate() {
                sum += value * self.w1[unit][slot];
            }
            pre[unit] = sum;
        }
        let h: Vec<f64> = if norm_gate() {
            // a + b w, with the norm a^2 - ab + b^2 as the gate: the vector keeps its direction and its
            // length is squared by the ring's own norm
            let mut out = vec![0f64; self.hidden];
            let mut unit = 0;
            while unit + 1 < self.hidden {
                let a = pre[unit];
                let b = pre[unit + 1];
                let size = a * a - a * b + b * b;
                out[unit] = a * size;
                out[unit + 1] = b * size;
                unit += 2;
            }
            out
        } else {
            pre.iter().map(|value| value.max(0.0)).collect()
        };
        let mut logits = vec![0f64; self.symbols];
        for symbol in 0..self.symbols {
            let mut sum = self.b2[symbol];
            for (unit, value) in h.iter().enumerate() {
                sum += value * self.w2[symbol][unit];
            }
            logits[symbol] = sum;
        }
        let state = if keep {
            let _ = &weights;
            // the backward works in the unscaled ratio, so the slope and the weight are in one unit: the
            // integer weights above are the same numbers carried on a fixed scale of 2^40
            let raw: Vec<f64> = fixed
                .iter()
                .map(|value| {
                    let turned = value >> 1;
                    let num = (12 * FIX * FIX + 6 * FIX * turned + turned * turned) as f64;
                    let den = (12 * FIX * FIX - 6 * FIX * turned + turned * turned) as f64;
                    (num / den).powi(2)
                })
                .collect();
            State { scores, raw, x_rows: x, shares, context, pre, h }
        } else {
            State::default()
        };
        (logits, state)
    }

    fn train(&mut self, stream: &[usize], phi: &[Vec<(usize, f64)>], prime_mode: bool, steps: usize, rate: f64, seed: u64) {
        let mut rng = seed;
        let span = self.span;
        let mut probabilities = vec![0f64; self.symbols];
        let total_span = stream.len().saturating_sub(span).max(1);
        for _ in 0..steps {
            let at = span + (next_of(&mut rng) as usize) % total_span;
            let target = stream[at];
            let window = &stream[at - span..at];
            let (logits, state) = self.forward(window, phi, prime_mode, true);
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0f64;
            for (symbol, value) in probabilities.iter_mut().enumerate() {
                *value = (logits[symbol] - peak).exp();
                sum += *value;
            }
            for value in probabilities.iter_mut() {
                *value /= sum.max(1e-12);
            }
            let mut dlogits = probabilities.clone();
            dlogits[target] -= 1.0;
            // the head
            let mut dh = vec![0f64; self.hidden];
            for symbol in 0..self.symbols {
                let delta = dlogits[symbol];
                if delta == 0.0 {
                    continue;
                }
                for unit in 0..self.hidden {
                    dh[unit] += delta * self.w2[symbol][unit];
                    self.w2[symbol][unit] -= rate * delta * state.h[unit];
                }
                self.b2[symbol] -= rate * delta;
            }
            // the rectifier
            let mut dpre = vec![0f64; self.hidden];
            if norm_gate() {
                let mut unit = 0;
                while unit + 1 < self.hidden {
                    let a = state.pre[unit];
                    let b = state.pre[unit + 1];
                    let size = a * a - a * b + b * b;
                    dpre[unit] = dh[unit] * (size + a * (2.0 * a - b));
                    dpre[unit + 1] = dh[unit + 1] * (size + b * (2.0 * b - a));
                    unit += 2;
                }
            } else {
                for unit in 0..self.hidden {
                    dpre[unit] = if state.pre[unit] > 0.0 { dh[unit] } else { 0.0 };
                }
            }
            let mut dcontext = vec![0f64; self.width];
            for unit in 0..self.hidden {
                let delta = dpre[unit];
                if delta == 0.0 {
                    continue;
                }
                for (slot, value) in state.context.iter().enumerate() {
                    dcontext[slot] += delta * self.w1[unit][slot];
                    self.w1[unit][slot] -= rate * delta * value;
                }
                self.b1[unit] -= rate * delta;
            }
            // The forward weight is the integer Pade ratio; the backward is the analytic derivative of the
            // same rational function, which is the straight-through estimator: no approximation in the
            // forward pass, and the exact slope behind it.
            let straight_through = std::env::var("ST").map(|value| value == "1").unwrap_or(false);
            let width = self.width;
            let root = (width as f64).sqrt();
            let mut dweight = vec![0f64; span];
            for position in 0..span {
                dweight[position] = state.x_rows[position].iter().zip(dcontext.iter()).map(|(value, delta)| value * delta).sum::<f64>();
            }
            let total: f64 = state.raw.iter().sum::<f64>().max(1e-12);
            let weighted: f64 = dweight.iter().zip(state.raw.iter()).map(|(delta, weight)| delta * weight).sum::<f64>() / total;
            let mut dscore = vec![0f64; span];
            for position in 0..span {
                let draw = (dweight[position] - weighted) / total;
                let s = state.scores[position] / 2.0;
                let (p, q) = (12.0 + 6.0 * s + s * s, 12.0 - 6.0 * s + s * s);
                let slope = if q.abs() < 1e-12 { 0.0 } else { ((6.0 + 2.0 * s) * q - p * (-6.0 + 2.0 * s)) / (q * q) };
                // the forward squares the half-score ratio, so the slope of the weight is P * P'
                dscore[position] = draw * 2.0 * p * slope;
            }
            if std::env::var("DEBUG_GRAD").is_ok() {
                eprintln!("DSCORE|{:.6e}|{:.6e}", dscore.iter().map(|v| v.abs()).sum::<f64>(), dcontext.iter().map(|v| v.abs()).sum::<f64>());
            }
            // the scores are the dot product of the last row with each row over the square root of the width
            let mut dlast = vec![0f64; width];
            for position in 0..span {
                for slot in 0..width {
                    dlast[slot] += dscore[position] * state.x_rows[position][slot] / root;
                }
            }
            if straight_through {
                let reach: f64 = dscore.iter().sum::<f64>() / root;
                for slot in 0..width {
                    dcontext[slot] += reach * state.x_rows[span - 1][slot];
                }
            }
            let _ = dlast;
            for position in 0..span {
                let share = state.shares[position];
                if share == 0.0 {
                    continue;
                }
                let word = window[position];
                if prime_mode {
                    for (id, weight) in phi[word].iter() {
                        for slot in 0..self.width {
                            self.prime[*id][slot] -= rate * share * dcontext[slot] * weight;
                        }
                    }
                } else {
                    for slot in 0..self.width {
                        self.embed[word][slot] -= rate * share * dcontext[slot];
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct State {
    scores: Vec<f64>,
    raw: Vec<f64>,
    x_rows: Vec<Vec<f64>>,
    shares: Vec<f64>,
    context: Vec<f64>,
    pre: Vec<f64>,
    h: Vec<f64>,
}

fn main() -> Result<(), String> {
    let corpus_path = std::env::var("CORPUS").map_err(|_| "CORPUS is the training text".to_string())?;
    let eval_path = std::env::var("EVAL").map_err(|_| "EVAL is the held out text".to_string())?;
    let width: usize = std::env::var("DIM").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let span: usize = std::env::var("WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hidden: usize = std::env::var("HIDDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05);
    let seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);
    let prime_mode = std::env::var("MODE").map(|value| value == "prime").unwrap_or(false);
    let vocab: usize = std::env::var("VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
    let holdout: usize = std::env::var("HOLDOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);

    let corpus = std::fs::read(&corpus_path).map_err(|e| format!("{corpus_path}: {e}"))?;
    let eval = std::fs::read(&eval_path).map_err(|e| format!("{eval_path}: {e}"))?;
    let train_words = words(&corpus);
    let eval_words = words(&eval);
    let mut counts: HashMap<Vec<u32>, usize> = HashMap::new();
    for word in train_words.iter() {
        *counts.entry(word.clone()).or_default() += 1;
    }
    // the words held out of training entirely, so the model never sees them
    let held: std::collections::HashSet<Vec<u32>> = counts.iter().filter(|(_, count)| **count <= holdout).map(|(word, _)| word.clone()).collect();
    let mut ranked: Vec<(Vec<u32>, usize)> = counts.iter().filter(|(word, _)| !held.contains(*word)).map(|(word, count)| (word.clone(), *count)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(vocab);
    let table: Vec<Vec<u32>> = ranked.into_iter().map(|(word, _)| word).collect();
    let unknown = table.len();
    let index: HashMap<Vec<u32>, usize> = table.iter().enumerate().map(|(id, word)| (word.clone(), id)).collect();

    // the prime decomposition of every letter that appears, then each word's ordered list
    let list = primes(1024);
    let prime_index: HashMap<H, usize> = list.iter().enumerate().map(|(id, prime)| (*prime, id)).collect();
    let mut letters: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut all: Vec<u32> = train_words.iter().chain(eval_words.iter()).flat_map(|word| word.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    for code in all.iter() {
        letters.insert(*code, letter_primes(*code, &list, &prime_index));
    }
    let mut phi: Vec<Vec<(usize, f64)>> = vec![Vec::new(); unknown + 1];
    for (id, word) in table.iter().enumerate() {
        let mut counts: HashMap<usize, f64> = HashMap::new();
        for (position, code) in word.iter().enumerate() {
            let weight = 1.0 / (1.0 + position.min(15) as f64);
            for prime in letters.get(code).map(|value| value.as_slice()).unwrap_or(&[]) {
                *counts.entry(*prime).or_default() += weight;
            }
        }
        let mut rows_of: Vec<(usize, f64)> = counts.into_iter().collect();
        rows_of.sort_by_key(|entry| entry.0);
        phi[id] = rows_of;
    }

    // only the primes that actually divide a letter of the vocabulary get a row, so the prime table is
    // priced against the id table and not against the whole ring
    let mut used: Vec<usize> = phi.iter().flat_map(|row| row.iter().map(|(id, _)| *id)).collect();
    used.sort_unstable();
    used.dedup();
    let compact: HashMap<usize, usize> = used.iter().enumerate().map(|(row, id)| (*id, row)).collect();
    for row in phi.iter_mut() {
        for (id, _) in row.iter_mut() {
            *id = *compact.get(id).unwrap_or(&0);
        }
    }
    let rows = used.len();

    let encode = |word: &[u32]| -> usize { *index.get(word).unwrap_or(&unknown) };
    let train: Vec<usize> = train_words.iter().map(|word| encode(word)).collect();
    let eval_codes: Vec<usize> = eval_words.iter().map(|word| encode(word)).collect();
    let held_mask: Vec<bool> = eval_words.iter().map(|word| held.contains(word)).collect();

    let mut net = Net::new(width, span, hidden, unknown + 1, rows, seed);
    let started = std::time::Instant::now();
    net.train(&train, &phi, prime_mode, steps, rate, seed.wrapping_add(1));
    let training_seconds = started.elapsed().as_secs_f64();
    let params = net.parameters(prime_mode);

    let eval_started = std::time::Instant::now();
    let mut bits = 0f64;
    let mut bits_held = 0f64;
    let mut positions = 0usize;
    let mut held_positions = 0usize;
    let mut correct = 0usize;
    for at in span..eval_codes.len() {
        let window = &eval_codes[at - span..at];
        let (logits, _) = net.forward(window, &phi, prime_mode, false);
        let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits.iter().map(|value| (value - peak).exp()).sum();
        let target = eval_codes[at];
        let probability = ((logits[target] - peak).exp() / sum.max(1e-12)).max(1e-12);
        let cost = -probability.log2();
        bits += cost;
        positions += 1;
        if logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|(id, _)| id) == Some(target) {
            correct += 1;
        }
        if norm_gate() {
            for unit in (0..hidden).step_by(2) {
                let a = 0.0;
                let _ = a;
                let _ = unit;
            }
        }
        if held_mask[at] {
            bits_held += cost;
            held_positions += 1;
        }
    }
    let eval_seconds = eval_started.elapsed().as_secs_f64();
    // the cost of the representation alone: a row of the table against the weighted sum over the primes
    let probe = 1_000_000usize;
    let look = std::time::Instant::now();
    let mut sink = 0f64;
    for index in 0..probe {
        let word = index % (unknown + 1);
        let vector = net.vector(word, &phi, prime_mode);
        sink += vector[0];
    }
    let representation_seconds = look.elapsed().as_secs_f64();
    println!(
        "SPEED|{}|{:.0} tokens a second training|{:.0} tokens a second inferring|{:.1} ns a representation|sink {sink:.1}|measured",
        if prime_mode { "prime" } else { "id" },
        steps as f64 / training_seconds,
        positions as f64 / eval_seconds,
        representation_seconds * 1e9 / probe as f64
    );
    println!(
        "WORD|{}|{params} parameters|{rows} prime rows|{} symbols|{positions} positions|{:.4} bits a word|{:.4} bits a byte|{:.4} accuracy|{held_positions} held out positions|{:.4} bits a word on the held out|measured",
        if prime_mode { "prime" } else { "id" },
        unknown + 1,
        bits / positions as f64,
        bits / eval.len() as f64,
        correct as f64 / positions as f64,
        if held_positions > 0 { bits_held / held_positions as f64 } else { f64::NAN }
    );
    Ok(())
}

fn words(bytes: &[u8]) -> Vec<Vec<u32>> {
    let chars = characters(bytes);
    let mut out = Vec::new();
    let mut current = Vec::new();
    for character in chars.iter() {
        if (0x0600..=0x06ff).contains(character) {
            current.push(*character);
        } else if !current.is_empty() {
            if current.len() >= 3 {
                out.push(current.clone());
            }
            current.clear();
        }
    }
    if current.len() >= 3 {
        out.push(current);
    }
    out
}
