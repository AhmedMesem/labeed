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


// ---- the weights on the hexagonal lattice, two integers a pair, straight through

const SQRT3: f64 = 1.7320508075688772;

fn tie() -> bool {
    std::env::var("TIE").map(|value| value == "1").unwrap_or(false)
}

/// The tied head is the bilinear form `logits_v = <h, x_v>`: `h` is the hidden layer and `x_v` the
/// vector the input side builds, so the two have to be the same width. When the hidden layer is the
/// wider one the head reads a prefix of `h` and the run is a different model under the same name
/// (`DIM=8` with the default `HIDDEN=16` read eight of sixteen units and printed a number anyway);
/// when it is the narrower one the read is out of bounds. The width is refused rather than trimmed,
/// because a silently shorter vector is a result about a model nobody asked for.
fn tie_width_error(tied: bool, width: usize, hidden: usize) -> Option<String> {
    if tied && width != hidden {
        Some(format!(
            "TIE=1 reads the head as <h, x>, so HIDDEN has to equal DIM: DIM={width}, HIDDEN={hidden}"
        ))
    } else {
        None
    }
}

fn ideal() -> bool {
    std::env::var("IDEAL").map(|value| value == "1").unwrap_or(false)
}

fn decoder() -> bool {
    std::env::var("DECODER").map(|value| value == "1").unwrap_or(false)
}

fn eisen() -> bool {
    std::env::var("EIS").map(|value| value == "1").unwrap_or(false)
}

/// The nearest point of the triangular lattice, in the scaled units: the lattice is
/// a (1,0) + b (1/2, sqrt 3 / 2), and the nearest point lies in the two by two box of the integer
/// grid around the oblique coordinates, so four candidates settle it.
fn nearest_pair(x: f64, y: f64) -> (f64, f64) {
    let b = 2.0 * y / SQRT3;
    let a = x - b / 2.0;
    let (low_a, low_b) = (a.floor(), b.floor());
    let (mut best, mut best_a, mut best_b) = (f64::INFINITY, low_a, low_b);
    for step_a in [0.0, 1.0] {
        for step_b in [0.0, 1.0] {
            let (candidate_a, candidate_b) = (low_a + step_a, low_b + step_b);
            let px = candidate_a + candidate_b / 2.0;
            let py = candidate_b * SQRT3 / 2.0;
            let distance = (x - px).powi(2) + (y - py).powi(2);
            if distance < best {
                best = distance;
                best_a = candidate_a;
                best_b = candidate_b;
            }
        }
    }
    (best_a + best_b / 2.0, best_b * SQRT3 / 2.0)
}

/// One row of weights, quantised in place: the scale is set by the row's own largest weight, so the
/// covering radius follows the range instead of being chosen.
fn quantise_row(row: &mut [f64]) {
    let mut width = 0f64;
    for value in row.iter() {
        width = width.max(value.abs());
    }
    if width == 0.0 {
        return;
    }
    let scale = 127.0 / width;
    let mut at = 0;
    while at + 1 < row.len() {
        let (x, y) = (row[at] * scale, row[at + 1] * scale);
        let (px, py) = nearest_pair(x, y);
        row[at] = px / scale;
        row[at + 1] = py / scale;
        at += 2;
    }
}

fn each_tensor_mut(net: &mut Net, mut apply: impl FnMut(&mut Vec<f64>)) {
    for row in net.embed.iter_mut() {
        apply(row);
    }
    for row in net.prime.iter_mut() {
        apply(row);
    }
    for row in net.w1.iter_mut() {
        apply(row);
    }
    apply(&mut net.b1);
    for row in net.w2.iter_mut() {
        apply(row);
    }
    apply(&mut net.b2);
}

fn gather(net: &Net) -> Vec<f64> {
    let mut out = Vec::new();
    let mut take = |row: &Vec<f64>| out.extend_from_slice(row);
    for row in net.embed.iter() {
        take(row);
    }
    for row in net.prime.iter() {
        take(row);
    }
    for row in net.w1.iter() {
        take(row);
    }
    take(&net.b1);
    for row in net.w2.iter() {
        take(row);
    }
    take(&net.b2);
    out
}

fn scatter(net: &mut Net, flat: &[f64]) {
    let mut at = 0usize;
    let mut put = |row: &mut Vec<f64>| {
        let width = row.len();
        row.copy_from_slice(&flat[at..at + width]);
        at += width;
    };
    for row in net.embed.iter_mut() {
        put(row);
    }
    for row in net.prime.iter_mut() {
        put(row);
    }
    for row in net.w1.iter_mut() {
        put(row);
    }
    put(&mut net.b1);
    for row in net.w2.iter_mut() {
        put(row);
    }
    put(&mut net.b2);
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
    /// the compositional output: the primes in order, the previous one and the context state
    dec_w: Vec<f64>,
    dec_b: Vec<f64>,
    dec_e: Vec<f64>,
    dec_rec: Vec<f64>,
    dec_in: Vec<f64>,
    dec_br: Vec<f64>,
    dec_rows: usize,
    /// the diagnostic table: the word's own identity handed to the decoder, so the factorisation is
    /// measured with the context out of the way
    ideal: Vec<Vec<f64>>,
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
            dec_w: {
                let mut rng = seed.wrapping_mul(31).wrapping_add(7);
                (0..(rows + 1) * hidden).map(|_| noise_of(&mut rng)).collect()
            },
            dec_b: vec![0.0; rows + 1],
            dec_e: {
                let mut rng = seed.wrapping_mul(17).wrapping_add(3);
                (0..(rows + 1) * hidden).map(|_| noise_of(&mut rng)).collect()
            },
            dec_rec: {
                let mut rng = seed.wrapping_mul(13).wrapping_add(5);
                (0..hidden * hidden).map(|_| noise_of(&mut rng)).collect()
            },
            dec_in: {
                let mut rng = seed.wrapping_mul(23).wrapping_add(9);
                (0..hidden * hidden).map(|_| noise_of(&mut rng)).collect()
            },
            dec_br: vec![0.0; hidden],
            dec_rows: rows,
            ideal: {
                let mut rng = seed.wrapping_mul(29).wrapping_add(11);
                (0..symbols).map(|_| (0..hidden).map(|_| noise_of(&mut rng)).collect()).collect()
            },
        }
    }

    fn clone_for_check(&self) -> Net {
        Net {
            width: self.width,
            span: self.span,
            hidden: self.hidden,
            symbols: self.symbols,
            embed: self.embed.clone(),
            prime: self.prime.clone(),
            w1: self.w1.clone(),
            b1: self.b1.clone(),
            w2: self.w2.clone(),
            b2: self.b2.clone(),
            dec_w: self.dec_w.clone(),
            dec_b: self.dec_b.clone(),
            dec_e: self.dec_e.clone(),
            dec_rec: self.dec_rec.clone(),
            dec_in: self.dec_in.clone(),
            dec_br: self.dec_br.clone(),
            dec_rows: self.dec_rows,
            ideal: self.ideal.clone(),
        }
    }

    fn parameters(&self, prime_mode: bool) -> usize {
        let embed = if prime_mode { self.prime.len() * self.width } else { self.symbols * self.width };
        let body = embed + self.hidden * self.width + self.hidden;
        if decoder() {
            body + self.dec_w.len() + self.dec_b.len() + self.dec_e.len() + self.dec_rec.len() + self.dec_in.len() + self.dec_br.len()
        } else if tie() {
            body + self.symbols
        } else {
            body + self.symbols * self.hidden + self.symbols
        }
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

    /// One word through the compositional output: a state that carries the prefix, the primes of the
    /// target in order, and END after the last. Teacher forced, so the cost is the chain rule and the
    /// backward runs through the recurrence exactly.
    fn decoder_step(&mut self, h: &[f64], list: &[usize], rate: f64) -> Vec<f64> {
        let hidden = self.hidden;
        let alphabet = self.dec_rows + 1;
        let end = self.dec_rows;
        let steps: Vec<usize> = list.iter().copied().chain(std::iter::once(end)).collect();
        let mut states: Vec<Vec<f64>> = Vec::with_capacity(steps.len() + 1);
        let mut pres: Vec<Vec<f64>> = Vec::with_capacity(steps.len());
        states.push(h.to_vec());
        let mut previous = end;
        for prime in steps.iter().copied() {
            let state = states.last().unwrap().clone();
            let mut pre = vec![0f64; hidden];
            for unit in 0..hidden {
                let mut sum = self.dec_br[unit];
                for slot in 0..hidden {
                    sum += self.dec_rec[unit * hidden + slot] * state[slot];
                    sum += self.dec_in[unit * hidden + slot] * self.dec_e[previous * hidden + slot];
                }
                pre[unit] = sum;
            }
            let next: Vec<f64> = pre.iter().map(|value| value.tanh()).collect();
            pres.push(pre);
            states.push(next);
            previous = prime;
        }
        // the backward through time. states[t] is what the logits at step t read; states[t] for t > 0
        // was made by tanh(pres[t-1]), so the rectifier factor belongs to the state it produced, not to
        // the state the logits read.
        let mut carry = vec![0f64; hidden];
        let mut drec = vec![0f64; hidden * hidden];
        let mut din = vec![0f64; hidden * hidden];
        let mut dbr = vec![0f64; hidden];
        let mut de = vec![0f64; self.dec_e.len()];
        let mut dh = vec![0f64; hidden];
        for at in (0..steps.len()).rev() {
            let prime = steps[at];
            let mut logits = vec![0f64; alphabet];
            for row in 0..alphabet {
                let mut sum = self.dec_b[row];
                for slot in 0..hidden {
                    sum += self.dec_w[row * hidden + slot] * states[at][slot];
                }
                logits[row] = sum;
            }
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for value in logits.iter_mut() {
                *value = (*value - peak).exp();
                total += *value;
            }
            let mut dlogits: Vec<f64> = logits.iter().map(|value| value / total.max(1e-12)).collect();
            dlogits[prime] -= 1.0;
            let mut dst = carry.clone();
            for row in 0..alphabet {
                let delta = dlogits[row];
                if delta == 0.0 {
                    continue;
                }
                for slot in 0..hidden {
                    dst[slot] += delta * self.dec_w[row * hidden + slot];
                    self.dec_w[row * hidden + slot] -= rate * delta * states[at][slot];
                }
                self.dec_b[row] -= rate * delta;
            }
            if at == 0 {
                dh = dst;
            } else {
                // pres[at-1] made states[at], and it read the prime that came before it
                let input = if at >= 2 { steps[at - 2] } else { end };
                let mut dz = vec![0f64; hidden];
                for unit in 0..hidden {
                    dz[unit] = dst[unit] * (1.0 - states[at][unit].powi(2));
                }
                for unit in 0..hidden {
                    for slot in 0..hidden {
                        drec[unit * hidden + slot] += dz[unit] * states[at - 1][slot];
                        din[unit * hidden + slot] += dz[unit] * self.dec_e[input * hidden + slot];
                    }
                    dbr[unit] += dz[unit];
                }
                for slot in 0..hidden {
                    let mut sum = 0f64;
                    for unit in 0..hidden {
                        sum += dz[unit] * self.dec_in[unit * hidden + slot];
                    }
                    de[input * hidden + slot] += sum;
                }
                let mut next = vec![0f64; hidden];
                for slot in 0..hidden {
                    let mut sum = 0f64;
                    for unit in 0..hidden {
                        sum += dz[unit] * self.dec_rec[unit * hidden + slot];
                    }
                    next[slot] = sum;
                }
                carry = next;
            }
        }
        for slot in 0..drec.len() {
            self.dec_rec[slot] -= rate * drec[slot];
            self.dec_in[slot] -= rate * din[slot];
        }
        for slot in 0..hidden {
            self.dec_br[slot] -= rate * dbr[slot];
        }
        for slot in 0..self.dec_e.len() {
            self.dec_e[slot] -= rate * de[slot];
        }
        dh
    }

    /// The cost of one word under the compositional output, in bits, teacher forced.
    fn decoder_cost(&self, h: &[f64], list: &[usize]) -> f64 {
        let hidden = self.hidden;
        let alphabet = self.dec_rows + 1;
        let end = self.dec_rows;
        let mut state = h.to_vec();
        let mut previous = end;
        let mut bits = 0f64;
        for prime in list.iter().copied().chain(std::iter::once(end)) {
            let mut logits = vec![0f64; alphabet];
            for row in 0..alphabet {
                let mut sum = self.dec_b[row];
                for slot in 0..hidden {
                    sum += self.dec_w[row * hidden + slot] * state[slot];
                }
                logits[row] = sum;
            }
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logits.iter().map(|value| (value - peak).exp()).sum();
            let probability = ((logits[prime] - peak).exp() / total.max(1e-12)).max(1e-12);
            bits -= probability.log2();
            let mut next = vec![0f64; hidden];
            for unit in 0..hidden {
                let mut sum = self.dec_br[unit];
                for slot in 0..hidden {
                    sum += self.dec_rec[unit * hidden + slot] * state[slot];
                    sum += self.dec_in[unit * hidden + slot] * self.dec_e[previous * hidden + slot];
                }
                next[unit] = sum.tanh();
            }
            state = next;
            previous = prime;
        }
        bits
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
        if tie() {
            // the output is the input read backwards: logits_v = <h, A phi(v)>, so the head costs nothing
            for symbol in 0..self.symbols {
                let mut sum = self.b2[symbol];
                if prime_mode {
                    for (id, weight) in phi[symbol].iter() {
                        let row = &self.prime[*id];
                        let mut dot = 0f64;
                        for slot in 0..self.width {
                            dot += row[slot] * h[slot];
                        }
                        sum += weight * dot;
                    }
                } else {
                    let row = &self.embed[symbol];
                    for slot in 0..self.width {
                        sum += row[slot] * h[slot];
                    }
                }
                logits[symbol] = sum;
            }
        } else {
            for symbol in 0..self.symbols {
                let mut sum = self.b2[symbol];
                for (unit, value) in h.iter().enumerate() {
                    sum += value * self.w2[symbol][unit];
                }
                logits[symbol] = sum;
            }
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

    #[allow(clippy::too_many_arguments)]
    fn train(&mut self, stream: &[usize], phi: &[Vec<(usize, f64)>], seq: &[Vec<usize>], prime_mode: bool, steps: usize, rate: f64, seed: u64) {
        let mut rng = seed;
        let span = self.span;
        let mut probabilities = vec![0f64; self.symbols];
        let total_span = stream.len().saturating_sub(span).max(1);
        // zero, the default: the weights are quantised once, before the eval, and the training sees the
        // full precision ones. Every step is 9,999 tokens a second against 77,542 and buys 0.0085 bits a
        // word, inside the 0.021 spread, so it is asked for with QEVERY rather than paid for by everyone.
        let every: usize = std::env::var("QEVERY").ok().and_then(|value| value.parse().ok()).unwrap_or(0);
        for step in 0..steps {
            let quantise_now = eisen() && every > 0 && step % every == 0;
            let shadow = if quantise_now {
                let held = gather(self);
                each_tensor_mut(self, |row| quantise_row(row));
                held
            } else {
                Vec::new()
            };
            let quantised = if quantise_now { gather(self) } else { Vec::new() };
            let at = span + (next_of(&mut rng) as usize) % total_span;
            let target = stream[at];
            let window = &stream[at - span..at];
            let (logits, state) = self.forward(window, phi, prime_mode, true);
            let mut dh = vec![0f64; self.hidden];
            if decoder() {
                let hidden_state = if ideal() { self.ideal[target].clone() } else { state.h.clone() };
                let into = self.decoder_step(&hidden_state, &seq[target], rate);
                if ideal() {
                    for slot in 0..self.hidden {
                        self.ideal[target][slot] -= rate * into[slot];
                    }
                } else {
                    dh = into;
                }
            } else {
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
                for symbol in 0..self.symbols {
                    let delta = dlogits[symbol];
                    if delta == 0.0 {
                        continue;
                    }
                    if tie() {
                        if prime_mode {
                            for (id, weight) in phi[symbol].iter() {
                                for slot in 0..self.width {
                                    dh[slot] += delta * weight * self.prime[*id][slot];
                                    self.prime[*id][slot] -= rate * delta * weight * state.h[slot];
                                }
                            }
                        } else {
                            for slot in 0..self.width {
                                dh[slot] += delta * self.embed[symbol][slot];
                                self.embed[symbol][slot] -= rate * delta * state.h[slot];
                            }
                        }
                        self.b2[symbol] -= rate * delta;
                        continue;
                    }
                    for unit in 0..self.hidden {
                        dh[unit] += delta * self.w2[symbol][unit];
                        self.w2[symbol][unit] -= rate * delta * state.h[unit];
                    }
                    self.b2[symbol] -= rate * delta;
                }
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
            // the step moved the quantised weights; the same move lands on the full precision shadow,
            // which is the straight through estimator
            if quantise_now {
                let moved = gather(self);
                let mut next = shadow;
                for slot in 0..moved.len() {
                    next[slot] += moved[slot] - quantised[slot];
                }
                scatter(self, &next);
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

// ---- can the representation produce the correlation, or does it have to be stored?

/// Ranks with ties averaged, one based.
fn rank_of(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*a].partial_cmp(&values[*b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0f64; values.len()];
    let mut at = 0usize;
    while at < order.len() {
        let mut end = at + 1;
        while end < order.len() && values[order[end]] == values[order[at]] {
            end += 1;
        }
        let shared = (at + end + 1) as f64 / 2.0;
        for slot in at..end {
            out[order[slot]] = shared;
        }
        at = end;
    }
    out
}

fn spearman(left: &[f64], right: &[f64]) -> f64 {
    let a = rank_of(left);
    let b = rank_of(right);
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut cov, mut va, mut vb) = (0f64, 0f64, 0f64);
    for slot in 0..a.len() {
        let x = a[slot] - ma;
        let y = b[slot] - mb;
        cov += x * y;
        va += x * x;
        vb += y * y;
    }
    if va == 0.0 || vb == 0.0 {
        return f64::NAN;
    }
    cov / (va.sqrt() * vb.sqrt())
}

/// The probability that a positive is closer than a negative, with the score being minus the distance.
fn auc_of_closer(entries: &[(f64, bool)]) -> f64 {
    let scores: Vec<f64> = entries.iter().map(|(value, _)| *value).collect();
    let ranks = rank_of(&scores);
    let (mut sum, mut positives, mut negatives) = (0f64, 0usize, 0usize);
    for (place, (_, positive)) in entries.iter().enumerate() {
        if *positive {
            sum += ranks[place];
            positives += 1;
        } else {
            negatives += 1;
        }
    }
    let u = sum - (positives * (positives + 1)) as f64 / 2.0;
    u / (positives * negatives) as f64
}

fn edit_distance(left: &[usize], right: &[usize]) -> f64 {
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0usize; right.len() + 1];
    for i in 1..=left.len() {
        current[0] = i;
        for j in 1..=right.len() {
            let cost = if left[i - 1] == right[j - 1] { 0 } else { 1 };
            current[j] = (previous[j] + 1).min(current[j - 1] + 1).min(previous[j - 1] + cost);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()] as f64
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

// ---- is the ordered prime list a free monoid, and how far does one number carry it?

fn mul_checked(a: H, b: H) -> Option<H> {
    let [a0, a1, a2, a3] = a.p;
    let [b0, b1, b2, b3] = b.p;
    let raw = [
        a0.checked_mul(b0)?.checked_sub(a1.checked_mul(b1)?)?.checked_sub(a2.checked_mul(b2)?)?.checked_sub(a3.checked_mul(b3)?)?,
        a0.checked_mul(b1)?.checked_add(a1.checked_mul(b0)?)?.checked_add(a2.checked_mul(b3)?)?.checked_sub(a3.checked_mul(b2)?)?,
        a0.checked_mul(b2)?.checked_sub(a1.checked_mul(b3)?)?.checked_add(a2.checked_mul(b0)?)?.checked_add(a3.checked_mul(b1)?)?,
        a0.checked_mul(b3)?.checked_add(a1.checked_mul(b2)?)?.checked_sub(a2.checked_mul(b1)?)?.checked_add(a3.checked_mul(b0)?)?,
    ];
    Some(H { p: [raw[0] / 2, raw[1] / 2, raw[2] / 2, raw[3] / 2] })
}

fn mul_checked_64(a: H, b: H) -> Option<H> {
    let narrow = |value: i128| -> Option<i64> { i64::try_from(value).ok() };
    let [a0, a1, a2, a3] = [narrow(a.p[0])?, narrow(a.p[1])?, narrow(a.p[2])?, narrow(a.p[3])?];
    let [b0, b1, b2, b3] = [narrow(b.p[0])?, narrow(b.p[1])?, narrow(b.p[2])?, narrow(b.p[3])?];
    let raw = [
        a0.checked_mul(b0)?.checked_sub(a1.checked_mul(b1)?)?.checked_sub(a2.checked_mul(b2)?)?.checked_sub(a3.checked_mul(b3)?)?,
        a0.checked_mul(b1)?.checked_add(a1.checked_mul(b0)?)?.checked_add(a2.checked_mul(b3)?)?.checked_sub(a3.checked_mul(b2)?)?,
        a0.checked_mul(b2)?.checked_sub(a1.checked_mul(b3)?)?.checked_add(a2.checked_mul(b0)?)?.checked_add(a3.checked_mul(b1)?)?,
        a0.checked_mul(b3)?.checked_add(a1.checked_mul(b2)?)?.checked_sub(a2.checked_mul(b1)?)?.checked_add(a3.checked_mul(b0)?)?,
    ];
    Some(H { p: [i128::from(raw[0] / 2), i128::from(raw[1] / 2), i128::from(raw[2] / 2), i128::from(raw[3] / 2)] })
}

fn factor_element(x: H, list: &[H], sizes: &[i128], index: &HashMap<H, usize>) -> (Vec<usize>, H) {
    let mut remaining = x;
    let mut ids = Vec::new();
    loop {
        let mut moved = false;
        let size = norm(remaining);
        for (place, prime) in list.iter().enumerate() {
            // a prime can only divide what its own norm divides, which is what makes the scan cheap
            if sizes[place] <= 1 || size % sizes[place] != 0 {
                continue;
            }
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
    (ids, remaining)
}

fn is_unit(value: H) -> bool {
    units().iter().any(|unit| unit.p == value.p)
}

// ---- the state law: is the map with a quadratic term still a bijection, and how long are its orbits?

const SD: usize = 8;
const SQ: usize = SD * (SD + 1) / 2;

struct StateMap {
    k: u32,
    a: [[i128; SD]; SD],
    q: [[i128; SQ]; SD],
}

impl StateMap {
    fn build(seed: u64, k: u32) -> StateMap {
        let mask = if k >= 64 { i128::MAX } else { (1i128 << k) - 1 };
        let mut rng = seed | 1;
        let mut draw = |bound: i128| -> i128 { (next_of(&mut rng) as i128) % bound };
        let mut map = StateMap { k, a: [[0; SD]; SD], q: [[0; SQ]; SD] };
        loop {
            for row in map.a.iter_mut() {
                for value in row.iter_mut() {
                    *value = draw(mask + 1);
                }
            }
            if odd_determinant(&map.a) {
                break;
            }
        }
        for row in map.q.iter_mut() {
            let mut place = 0;
            for first in 0..SD {
                for second in first..SD {
                    let value = draw(mask + 1);
                    // the square terms are even, so the map is linear mod two and the lifting applies
                    row[place] = if first == second { value & !1 } else { value };
                    place += 1;
                }
            }
        }
        map
    }

    fn step(&self, state: &[i128; SD]) -> [i128; SD] {
        let mask = if self.k >= 64 { i128::MAX } else { (1i128 << self.k) - 1 };
        let mut out = [0i128; SD];
        for row in 0..SD {
            let mut sum = 0i128;
            for column in 0..SD {
                sum += self.a[row][column] * state[column];
            }
            let mut place = 0;
            for first in 0..SD {
                for second in first..SD {
                    let product = if first == second { state[first] * state[second] } else { 2 * state[first] * state[second] };
                    sum += self.q[row][place] * product;
                    place += 1;
                }
            }
            out[row] = sum & mask;
        }
        out
    }

}

fn odd_determinant(matrix: &[[i128; SD]; SD]) -> bool {
    // elimination over the field of two elements
    let mut rows: Vec<Vec<u8>> = matrix.iter().map(|row| row.iter().map(|value| (value.rem_euclid(2)) as u8).collect()).collect();
    let mut rank = 0usize;
    for column in 0..SD {
        let pivot = (rank..SD).find(|row| rows[*row][column] == 1);
        if let Some(row) = pivot {
            rows.swap(rank, row);
            for other in 0..SD {
                if other != rank && rows[other][column] == 1 {
                    for slot in column..SD {
                        rows[other][slot] ^= rows[rank][slot];
                    }
                }
            }
            rank += 1;
        }
    }
    rank == SD
}

fn encode(state: &[i128; SD], k: u32) -> u64 {
    let mut out = 0u64;
    for (slot, value) in state.iter().enumerate() {
        out |= (*value as u64) << (slot as u32 * k);
    }
    out
}

fn decode(index: u64, k: u32) -> [i128; SD] {
    let mut state = [0i128; SD];
    let mask = (1u64 << k) - 1;
    for (slot, value) in state.iter_mut().enumerate() {
        *value = ((index >> (slot as u32 * k)) & mask) as i128;
    }
    state
}

fn orbits(map: &StateMap) -> (usize, f64, usize, usize) {
    let bits = (SD as u32) * map.k;
    let total: u64 = 1u64 << bits;
    let mut seen = vec![false; total as usize];
    let (mut count, mut longest, mut total_length) = (0usize, 0usize, 0usize);
    for start in 0..total {
        if seen[start as usize] {
            continue;
        }
        count += 1;
        let mut at = start;
        let mut length = 0usize;
        loop {
            seen[at as usize] = true;
            length += 1;
            let next = map.step(&decode(at, map.k));
            at = encode(&next, map.k);
            if seen[at as usize] {
                break;
            }
        }
        total_length += length;
        longest = longest.max(length);
    }
    (count, total_length as f64 / count as f64, longest, total as usize)
}

/// The length of the cycle a start falls into, by Floyd, without keeping the states.
fn cycle_length(map: &StateMap, start: [i128; SD], cap: usize) -> usize {
    let (mut slow, mut fast) = (start, start);
    let mut steps = 0usize;
    loop {
        slow = map.step(&slow);
        fast = map.step(&map.step(&fast));
        steps += 1;
        if slow == fast {
            break;
        }
        if steps > cap {
            return 0;
        }
    }
    let mut entry = 0usize;
    slow = start;
    while slow != fast {
        slow = map.step(&slow);
        fast = map.step(&fast);
        entry += 1;
        if entry > cap {
            return 0;
        }
    }
    let mut length = 1usize;
    fast = map.step(&slow);
    while slow != fast {
        fast = map.step(&fast);
        length += 1;
        if length > cap {
            return 0;
        }
    }
    length
}

fn state_law() -> Result<(), String> {
    let k: u32 = std::env::var("K").ok().and_then(|value| value.parse().ok()).unwrap_or(40);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(11);
    let map = StateMap::build(seed, k);
    let small = StateMap::build(seed, 1);
    // the two mod two conditions: the derivative is A, and the map itself is A plus the even squares
    let derivative = odd_determinant(&map.a);
    let mut points = [0i128; SD];
    let mut hit = vec![false; 1 << SD];
    for point in 0..(1usize << SD) {
        for (slot, value) in points.iter_mut().enumerate() {
            *value = ((point >> slot) & 1) as i128;
        }
        let mut reduced = map.step(&points);
        for value in reduced.iter_mut() {
            *value &= 1;
        }
        hit[encode(&reduced, 1) as usize] = true;
    }
    let permutation = hit.iter().filter(|value| **value).count();
    println!(
        "STATEMAP|{k} bits|the derivative has an odd determinant {derivative}|the map mod two reaches {permutation} of {} points|so the map is a bijection on (Z/2^{k})^{SD} {}\u{200b}|measured",
        1usize << SD,
        derivative && permutation == (1 << SD)
    );

    // the orbit law where the whole space can be walked
    if std::env::var("ORBITS").is_ok() {
        for small_k in [2u32, 3u32] {
            let here = StateMap::build(seed, small_k);
            let (count, mean, longest, total) = orbits(&here);
            println!(
                "ORBITS|{small_k} bits a coordinate|{total} states|{count} orbits|mean {mean:.1}|longest {longest}|the longest holds {:.4} of the space|measured",
                longest as f64 / total as f64
            );
        }
    }
    // the cycle length from a random start, by Floyd, where the space is too large to walk
    let starts = 20usize;
    let highest: u32 = std::env::var("HIGHEST").ok().and_then(|value| value.parse().ok()).unwrap_or(16);
    let mut law: Vec<(u32, f64, usize)> = Vec::new();
    for small_k in 2..=highest {
        let here = StateMap::build(seed, small_k);
        let mut lengths: Vec<usize> = Vec::new();
        for trial in 0..starts {
            let mut start = [0i128; SD];
            let mut rng = seed.wrapping_mul(7919).wrapping_add(trial as u64 * 104729 + 1);
            for value in start.iter_mut() {
                *value = (next_of(&mut rng) as i128) & ((1i128 << small_k) - 1);
            }
            lengths.push(cycle_length(&here, start, 20_000_000));
        }
        let mean = lengths.iter().sum::<usize>() as f64 / starts as f64;
        let longest = *lengths.iter().max().unwrap_or(&0);
        law.push((small_k, mean, longest));
        println!("CYCLE|{small_k} bits a coordinate|{starts} starts|mean {mean:.1}|longest {longest}|measured");
    }
    // the law, fitted on the log of the mean, then read at the width the design uses
    if law.len() >= 3 {
        let n = law.len() as f64;
        let mean_x = law.iter().map(|(k, _, _)| *k as f64).sum::<f64>() / n;
        let mean_y = law.iter().map(|(_, mean, _)| mean.log2()).sum::<f64>() / n;
        let mut num = 0f64;
        let mut den = 0f64;
        for (k, mean, _) in law.iter() {
            num += (*k as f64 - mean_x) * (mean.log2() - mean_y);
            den += (*k as f64 - mean_x).powi(2);
        }
        let slope = num / den;
        let at = mean_y + slope * (k as f64 - mean_x);
        println!("CYCLELAW|the mean cycle length grows {slope:.3} bits for every bit of a coordinate|at {k} bits that is 2^{at:.1}|measured");
    }

    // a long walk at the real width: does a state ever come back
    if std::env::var("WALK").is_ok() {
    let steps: usize = std::env::var("STEPS").ok().and_then(|value| value.parse().ok()).unwrap_or(10_000_000);
    let mut at = [0i128; SD];
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    for value in at.iter_mut() {
        *value = (next_of(&mut rng) as i128) & ((1i128 << k) - 1);
    }
    let mut seen: std::collections::HashSet<[i128; SD]> = std::collections::HashSet::new();
    let mut repeats = 0usize;
    let mut first_repeat = 0usize;
    for step in 0..steps {
        if !seen.insert(at) {
            repeats += 1;
            if first_repeat == 0 {
                first_repeat = step;
            }
        }
        at = map.step(&at);
    }
    println!("WALK|{steps} steps at {k} bits|{repeats} repeated states|first repeat at step {first_repeat}|measured");
    }

    // the contractive variant: one coordinate, s <- (3 s + c) >> shift, which drops low bits and so merges states
    let mask = (1i128 << k) - 1;
    for shift in [1u32, 2u32, 4u32] {
        let starts = 200usize;
        let mut lengths: Vec<usize> = Vec::new();
        for trial in 0..starts {
            let mut at: i128 = (trial as i128 * 7919 + 13) & mask;
            let mut seen: std::collections::HashSet<i128> = std::collections::HashSet::new();
            let mut length = 0usize;
            loop {
                if !seen.insert(at) {
                    break;
                }
                at = ((3 * at + 1) >> shift) & mask;
                length += 1;
                if length > 100_000 {
                    break;
                }
            }
            lengths.push(length);
        }
        lengths.sort_unstable();
        println!(
            "SHRINK|shift {shift}|{starts} starts|steps until the state repeats|smallest {}|median {}|largest {}|measured",
            lengths[0],
            lengths[starts / 2],
            lengths[starts - 1]
        );
    }
    let _ = small;
    Ok(())
}

fn free() -> Result<(), String> {
    let list = primes(1024);
    let index: HashMap<H, usize> = list.iter().enumerate().map(|(id, prime)| (*prime, id)).collect();
    let prime_sizes: Vec<i128> = list.iter().map(|prime| norm(*prime)).collect();
    let two = *list.iter().find(|prime| norm(**prime) == 2).ok_or("no prime of norm two")?;
    let three = *list.iter().find(|prime| norm(**prime) == 3).ok_or("no prime of norm three")?;
    let forward = mul(two, three);
    let backward = mul(three, two);
    // the unit that carries one order to the other: u = (p1 p0) (p0 p1)^-1
    let scale = norm(forward);
    let scaled = raw_mul(backward.p, conj(forward).p);
    let mut unit = H { p: [0; 4] };
    let mut exact = true;
    for slot in 0..4 {
        if scaled[slot] % (2 * scale) != 0 {
            exact = false;
        }
        unit.p[slot] = scaled[slot] / (2 * scale);
    }
    println!(
        "FREE|the two bit primes|norm {} and {}|p0 p1 and p1 p0 differ|their ratio divides exactly {exact}|the ratio is a unit {}|the ratio {:?}|measured",
        norm(two),
        norm(three),
        is_unit(unit),
        unit.p
    );

    // every bit string up to length twelve, for two choices of generator pair
    let longest = std::env::var("LONGEST").ok().and_then(|value| value.parse().ok()).unwrap_or(12usize);
    let pair_of = |first: i128, second: i128| -> (H, H) {
        let left = *list.iter().find(|prime| norm(**prime) == first).unwrap_or(&two);
        let right = *list.iter().find(|prime| norm(**prime) == second).unwrap_or(&three);
        (left, right)
    };
    for (first, second) in [(2i128, 3i128), (3, 5)] {
        let (p0, p1) = pair_of(first, second);
        let forward = mul(p0, p1);
        let backward = mul(p1, p0);
        let scale = norm(forward);
        let scaled = raw_mul(backward.p, conj(forward).p);
        let mut ratio = H { p: [0; 4] };
        let mut divides = true;
        for slot in 0..4 {
            if scaled[slot] % (2 * scale) != 0 {
                divides = false;
            }
            ratio.p[slot] = scaled[slot] / (2 * scale);
        }
        println!(
            "FREE|generators of norm {first} and {second}|p0 p1 and p1 p0 are {}|their ratio divides exactly {divides}|that ratio is a unit {}|{:?}|measured",
            if forward.p == backward.p { "equal" } else { "different" },
            divides && is_unit(ratio),
            ratio.p
        );
        let mut strings = 0usize;
        let mut same = 0usize;
        let mut backwards = 0usize;
        let mut other = 0usize;
        let mut elements: std::collections::HashSet<H> = std::collections::HashSet::new();
        let mut lists: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut example: Option<(String, Vec<usize>, Vec<usize>)> = None;
        let mut leftover = 0usize;
        let mut seen: HashMap<H, String> = HashMap::new();
        let mut collision: Option<(String, String)> = None;
        for length in 1..=longest {
            for mask in 0..(1u32 << length) {
                let mut element = H { p: [2, 0, 0, 0] };
                let mut wanted: Vec<usize> = Vec::with_capacity(length);
                let mut written = String::new();
                for at in 0..length {
                    let bit = (mask >> (length - 1 - at)) & 1;
                    let prime = if bit == 0 { p0 } else { p1 };
                    element = mul(element, prime);
                    wanted.push(*index.get(&prime).unwrap_or(&0));
                    written.push(if bit == 0 { '0' } else { '1' });
                }
                strings += 1;
                let shape = canonical(element);
                elements.insert(shape);
                if collision.is_none() {
                    match seen.get(&shape) {
                        Some(earlier) => collision = Some((earlier.clone(), written.clone())),
                        None => {
                            seen.insert(shape, written.clone());
                        }
                    }
                }
                let (found, rest) = factor_element(element, &list, &prime_sizes, &index);
                if !is_unit(rest) {
                    leftover += 1;
                }
                lists.insert(found.clone());
                if found == wanted {
                    same += 1;
                } else {
                    let mut reversed = wanted.clone();
                    reversed.reverse();
                    if found == reversed {
                        backwards += 1;
                    } else {
                        other += 1;
                    }
                    if example.is_none() {
                        example = Some((written.clone(), wanted.clone(), found.clone()));
                    }
                }
            }
        }
        println!(
            "FREE|bit alphabet of norms {first} and {second}|{strings} strings up to length {longest}|{same} factor back in the order they were built|{backwards} come back reversed|{other} come back in another order|{} distinct elements|{} distinct factor lists|{leftover} leave a unit behind|measured",
            elements.len(),
            lists.len()
        );
        if let Some((written, wanted, found)) = example {
            let name = |ids: &[usize]| -> String { ids.iter().map(|id| id.to_string()).collect::<Vec<String>>().join(",") };
            println!("FREE|first disagreement at norms {first} and {second}|the string {written} was built as [{}] and factors back as [{}]|measured", name(&wanted), name(&found));
        }
        if let Some((earlier, later)) = collision {
            println!("FREE|first collision at norms {first} and {second}|the strings {earlier} and {later} are the same element after the units are divided out|measured");
        }
    }

    // the byte alphabet: 256 prime classes, a sample of the strings
    let alphabet: Vec<H> = list.iter().take(256).copied().collect();
    let highest = alphabet.iter().map(|prime| norm(*prime)).max().unwrap_or(0);
    let draws = std::env::var("DRAWS").ok().and_then(|value| value.parse().ok()).unwrap_or(3_000usize);
    let mut rng: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(11);
    let mut sampled = 0usize;
    let mut sampled_same = 0usize;
    let mut sampled_elements: std::collections::HashSet<H> = std::collections::HashSet::new();
    for _ in 0..draws {
        let length = 4 + (next_of(&mut rng) as usize) % 9;
        let mut element = H { p: [2, 0, 0, 0] };
        let mut wanted: Vec<usize> = Vec::with_capacity(length);
        for _ in 0..length {
            let pick = (next_of(&mut rng) as usize) % alphabet.len();
            element = mul(element, alphabet[pick]);
            wanted.push(pick);
        }
        sampled += 1;
        sampled_elements.insert(canonical(element));
        let (found, _) = factor_element(element, &list, &prime_sizes, &index);
        if found == wanted {
            sampled_same += 1;
        }
    }
    println!(
        "FREE|byte alphabet|{} primes, norm up to {highest}|{sampled} sampled strings of length 4 to 12|{sampled_same} factor back in the order they were built|{} distinct elements|measured",
        alphabet.len(),
        sampled_elements.len()
    );

    // how far one number carries a string
    let corpus = std::env::var("CORPUS").ok();
    let mut letters: Vec<u32> = Vec::new();
    if let Some(path) = corpus {
        let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        for character in characters(&bytes) {
            if (0x0600..=0x06ff).contains(&character) && !letters.contains(&character) {
                letters.push(character);
            }
        }
    }
    letters.sort_unstable();
    let mut lowest = (i128::MAX, 0u32);
    let mut highest_norm = (0i128, 0u32);
    for code in letters.iter() {
        let size = norm(character(*code));
        if size < lowest.0 {
            lowest = (size, *code);
        }
        if size > highest_norm.0 {
            highest_norm = (size, *code);
        }
    }
    let reach = |prime: H| -> (usize, usize) {
        let mut wide = H { p: [2, 0, 0, 0] };
        let mut narrow = H { p: [2, 0, 0, 0] };
        let mut wide_at = 0usize;
        let mut narrow_at = 0usize;
        while let Some(next) = mul_checked(wide, prime) {
            wide = next;
            wide_at += 1;
        }
        while let Some(next) = mul_checked_64(narrow, prime) {
            narrow = next;
            narrow_at += 1;
        }
        (wide_at, narrow_at)
    };
    let (wide_big, narrow_big) = reach(character(highest_norm.1));
    let (wide_small, narrow_small) = reach(character(lowest.1));
    println!(
        "NORM|the letter map|{} letters|norm from {} to {}|{:.2} to {:.2} bits a letter|the widest letter carries {narrow_big} in i64 and {wide_big} in i128|the narrowest carries {narrow_small} in i64 and {wide_small} in i128|measured",
        letters.len(),
        lowest.0,
        highest_norm.0,
        (lowest.0 as f64).log2(),
        (highest_norm.0 as f64).log2()
    );
    let (bit_wide, bit_narrow) = reach(three);
    let (two_wide, two_narrow) = reach(two);
    println!(
        "NORM|bit alphabet|the larger prime has norm {}|carries {bit_narrow} in i64 and {bit_wide} in i128|the norm two prime carries {two_narrow} in i64 and {two_wide} in i128|measured",
        norm(three)
    );
    Ok(())
}

fn link() -> Result<(), String> {
    let corpus_path = std::env::var("CORPUS").map_err(|_| "CORPUS is the text".to_string())?;
    let bytes = std::fs::read(&corpus_path).map_err(|e| format!("{corpus_path}: {e}"))?;
    let limit: usize = std::env::var("LIMIT").ok().and_then(|value| value.parse().ok()).unwrap_or(600_000);
    let top_size: usize = std::env::var("TOP").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    let blocks: usize = std::env::var("BLOCKS").ok().and_then(|value| value.parse().ok()).unwrap_or(100);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(11);
    let mut tokens = words(&bytes);
    tokens.truncate(limit);

    let mut index: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut vocab: Vec<Vec<u32>> = Vec::new();
    let mut stream: Vec<usize> = Vec::with_capacity(tokens.len());
    for word in tokens.iter() {
        let id = match index.get(word) {
            Some(id) => *id,
            None => {
                let id = vocab.len();
                index.insert(word.clone(), id);
                vocab.push(word.clone());
                id
            }
        };
        stream.push(id);
    }
    let mut frequency = vec![0u32; vocab.len()];
    for id in stream.iter() {
        frequency[*id] += 1;
    }
    let mut order: Vec<usize> = (0..vocab.len()).collect();
    order.sort_by(|a, b| frequency[*b].cmp(&frequency[*a]).then(a.cmp(b)));
    let top: Vec<usize> = order.iter().take(top_size).copied().collect();

    // the representation, built exactly as the model builds it
    let list = primes(1024);
    let prime_index: HashMap<H, usize> = list.iter().enumerate().map(|(id, prime)| (*prime, id)).collect();
    let mut letters: HashMap<u32, Vec<usize>> = HashMap::new();
    for word in vocab.iter() {
        for code in word.iter() {
            if !letters.contains_key(code) {
                letters.insert(*code, letter_primes(*code, &list, &prime_index));
            }
        }
    }
    let ordered: Vec<Vec<usize>> = vocab.iter().map(|word| word.iter().flat_map(|code| letters[code].iter().copied()).collect()).collect();
    let mut used: Vec<usize> = ordered.iter().flat_map(|row| row.iter().copied()).collect();
    used.sort_unstable();
    used.dedup();
    println!("PRIMES|{} distinct primes over {} words|{} letters|measured", used.len(), vocab.len(), letters.len());
    let slot: HashMap<usize, usize> = used.iter().enumerate().map(|(place, id)| (*id, place)).collect();
    let multiset: Vec<Vec<u32>> = ordered
        .iter()
        .map(|row| {
            let mut out = vec![0u32; used.len()];
            for prime in row.iter() {
                out[slot[prime]] += 1;
            }
            out
        })
        .collect();
    let weighted: Vec<Vec<f64>> = vocab
        .iter()
        .map(|word| {
            let mut out = vec![0f64; used.len()];
            for (position, code) in word.iter().enumerate() {
                let weight = 1.0 / (1.0 + position.min(15) as f64);
                for prime in letters[code].iter() {
                    out[slot[prime]] += weight;
                }
            }
            out
        })
        .collect();

    let block_table = |stream: &[usize]| -> Vec<Vec<u32>> {
        let size = (stream.len() / blocks).max(1);
        let mut out = vec![vec![0u32; vocab.len()]; blocks];
        for (position, id) in stream.iter().enumerate() {
            out[(position / size).min(blocks - 1)][*id] += 1;
        }
        out
    };
    let table = block_table(&stream);
    let mut shuffled = stream.clone();
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    for position in (1..shuffled.len()).rev() {
        let other = (next_of(&mut rng) as usize) % (position + 1);
        shuffled.swap(position, other);
    }
    let shuffled_table = block_table(&shuffled);

    let pair_count = top.len() * (top.len() - 1) / 2;
    let pair_of = |place: usize| -> (usize, usize) {
        // place is the index into the upper triangle in row order
        let mut remaining = place;
        for i in 0..top.len() {
            let row = top.len() - i - 1;
            if remaining < row {
                return (i, i + 1 + remaining);
            }
            remaining -= row;
        }
        (0, 1)
    };
    let margins = |table: &Vec<Vec<u32>>| -> Vec<(i64, i64)> {
        let mut out = Vec::with_capacity(pair_count);
        for i in 0..top.len() {
            for j in (i + 1)..top.len() {
                let (a, b) = (top[i], top[j]);
                let (mut agree, mut disagree) = (0i64, 0i64);
                for x in 0..blocks {
                    for y in (x + 1)..blocks {
                        let (a_x, a_y) = (table[x][a], table[y][a]);
                        let (b_x, b_y) = (table[x][b], table[y][b]);
                        if a_x == a_y || b_x == b_y {
                            continue;
                        }
                        if (a_x > a_y) == (b_x > b_y) {
                            agree += 1;
                        } else {
                            disagree += 1;
                        }
                    }
                }
                out.push((agree, disagree));
            }
        }
        out
    };
    let real = margins(&table);
    let shuffled_marks = margins(&shuffled_table);
    let count = |marks: &Vec<(i64, i64)>| -> (usize, usize, usize, usize, usize) {
        let (mut direct, mut inverse, mut flat, mut strong_direct, mut strong_inverse) = (0, 0, 0, 0, 0);
        for (agree, disagree) in marks.iter() {
            let margin = agree - disagree;
            let total = agree + disagree;
            if total == 0 || margin == 0 {
                flat += 1;
            } else if margin > 0 {
                direct += 1;
                if 4 * margin > total {
                    strong_direct += 1;
                }
            } else {
                inverse += 1;
                if -4 * margin > total {
                    strong_inverse += 1;
                }
            }
        }
        (direct, inverse, flat, strong_direct, strong_inverse)
    };
    for (name, marks) in [("real", &real), ("shuffled", &shuffled_marks)].iter() {
        let (direct, inverse, flat, strong_direct, strong_inverse) = count(marks);
        println!("LINKREPRO|{name}|{} words|{pair_count} pairs|{direct} direct|{inverse} inverse|{flat} flat|{strong_direct} strong direct|{strong_inverse} strong inverse|{blocks} blocks|measured", top.len());
    }

    let margin: Vec<f64> = real.iter().map(|(agree, disagree)| (agree - disagree) as f64).collect();
    let strength: Vec<f64> = real
        .iter()
        .map(|(agree, disagree)| {
            let total = (agree + disagree) as f64;
            if total == 0.0 {
                0.0
            } else {
                (agree - disagree).abs() as f64 / total
            }
        })
        .collect();
    let mut distance_ordered = Vec::with_capacity(pair_count);
    let mut distance_multiset = Vec::with_capacity(pair_count);
    let mut distance_weighted = Vec::with_capacity(pair_count);
    for place in 0..pair_count {
        let (i, j) = pair_of(place);
        let (a, b) = (top[i], top[j]);
        distance_ordered.push(edit_distance(&ordered[a], &ordered[b]));
        distance_multiset.push(
            multiset[a]
                .iter()
                .zip(multiset[b].iter())
                .map(|(left, right)| (*left as i64 - *right as i64).unsigned_abs() as f64)
                .sum::<f64>(),
        );
        distance_weighted.push(weighted[a].iter().zip(weighted[b].iter()).map(|(left, right)| (left - right).abs()).sum::<f64>());
    }

    // the same number of random pairs, matched on the pair's two lengths
    let mut pool: HashMap<usize, Vec<usize>> = HashMap::new();
    for (id, word) in vocab.iter().enumerate() {
        pool.entry(word.len()).or_default().push(id);
    }
    // ten draws for every pair, so the mean is the pair's own length matched null and can be subtracted
    let draws = 10usize;
    let mut control_ordered = Vec::with_capacity(pair_count);
    let mut control_multiset = Vec::with_capacity(pair_count);
    for place in 0..pair_count {
        let (i, j) = pair_of(place);
        let left_pool = &pool[&vocab[top[i]].len()];
        let right_pool = &pool[&vocab[top[j]].len()];
        let (mut sum_ordered, mut sum_multiset) = (0f64, 0f64);
        for _ in 0..draws {
            let a = left_pool[(next_of(&mut rng) as usize) % left_pool.len()];
            let b = right_pool[(next_of(&mut rng) as usize) % right_pool.len()];
            sum_ordered += edit_distance(&ordered[a], &ordered[b]);
            sum_multiset += multiset[a]
                .iter()
                .zip(multiset[b].iter())
                .map(|(left, right)| (*left as i64 - *right as i64).unsigned_abs() as f64)
                .sum::<f64>();
        }
        control_ordered.push(sum_ordered / draws as f64);
        control_multiset.push(sum_multiset / draws as f64);
    }
    let residual_ordered: Vec<f64> = (0..pair_count).map(|place| distance_ordered[place] - control_ordered[place]).collect();
    let residual_multiset: Vec<f64> = (0..pair_count).map(|place| distance_multiset[place] - control_multiset[place]).collect();
    println!(
        "RESIDUAL|the pair's ordered distance minus the mean of {draws} length matched random pairs|rho {:+.4} against the margin|rho {:+.4} against the absolute margin over its total|measured",
        spearman(&residual_ordered, &margin),
        spearman(&residual_ordered, &strength)
    );
    println!("RESIDUAL|multiset|rho {:+.4} against the margin|measured", spearman(&residual_multiset, &margin));
    let group = |values: &Vec<f64>, want: i64| -> (f64, f64, usize) {
        let taken: Vec<f64> = (0..pair_count)
            .filter(|place| {
                let margin_here = real[*place].0 - real[*place].1;
                (margin_here > 0 && want > 0) || (margin_here < 0 && want < 0)
            })
            .map(|place| values[place])
            .collect();
        let n = taken.len();
        let mean = taken.iter().sum::<f64>() / n as f64;
        let variance = taken.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
        (mean, variance, n)
    };
    for (name, values) in [("ordered", &residual_ordered), ("multiset", &residual_multiset)].iter() {
        let (direct_mean, direct_variance, direct_n) = group(values, 1);
        let (inverse_mean, inverse_variance, inverse_n) = group(values, -1);
        let standard = (direct_variance / direct_n as f64 + inverse_variance / inverse_n as f64).sqrt();
        println!(
            "RESIDUAL|{name}|direct mean {direct_mean:+.3} of {direct_n}|inverse mean {inverse_mean:+.3} of {inverse_n}|difference {:+.3}|z {:+.2}|measured",
            direct_mean - inverse_mean,
            (direct_mean - inverse_mean) / standard.max(1e-12)
        );
    }
    // the same correlation inside each length stratum, so no length term can produce it
    let mut strata: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for place in 0..pair_count {
        let (i, j) = pair_of(place);
        strata.entry((vocab[top[i]].len(), vocab[top[j]].len())).or_default().push(place);
    }
    let mut weighted_rho = 0f64;
    let mut weight_total = 0usize;
    let mut used_strata = 0usize;
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    let mut keys: Vec<(usize, usize)> = strata.keys().copied().collect();
    keys.sort_unstable();
    for key in keys.iter() {
        let places = &strata[key];
        if places.len() < 100 {
            continue;
        }
        let left: Vec<f64> = places.iter().map(|place| distance_ordered[*place]).collect();
        let right: Vec<f64> = places.iter().map(|place| margin[*place]).collect();
        let rho = spearman(&left, &right);
        if rho.is_nan() {
            continue;
        }
        weighted_rho += rho * places.len() as f64;
        weight_total += places.len();
        used_strata += 1;
        lowest = lowest.min(rho);
        highest = highest.max(rho);
    }
    println!(
        "STRATUM|ordered distance against the margin, inside a fixed pair of lengths|weighted mean rho {:+.4}|{used_strata} strata of at least 100 pairs|{weight_total} pairs|range {lowest:+.4} to {highest:+.4}|measured",
        if weight_total > 0 { weighted_rho / weight_total as f64 } else { f64::NAN }
    );
    let mut length_sum: Vec<f64> = Vec::with_capacity(pair_count);
    for place in 0..pair_count {
        let (i, j) = pair_of(place);
        length_sum.push((vocab[top[i]].len() + vocab[top[j]].len()) as f64);
    }
    println!(
        "CONFOUND|the two lengths added, against the margin|rho {:+.4}|against the ordered distance|rho {:+.4}|measured",
        spearman(&length_sum, &margin),
        spearman(&length_sum, &distance_ordered)
    );
    let mut entries_residual: Vec<(f64, bool)> = Vec::new();
    for place in 0..pair_count {
        let margin_here = real[place].0 - real[place].1;
        if margin_here == 0 {
            continue;
        }
        entries_residual.push((-residual_ordered[place], margin_here > 0));
    }
    let auc_residual = auc_of_closer(&entries_residual);
    let positive_residual = entries_residual.iter().filter(|(_, positive)| *positive).count();
    let negative_residual = entries_residual.len() - positive_residual;
    let null_residual = (((positive_residual + negative_residual + 1) as f64) / (12.0 * positive_residual as f64 * negative_residual as f64)).sqrt();
    println!("AUC|length controlled|{auc_residual:.4}|{positive_residual} direct|{negative_residual} inverse|z {:+.2}|measured", (auc_residual - 0.5) / null_residual);
    let mut cut_residual = residual_ordered.clone();
    let cut_at = median(&mut cut_residual);
    let mut hit_residual = 0usize;
    for place in 0..pair_count {
        if real[place].0 == real[place].1 {
            continue;
        }
        if (residual_ordered[place] <= cut_at) == (real[place].0 > real[place].1) {
            hit_residual += 1;
        }
    }
    let non_flat = real.iter().filter(|(agree, disagree)| agree != disagree).count();
    println!("SIGN|length controlled, closer than the median predicts direct|{hit_residual} of {non_flat} correct|{:.4}|measured", hit_residual as f64 / non_flat as f64);

    for (name, distance) in [
        ("ordered hurwitz list", &distance_ordered),
        ("multiset of primes", &distance_multiset),
        ("position weighted primes", &distance_weighted),
        ("random pairs, matched lengths", &control_ordered),
    ]
    .iter()
    {
        let rho = spearman(distance, &margin);
        let rho_strength = spearman(distance, &strength);
        println!("SPEARMAN|{name} vs the block margin|rho {rho:+.4}|vs the absolute margin over its total|rho {rho_strength:+.4}|{pair_count} pairs|measured");
    }
    println!("SPEARMAN|random pairs, matched lengths, multiset vs the block margin|rho {:+.4}|{pair_count} pairs|measured", spearman(&control_multiset, &margin));
    println!("SPEARMAN|shuffled stream margin vs the ordered distance|rho {:+.4}|{pair_count} pairs|measured", spearman(&distance_ordered, &shuffled_marks.iter().map(|(agree, disagree)| (agree - disagree) as f64).collect::<Vec<f64>>()));

    // the permutation null for the correlation itself
    let permutations = 200usize;
    let mut exceed = 0usize;
    let mut null: Vec<f64> = Vec::with_capacity(permutations);
    for _ in 0..permutations {
        let mut drawn = margin.clone();
        for position in (1..drawn.len()).rev() {
            let other = (next_of(&mut rng) as usize) % (position + 1);
            drawn.swap(position, other);
        }
        let rho = spearman(&distance_ordered, &drawn);
        if rho.abs() >= spearman(&distance_ordered, &margin).abs() {
            exceed += 1;
        }
        null.push(rho);
    }
    let mean_null = null.iter().sum::<f64>() / permutations as f64;
    let sd_null = (null.iter().map(|value| (value - mean_null).powi(2)).sum::<f64>() / (permutations - 1) as f64).sqrt();
    println!("NULL|{permutations} permutations of the margin|ordered distance|null mean {mean_null:+.4}|null sd {sd_null:.4}|{exceed} of {permutations} at least as large as the observed|measured");

    // is the inverse farther, or is it only not close: the two distributions against each other
    let mut entries: Vec<(f64, bool)> = Vec::new();
    for place in 0..pair_count {
        let margin_here = real[place].0 - real[place].1;
        if margin_here == 0 {
            continue;
        }
        entries.push((-distance_ordered[place], margin_here > 0));
    }
    let auc = auc_of_closer(&entries);
    let positives = entries.iter().filter(|(_, positive)| *positive).count();
    let negatives = entries.len() - positives;
    let null_sd = (((positives + negatives + 1) as f64) / (12.0 * positives as f64 * negatives as f64)).sqrt();
    println!("AUC|a direct pair is closer than an inverse pair, ordered distance|{auc:.4}|{positives} direct|{negatives} inverse|z {:+.2}|measured", (auc - 0.5) / null_sd);

    let mut direct_ordered: Vec<f64> = Vec::new();
    let mut inverse_ordered: Vec<f64> = Vec::new();
    let mut direct_multiset: Vec<f64> = Vec::new();
    let mut inverse_multiset: Vec<f64> = Vec::new();
    for place in 0..pair_count {
        let margin_here = real[place].0 - real[place].1;
        if margin_here > 0 {
            direct_ordered.push(distance_ordered[place]);
            direct_multiset.push(distance_multiset[place]);
        } else if margin_here < 0 {
            inverse_ordered.push(distance_ordered[place]);
            inverse_multiset.push(distance_multiset[place]);
        }
    }
    let mut control_here = control_ordered.clone();
    println!(
        "DISTRIBUTION|ordered distance|direct median {:.1} mean {:.2}|inverse median {:.1} mean {:.2}|random pairs median {:.1} mean {:.2}|measured",
        median(&mut direct_ordered.clone()),
        direct_ordered.iter().sum::<f64>() / direct_ordered.len() as f64,
        median(&mut inverse_ordered.clone()),
        inverse_ordered.iter().sum::<f64>() / inverse_ordered.len() as f64,
        median(&mut control_here),
        control_ordered.iter().sum::<f64>() / control_ordered.len() as f64
    );
    println!(
        "DISTRIBUTION|multiset distance|direct median {:.1}|inverse median {:.1}|random pairs median {:.1}|measured",
        median(&mut direct_multiset.clone()),
        median(&mut inverse_multiset.clone()),
        median(&mut control_multiset.clone())
    );

    // the rule the question asks for: close means direct
    let mut threshold = distance_ordered.clone();
    let cut = median(&mut threshold);
    let mut hit = 0usize;
    for place in 0..pair_count {
        if real[place].0 == real[place].1 {
            continue;
        }
        let guess = distance_ordered[place] <= cut;
        if guess == (real[place].0 > real[place].1) {
            hit += 1;
        }
    }
    let base = (positives as f64 / entries.len() as f64).max(negatives as f64 / entries.len() as f64);
    println!(
        "SIGN|closer than the median distance predicts direct|{hit} of {} correct|{:.4}|the best constant guess is the base rate {:.4}|measured",
        entries.len(),
        hit as f64 / entries.len() as f64,
        base
    );

    // anagram pairs: distance zero in the multiset, so the multiset cannot separate them at all
    let mut zero_multiset = 0usize;
    let mut zero_direct = 0usize;
    let mut zero_inverse = 0usize;
    for place in 0..pair_count {
        if distance_multiset[place] == 0.0 {
            zero_multiset += 1;
            if real[place].0 > real[place].1 {
                zero_direct += 1;
            } else if real[place].0 < real[place].1 {
                zero_inverse += 1;
            }
        }
    }
    println!("ZERO|{zero_multiset} pairs at multiset distance zero|{zero_direct} direct|{zero_inverse} inverse|measured");
    Ok(())
}

fn decoder_check() -> Result<(), String> {
    let hidden = 16usize;
    let rows = 49usize;
    let mut net = Net::new(8, 8, hidden, 60, rows, 11);
    // a real shape of list: twelve primes then END, which is what a word costs
    let mut list: Vec<usize> = vec![3, 17, 41, 2, 9, 33, 7, 21, 48, 5, 12, 30];
    if let Ok(value) = std::env::var("LIST") {
        let take: usize = value.parse().unwrap_or(1);
        list.truncate(take);
    }
    if std::env::var("ZERO").is_ok() {
        for value in net.dec_rec.iter_mut() {
            *value = 0.0;
        }
        for value in net.dec_in.iter_mut() {
            *value = 0.0;
        }
    }
    let mut rng = 12345u64;
    let h: Vec<f64> = (0..hidden).map(|_| noise_of(&mut rng)).collect();
    let step = 1e-3f64;
    let base = net.decoder_cost(&h, &list);
    // the analytic gradients, from the update the step makes at a rate of one
    let mut worker = net.clone_for_check();
    let before_w = worker.dec_w.clone();
    let before_b = worker.dec_b.clone();
    let before_e = worker.dec_e.clone();
    let before_rec = worker.dec_rec.clone();
    let before_in = worker.dec_in.clone();
    let before_br = worker.dec_br.clone();
    let analytic_h = worker.decoder_step(&h, &list, 1.0);
    let grad_of = |before: &Vec<f64>, after: &Vec<f64>| -> Vec<f64> { before.iter().zip(after.iter()).map(|(a, b)| a - b).collect() };
    let _ = (&before_b, &before_e, &before_rec, &before_in, &before_br);
    let mut worst = 0f64;
    let mut report = Vec::new();
    for (name, before, after) in [("dec_w", &before_w, &worker.dec_w), ("dec_b", &before_b, &worker.dec_b), ("dec_e", &before_e, &worker.dec_e), ("dec_rec", &before_rec, &worker.dec_rec), ("dec_in", &before_in, &worker.dec_in), ("dec_br", &before_br, &worker.dec_br)].iter() {
        let grad = grad_of(before, after);
        let mut worst_here = 0f64;
        let (mut dot, mut na, mut nf) = (0f64, 0f64, 0f64);
        for at in 0..grad.len() {
            let mut up = net.clone_for_check();
            let mut down = net.clone_for_check();
            match *name {
                "dec_w" => { up.dec_w[at] += step; down.dec_w[at] -= step; }
                "dec_b" => { up.dec_b[at] += step; down.dec_b[at] -= step; }
                "dec_e" => { up.dec_e[at] += step; down.dec_e[at] -= step; }
                "dec_rec" => { up.dec_rec[at] += step; down.dec_rec[at] -= step; }
                "dec_in" => { up.dec_in[at] += step; down.dec_in[at] -= step; }
                _ => { up.dec_br[at] += step; down.dec_br[at] -= step; }
            }
            let here = (up.decoder_cost(&h, &list) - down.decoder_cost(&h, &list)) / (2.0 * step);
            let scaled = grad[at] / std::f64::consts::LN_2;
            dot += scaled * here;
            na += scaled * scaled;
            nf += here * here;
            // the step works in nats and the cost is in bits, so the analytic gradient carries 1/ln 2
            let relative = if scaled.abs() > 1e-7 { ((here - scaled) / scaled).abs() } else { (here - scaled).abs() };
            worst_here = worst_here.max(relative);
            if report.len() < 6 {
                report.push(format!("{name}[{at}] analytic {:.6e} scaled {:.6e} finite {here:.6e}", grad[at], scaled));
            }
        }
        worst = worst.max(worst_here);
        let cosine = if na > 0.0 && nf > 0.0 { dot / (na.sqrt() * nf.sqrt()) } else { f64::NAN };
        println!("CHECK|{name}|{} entries|cosine with the finite difference {cosine:.4}|worst relative difference {worst_here:.3}|measured", grad.len());
    }
    let mut worst_h = 0f64;
    let (mut dot_h, mut na_h, mut nf_h) = (0f64, 0f64, 0f64);
    for slot in 0..hidden {
        let mut up = h.clone();
        let mut down = h.clone();
        up[slot] += step;
        down[slot] -= step;
        let here = (net.decoder_cost(&up, &list) - net.decoder_cost(&down, &list)) / (2.0 * step);
        let scaled = analytic_h[slot] / std::f64::consts::LN_2;
        dot_h += scaled * here;
        na_h += scaled * scaled;
        nf_h += here * here;
        let relative = if scaled.abs() > 1e-7 { ((here - scaled) / scaled).abs() } else { (here - scaled).abs() };
        worst_h = worst_h.max(relative);
    }
    let cosine_h = if na_h > 0.0 && nf_h > 0.0 { dot_h / (na_h.sqrt() * nf_h.sqrt()) } else { f64::NAN };
    println!("CHECK|h|{hidden} entries|cosine {cosine_h:.4}|worst relative difference {worst_h:.3}|measured");
    println!("CHECK|loss|{base:.6} bits for {} steps|measured", list.len() + 1);
    for line in report {
        println!("CHECK|{line}|measured");
    }
    Ok(())
}

fn save_checkpoint(path: &str, net: &Net, steps: usize) -> std::io::Result<()> {
    use std::io::Write;
    let flat = gather(net);
    let mut file = std::fs::File::create(path)?;
    file.write_all(b"RUTRIX1\0")?;
    file.write_all(&(steps as u64).to_le_bytes())?;
    file.write_all(&(flat.len() as u64).to_le_bytes())?;
    for value in flat.iter() { file.write_all(&value.to_le_bytes())?; }
    file.flush()
}

fn load_checkpoint(path: &str, net: &mut Net) -> std::io::Result<usize> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < 24 || &bytes[0..8] != b"RUTRIX1\0" { return Ok(0); }
    let steps = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8])) as usize;
    let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap_or([0; 8])) as usize;
    if bytes.len() < 24 + count * 8 { return Ok(0); }
    let mut flat = Vec::with_capacity(count);
    for at in 0..count {
        let start = 24 + at * 8;
        flat.push(f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap_or([0; 8])));
    }
    if flat.len() != gather(net).len() { return Ok(0); }
    scatter(net, &flat);
    Ok(steps)
}

fn main() -> Result<(), String> {
    if std::env::var("MODE").map(|value| value == "link").unwrap_or(false) {
        return link();
    }
    if std::env::var("MODE").map(|value| value == "free").unwrap_or(false) {
        return free();
    }
    if std::env::var("MODE").map(|value| value == "state").unwrap_or(false) {
        return state_law();
    }
    if std::env::var("MODE").map(|value| value == "checkdec").unwrap_or(false) {
        return decoder_check();
    }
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
    if let Some(message) = tie_width_error(tie(), width, hidden) {
        return Err(message);
    }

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
    // the ordered prime list of every word, after the compaction: the compositional output reads this
    let mut seq: Vec<Vec<usize>> = vec![Vec::new(); unknown + 1];
    for (id, word) in table.iter().enumerate() {
        let mut list: Vec<usize> = Vec::new();
        for code in word.iter() {
            for prime in letters.get(code).map(|value| value.as_slice()).unwrap_or(&[]).iter() {
                list.push(*compact.get(prime).unwrap_or(&0));
            }
        }
        seq[id] = list;
    }

    let encode = |word: &[u32]| -> usize { *index.get(word).unwrap_or(&unknown) };
    let train: Vec<usize> = train_words.iter().map(|word| encode(word)).collect();
    let eval_codes: Vec<usize> = eval_words.iter().map(|word| encode(word)).collect();
    let held_mask: Vec<bool> = eval_words.iter().map(|word| held.contains(word)).collect();

    if std::env::var("MODE").map(|value| value == "base").unwrap_or(false) {
        let total = train.len();
        let mut uni = vec![0usize; unknown + 1];
        for word in train.iter() { uni[*word] += 1; }
        let mut pairs: HashMap<(usize, usize), usize> = HashMap::new();
        for at in 1..train.len() { *pairs.entry((train[at - 1], train[at])).or_default() += 1; }
        let alpha = 0.5f64;
        let mut uni_bits = 0f64;
        let mut bi_bits = 0f64;
        let mut positions = 0usize;
        for at in 1..eval_codes.len() {
            let target = eval_codes[at];
            let context = eval_codes[at - 1];
            let p_uni = (uni[target] as f64 + 1.0) / (total as f64 + (unknown + 1) as f64);
            uni_bits -= p_uni.log2();
            let c_pair = *pairs.get(&(context, target)).unwrap_or(&0) as f64;
            let p_bi = (c_pair + alpha * p_uni) / (uni[context] as f64 + alpha);
            bi_bits -= p_bi.log2();
            positions += 1;
        }
        println!("BASE|unigram|{:.4} bits a word|{} positions|{} counters|{} bytes|measured", uni_bits / positions as f64, positions, unknown + 1, (unknown + 1) * 4);
        println!("BASE|bigram|{:.4} bits a word|{} positions|{} distinct pairs|{} bytes dense|{} bytes sparse|measured", bi_bits / positions as f64, positions, pairs.len(), (unknown + 1) * (unknown + 1) * 4, pairs.len() * 4);
        let mut kept: HashMap<(usize, usize), usize> = HashMap::new();
        for (key, count) in pairs.iter() {
            let p_uni = (uni[key.1] as f64 + 1.0) / (total as f64 + (unknown + 1) as f64);
            let p_bi = (*count as f64 + alpha * p_uni) / (uni[key.0] as f64 + alpha);
            let gain = *count as f64 * (p_bi / p_uni).log2();
            if gain > 32.0 { kept.insert(*key, *count); }
        }
        let mut kept_bits = 0f64;
        for at in 1..eval_codes.len() {
            let target = eval_codes[at];
            let context = eval_codes[at - 1];
            let p_uni = (uni[target] as f64 + 1.0) / (total as f64 + (unknown + 1) as f64);
            let p_bi = match kept.get(&(context, target)) {
                Some(count) => (*count as f64 + alpha * p_uni) / (uni[context] as f64 + alpha),
                None => p_uni,
            };
            kept_bits -= p_bi.log2();
        }
        println!("BASE|bigram pruned|{:.4} bits a word|{} positions|{} pairs kept of {}|{} bytes|measured", kept_bits / positions as f64, positions, kept.len(), pairs.len(), kept.len() * 4);
        println!("BASE|constant|{:.4} bits a word|log2 of the vocabulary|measured", ((unknown + 1) as f64).log2());
        return Ok(());
    }

    let mut net = Net::new(width, span, hidden, unknown + 1, rows, seed);
    let started = std::time::Instant::now();
    let checkpoint = std::env::var("CKPT").ok();
    let chunk: usize = std::env::var("CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut done: usize = 0;
    if let Some(path) = &checkpoint
        && std::env::var("RESUME").map(|value| value == "1").unwrap_or(false)
    {
        done = load_checkpoint(path, &mut net).unwrap_or(0);
    }
    while done < steps {
        let take = chunk.min(steps - done);
        net.train(&train, &phi, &seq, prime_mode, take, rate, seed.wrapping_add(1).wrapping_add(done as u64));
        done += take;
        if let Some(path) = &checkpoint
            && let Err(error) = save_checkpoint(path, &net, done)
        {
            return Err(format!("checkpoint {path}: {error}"));
        }
        eprintln!("STEP|{done} of {steps}");
    }
    // the deployed model carries the lattice weights, so the eval reads the quantised ones
    if eisen() {
        each_tensor_mut(&mut net, |row| quantise_row(row));
    }
    let training_seconds = started.elapsed().as_secs_f64();
    let params = net.parameters(prime_mode);

    let eval_started = std::time::Instant::now();
    let mut bits = 0f64;
    let mut bits_held = 0f64;
    let mut positions = 0usize;
    let mut held_positions = 0usize;
    let mut bits_known = 0f64;
    let mut known_positions = 0usize;
    let mut correct = 0usize;
    for at in span..eval_codes.len() {
        let window = &eval_codes[at - span..at];
        let (logits, state) = net.forward(window, &phi, prime_mode, decoder());
        let target = eval_codes[at];
        let cost = if decoder() {
            let feeding = if ideal() { net.ideal[target].clone() } else { state.h.clone() };
            net.decoder_cost(&feeding, &seq[target])
        } else {
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = logits.iter().map(|value| (value - peak).exp()).sum();
            let probability = ((logits[target] - peak).exp() / sum.max(1e-12)).max(1e-12);
            -probability.log2()
        };
        bits += cost;
        positions += 1;
        if !decoder() && logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|(id, _)| id) == Some(target) {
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
        if target != unknown {
            bits_known += cost;
            known_positions += 1;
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
        "KNOWN|{known_positions} positions whose next word is in the vocabulary|{:.4} bits a word on those|{:.4} of the positions|measured",
        if known_positions > 0 { bits_known / known_positions as f64 } else { f64::NAN },
        known_positions as f64 / positions as f64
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
    if std::env::var("GEN").map(|value| value == "1").unwrap_or(false) {
        let count: usize = std::env::var("GEN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let prompt_len: usize = std::env::var("GEN_PROMPT").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        let temperature: f64 = std::env::var("TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        let topk: usize = std::env::var("TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
        let vocabulary = unknown + 1;
        let render = |id: usize| -> String {
            if id == unknown { return "<unk>".to_string(); }
            table[id].iter().filter_map(|code| char::from_u32(*code)).collect::<String>()
        };
        let mut context: Vec<usize> = train[..prompt_len.min(train.len())].to_vec();
        let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut out: Vec<String> = context.iter().map(|id| render(*id)).collect();
        let started_gen = std::time::Instant::now();
        let mut generated = 0usize;
        let mut entropy_total = 0f64;
        for _ in 0..count {
            let window = &context[context.len() - span..];
            let (logits, _) = net.forward(window, &phi, prime_mode, false);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap_or(std::cmp::Ordering::Equal));
            let keep = if topk == 0 { order.len() } else { topk.min(order.len()) };
            let peak = logits[order[0]];
            let weights: Vec<f64> = order[..keep].iter().map(|id| ((logits[*id] - peak) / temperature).exp()).collect();
            let total: f64 = weights.iter().sum();
            let mut draw = ((next_of(&mut rng) >> 11) as f64) / ((1u64 << 53) as f64) * total;
            let mut pick = order[0];
            for (at, weight) in weights.iter().enumerate() {
                draw -= weight;
                if draw <= 0.0 { pick = order[at]; break; }
            }
            let mut total_weight = 0f64;
            for value in logits.iter() { total_weight += ((value - peak) / temperature).exp(); }
            if total_weight > 0.0 {
                let mut entropy = 0f64;
                for value in logits.iter() {
                    let probability = ((value - peak) / temperature).exp() / total_weight;
                    if probability > 1e-300 { entropy -= probability * probability.ln(); }
                }
                entropy_total += entropy / std::f64::consts::LN_2;
            }
            out.push(render(pick));
            context.push(pick);
            if context.len() > span { let cut = context.len() - span; context.drain(..cut); }
            generated += 1;
        }
        let seconds = started_gen.elapsed().as_secs_f64();
        println!("GEN|{:.1} words a second|{} words|temperature {}|top-k {}|prompt {} words|measured", generated as f64 / seconds.max(1e-9), generated, temperature, topk, prompt_len);
        println!("ENTROPY|{:.4} bits a step|{:.4} is log2 of the vocabulary|measured", entropy_total / generated.max(1) as f64, (vocabulary as f64).log2());
        println!("TEXT|{}", out.join(" "));
    }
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

#[cfg(test)]
mod tests {
    use super::tie_width_error;

    /// The tied head reads one vector against another, so a hidden layer of a different width is a
    /// different model. The guard is on the shape, not on the flag alone: with the tie off the two
    /// widths are free, and with it on they are one number.
    #[test]
    fn the_tied_head_refuses_a_width_it_cannot_read() {
        assert!(tie_width_error(true, 16, 16).is_none());
        assert!(tie_width_error(true, 8, 16).is_some(), "a hidden layer wider than the embedding is trimmed silently");
        assert!(tie_width_error(true, 16, 8).is_some(), "a hidden layer narrower than the embedding reads out of bounds");
        assert!(tie_width_error(false, 8, 16).is_none(), "untied, the head has its own matrix and the widths are free");
        assert!(tie_width_error(false, 16, 8).is_none());
    }
}
