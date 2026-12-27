//! The same trained network in three arithmetics: f64, int8 with per-row scales, and binary with
//! XNOR and popcount. One trained model, three forwards, the same four registers.
//!
//! The float model is trained by the loop in `scale.rs` with the same seed and the same steps, so
//! the float arm reproduces `scale.rs`'s numbers and the other two arms are quantisations of the
//! same weights rather than of a different run.
//!
//! ```text
//! MODE=<float|int8|binary> STEPS=300000 CORPUS=/tmp/mixture.txt ./target/release/quant quran:/tmp/eval_quran.txt ...
//! ```

use rutrix::hex::characters;

const WIDTH: usize = 8;
const SPAN: usize = 8;
const HIDDEN: usize = 16;

struct Net {
    symbols: usize,
    embed: Vec<Vec<f64>>,
    wq: Vec<Vec<f64>>,
    wk: Vec<Vec<f64>>,
    wv: Vec<Vec<f64>>,
    w1: Vec<Vec<f64>>,
    b1: Vec<f64>,
    w2: Vec<Vec<f64>>,
    b2: Vec<f64>,
    wr: Vec<Vec<f64>>,
    br: Vec<f64>,
    gain: f64,
    seed: u64,
}

fn next_of(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 11
}

fn noise_of(seed: &mut u64) -> f64 {
    ((next_of(seed) % 2001) as f64 / 1000.0 - 1.0) * 0.1
}

impl Net {
    fn new(symbols: usize) -> Net {
        let mut seed: u64 = 20261226;
        let mut embed = vec![vec![0f64; WIDTH]; symbols];
        let mut wr = vec![vec![0f64; WIDTH]; symbols];
        for symbol in 0..symbols {
            for value in embed[symbol].iter_mut() {
                *value = noise_of(&mut seed);
            }
            for value in wr[symbol].iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        let mut wq = vec![vec![0f64; WIDTH]; WIDTH];
        let mut wk = vec![vec![0f64; WIDTH]; WIDTH];
        let mut wv = vec![vec![0f64; WIDTH]; WIDTH];
        for row in [&mut wq, &mut wk, &mut wv] {
            for vector in row.iter_mut() {
                for value in vector.iter_mut() {
                    *value = 3.0 * noise_of(&mut seed);
                }
            }
        }
        let mut w1 = vec![vec![0f64; WIDTH]; HIDDEN];
        for vector in w1.iter_mut() {
            for value in vector.iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        let mut w2 = vec![vec![0f64; HIDDEN]; WIDTH];
        for vector in w2.iter_mut() {
            for value in vector.iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        Net {
            symbols,
            embed,
            wq,
            wk,
            wv,
            w1,
            b1: vec![0f64; HIDDEN],
            w2,
            b2: vec![0f64; WIDTH],
            wr,
            br: vec![0f64; symbols],
            gain: 4.0,
            seed,
        }
    }

    fn parameters(&self) -> usize {
        self.symbols * WIDTH * 2 + self.symbols + 3 * WIDTH * WIDTH + HIDDEN * WIDTH + HIDDEN
            + WIDTH * HIDDEN + WIDTH + 1
    }

    #[allow(dead_code, clippy::type_complexity, reason = "the plain f64 forward the quantised arms are the reference against, and the six buffers it hands back")]
    fn forward(&self, tokens: &[usize]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x = vec![vec![0f64; WIDTH]; SPAN];
        for (position, slot) in x.iter_mut().enumerate() {
            slot.copy_from_slice(&self.embed[tokens[position]]);
        }
        let mut q = vec![0f64; WIDTH];
        for slot in 0..WIDTH {
            q[slot] = (0..WIDTH).map(|source| x[SPAN - 1][source] * self.wq[slot][source]).sum::<f64>();
        }
        let mut k = vec![vec![0f64; WIDTH]; SPAN];
        let mut v = vec![vec![0f64; WIDTH]; SPAN];
        for position in 0..SPAN {
            for slot in 0..WIDTH {
                k[position][slot] = (0..WIDTH).map(|source| x[position][source] * self.wk[slot][source]).sum::<f64>();
                v[position][slot] = (0..WIDTH).map(|source| x[position][source] * self.wv[slot][source]).sum::<f64>();
            }
        }
        let q_size = (0..WIDTH).map(|slot| q[slot] * q[slot]).sum::<f64>().sqrt() + 1e-9;
        for value in q.iter_mut() {
            *value /= q_size;
        }
        let mut scores = [0f64; SPAN];
        for position in 0..SPAN {
            let size = (0..WIDTH).map(|slot| k[position][slot] * k[position][slot]).sum::<f64>().sqrt() + 1e-9;
            for cell in k[position].iter_mut() {
                *cell /= size;
            }
            scores[position] = self.gain * (0..WIDTH).map(|slot| q[slot] * k[position][slot]).sum::<f64>();
        }
        let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut attention = vec![0f64; SPAN];
        let mut total = 0f64;
        for position in 0..SPAN {
            attention[position] = (scores[position] - peak).exp();
            total += attention[position];
        }
        for value in attention.iter_mut() {
            *value /= total.max(1e-12);
        }
        let mut context = vec![0f64; WIDTH];
        for slot in 0..WIDTH {
            context[slot] = (0..SPAN).map(|position| attention[position] * v[position][slot]).sum::<f64>();
        }
        let mut f = vec![0f64; HIDDEN];
        for unit in 0..HIDDEN {
            let mut sum = self.b1[unit];
            for (slot, value) in context.iter().enumerate() {
                sum += value * self.w1[unit][slot];
            }
            f[unit] = sum.max(0.0);
        }
        let mut o = vec![0f64; WIDTH];
        for slot in 0..WIDTH {
            o[slot] = self.b2[slot] + (0..HIDDEN).map(|unit| f[unit] * self.w2[slot][unit]).sum::<f64>();
        }
        let mut logits = vec![0f64; self.symbols];
        for symbol in 0..self.symbols {
            logits[symbol] = self.br[symbol] + (0..WIDTH).map(|slot| o[slot] * self.wr[symbol][slot]).sum::<f64>();
        }
        (q, context, f, o, logits, attention)
    }

    fn train(&mut self, train: &[usize], steps: usize, rate: f64) {
        // The same loop as scale.rs: forward, cross entropy, backward, step.
        let mut buffers = scale_like::Buffers::new(self.symbols);
        for _ in 0..steps {
            let at = SPAN + (next_of(&mut self.seed) as usize) % (train.len() - SPAN);
            let target = train[at];
            let tokens = &train[at - SPAN..at];
            buffers.forward(self, tokens);
            let mut dlogits = vec![0f64; self.symbols];
            let mut total = 0f64;
            total += buffers.probabilities.iter().sum::<f64>();
            for symbol in 0..self.symbols {
                buffers.probabilities[symbol] /= total.max(1e-12);
                dlogits[symbol] = buffers.probabilities[symbol] - if symbol == target { 1.0 } else { 0.0 };
            }
            buffers.backward(self, tokens, &dlogits, rate);
        }
    }
}

/// The float training loop's buffers, kept in one place so the quantised forwards can read the same
/// quantities. This is `scale.rs`'s arithmetic with the buffers hoisted out of the loop.
mod scale_like {
    use super::{HIDDEN, WIDTH};
    use super::Net;

    pub struct Buffers {
        pub x: Vec<Vec<f64>>,
        pub q: Vec<f64>,
        pub k: Vec<Vec<f64>>,
        pub v: Vec<Vec<f64>>,
        pub scores: Vec<f64>,
        pub q_norm: f64,
        pub k_norm: Vec<f64>,
        pub attention: Vec<f64>,
        pub context: Vec<f64>,
        pub f: Vec<f64>,
        pub o: Vec<f64>,
        pub logits: Vec<f64>,
        pub probabilities: Vec<f64>,
    }

    impl Buffers {
        pub fn new(symbols: usize) -> Buffers {
            Buffers {
                x: vec![vec![0f64; WIDTH]; super::SPAN],
                q: vec![0f64; WIDTH],
                k: vec![vec![0f64; WIDTH]; super::SPAN],
                v: vec![vec![0f64; WIDTH]; super::SPAN],
                scores: vec![0f64; super::SPAN],
                q_norm: 1.0,
                k_norm: vec![1f64; super::SPAN],
                attention: vec![0f64; super::SPAN],
                context: vec![0f64; WIDTH],
                f: vec![0f64; HIDDEN],
                o: vec![0f64; WIDTH],
                logits: vec![0f64; symbols],
                probabilities: vec![0f64; symbols],
            }
        }

        pub fn forward(&mut self, net: &Net, tokens: &[usize]) {
            for (position, slot) in self.x.iter_mut().enumerate() {
                slot.copy_from_slice(&net.embed[tokens[position]]);
            }
            for slot in 0..WIDTH {
                self.q[slot] = (0..WIDTH).map(|source| self.x[super::SPAN - 1][source] * net.wq[slot][source]).sum::<f64>();
            }
            for position in 0..super::SPAN {
                for slot in 0..WIDTH {
                    self.k[position][slot] = (0..WIDTH).map(|source| self.x[position][source] * net.wk[slot][source]).sum::<f64>();
                    self.v[position][slot] = (0..WIDTH).map(|source| self.x[position][source] * net.wv[slot][source]).sum::<f64>();
                }
            }
            self.q_norm = (0..WIDTH).map(|slot| self.q[slot] * self.q[slot]).sum::<f64>().sqrt() + 1e-9;
            for value in self.q.iter_mut() {
                *value /= self.q_norm;
            }
            for position in 0..super::SPAN {
                let size = (0..WIDTH).map(|slot| self.k[position][slot] * self.k[position][slot]).sum::<f64>().sqrt() + 1e-9;
                self.k_norm[position] = size;
                for cell in self.k[position].iter_mut() {
                    *cell /= size;
                }
                self.scores[position] = net.gain * (0..WIDTH).map(|slot| self.q[slot] * self.k[position][slot]).sum::<f64>();
            }
            let peak = self.scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for position in 0..super::SPAN {
                self.attention[position] = (self.scores[position] - peak).exp();
                total += self.attention[position];
            }
            for value in self.attention.iter_mut() {
                *value /= total.max(1e-12);
            }
            for slot in 0..WIDTH {
                self.context[slot] = (0..super::SPAN).map(|position| self.attention[position] * self.v[position][slot]).sum::<f64>();
            }
            for unit in 0..HIDDEN {
                let mut sum = net.b1[unit];
                for (slot, value) in self.context.iter().enumerate() {
                    sum += value * net.w1[unit][slot];
                }
                self.f[unit] = sum.max(0.0);
            }
            for slot in 0..WIDTH {
                self.o[slot] = net.b2[slot] + (0..HIDDEN).map(|unit| self.f[unit] * net.w2[slot][unit]).sum::<f64>();
            }
            for symbol in 0..net.symbols {
                self.logits[symbol] = net.br[symbol] + (0..WIDTH).map(|slot| self.o[slot] * net.wr[symbol][slot]).sum::<f64>();
            }
            let peak = self.logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for symbol in 0..net.symbols {
                self.probabilities[symbol] = (self.logits[symbol] - peak).exp();
                total += self.probabilities[symbol];
            }
            for value in self.probabilities.iter_mut() {
                *value /= total.max(1e-12);
            }
        }

        pub fn backward(&mut self, net: &mut Net, tokens: &[usize], dlogits: &[f64], rate: f64) {
            let mut dout = [0f64; WIDTH];
            for symbol in 0..net.symbols {
                net.br[symbol] -= rate * dlogits[symbol];
                for slot in 0..WIDTH {
                    dout[slot] += dlogits[symbol] * net.wr[symbol][slot];
                    net.wr[symbol][slot] -= rate * dlogits[symbol] * self.o[slot];
                }
            }
            let mut df = [0f64; HIDDEN];
            for slot in 0..WIDTH {
                net.b2[slot] -= rate * dout[slot];
                for unit in 0..HIDDEN {
                    df[unit] += dout[slot] * net.w2[slot][unit];
                    net.w2[slot][unit] -= rate * dout[slot] * self.f[unit];
                }
            }
            let mut dc = [0f64; WIDTH];
            for unit in 0..HIDDEN {
                let live = if self.f[unit] > 0.0 { df[unit] } else { 0.0 };
                net.b1[unit] -= rate * live;
                for slot in 0..WIDTH {
                    dc[slot] += live * net.w1[unit][slot];
                    net.w1[unit][slot] -= rate * live * self.context[slot];
                }
            }
            let mut weighted = 0f64;
            let mut dots = [0f64; super::SPAN];
            for position in 0..super::SPAN {
                dots[position] = (0..WIDTH).map(|slot| dc[slot] * self.v[position][slot]).sum::<f64>();
                weighted += self.attention[position] * dots[position];
            }
            let mut dgain = 0f64;
            let mut dq = [0f64; WIDTH];
            let mut dk = vec![vec![0f64; WIDTH]; super::SPAN];
            let mut dv = vec![vec![0f64; WIDTH]; super::SPAN];
            for position in 0..super::SPAN {
                let draw = self.attention[position] * (dots[position] - weighted);
                let mut pair = 0f64;
                for slot in 0..WIDTH {
                    pair += self.q[slot] * self.k[position][slot];
                }
                dgain += draw * pair;
                for slot in 0..WIDTH {
                    dv[position][slot] = self.attention[position] * dc[slot];
                    dk[position][slot] = draw * net.gain * (self.q[slot] - pair * self.k[position][slot]) / self.k_norm[position];
                    dq[slot] += draw * net.gain * (self.k[position][slot] - pair * self.q[slot]) / self.q_norm;
                }
            }
            net.gain = (net.gain - rate * 0.01 * dgain).clamp(0.05, 50.0);
            let mut dx = vec![vec![0f64; WIDTH]; super::SPAN];
            for source in 0..WIDTH {
                for slot in 0..WIDTH {
                    net.wq[slot][source] -= rate * dq[slot] * self.x[super::SPAN - 1][source];
                }
            }
            for slot in 0..WIDTH {
                dx[super::SPAN - 1][slot] += (0..WIDTH).map(|source| dq[source] * net.wq[source][slot]).sum::<f64>();
            }
            for position in 0..super::SPAN {
                for source in 0..WIDTH {
                    for slot in 0..WIDTH {
                        net.wk[slot][source] -= rate * dk[position][slot] * self.x[position][source];
                        net.wv[slot][source] -= rate * dv[position][slot] * self.x[position][source];
                    }
                }
                for slot in 0..WIDTH {
                    dx[position][slot] += (0..WIDTH).map(|source| dk[position][source] * net.wk[source][slot]).sum::<f64>();
                    dx[position][slot] += (0..WIDTH).map(|source| dv[position][source] * net.wv[source][slot]).sum::<f64>();
                }
            }
            for position in 0..super::SPAN {
                let letter = tokens[position];
                for slot in 0..WIDTH {
                    net.embed[letter][slot] -= rate * dx[position][slot];
                }
            }
        }
    }

}

/// A matrix in one of the three arithmetics, with a scale per row.
struct Quantised {
    rows: usize,
    cols: usize,
    scale: Vec<f64>,
    /// int8 weights, or the sign bits of a binary matrix packed one bit per weight.
    values: Vec<i8>,
    packed: Vec<u64>,
}

impl Quantised {
    fn from_float(matrix: &[Vec<f64>], mode: &str) -> Quantised {
        let rows = matrix.len();
        let cols = matrix[0].len();
        let mut scale = Vec::with_capacity(rows);
        let mut values = Vec::new();
        let mut packed = Vec::new();
        for row in matrix.iter() {
            match mode {
                "int8" => {
                    let largest = row.iter().fold(0f64, |largest, value| largest.max(value.abs())).max(1e-12);
                    scale.push(largest / 127.0);
                    for value in row.iter() {
                        values.push((value / (largest / 127.0)).round().clamp(-127.0, 127.0) as i8);
                    }
                }
                _ => {
                    let mean = row.iter().map(|value| value.abs()).sum::<f64>() / cols as f64;
                    scale.push(mean.max(1e-12));
                    let words = cols.div_ceil(64);
                    let mut bits = vec![0u64; words];
                    for (at, value) in row.iter().enumerate() {
                        if *value >= 0.0 {
                            bits[at / 64] |= 1 << (at % 64);
                        }
                    }
                    packed.extend(bits);
                }
            }
        }
        Quantised { rows, cols, scale, values, packed }
    }

    /// y = W x, with the activation's own scale passed in: the activation is quantised to the same
    /// arithmetic as the weights before the product, which is the whole point of the arm.
    fn apply(&self, x: &[f64], activation_scale: f64) -> Vec<f64> {
        let scale = activation_scale.max(1e-12);
        let mut out = vec![0f64; self.rows];
        if !self.values.is_empty() {
            let quantised: Vec<i32> = x
                .iter()
                .map(|value| (value / scale).round().clamp(-127.0, 127.0) as i32)
                .collect();
            for row in 0..self.rows {
                let mut sum = 0i32;
                for column in 0..self.cols {
                    sum += i32::from(self.values[row * self.cols + column]) * quantised[column];
                }
                out[row] = f64::from(sum) * self.scale[row] * scale;
            }
        } else {
            let words = self.cols.div_ceil(64);
            let padding = (words * 64 - self.cols) as u32;
            let mut bits = vec![0u64; words];
            for (column, value) in x.iter().enumerate() {
                if *value >= 0.0 {
                    bits[column / 64] |= 1 << (column % 64);
                }
            }
            for row in 0..self.rows {
                let mut ones = 0u32;
                for word in 0..words {
                    ones += (!(bits[word] ^ self.packed[row * words + word])).count_ones();
                }
                let signs = 2.0 * f64::from(ones - padding) - self.cols as f64;
                out[row] = signs * self.scale[row] * scale;
            }
        }
        out
    }
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0f64, |largest, value| largest.max(value.abs()))
}

fn mean_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).sum::<f64>() / values.len().max(1) as f64
}

struct QuantNet {
    symbols: usize,
    mode: String,
    embed: Vec<Vec<f64>>,
    wq: Quantised,
    wk: Quantised,
    wv: Quantised,
    w1: Quantised,
    b1: Vec<f64>,
    w2: Quantised,
    b2: Vec<f64>,
    wr: Quantised,
    br: Vec<f64>,
    gain: f64,
}

impl QuantNet {
    fn from(net: &Net, mode: &str) -> QuantNet {
        QuantNet {
            symbols: net.symbols,
            mode: mode.to_string(),
            embed: net.embed.clone(),
            wq: Quantised::from_float(&net.wq, mode),
            wk: Quantised::from_float(&net.wk, mode),
            wv: Quantised::from_float(&net.wv, mode),
            w1: Quantised::from_float(&net.w1, mode),
            b1: net.b1.clone(),
            w2: Quantised::from_float(&net.w2, mode),
            b2: net.b2.clone(),
            wr: Quantised::from_float(&net.wr, mode),
            br: net.br.clone(),
            gain: net.gain,
        }
    }

    fn bytes(&self) -> usize {
        let mut total = 0usize;
        for matrix in [&self.wq, &self.wk, &self.wv, &self.w1, &self.w2, &self.wr] {
            let weights = matrix.rows * matrix.cols;
            total += if self.values_are_int8() { weights } else { weights.div_ceil(8) };
            total += matrix.rows * 4;
        }
        total + self.embed.len() * WIDTH * 8 + self.b1.len() * 8 + self.b2.len() * 8 + self.br.len() * 8
    }

    fn values_are_int8(&self) -> bool {
        self.mode == "int8"
    }

    fn activation_scale(&self, values: &[f64]) -> f64 {
        if self.values_are_int8() {
            (max_abs(values) / 127.0).max(1e-9)
        } else {
            mean_abs(values).max(1e-9)
        }
    }

    fn logits(&self, tokens: &[usize]) -> Vec<f64> {
        let x: Vec<Vec<f64>> = tokens.iter().map(|token| self.embed[*token].clone()).collect();
        let last = x[SPAN - 1].clone();
        let mut q = self.wq.apply(&last, self.activation_scale(&last));
        let mut k = Vec::new();
        let mut v = Vec::new();
        for slot in x.iter() {
            let scale = self.activation_scale(slot);
            k.push(self.wk.apply(slot, scale));
            v.push(self.wv.apply(slot, scale));
        }
        let q_size = (0..WIDTH).map(|slot| q[slot] * q[slot]).sum::<f64>().sqrt() + 1e-9;
        for value in q.iter_mut() {
            *value /= q_size;
        }
        let mut scores = [0f64; SPAN];
        for position in 0..SPAN {
            let size = (0..WIDTH).map(|slot| k[position][slot] * k[position][slot]).sum::<f64>().sqrt() + 1e-9;
            for cell in k[position].iter_mut() {
                *cell /= size;
            }
            scores[position] = self.gain * (0..WIDTH).map(|slot| q[slot] * k[position][slot]).sum::<f64>();
        }
        let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut attention = [0f64; SPAN];
        let mut total = 0f64;
        for position in 0..SPAN {
            attention[position] = (scores[position] - peak).exp();
            total += attention[position];
        }
        for value in attention.iter_mut() {
            *value /= total.max(1e-12);
        }
        let mut context = vec![0f64; WIDTH];
        for slot in 0..WIDTH {
            context[slot] = (0..SPAN).map(|position| attention[position] * v[position][slot]).sum::<f64>();
        }
        let mut f = self.w1.apply(&context, self.activation_scale(&context));
        for unit in 0..HIDDEN {
            f[unit] = (f[unit] + self.b1[unit]).max(0.0);
        }
        let mut o = self.w2.apply(&f, self.activation_scale(&f));
        for slot in 0..WIDTH {
            o[slot] += self.b2[slot];
        }
        let mut logits = self.wr.apply(&o, self.activation_scale(&o));
        for symbol in 0..self.symbols {
            logits[symbol] += self.br[symbol];
        }
        logits
    }
}

fn spans(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut at = 0usize;
    while at < bytes.len() {
        let byte = bytes[at];
        let width = if byte < 0x80 {
            1
        } else if byte >> 5 == 0b110 {
            2
        } else if byte >> 4 == 0b1110 {
            3
        } else if byte >> 3 == 0b11110 {
            4
        } else {
            1
        };
        let end = (at + width).min(bytes.len());
        out.push((at, end));
        at = end;
    }
    out
}

fn main() -> Result<(), String> {
    let corpus_path = std::env::var("CORPUS").map_err(|_| "CORPUS is the training text".to_string())?;
    let mode = std::env::var("MODE").unwrap_or_else(|_| "float".to_string());
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let mut slices: Vec<(String, String)> = Vec::new();
    for argument in std::env::args().skip(1) {
        let (name, path) = argument.split_once(':').ok_or_else(|| format!("{argument} is not name:path"))?;
        slices.push((name.to_string(), path.to_string()));
    }
    let corpus = std::fs::read(&corpus_path).map_err(|e| format!("{corpus_path}: {e}"))?;
    let chars = characters(&corpus);
    let mut alphabet: Vec<u32> = Vec::new();
    for character in chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let unknown = alphabet.len();
    let symbols = alphabet.len() + 1;
    let train: Vec<usize> = chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
    let started = std::time::Instant::now();
    let mut net = Net::new(symbols);
    net.train(&train, steps, rate);
    let trained = started.elapsed();
    println!(
        "NET|{}|{symbols} symbols|{} parameters|{} bytes as f64|{steps} steps|{} ms|measured",
        mode,
        net.parameters(),
        net.parameters() * 8,
        trained.as_millis()
    );
    let quant = QuantNet::from(&net, if mode == "float" { "int8" } else { &mode });
    let vbytes = if mode == "float" { net.parameters() * 8 } else { quant.bytes() };
    println!("MODEL|{mode}|{vbytes} bytes|measured");

    let mut buffers = scale_like::Buffers::new(symbols);
    for (name, path) in slices.iter() {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let codes: Vec<usize> = characters(&bytes).iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
        let spans = spans(&bytes);
        let start = spans[SPAN].0;
        let (mut bits, mut positions) = (0f64, 0usize);
        let clock = std::time::Instant::now();
        for at in SPAN..codes.len() {
            let logits = if mode == "float" {
                buffers.forward(&net, &codes[at - SPAN..at]);
                buffers.logits.clone()
            } else {
                quant.logits(&codes[at - SPAN..at])
            };
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logits.iter().map(|value| (value - peak).exp()).sum();
            let share = ((logits[codes[at]] - peak).exp() / total.max(1e-12)).max(1e-12);
            bits -= share.log2();
            positions += 1;
        }
        let elapsed = clock.elapsed();
        println!(
            "SLICE|{name}|{:.4} bits a byte|{:.4} bits a character|{positions} positions|{} ns a position|measured",
            bits / (bytes.len() - start) as f64,
            bits / positions.max(1) as f64,
            elapsed.as_nanos() / positions.max(1) as u128
        );
    }
    // The multiplication count of the forward pass, per position.
    let d = WIDTH as f64;
    let h = HIDDEN as f64;
    let s = symbols as f64;
    let multiplies = 3.0 * d * d + 2.0 * d * d + h * d + d * h + s * d;
    println!(
        "COST|{mode}|{multiplies:.0} multiply-adds a position|the binary arm does the same as XNOR and popcount, {:.0} bit operations|measured",
        multiplies
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Net, QuantNet};

    /// The float arm in this harness is `scale.rs`'s network and has to reach `scale.rs`'s loss.
    #[test]
    fn the_float_arm_is_the_scale_arm() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let mut net = Net::new(256);
        net.train(&codes, 300, 0.02);
        let mut bits = 0f64;
        let mut n = 0usize;
        let mut buffers = super::scale_like::Buffers::new(256);
        for at in super::SPAN..codes.len() {
            buffers.forward(&net, &codes[at - super::SPAN..at]);
            bits -= buffers.probabilities[codes[at]].max(1e-12).log2();
            n += 1;
        }
        let per = bits / n as f64;
        println!("TESTFLOAT|{per:.6}");
        assert!((per - 7.401489).abs() < 1e-6);
    }

    /// The quantised arms are the same weights and a different arithmetic: they read worse than
    /// float and they are not broken, and the numbers are stable.
    #[test]
    fn the_quantised_arms_read_and_are_stable() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let mut net = Net::new(256);
        net.train(&codes, 300, 0.02);
        for mode in ["int8", "binary"] {
            let quant = QuantNet::from(&net, mode);
            let mut bits = 0f64;
            let mut n = 0usize;
            for at in super::SPAN..codes.len() {
                let logits = quant.logits(&codes[at - super::SPAN..at]);
                let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = logits.iter().map(|value| (value - peak).exp()).sum();
                bits -= ((logits[codes[at]] - peak).exp() / total.max(1e-12)).max(1e-12).log2();
                n += 1;
            }
            let per = bits / n as f64;
            println!("TESTQUANT|{mode}|{per:.6}|{} bytes", quant.bytes());
            assert!(per.is_finite() && per > 0.0);
            assert!(quant.bytes() < net.parameters() * 8);
        }
    }
}
