//! A MEASUREMENT REFERENCE, NOT A MODEL: the character-level transformer every number in the notes was
//! taken on. It stays so those numbers can be reproduced; new work belongs in `model`, not here.
//! One network, one corpus, four registers, at whatever width, window and step count the
//! environment asks for. This is the harness for the byte-versus-character question: the same
//! network `attention_run` trains, with the dimensions lifted out of the constants so the two
//! vocabularies can be priced on the same text and the same positions.
//!
//! It is `combine.rs`'s network with the table taken out. The two controls are the same ones: the
//! character configuration at 8/8/16 and 300,000 steps has to print the numbers the `attention`
//! binary prints (2.3248 / 2.4768 / 2.4329 / 2.0466 bits a byte on the four slices), and the table
//! arms are gone, so nothing else can hide a difference.
//!
//! Usage:
//!   MODE=byte WINDOW=8 DIM=8 HIDDEN=16 STEPS=300000 CORPUS=/tmp/mixture.txt \
//!     ./target/release/scale quran:/tmp/eval_quran.txt wiki:/tmp/eval_wiki.txt \
//!     classical:/tmp/eval_classical.txt hadith:/tmp/eval_hadith.txt

use rutrix::hex::characters;

// Cloneable for the gradient check, which compares a stepped net against the net it came from.
#[derive(Clone)]
struct Net {
    width: usize,
    span: usize,
    hidden: usize,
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
    /// A distance-proportional bias on the attention scores: score_i loses `alibi` times how many
    /// positions back position i is. Zero is the unpositioned net this harness has always run.
    alibi: f64,
    /// A learned bias per relative offset, one parameter for each position in the window, added to
    /// the attention score before the softmax. Zeros by default, and adding zero is exact, so the
    /// switch off reproduces the old net bit for bit.
    offset_bias: Vec<f64>,
    offset_live: bool,
    /// A constant added to every attention score at every step. The softmax over positions cannot
    /// see it, so the output distribution must not move. Zero by default, and adding zero is exact.
    score_shift: f64,
    /// True only when `ALIBI` was asked for. An unset switch must reproduce the old numbers at any
    /// step count, so the update below is skipped entirely rather than applied to a zero.
    alibi_live: bool,
    seed: u64,
}

fn next_of(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 11
}

fn noise_of(seed: &mut u64) -> f64 {
    ((next_of(seed) % 2001) as f64 / 1000.0 - 1.0) * 0.1
}

struct Buf {
    x: Vec<Vec<f64>>,
    q: Vec<f64>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    scores: Vec<f64>,
    q_norm: f64,
    k_norm: Vec<f64>,
    attention: Vec<f64>,
    context: Vec<f64>,
    f: Vec<f64>,
    o: Vec<f64>,
    logits: Vec<f64>,
}

impl Buf {
    fn new(width: usize, span: usize, hidden: usize, symbols: usize) -> Buf {
        Buf {
            x: vec![vec![0f64; width]; span],
            q: vec![0f64; width],
            k: vec![vec![0f64; width]; span],
            v: vec![vec![0f64; width]; span],
            scores: vec![0f64; span],
            q_norm: 1.0,
            k_norm: vec![1f64; span],
            attention: vec![0f64; span],
            context: vec![0f64; width],
            f: vec![0f64; hidden],
            o: vec![0f64; width],
            logits: vec![0f64; symbols],
        }
    }
}

struct Grad {
    dx: Vec<Vec<f64>>,
    dq: Vec<f64>,
    dk: Vec<Vec<f64>>,
    dv: Vec<Vec<f64>>,
    dc: Vec<f64>,
    df: Vec<f64>,
    dout: Vec<f64>,
    dlogits: Vec<f64>,
}

impl Grad {
    fn new(width: usize, span: usize, hidden: usize, symbols: usize) -> Grad {
        Grad {
            dx: vec![vec![0f64; width]; span],
            dq: vec![0f64; width],
            dk: vec![vec![0f64; width]; span],
            dv: vec![vec![0f64; width]; span],
            dc: vec![0f64; width],
            df: vec![0f64; hidden],
            dout: vec![0f64; width],
            dlogits: vec![0f64; symbols],
        }
    }
}

impl Net {
    fn new(width: usize, span: usize, hidden: usize, symbols: usize) -> Net {
        let mut seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(20261226);
        let mut embed = vec![vec![0f64; width]; symbols];
        let mut wr = vec![vec![0f64; width]; symbols];
        for symbol in 0..symbols {
            for value in embed[symbol].iter_mut() {
                *value = noise_of(&mut seed);
            }
            for value in wr[symbol].iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        let mut wq = vec![vec![0f64; width]; width];
        let mut wk = vec![vec![0f64; width]; width];
        let mut wv = vec![vec![0f64; width]; width];
        for row in [&mut wq, &mut wk, &mut wv] {
            for vector in row.iter_mut() {
                for value in vector.iter_mut() {
                    *value = 3.0 * noise_of(&mut seed);
                }
            }
        }
        let mut w1 = vec![vec![0f64; width]; hidden];
        for vector in w1.iter_mut() {
            for value in vector.iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        let mut w2 = vec![vec![0f64; hidden]; width];
        for vector in w2.iter_mut() {
            for value in vector.iter_mut() {
                *value = noise_of(&mut seed);
            }
        }
        Net {
            width,
            span,
            hidden,
            symbols,
            embed,
            wq,
            wk,
            wv,
            w1,
            b1: vec![0f64; hidden],
            w2,
            b2: vec![0f64; width],
            wr,
            br: vec![0f64; symbols],
            gain: 4.0,
            alibi: std::env::var("ALIBI").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            offset_bias: vec![0.0; span],
            offset_live: std::env::var("POSITION_BIAS").is_ok(),
            score_shift: 0.0,
            alibi_live: std::env::var("ALIBI").is_ok(),
            seed,
        }
    }

    /// The weights as text, seventeen significant digits a value, so the file reads back to the
    /// same bits. One line a matrix header, then its values.
    fn write(&self, path: &str) -> Result<(), String> {
        let mut out = String::new();
        out.push_str("rutrix-scale-weights 3\n");
        out.push_str(&format!(
            "shape {} {} {} {} {:.17e} {} {:.17e}\n",
            self.width, self.span, self.hidden, self.symbols, self.gain, self.seed, self.alibi
        ));
        let matrices: [(&str, &Vec<Vec<f64>>); 7] = [
            ("embed", &self.embed),
            ("wq", &self.wq),
            ("wk", &self.wk),
            ("wv", &self.wv),
            ("w1", &self.w1),
            ("w2", &self.w2),
            ("wr", &self.wr),
        ];
        for (name, matrix) in matrices {
            out.push_str(&format!("matrix {name} {} {}\n", matrix.len(), matrix[0].len()));
            for row in matrix.iter() {
                for value in row.iter() {
                    out.push_str(&format!("{value:.17e} "));
                }
                out.push('\n');
            }
        }
        let vectors: [(&str, &Vec<f64>); 4] = [("b1", &self.b1), ("b2", &self.b2), ("br", &self.br), ("offset_bias", &self.offset_bias)];
        for (name, vector) in vectors {
            out.push_str(&format!("vector {name} {}\n", vector.len()));
            for value in vector.iter() {
                out.push_str(&format!("{value:.17e} "));
            }
            out.push('\n');
        }
        std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
    }

    fn read(path: &str) -> Result<Net, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut lines = text.lines();
        let first = lines.next().ok_or_else(|| format!("{path} is empty"))?;
        let header: Vec<&str> = first.split_whitespace().collect();
        if header.len() != 2 || header[0] != "rutrix-scale-weights" {
            return Err(format!("{path} is not a weights file"));
        }
        // The version is checked rather than tolerated: a file written before a field existed cannot
        // be read as if that field were zero, because a parameter silently dropped on load is a run
        // that silently stops being the run it claims to be.
        if header[1] != "3" {
            return Err(format!("{path}: weights file version {} is not 3", header[1]));
        }
        let shape: Vec<&str> = lines.next().ok_or_else(|| format!("{path}: no shape"))?.split_whitespace().collect();
        if shape.len() != 8 || shape[0] != "shape" {
            return Err(format!("{path}: shape line is not a shape"));
        }
        let number = |text: &str| -> Result<f64, String> { text.parse::<f64>().map_err(|_| format!("{path}: {text} is not a number")) };
        let width: usize = shape[1].parse().map_err(|_| format!("{path}: bad width"))?;
        let span: usize = shape[2].parse().map_err(|_| format!("{path}: bad span"))?;
        let hidden: usize = shape[3].parse().map_err(|_| format!("{path}: bad hidden"))?;
        let symbols: usize = shape[4].parse().map_err(|_| format!("{path}: bad symbols"))?;
        let gain = number(shape[5])?;
        let seed: u64 = shape[6].parse().map_err(|_| format!("{path}: bad seed"))?;
        // A version 1 file has no alibi: it was written by a net that could not have one.
        let alibi = if shape.len() == 8 { number(shape[7])? } else { 0.0 };
        let mut matrices: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut vectors: Vec<Vec<f64>> = Vec::new();
        while let Some(line) = lines.next() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            match parts[0] {
                "matrix" => {
                    let rows: usize = parts[2].parse().map_err(|_| format!("{path}: bad rows"))?;
                    let cols: usize = parts[3].parse().map_err(|_| format!("{path}: bad cols"))?;
                    let mut matrix = Vec::with_capacity(rows);
                    for _ in 0..rows {
                        let values: Vec<f64> = lines
                            .next()
                            .ok_or_else(|| format!("{path}: matrix ends early"))?
                            .split_whitespace()
                            .map(number)
                            .collect::<Result<_, _>>()?;
                        if values.len() != cols {
                            return Err(format!("{path}: row is {} values, not {cols}", values.len()));
                        }
                        matrix.push(values);
                    }
                    matrices.push(matrix);
                }
                "vector" => {
                    let values: Vec<f64> = lines
                        .next()
                        .ok_or_else(|| format!("{path}: vector ends early"))?
                        .split_whitespace()
                        .map(number)
                        .collect::<Result<_, _>>()?;
                    vectors.push(values);
                }
                other => return Err(format!("{path}: {other} is not a section")),
            }
        }
        if matrices.len() != 7 || vectors.len() != 4 {
            return Err(format!("{path}: {} matrices and {} vectors, not 7 and 4", matrices.len(), vectors.len()));
        }
        let mut it = matrices.into_iter();
        let mut rest = vectors.into_iter();
        let (b1, b2, br) = (rest.next().unwrap(), rest.next().unwrap(), rest.next().unwrap());
        let offset_bias = rest.next().unwrap();
        Ok(Net {
            width,
            span,
            hidden,
            symbols,
            embed: it.next().unwrap(),
            wq: it.next().unwrap(),
            wk: it.next().unwrap(),
            wv: it.next().unwrap(),
            w1: it.next().unwrap(),
            w2: it.next().unwrap(),
            wr: it.next().unwrap(),
            b1,
            b2,
            br,
            gain,
            alibi,
            offset_live: offset_bias.iter().any(|value| *value != 0.0),
            offset_bias,
            score_shift: 0.0,
            alibi_live: alibi != 0.0,
            seed,
        })
    }

    fn parameters(&self) -> usize {
        let offsets = if self.offset_live { self.span } else { 0 };
        offsets + self.symbols * self.width * 2 + self.symbols + 3 * self.width * self.width
            + self.hidden * self.width + self.hidden + self.width * self.hidden + self.width + 1
    }

    fn logits_last(&self, tokens: &[usize], b: &mut Buf) {
        let (width, span) = (self.width, self.span);
        for (position, slot) in b.x.iter_mut().enumerate() {
            slot.copy_from_slice(&self.embed[tokens[position]]);
        }
        for value in b.q.iter_mut() {
            *value = 0.0;
        }
        for slot in 0..width {
            let mut sum = 0f64;
            for (source, value) in b.x[span - 1].iter().enumerate() {
                sum += value * self.wq[slot][source];
            }
            b.q[slot] = sum;
        }
        for position in 0..span {
            for slot in 0..width {
                let mut sum_k = 0f64;
                let mut sum_v = 0f64;
                for (source, value) in b.x[position].iter().enumerate() {
                    sum_k += value * self.wk[slot][source];
                    sum_v += value * self.wv[slot][source];
                }
                b.k[position][slot] = sum_k;
                b.v[position][slot] = sum_v;
            }
        }
        let q_size = (0..width).map(|slot| b.q[slot] * b.q[slot]).sum::<f64>().sqrt() + 1e-9;
        b.q_norm = q_size;
        for value in b.q.iter_mut() {
            *value /= q_size;
        }
        for position in 0..span {
            let size = (0..width).map(|slot| b.k[position][slot] * b.k[position][slot]).sum::<f64>().sqrt() + 1e-9;
            b.k_norm[position] = size;
            for cell in b.k[position].iter_mut() {
                *cell /= size;
            }
            b.scores[position] = self.gain * (0..width).map(|slot| b.q[slot] * b.k[position][slot]).sum::<f64>()
                - self.alibi * (span - 1 - position) as f64
                + self.score_shift
                + self.offset_bias[position];
        }
        let peak = b.scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0f64;
        for position in 0..span {
            b.attention[position] = (b.scores[position] - peak).exp();
            total += b.attention[position];
        }
        for value in b.attention.iter_mut() {
            *value /= total.max(1e-12);
        }
        for slot in 0..width {
            b.context[slot] = (0..span).map(|position| b.attention[position] * b.v[position][slot]).sum();
        }
        for unit in 0..self.hidden {
            let mut sum = self.b1[unit];
            for (slot, value) in b.context.iter().enumerate() {
                sum += value * self.w1[unit][slot];
            }
            b.f[unit] = sum.max(0.0);
        }
        for slot in 0..width {
            let mut sum = self.b2[slot];
            for (unit, value) in b.f.iter().enumerate() {
                sum += value * self.w2[slot][unit];
            }
            b.o[slot] = sum;
        }
        for symbol in 0..self.symbols {
            let mut sum = self.br[symbol];
            for (slot, value) in b.o.iter().enumerate() {
                sum += self.wr[symbol][slot] * value;
            }
            b.logits[symbol] = sum;
        }
    }

    fn probs(&self, tokens: &[usize], b: &mut Buf) -> Vec<f64> {
        self.logits_last(tokens, b);
        let peak = b.logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = b.logits.iter().map(|value| (value - peak).exp()).sum();
        b.logits.iter().map(|value| (value - peak).exp() / total.max(1e-12)).collect()
    }

    fn train(&mut self, train: &[usize], steps: usize, rate: f64) {
        let (width, span, hidden) = (self.width, self.span, self.hidden);
        let mut b = Buf::new(width, span, hidden, self.symbols);
        let mut d = Grad::new(width, span, hidden, self.symbols);
        let mut probabilities = vec![0f64; self.symbols];
        let total_span = train.len().saturating_sub(span).max(1);
        for _ in 0..steps {
            let at = span + (next_of(&mut self.seed) as usize) % total_span;
            let target = train[at];
            self.logits_last(&train[at - span..at], &mut b);
            let peak = b.logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for symbol in 0..self.symbols {
                probabilities[symbol] = (b.logits[symbol] - peak).exp();
                total += probabilities[symbol];
            }
            for value in probabilities.iter_mut() {
                *value /= total.max(1e-12);
            }
            for symbol in 0..self.symbols {
                d.dlogits[symbol] = probabilities[symbol] - if symbol == target { 1.0 } else { 0.0 };
            }
            d.dout.iter_mut().for_each(|value| *value = 0.0);
            for symbol in 0..self.symbols {
                self.br[symbol] -= rate * d.dlogits[symbol];
                for slot in 0..width {
                    d.dout[slot] += d.dlogits[symbol] * self.wr[symbol][slot];
                    self.wr[symbol][slot] -= rate * d.dlogits[symbol] * b.o[slot];
                }
            }
            d.df.iter_mut().for_each(|value| *value = 0.0);
            for slot in 0..width {
                self.b2[slot] -= rate * d.dout[slot];
                for unit in 0..hidden {
                    d.df[unit] += d.dout[slot] * self.w2[slot][unit];
                    self.w2[slot][unit] -= rate * d.dout[slot] * b.f[unit];
                }
            }
            d.dc.iter_mut().for_each(|value| *value = 0.0);
            for unit in 0..hidden {
                let live = if b.f[unit] > 0.0 { d.df[unit] } else { 0.0 };
                self.b1[unit] -= rate * live;
                for slot in 0..width {
                    d.dc[slot] += live * self.w1[unit][slot];
                    self.w1[unit][slot] -= rate * live * b.context[slot];
                }
            }
            let mut weighted = 0f64;
            let mut dgain = 0f64;
            let mut dalibi = 0f64;
            let mut doffset = vec![0f64; span];
            for position in 0..span {
                let dot: f64 = (0..width).map(|slot| d.dc[slot] * b.v[position][slot]).sum();
                b.scores[position] = dot;
                weighted += b.attention[position] * dot;
            }
            d.dq.iter_mut().for_each(|value| *value = 0.0);
            for position in 0..span {
                let da = b.attention[position] * (b.scores[position] - weighted);
                let mut pair = 0f64;
                for slot in 0..width {
                    pair += b.q[slot] * b.k[position][slot];
                }
                dgain += da * pair;
                dalibi -= da * (span - 1 - position) as f64;
                doffset[position] += da;
                for slot in 0..width {
                    d.dv[position][slot] = b.attention[position] * d.dc[slot];
                    d.dk[position][slot] = da * self.gain * (b.q[slot] - pair * b.k[position][slot]) / b.k_norm[position];
                    d.dq[slot] += da * self.gain * (b.k[position][slot] - pair * b.q[slot]) / b.q_norm;
                }
            }
            self.gain = (self.gain - rate * 0.01 * dgain).clamp(0.05, 50.0);
            if self.alibi_live {
                self.alibi = (self.alibi - rate * 0.01 * dalibi).clamp(0.0, 50.0);
            }
            if self.offset_live {
                for position in 0..span {
                    self.offset_bias[position] -= rate * doffset[position];
                }
            }
            d.dx.iter_mut().for_each(|row| row.iter_mut().for_each(|value| *value = 0.0));
            for source in 0..width {
                for slot in 0..width {
                    self.wq[slot][source] -= rate * d.dq[slot] * b.x[span - 1][source];
                }
            }
            for slot in 0..width {
                d.dx[span - 1][slot] += (0..width).map(|source| d.dq[source] * self.wq[source][slot]).sum::<f64>();
            }
            for position in 0..span {
                for source in 0..width {
                    for slot in 0..width {
                        self.wk[slot][source] -= rate * d.dk[position][slot] * b.x[position][source];
                        self.wv[slot][source] -= rate * d.dv[position][slot] * b.x[position][source];
                    }
                }
                for slot in 0..width {
                    d.dx[position][slot] += (0..width).map(|source| d.dk[position][source] * self.wk[source][slot]).sum::<f64>();
                    d.dx[position][slot] += (0..width).map(|source| d.dv[position][source] * self.wv[source][slot]).sum::<f64>();
                }
            }
            for position in 0..span {
                let letter = train[at - span + position];
                for slot in 0..width {
                    self.embed[letter][slot] -= rate * d.dx[position][slot];
                }
            }
        }
    }
}

/// Where each character's bytes are, walked the way `characters` walks them.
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
    let mode = std::env::var("MODE").unwrap_or_else(|_| "char".to_string());
    let window: usize = std::env::var("WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let width: usize = std::env::var("DIM").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hidden: usize = std::env::var("HIDDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let mut slices: Vec<(String, String)> = Vec::new();
    for argument in std::env::args().skip(1) {
        let (name, path) = argument.split_once(':').ok_or_else(|| format!("{argument} is not name:path"))?;
        slices.push((name.to_string(), path.to_string()));
    }

    let corpus = std::fs::read(&corpus_path).map_err(|e| format!("{corpus_path}: {e}"))?;

    // The vocabulary: the corpus's own characters and one unknown, or all 256 bytes.
    let byte_mode = mode == "byte";
    // The training symbols, the encoder for a held-out slice, the alphabet size and where scoring
    // starts: four things a run needs and no struct worth making for one line.
    type Encoded = (Vec<usize>, Box<dyn Fn(&[u8]) -> Vec<usize>>, usize, usize);
    let (train, encode, symbols, scored_start): Encoded = if byte_mode {
        (corpus.iter().map(|byte| usize::from(*byte)).collect(), Box::new(|bytes: &[u8]| bytes.iter().map(|byte| usize::from(*byte)).collect()), 256, window)
    } else {
        let chars = characters(&corpus);
        let mut alphabet: Vec<u32> = Vec::new();
        for character in chars.iter() {
            if !alphabet.contains(character) {
                alphabet.push(*character);
            }
        }
        let unknown = alphabet.len();
        let encode = {
            let alphabet = alphabet.clone();
            move |bytes: &[u8]| -> Vec<usize> {
                characters(bytes).iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect()
            }
        };
        (chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect(), Box::new(encode), alphabet.len() + 1, 0)
    };
    let _ = scored_start;

    let started = std::time::Instant::now();
    let mut net = Net::new(width, window, hidden, symbols);
    // `SAVE_WEIGHTS` writes the trained weights so another binary can price the description of the
    // model without training it again; `LOAD_WEIGHTS` reads them back and skips the training, which
    // is what makes one training run affordable to score against several evals.
    // `TRAIN_AFTER_LOAD` turns the cache into a resume: the saved weights are read and then
    // trained for `STEPS` more, so a run longer than one call is a sequence of runs that each pick
    // up where the last one stopped. Without it, a load still means score-only.
    match std::env::var("LOAD_WEIGHTS") {
        Ok(path) => {
            net = Net::read(&path)?;
            if std::env::var("TRAIN_AFTER_LOAD").is_ok() {
                net.train(&train, steps, rate);
            }
        }
        Err(_) => net.train(&train, steps, rate),
    }
    if let Ok(path) = std::env::var("SAVE_WEIGHTS") {
        net.write(&path)?;
    }
    let trained = started.elapsed();
    println!(
        "SCALE|{mode}|window {window}|dim {width}|hidden {hidden}|{steps} steps|{symbols} symbols|{} parameters|{} bytes|{} ms|measured",
        net.parameters(),
        net.parameters() * 8,
        trained.as_millis()
    );

    let mut b = Buf::new(width, window, hidden, symbols);
    for (name, path) in slices.iter() {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let codes = encode(&bytes);
        let spans = spans(&bytes);
        let start = if byte_mode { window } else { spans[window].0 };
        let (mut bits, mut lead, mut cont) = (0f64, 0f64, 0f64);
        let (mut lead_n, mut cont_n) = (0usize, 0usize);
        let mut positions = 0usize;
        for at in window..codes.len() {
            let probabilities = net.probs(&codes[at - window..at], &mut b);
            let cost = -probabilities[codes[at]].max(1e-12).log2();
            bits += cost;
            if byte_mode {
                let byte = bytes[at];
                if (0x80..=0xBF).contains(&byte) {
                    cont += cost;
                    cont_n += 1;
                } else {
                    lead += cost;
                    lead_n += 1;
                }
            }
            positions += 1;
        }
        let scored = bytes.len() - start;
        println!(
            "SLICE|{name}|{:.4} bits a byte|{:.4} bits a character|{:.3} bits on a lead byte|{:.3} on a continuation|{positions} positions|{scored} bytes|measured",
            bits / scored as f64,
            bits / positions as f64,
            if lead_n > 0 { lead / lead_n as f64 } else { 0.0 },
            if cont_n > 0 { cont / cont_n as f64 } else { 0.0 }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{characters, spans, Buf, Net};

    /// A tiny model on a tiny corpus, trained on the binary's own loop with the binary's own seed:
    /// the loss it reaches is a number this tree owns, and a change that moves it breaks here
    /// before it reaches the note.
    #[test]
    fn a_tiny_corpus_trains_to_a_stable_loss() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let mut net = Net::new(4, 4, 8, 256);
        net.train(&codes, 300, 0.02);
        let mut b = Buf::new(4, 4, 8, 256);
        let (mut bits, mut n) = (0f64, 0usize);
        for at in 4..codes.len() {
            let probabilities = net.probs(&codes[at - 4..at], &mut b);
            bits -= probabilities[codes[at]].max(1e-12).log2();
            n += 1;
        }
        let per = bits / n as f64;
        println!("TESTSCALE|{per:.6}");
        assert!((per - 7.479866).abs() < 1e-6);
    }

    /// The net has no positional encoding, so its prediction is a function of the multiset of the
    /// prefix and not of its order: reversing everything but the last token must not move a single
    /// bit of the distribution. This test states the defect rather than guarding against it; when
    /// a positional signal is added it must fail, and that failure is the proof the signal works.
    #[test]
    fn the_prefix_order_does_not_matter() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let mut net = Net::new(4, 4, 8, 256);
        // Pinned nonzero: the test then proves the positional signal works, not only that the
        // invariance holds when there is none.
        net.alibi = 0.5;
        net.alibi_live = true;
        net.train(&codes, 200, 0.02);
        let mut b = Buf::new(4, 4, 8, 256);
        let prefix = &codes[10..14];
        let mut shuffled = prefix.to_vec();
        shuffled[..3].reverse();
        let first = net.probs(prefix, &mut b);
        let second = net.probs(&shuffled, &mut b);
        let mut worst = 0f64;
        for (one, other) in first.iter().zip(second.iter()) {
            worst = worst.max((one - other).abs());
        }
        println!("REVERSAL|max difference {worst:.3e}");
        println!("REVERSAL|first  {}", first.iter().take(6).map(|v| format!("{v:.17e}")).collect::<Vec<_>>().join(" "));
        println!("REVERSAL|second {}", second.iter().take(6).map(|v| format!("{v:.17e}")).collect::<Vec<_>>().join(" "));
        assert!(worst > 1e-12, "the positional signal did not reach the scores");
    }

    /// The exact symmetries of the trained net: transformations that must leave the output
    /// distribution bit-identical because they change no number the forward pass can see. Each one
    /// prints the max absolute difference over the whole 193-way distribution, so the answer is
    /// "exactly zero" or a number, never a tolerance.
    #[test]
    fn the_net_has_these_exact_symmetries() {
        // The defaults are a tiny synthetic net so the test is fast; `SYM_*` runs it on the real arm.
        let env_usize = |name: &str, fallback: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback);
        let dim = env_usize("SYM_DIM", 4);
        let hidden = env_usize("SYM_HIDDEN", 8);
        let span = env_usize("SYM_SPAN", dim);
        let steps = env_usize("SYM_STEPS", 3000);
        let (codes, symbols): (Vec<usize>, usize) = match std::env::var("SYM_CORPUS") {
            Ok(path) => {
                let bytes = std::fs::read(&path).expect("the corpus reads");
                let chars = characters(&bytes);
                let mut alphabet: Vec<u32> = Vec::new();
                for character in chars.iter() {
                    if !alphabet.contains(character) {
                        alphabet.push(*character);
                    }
                }
                let unknown = alphabet.len();
                let codes = chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
                (codes, alphabet.len() + 1)
            }
            Err(_) => {
                let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(6);
                (corpus.iter().map(|byte| usize::from(*byte)).collect(), 256)
            }
        };
        let mut net = Net::new(dim, span, hidden, symbols);
        net.train(&codes, steps, 0.005);
        let mut b = Buf::new(dim, span, hidden, symbols);
        let prefix = &codes[20..20 + span];
        println!("SYMMETRY|net|dim {dim}|hidden {hidden}|{steps} steps|{symbols} symbols|{} parameters", net.parameters());
        let before = net.probs(prefix, &mut b);
        let worst = |a: &[f64], b: &[f64]| -> f64 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max)
        };

        // 1. FFN homogeneity: one hidden unit rescaled by lambda on the way in and 1/lambda on the
        // way out. ReLU is positively homogeneous, so the function is unchanged if this is exact.
        for lambda in [2.0f64, 7.0, 0.5] {
            let saved_in: Vec<f64> = net.w1[3].clone();
            let saved_bias = net.b1[3];
            let saved_out: Vec<f64> = (0..net.width).map(|slot| net.w2[slot][3]).collect();
            for value in net.w1[3].iter_mut() {
                *value *= lambda;
            }
            net.b1[3] *= lambda;
            for slot in 0..net.width {
                net.w2[slot][3] /= lambda;
            }
            let other = net.probs(prefix, &mut b);
            let difference = worst(&before, &other);
            println!("SYMMETRY|ffn homogeneity lambda {lambda}|max difference {difference:.3e}");
            // No sum changes here: the unit's activation is multiplied by lambda and its output
            // contribution divided by lambda, and both are single products. So this is exact or the
            // symmetry is broken, and there is no rounding to excuse a nonzero answer.
            assert_eq!(difference, 0.0, "FFN homogeneity failed at lambda {lambda}: {difference}");
            net.w1[3].copy_from_slice(&saved_in);
            net.b1[3] = saved_bias;
            for slot in 0..net.width {
                net.w2[slot][3] = saved_out[slot];
            }
        }

        // 2. A constant added to every head logit. Softmax cannot see it.
        let saved_br: Vec<f64> = net.br.clone();
        for value in net.br.iter_mut() {
            *value += 1.0;
        }
        let other = net.probs(prefix, &mut b);
        let difference = worst(&before, &other);
        println!("SYMMETRY|head logit shift 1.0|max difference {difference:.3e}");
        // The same symmetry one layer out, and it cannot be exact either: 193 logits are shifted and
        // the maximum is subtracted from all of them, so the rounding is spread over 193 values
        // instead of 8. Measured 6.9e-17 on the 900k arm and 3.3e-16 on a 200k arm; the bound is
        // 1e-14, two orders above the worst seen, so a real break still fails here.
        assert!(difference < 1e-14, "the head softmax saw a constant: {difference}");
        net.br.copy_from_slice(&saved_br);

        // 3. A constant added to every attention score. The softmax over positions cannot see it.
        // The shift is added before the maximum is subtracted, so in exact arithmetic every score
        // moves by the same amount and the softmax is unchanged; the only thing that can differ is
        // the rounding of (score + shift) - (max + shift). It is asserted at 1e-15, the same bound
        // as the control, because anything larger is not rounding.
        net.score_shift = 1.0;
        let other = net.probs(prefix, &mut b);
        let difference = worst(&before, &other);
        println!("SYMMETRY|attention score shift 1.0|max difference {difference:.3e}");
        assert!(difference < 1e-15, "the attention softmax saw a constant: {difference}");
        net.score_shift = 0.0;

        // 4. The control: a prefix permutation. The invariance is exact as mathematics, but the
        // context is a sum over positions and a permutation changes the order of that sum, so in
        // floating point the answer is zero or a few ulps depending on the weights. Anything above
        // 1e-15 would mean information about position is reaching the prediction.
        let mut permuted = prefix.to_vec();
        permuted[..3].reverse();
        let other = net.probs(&permuted, &mut b);
        let control = worst(&before, &other);
        println!("SYMMETRY|prefix permutation (control)|max difference {control:.3e}");
        assert!(control < 1e-15, "position information reached the prediction: {control}");
    }

    /// The head is linear in its input, so it can be fitted in closed form instead of by gradient
    /// descent: least squares of the one-hot target on the context vector, accumulated in one
    /// streaming pass as XtX and XtY, then solved. This is a least-squares classifier and not the
    /// softmax maximum likelihood, which has no closed form and needs a sequence of weighted
    /// least-squares steps.
    ///
    /// The reference run, which is the note's and not this test's: dim 8, hidden 32, 4,026
    /// parameters, 193 symbols, 900,000 steps at rate 0.005 on the five-register slice, scored on a
    /// 100 KB held-out wiki prefix at N 100,000. The softmax head trained by descent reads 2.2942
    /// bits a byte and the solved least-squares head reads 4.0994, a loss of 1.8052. The Gram matrix
    /// is 9x9, condition number 1.021e2, over 399,992 fit positions, so the solve is sound and the
    /// loss is the method's rather than the inverse's. It belongs to this parameterisation: eight
    /// context numbers are too few for a linear discriminant to separate 193 symbols.
    ///
    /// This runs the same architecture on an inline deterministic corpus, at 20,000 steps by
    /// default, and asserts the sign the reference run found rather than its magnitude: the solved
    /// head reads worse than the head trained by descent. The numbers it prints are its own, not the
    /// reference run's - on the inline corpus they are 5.4940 bits a byte from descent against
    /// 6.7807 solved, a loss of 1.2867 - and the two sets are kept apart on purpose, so that a fast
    /// run cannot be mistaken for the real measurement. `CLOSED_STEPS=900000` with the real slice
    /// reproduces the reference settings.
    ///
    /// Ignored by default, and that is deliberate: it measures a method the tree does not ship, so
    /// no change to shipped behaviour can fail it, and a guard that cannot fail does not belong in
    /// the suite. Run it on demand with
    /// `cargo test --release --bin scale the_head_has_a_closed_form -- --ignored --nocapture`.
    #[ignore = "measures a method the tree does not ship; run on demand with --ignored"]
    #[test]
    fn the_head_has_a_closed_form() {
        // An inline, deterministic corpus: the same architecture as the reference run in the doc
        // comment, on data every machine can produce. The real slice is not in the repository, so a
        // test that reads it cannot run anywhere but the machine that has it.
        let mut generator = 12345u64;
        let mut corpus = Vec::new();
        for _ in 0..200_000usize {
            generator = generator.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            corpus.push((((generator >> 33) % 193) as u8) + 1);
        }
        let chars = characters(&corpus);
        let mut alphabet: Vec<u32> = Vec::new();
        for character in chars.iter() {
            if !alphabet.contains(character) {
                alphabet.push(*character);
            }
        }
        let unknown = alphabet.len();
        let codes: Vec<usize> = chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
        let symbols = alphabet.len() + 1;
        let (width, span, hidden) = (8usize, 8usize, 32usize);
        let mut net = Net::new(width, span, hidden, symbols);
        let steps: usize = std::env::var("CLOSED_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
        net.train(&codes, steps, 0.005);
        let mut b = Buf::new(width, span, hidden, symbols);
        let mut generator = 98765u64;
        let mut eval = Vec::new();
        for _ in 0..100_000usize {
            generator = generator.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            eval.push((((generator >> 33) % 193) as u8) + 1);
        }
        let eval_codes: Vec<usize> = characters(&eval).iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
        // Bits a byte, so the numbers compare with every other row in the note: the denominator is
        // scored bytes, not scored characters.
        let scored_bytes = (eval.len() - spans(&eval)[span].0) as f64;
        let before = {
            let mut bits = 0f64;
            for at in span..eval_codes.len() {
                let p = net.probs(&eval_codes[at - span..at], &mut b);
                bits -= p[eval_codes[at]].max(1e-12).log2();
            }
            bits / scored_bytes
        };

        // One streaming pass over the training slice: XtX over [o, 1] and XtY over the one-hot target.
        let size = width + 1;
        let sample = codes.len().min(400_000);
        let mut xtx = vec![vec![0f64; size]; size];
        let mut xty = vec![vec![0f64; symbols]; size];
        let mut row = vec![0f64; size];
        for at in span..sample {
            net.logits_last(&codes[at - span..at], &mut b);
            row[..width].copy_from_slice(&b.o);
            row[width] = 1.0;
            let target = codes[at];
            for i in 0..size {
                for j in 0..size {
                    xtx[i][j] += row[i] * row[j];
                }
                xty[i][target] += row[i];
            }
        }
        let positions = sample - span;
        println!("CLOSED|fit saw {positions} positions, {} parameters", size * symbols);

        // Solve XtX W = XtY by Gaussian elimination with partial pivoting, one right-hand side column
        // at a time, and record the pivots for the conditioning report.
        let mut pivots = Vec::new();
        let mut weights = vec![vec![0f64; symbols]; size];
        for symbol in 0..symbols {
            let mut a = xtx.clone();
            let mut y: Vec<f64> = (0..size).map(|i| xty[i][symbol]).collect();
            for col in 0..size {
                let mut pivot = col;
                for candidate in col + 1..size {
                    if a[candidate][col].abs() > a[pivot][col].abs() {
                        pivot = candidate;
                    }
                }
                a.swap(col, pivot);
                y.swap(col, pivot);
                if symbol == 0 {
                    pivots.push(a[col][col].abs());
                }
                let scale = a[col][col];
                if scale.abs() < 1e-12 {
                    continue;
                }
                for cell in a[col][col..].iter_mut() {
                    *cell /= scale;
                }
                y[col] /= scale;
                for other in 0..size {
                    if other == col {
                        continue;
                    }
                    let factor = a[other][col];
                    if factor == 0.0 {
                        continue;
                    }
                    for cell in col..size {
                        a[other][cell] -= factor * a[col][cell];
                    }
                    y[other] -= factor * y[col];
                }
            }
            for i in 0..size {
                weights[i][symbol] = y[i];
            }
        }
        let largest = pivots.iter().cloned().fold(0f64, f64::max);
        let smallest = pivots.iter().cloned().fold(f64::INFINITY, f64::min);
        println!("CLOSED|pivot largest {largest:.6e}|smallest {smallest:.6e}|condition {:.3e}", largest / smallest.max(1e-300));

        for symbol in 0..symbols {
            for slot in 0..width {
                net.wr[symbol][slot] = weights[slot][symbol];
            }
            net.br[symbol] = weights[width][symbol];
        }
        let mut bits = 0f64;
        for at in span..eval_codes.len() {
            let p = net.probs(&eval_codes[at - span..at], &mut b);
            bits -= p[eval_codes[at]].max(1e-12).log2();
        }
        let after = bits / scored_bytes;
        println!("CLOSED|SGD head {before:.4} bits a byte|least squares head {after:.4}|difference {:+.4}", after - before);
        // The verdict is a sign and not a magnitude. The magnitude in the doc comment belongs to
        // the reference run and moves with the corpus; the sign is the claim and does not.
        assert!(after > before, "the solved head read {after:.4} against {before:.4} from descent: the closed form is supposed to lose here");
    }

    /// The position bias is a shipped parameter, so this guards the two things a change could break:
    /// that it is learned at all, and that the forward pass applies it. It does not claim the gain -
    /// the gain is a property of the corpus, and the verdict lives in the note's sheet.
    #[test]
    fn the_position_bias_is_learned_and_applied() {
        let mut generator = 12345u64;
        let mut corpus = Vec::new();
        for _ in 0..20_000usize {
            generator = generator.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            corpus.push((((generator >> 33) % 32) as u8) + 1);
        }
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let (width, span, hidden, symbols) = (4usize, 4usize, 8usize, 33usize);
        let mut net = Net::new(width, span, hidden, symbols);
        net.offset_live = true;
        net.train(&codes, 300, 0.02);
        assert!(net.offset_bias.iter().any(|value| *value != 0.0), "the position bias never moved from zero in 300 steps");
        let mut b = Buf::new(width, span, hidden, symbols);
        let prefix = &codes[20..20 + span];
        let with = net.probs(prefix, &mut b).to_vec();
        let saved = net.offset_bias.clone();
        net.offset_bias.iter_mut().for_each(|value| *value = 0.0);
        let without = net.probs(prefix, &mut b).to_vec();
        net.offset_bias.copy_from_slice(&saved);
        let moved = with.iter().zip(without.iter()).map(|(one, other)| (one - other).abs()).fold(0f64, f64::max);
        assert!(moved > 0.0, "zeroing the position bias changed nothing, so the forward pass does not apply it");
    }

    /// The training loop's own gradient, checked against a finite difference of the loss it claims to
    /// be minimising. Nothing in this tree has ever verified the backward pass, and every reading
    /// rests on it, so it is checked before any new architecture is built on top of it.
    #[test]
    fn the_gradient_matches_a_finite_difference() {
        let corpus = b"the quick brown fox jumps over the lazy dog, and then the dog sleeps. ".repeat(8);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let symbols = 256usize;
        let (width, span, hidden) = (8usize, 8usize, 12usize);
        let mut net = Net::new(width, span, hidden, symbols);
        net.train(&codes, 2_000, 0.005);
        let mut b = Buf::new(width, span, hidden, symbols);
        let at = 40usize;
        let loss = |n: &Net, b: &mut Buf| -> f64 {
            let p = n.probs(&codes[at - span..at], b);
            -p[codes[at]].max(1e-12).ln()
        };
        let rate = 1e-9;
        let mut stepped = net.clone();
        stepped.train(&codes[at - span..=at], 1, rate);
        let delta = 1e-6;
        let mut worst_absolute = 0f64;
        let mut worst_at = (0f64, 0f64);
        let mut checked = 0usize;
        let mut compare = |analytic: f64, up: &Net, down: &Net, b: &mut Buf| {
            let numeric = (loss(up, b) - loss(down, b)) / (2.0 * delta);
            let absolute = (analytic - numeric).abs();
            // The bound is absolute plus a term proportional to this parameter's own gradient, so a
            // relative error on a gradient of 1e-9 is judged against 1e-9 and not against the
            // loudest parameter in the net: asserting on the worst absolute difference alone lets a
            // one-percent error in a quiet parameter through, which is how the embedding update
            // passed this check before the bound was per parameter.
            let bound = 1e-8 + 1e-4 * numeric.abs();
            assert!(absolute <= bound, "parameter {checked} disagrees: analytic {analytic:.6e}, numeric {numeric:.6e}, absolute {absolute:.3e}, bound {bound:.3e}");
            if absolute > worst_absolute {
                worst_absolute = absolute;
                worst_at = (analytic, numeric);
            }
            checked += 1;
        };
        // The embedding is only read at the symbols in the window, so those are the only ones with a
        // gradient: sampling arbitrary symbols leaves half the check comparing zero against zero,
        // and a one-percent error in the embedding update then passes unseen. Take the symbols the
        // forward pass actually touched.
        let mut touched: Vec<usize> = Vec::new();
        for symbol in codes[at - span..at].iter() {
            if !touched.contains(symbol) {
                touched.push(*symbol);
            }
        }
        for symbol in touched.iter().take(6).cloned() {
            for slot in [0usize, 2, 5] {
                let analytic = (net.embed[symbol][slot] - stepped.embed[symbol][slot]) / rate;
                let mut up = net.clone();
                let mut down = net.clone();
                up.embed[symbol][slot] += delta;
                down.embed[symbol][slot] -= delta;
                compare(analytic, &up, &down, &mut b);
            }
        }
        for symbol in [0usize, 3, 7, 11, 25] {
            for slot in [0usize, 2, 5] {
                let analytic = (net.wr[symbol][slot] - stepped.wr[symbol][slot]) / rate;
                let mut up = net.clone();
                let mut down = net.clone();
                up.wr[symbol][slot] += delta;
                down.wr[symbol][slot] -= delta;
                compare(analytic, &up, &down, &mut b);
            }
        }
        for unit in [0usize, 3, 7] {
            for slot in [0usize, 4] {
                let analytic = (net.w1[unit][slot] - stepped.w1[unit][slot]) / rate;
                let mut up = net.clone();
                let mut down = net.clone();
                up.w1[unit][slot] += delta;
                down.w1[unit][slot] -= delta;
                compare(analytic, &up, &down, &mut b);
            }
        }
        println!("GRADCHECK|{checked} parameters|worst absolute difference {worst_absolute:.3e} (analytic {:.3e}, numeric {:.3e})", worst_at.0, worst_at.1);
        let relative = worst_absolute / worst_at.0.abs().max(worst_at.1.abs()).max(1e-12);
        println!("GRADCHECK|relative at that parameter {relative:.3e}");
    }


    /// A saved net reads back to the same numbers. The format has one definition and this is the
    /// test that keeps it that way: without it a seven-token shape line and a six-token reader sat
    /// next to each other and the round trip never ran.
    #[test]
    fn a_saved_net_reads_back_to_the_same_numbers() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(2);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let mut net = Net::new(4, 4, 8, 256);
        net.alibi = 0.5;
        net.alibi_live = true;
        net.train(&codes, 200, 0.02);
        // Every parameter the forward pass reads has to be in the file. The ones that default to
        // zero are set here, so a field that is added and not written fails this test instead of
        // loading back as zero: that is how the position bias was lost on every load.
        net.alibi = 0.5;
        net.alibi_live = true;
        for (position, value) in net.offset_bias.iter_mut().enumerate() {
            *value = 0.25 * position as f64;
        }
        net.offset_live = true;
        let path = std::env::temp_dir().join("rutrix-scale-roundtrip.txt");
        let path = path.to_str().expect("a temp path");
        net.write(path).expect("the weights write");
        let loaded = Net::read(path).expect("the weights read back");
        assert_eq!(loaded.offset_bias, net.offset_bias, "the position bias did not survive the file");
        assert_eq!(loaded.alibi.to_bits(), net.alibi.to_bits(), "the alibi did not survive the file");
        let mut before = Buf::new(4, 4, 8, 256);
        let mut after = Buf::new(4, 4, 8, 256);
        for at in 4..codes.len() {
            let first = net.probs(&codes[at - 4..at], &mut before);
            let second = loaded.probs(&codes[at - 4..at], &mut after);
            for (one, other) in first.iter().zip(second.iter()) {
                assert_eq!(one.to_bits(), other.to_bits());
            }
        }
    }
}
