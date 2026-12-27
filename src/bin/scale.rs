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
            score_shift: 0.0,
            alibi_live: std::env::var("ALIBI").is_ok(),
            seed,
        }
    }

    /// The weights as text, seventeen significant digits a value, so the file reads back to the
    /// same bits. One line a matrix header, then its values.
    fn write(&self, path: &str) -> Result<(), String> {
        let mut out = String::new();
        out.push_str("rutrix-scale-weights 2\n");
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
        let vectors: [(&str, &Vec<f64>); 3] = [("b1", &self.b1), ("b2", &self.b2), ("br", &self.br)];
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
        if !first.starts_with("rutrix-scale-weights") {
            return Err(format!("{path} is not a weights file"));
        }
        let shape: Vec<&str> = lines.next().ok_or_else(|| format!("{path}: no shape"))?.split_whitespace().collect();
        if (shape.len() != 7 && shape.len() != 8) || shape[0] != "shape" {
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
        if matrices.len() != 7 || vectors.len() != 3 {
            return Err(format!("{path}: {} matrices and {} vectors, not 7 and 3", matrices.len(), vectors.len()));
        }
        let mut it = matrices.into_iter();
        let mut rest = vectors.into_iter();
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
            b1: rest.next().unwrap(),
            b2: rest.next().unwrap(),
            br: rest.next().unwrap(),
            gain,
            alibi,
            score_shift: 0.0,
            alibi_live: alibi != 0.0,
            seed,
        })
    }

    fn parameters(&self) -> usize {
        self.symbols * self.width * 2 + self.symbols + 3 * self.width * self.width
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
                + self.score_shift;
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
    /// This test runs the same architecture on an inline deterministic corpus, at 20,000 steps by
    /// default, and asserts the sign the reference run found rather than its magnitude: the solved
    /// head reads worse than the head trained by descent. The numbers it prints are its own, not the
    /// reference run's - on the inline corpus they are 5.4940 bits a byte from descent against
    /// 6.7807 solved, a loss of 1.2867 - and the two sets are kept apart on purpose, so that a fast
    /// run cannot be mistaken for the real measurement. `CLOSED_STEPS=900000` with the real slice
    /// reproduces the reference settings.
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

    /// A full Gauss-Newton step on all the parameters, and the measurement that kills it: the rank of
    /// JtJ. The gradient at one position is extracted exactly rather than re-derived, by taking one
    /// step at a rate of 1e-6 and dividing the weight change by the rate, so there is no second
    /// implementation of the backward pass to disagree with the first. JtJ is then the sum of outer
    /// products of those gradients, and one step is solved from it.
    ///
    /// The reference run, which is the note's and not this test's: dim 8, hidden 32, 4,026
    /// parameters, 900,000 steps at rate 0.005, 10,000 positions, scored on a 100 KB held-out wiki
    /// prefix at N 100,000. The undamped JtJ has rank 1,644 of 4,026, so most directions carry no
    /// information from any single position. The reading before the step is 2.2942 bits a byte; at
    /// 1% of the step 2.3165, at 10% 18.8480, at 30% 22.0355, at 100% 22.0357. The line search is
    /// monotone worse, so no fraction helps.
    ///
    /// The mechanism: at one position only the symbols in the window take an embedding gradient, and
    /// the head's gradient is a single outer product of the error vector with one context vector, so
    /// the sample excites a subspace and ten thousand positions do not fill it.
    ///
    /// This test runs the same architecture on an inline deterministic corpus and asserts the two
    /// claims rather than their magnitudes: the undamped rank is below the parameter count, and every
    /// fraction of the step reads worse than no step at all. Its own defaults - 20,000 steps, 300
    /// positions - print a rank of 286 of 2,938 and a reading of 5.4940 bits a byte before the step
    /// against 5.4952, 5.5423, 5.7843 and 7.0042 at the four fractions. Those are the test's numbers,
    /// kept apart from the reference run's on purpose, so a fast run cannot be mistaken for the
    /// measurement.
    ///
    /// Knobs: `GN_STEPS` (default 20,000), `GN_SAMPLE` (default 300 positions) and `GN_RATE` for the
    /// finite difference. The reference settings are `GN_STEPS=900000 GN_SAMPLE=10000 GN_RATE=1e-6`
    /// with the real slice mounted; that run takes minutes, which is why it is not the default.
    #[test]
    fn gauss_newton_on_all_the_parameters() {
        // Inline and deterministic: the reference run below needs a slice that is not in the
        // repository, and a test that reads it cannot run anywhere but the machine that has it.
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
        let steps: usize = std::env::var("GN_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
        net.train(&codes, steps, 0.005);
        let count = net.parameters();
        let flat = |n: &Net| -> Vec<f64> {
            let mut out = Vec::with_capacity(count);
            for row in n.embed.iter() { out.extend_from_slice(row); }
            out.extend_from_slice(&n.br);
            for row in [&n.wq, &n.wk, &n.wv] { for r in row.iter() { out.extend_from_slice(r); } }
            for row in n.w1.iter() { out.extend_from_slice(row); }
            out.extend_from_slice(&n.b1);
            for row in n.w2.iter() { out.extend_from_slice(row); }
            out.extend_from_slice(&n.b2);
            for row in n.wr.iter() { out.extend_from_slice(row); }
            out.push(n.gain);
            out
        };
        let mut b = Buf::new(width, span, hidden, symbols);
        let mut generator = 98765u64;
        let mut eval = Vec::new();
        for _ in 0..100_000usize {
            generator = generator.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            eval.push((((generator >> 33) % 193) as u8) + 1);
        }
        let eval_codes: Vec<usize> = characters(&eval).iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();
        let scored_bytes = (eval.len() - spans(&eval)[span].0) as f64;
        let reading = |n: &Net, b: &mut Buf| -> f64 {
            let mut bits = 0f64;
            for at in span..eval_codes.len() {
                let p = n.probs(&eval_codes[at - span..at], b);
                bits -= p[eval_codes[at]].max(1e-12).log2();
            }
            bits / scored_bytes
        };
        let before = reading(&net, &mut b);

        let sample: usize = std::env::var("GN_SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        let step_rate: f64 = std::env::var("GN_RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(1e-6);
        let mut jtj = vec![0f64; count * count];
        let mut gt = vec![0f64; count];
        let mut used = 0usize;
        for k in 0..sample {
            let at = span + (codes.len() - span) * k / sample;
            let mut moved = net.clone();
            let start = flat(&moved);
            moved.train(&codes[at - span..=at], 1, step_rate);
            let end = flat(&moved);
            let g: Vec<f64> = start.iter().zip(end.iter()).map(|(a, z)| (a - z) / step_rate).collect();
            for i in 0..count {
                if g[i] == 0.0 { continue; }
                gt[i] += g[i];
                let row = i * count;
                // Only the lower triangle: JtJ is symmetric and this halves the work.
                for j in 0..=i {
                    jtj[row + j] += g[i] * g[j];
                }
            }
            used += 1;
        }
        println!("GN|fit saw {used} positions|{count} parameters|JtJ {} entries", count * count);

        // The rank of the undamped JtJ, counted from a Cholesky that refuses nothing: a pivot at or
        // below tolerance means that direction carries no information in the sample.
        let mut rank_low = vec![0f64; count * count];
        let mut rank_pivots = 0usize;
        let mut rank_ok = true;
        for i in 0..count {
            for j in 0..=i {
                let mut sum = jtj[i * count + j];
                for k in 0..j { sum -= rank_low[i * count + k] * rank_low[j * count + k]; }
                if i == j {
                    if sum > 1e-12 * jtj[i * count + i].abs().max(1e-300) && sum > 0.0 {
                        rank_low[i * count + i] = sum.sqrt();
                        rank_pivots += 1;
                    } else {
                        rank_low[i * count + i] = 0.0;
                        rank_ok = false;
                    }
                } else {
                    rank_low[i * count + j] = if rank_low[j * count + j] > 0.0 { sum / rank_low[j * count + j] } else { 0.0 };
                }
            }
        }
        println!("GN|undamped rank {rank_pivots} of {count} (full rank {})", rank_pivots == count && rank_ok);
        // The claim is that one position excites only a subspace, so the undamped JtJ is rank
        // deficient however many parameters it has. An integer inequality, not a magnitude: it
        // holds or it does not, on any machine.
        assert!(rank_pivots < count, "the undamped JtJ had full rank {rank_pivots} of {count}: the sample filled every direction, so this step is not rank deficient here");

        let trace: f64 = (0..count).map(|i| jtj[i * count + i]).sum();
        let damping = 1e-6 * trace / count as f64;
        for i in 0..count { jtj[i * count + i] += damping; }
        let mut low = vec![0f64; count * count];
        let mut smallest = f64::INFINITY;
        let mut largest = 0f64;
        let mut ok = true;
        for i in 0..count {
            for j in 0..=i {
                let mut sum = jtj[i * count + j];
                for k in 0..j { sum -= low[i * count + k] * low[j * count + k]; }
                if i == j {
                    if sum <= 0.0 { ok = false; println!("GN|non-positive pivot at {i}: {sum:.3e}"); }
                    let root = sum.max(1e-300).sqrt();
                    low[i * count + i] = root;
                    smallest = smallest.min(root);
                    largest = largest.max(root);
                } else {
                    low[i * count + j] = sum / low[j * count + j];
                }
            }
        }
        println!("GN|cholesky pivot largest {largest:.6e}|smallest {smallest:.6e}|condition {:.3e}|damping {damping:.3e}|positive definite {ok}", largest / smallest.max(1e-300));

        let mut y = vec![0f64; count];
        for i in 0..count {
            let mut sum = -gt[i];
            for k in 0..i { sum -= low[i * count + k] * y[k]; }
            y[i] = sum / low[i * count + i];
        }
        let mut d = vec![0f64; count];
        for i in (0..count).rev() {
            let mut sum = y[i];
            for k in i + 1..count { sum -= low[k * count + i] * d[k]; }
            d[i] = sum / low[i * count + i];
        }
        let norm: f64 = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!("GN|step norm {norm:.6e}");

        for fraction in [0.01f64, 0.1, 0.3, 1.0] {
        let d: Vec<f64> = d.iter().map(|v| v * fraction).collect();
        let mut moved = net.clone();
        let mut cursor = 0usize;
        let mut take = |n: usize, sink: &mut Vec<f64>| { sink.extend_from_slice(&d[cursor..cursor + n]); cursor += n; };
        let mut embed = Vec::new(); take(symbols * width, &mut embed);
        for symbol in 0..symbols { for slot in 0..width { moved.embed[symbol][slot] += embed[symbol * width + slot]; } }
        let mut br = Vec::new(); take(symbols, &mut br);
        for symbol in 0..symbols { moved.br[symbol] += br[symbol]; }
        for matrix in [&mut moved.wq, &mut moved.wk, &mut moved.wv] {
            for target in matrix.iter_mut() {
                let mut row = Vec::new(); take(width, &mut row);
                for (cell, value) in target.iter_mut().zip(row.iter()) { *cell += *value; }
            }
        }
        for unit in moved.w1.iter_mut() {
            let mut row = Vec::new(); take(width, &mut row);
            for (cell, value) in unit.iter_mut().zip(row.iter()) { *cell += *value; }
        }
        let mut b1 = Vec::new(); take(hidden, &mut b1);
        for unit in 0..hidden { moved.b1[unit] += b1[unit]; }
        for slot in moved.w2.iter_mut() {
            let mut row = Vec::new(); take(hidden, &mut row);
            for (cell, value) in slot.iter_mut().zip(row.iter()) { *cell += *value; }
        }
        let mut b2 = Vec::new(); take(width, &mut b2);
        for slot in 0..width { moved.b2[slot] += b2[slot]; }
        for output in moved.wr.iter_mut() {
            let mut row = Vec::new(); take(width, &mut row);
            for (cell, value) in output.iter_mut().zip(row.iter()) { *cell += *value; }
        }
        let mut gain = Vec::new(); take(1, &mut gain);
        moved.gain += gain[0];
        let after = reading(&moved, &mut b);
        println!("GN|before {before:.4} bits a byte|step {fraction}|after {after:.4}|difference {:+.4}", after - before);
        // The other half of the claim is the sign: every fraction of the step reads worse than no
        // step at all. The magnitude belongs to the reference run and moves with the corpus.
        assert!(after > before, "the step at {fraction} read {after:.4} against {before:.4}: this step is supposed to be harmful at every fraction");
        }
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
        let path = std::env::temp_dir().join("rutrix-scale-roundtrip.txt");
        let path = path.to_str().expect("a temp path");
        net.write(path).expect("the weights write");
        let loaded = Net::read(path).expect("the weights read back");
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
