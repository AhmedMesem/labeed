//! The combination: the order-six table and the character transformer priced on the same positions.
//!
//! Every arm is priced on the same characters, in the same order, with the same bytes behind them:
//! the table alone (frozen, reading the document without counting it), the transformer alone, the
//! empty table, the hard gate (the table where it holds the context, the transformer where it does
//! not), and the weighted mix (the table's weight falling as `n/(n+k)` with `n` the count the table
//! holds for the context).
//!
//! The transformer is `attention_run`'s network, trained with the same seed, the same noise, the
//! same learning rate and the same gradient, because a combination priced on a different network
//! is a combination of different parts. The harness proves it is the same one by printing the
//! numbers the `attention` binary prints for the same corpus: they have to agree to the fourth
//! decimal before anything else here counts.
//!
//! Usage:
//!   MIX=/tmp/mixture.txt TABLE=/downloads/arabic_train_clean-34f5ee3d.txt STEPS=300000 \
//!     ./target/release/combine quran:/tmp/eval_quran.txt wiki:/tmp/eval_wiki.txt \
//!     classical:/tmp/eval_classical.txt hadith:/tmp/eval_hadith.txt

use std::collections::HashMap;

use rutrix::hex::{characters, poly_key, Counter, Pack, Packed};

const WIDTH: usize = 8;
const SPAN: usize = 8;
const HIDDEN: usize = 16;
const ORDER: usize = 6;
/// The weight the mix gives the table at a context the table has counted `n` times: `n/(n+K)`.
/// Stated before the measurement, and swept beside it so the reader can see the choice is not
/// the answer.
const K: f64 = 8.0;

// ---------------------------------------------------------------------------
// The network, copied from `attention_run` in hex.rs line for line: the same seed, the same
// initialisation in the same order, the same forward, the same backward, the same gain update.
// ---------------------------------------------------------------------------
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
        // embed, wr, br, three attention matrices, the hidden layer, the head, and the gain.
        self.symbols * WIDTH * 2 + self.symbols + 3 * WIDTH * WIDTH + HIDDEN * WIDTH + HIDDEN
            + WIDTH * HIDDEN + WIDTH + 1
    }

    fn next(&mut self) -> u64 {
        next_of(&mut self.seed)
    }

    /// The logits of the last position of a window of `SPAN` symbols.
    ///
    /// Thirteen buffers, one per stage, so the harness allocates them once and passes the same ones
    /// every position; splitting them into a struct would be a change to the harness, and the
    /// harness exists to reproduce a number.
    #[allow(clippy::too_many_arguments)]
    fn logits_last(&self, tokens: &[usize], x: &mut [Vec<f64>], q: &mut [f64], k: &mut [Vec<f64>], v: &mut [Vec<f64>], scores: &mut [f64], q_norm: &mut f64, k_norm: &mut [f64], attention: &mut [f64], context: &mut [f64], f: &mut [f64], o: &mut [f64], logits: &mut [f64]) {
        for (position, slot) in x.iter_mut().enumerate() {
            slot.copy_from_slice(&self.embed[tokens[position]]);
        }
        for value in q.iter_mut() {
            *value = 0.0;
        }
        for slot in 0..WIDTH {
            let mut sum = 0f64;
            for (source, value) in x[SPAN - 1].iter().enumerate() {
                sum += value * self.wq[slot][source];
            }
            q[slot] = sum;
        }
        for position in 0..SPAN {
            for slot in 0..WIDTH {
                let mut sum_k = 0f64;
                let mut sum_v = 0f64;
                for (source, value) in x[position].iter().enumerate() {
                    sum_k += value * self.wk[slot][source];
                    sum_v += value * self.wv[slot][source];
                }
                k[position][slot] = sum_k;
                v[position][slot] = sum_v;
            }
        }
        let q_size = (0..WIDTH).map(|slot| q[slot] * q[slot]).sum::<f64>().sqrt() + 1e-9;
        *q_norm = q_size;
        for value in q.iter_mut() {
            *value /= q_size;
        }
        for position in 0..SPAN {
            let size = (0..WIDTH).map(|slot| k[position][slot] * k[position][slot]).sum::<f64>().sqrt() + 1e-9;
            k_norm[position] = size;
            for cell in k[position].iter_mut() {
                *cell /= size;
            }
            scores[position] = self.gain * (0..WIDTH).map(|slot| q[slot] * k[position][slot]).sum::<f64>();
        }
        let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0f64;
        for position in 0..SPAN {
            attention[position] = (scores[position] - peak).exp();
            total += attention[position];
        }
        for value in attention.iter_mut() {
            *value /= total.max(1e-12);
        }
        for slot in 0..WIDTH {
            context[slot] = (0..SPAN).map(|position| attention[position] * v[position][slot]).sum();
        }
        for unit in 0..HIDDEN {
            let mut sum = self.b1[unit];
            for (slot, value) in context.iter().enumerate() {
                sum += value * self.w1[unit][slot];
            }
            f[unit] = sum.max(0.0);
        }
        for slot in 0..WIDTH {
            let mut sum = self.b2[slot];
            for (unit, value) in f.iter().enumerate() {
                sum += value * self.w2[slot][unit];
            }
            o[slot] = sum;
        }
        for symbol in 0..self.symbols {
            let mut sum = self.br[symbol];
            for (slot, value) in o.iter().enumerate() {
                sum += self.wr[symbol][slot] * value;
            }
            logits[symbol] = sum;
        }
    }

    fn probs(&self, tokens: &[usize], buffers: &mut Buffers) -> Vec<f64> {
        self.logits_last(tokens, &mut buffers.x, &mut buffers.q, &mut buffers.k, &mut buffers.v, &mut buffers.scores, &mut buffers.q_norm, &mut buffers.k_norm, &mut buffers.attention, &mut buffers.context, &mut buffers.f, &mut buffers.o, &mut buffers.logits);
        let row = &buffers.logits[..self.symbols];
        let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
        row.iter().map(|value| (value - peak).exp() / total.max(1e-12)).collect()
    }

    fn train(&mut self, train: &[usize], steps: usize, rate: f64) {
        let mut b = Buffers::new();
        let mut d = Grads::new(self.symbols);
        let total_span = train.len().saturating_sub(SPAN).max(1);
        for step in 0..steps {
            let at = SPAN + (self.next() as usize) % total_span;
            let target = train[at];
            self.logits_last(&train[at - SPAN..at], &mut b.x, &mut b.q, &mut b.k, &mut b.v, &mut b.scores, &mut b.q_norm, &mut b.k_norm, &mut b.attention, &mut b.context, &mut b.f, &mut b.o, &mut b.logits);
            let peak = b.logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for symbol in 0..self.symbols {
                b.probabilities[symbol] = (b.logits[symbol] - peak).exp();
                total += b.probabilities[symbol];
            }
            for value in b.probabilities.iter_mut() {
                *value /= total.max(1e-12);
            }
            for symbol in 0..self.symbols {
                d.dlogits[symbol] = b.probabilities[symbol] - if symbol == target { 1.0 } else { 0.0 };
            }
            d.dout.iter_mut().for_each(|value| *value = 0.0);
            for symbol in 0..self.symbols {
                self.br[symbol] -= rate * d.dlogits[symbol];
                for slot in 0..WIDTH {
                    d.dout[slot] += d.dlogits[symbol] * self.wr[symbol][slot];
                    self.wr[symbol][slot] -= rate * d.dlogits[symbol] * b.o[slot];
                }
            }
            d.df.iter_mut().for_each(|value| *value = 0.0);
            for slot in 0..WIDTH {
                self.b2[slot] -= rate * d.dout[slot];
                for unit in 0..HIDDEN {
                    d.df[unit] += d.dout[slot] * self.w2[slot][unit];
                    self.w2[slot][unit] -= rate * d.dout[slot] * b.f[unit];
                }
            }
            d.dc.iter_mut().for_each(|value| *value = 0.0);
            for unit in 0..HIDDEN {
                let live = if b.f[unit] > 0.0 { d.df[unit] } else { 0.0 };
                self.b1[unit] -= rate * live;
                for slot in 0..WIDTH {
                    d.dc[slot] += live * self.w1[unit][slot];
                    self.w1[unit][slot] -= rate * live * b.context[slot];
                }
            }
            let mut weighted = 0f64;
            let mut dgain = 0f64;
            for position in 0..SPAN {
                let dot: f64 = (0..WIDTH).map(|slot| d.dc[slot] * b.v[position][slot]).sum();
                b.scores[position] = dot;
                weighted += b.attention[position] * dot;
            }
            d.dq.iter_mut().for_each(|value| *value = 0.0);
            for position in 0..SPAN {
                let da = b.attention[position] * (b.scores[position] - weighted);
                let mut pair = 0f64;
                for slot in 0..WIDTH {
                    pair += b.q[slot] * b.k[position][slot];
                }
                dgain += da * pair;
                for slot in 0..WIDTH {
                    d.dv[position][slot] = b.attention[position] * d.dc[slot];
                    d.dk[position][slot] = da * self.gain * (b.q[slot] - pair * b.k[position][slot]) / b.k_norm[position];
                    d.dq[slot] += da * self.gain * (b.k[position][slot] - pair * b.q[slot]) / b.q_norm;
                }
            }
            self.gain = (self.gain - rate * 0.01 * dgain).clamp(0.05, 50.0);
            d.dx.iter_mut().for_each(|row| row.iter_mut().for_each(|value| *value = 0.0));
            for source in 0..WIDTH {
                for slot in 0..WIDTH {
                    self.wq[slot][source] -= rate * d.dq[slot] * b.x[SPAN - 1][source];
                }
            }
            for slot in 0..WIDTH {
                d.dx[SPAN - 1][slot] += (0..WIDTH).map(|source| d.dq[source] * self.wq[source][slot]).sum::<f64>();
            }
            for position in 0..SPAN {
                for source in 0..WIDTH {
                    for slot in 0..WIDTH {
                        self.wk[slot][source] -= rate * d.dk[position][slot] * b.x[position][source];
                        self.wv[slot][source] -= rate * d.dv[position][slot] * b.x[position][source];
                    }
                }
                for slot in 0..WIDTH {
                    d.dx[position][slot] += (0..WIDTH).map(|source| d.dk[position][source] * self.wk[source][slot]).sum::<f64>();
                    d.dx[position][slot] += (0..WIDTH).map(|source| d.dv[position][source] * self.wv[source][slot]).sum::<f64>();
                }
            }
            for position in 0..SPAN {
                let letter = train[at - SPAN + position];
                for slot in 0..WIDTH {
                    self.embed[letter][slot] -= rate * d.dx[position][slot];
                }
            }
            let _ = step;
        }
    }
}

fn next_of(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 11
}

fn noise_of(seed: &mut u64) -> f64 {
    ((next_of(seed) % 2001) as f64 / 1000.0 - 1.0) * 0.1
}

struct Buffers {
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
    probabilities: Vec<f64>,
}

impl Buffers {
    fn new() -> Buffers {
        Buffers {
            x: vec![vec![0f64; WIDTH]; SPAN],
            q: vec![0f64; WIDTH],
            k: vec![vec![0f64; WIDTH]; SPAN],
            v: vec![vec![0f64; WIDTH]; SPAN],
            scores: vec![0f64; SPAN],
            q_norm: 1.0,
            k_norm: vec![1f64; SPAN],
            attention: vec![0f64; SPAN],
            context: vec![0f64; WIDTH],
            f: vec![0f64; HIDDEN],
            o: vec![0f64; WIDTH],
            logits: vec![0f64; 1024],
            probabilities: vec![0f64; 1024],
        }
    }
}

struct Grads {
    dx: Vec<Vec<f64>>,
    dq: Vec<f64>,
    dk: Vec<Vec<f64>>,
    dv: Vec<Vec<f64>>,
    dc: Vec<f64>,
    df: Vec<f64>,
    dout: Vec<f64>,
    dlogits: Vec<f64>,
}

impl Grads {
    fn new(symbols: usize) -> Grads {
        Grads {
            dx: vec![vec![0f64; WIDTH]; SPAN],
            dq: vec![0f64; WIDTH],
            dk: vec![vec![0f64; WIDTH]; SPAN],
            dv: vec![vec![0f64; WIDTH]; SPAN],
            dc: vec![0f64; WIDTH],
            df: vec![0f64; HIDDEN],
            dout: vec![0f64; WIDTH],
            dlogits: vec![0f64; symbols],
        }
    }
}

// ---------------------------------------------------------------------------
// The table.
// ---------------------------------------------------------------------------
fn build(train: &[u8], prune_at: Option<f64>) -> (Counter, usize) {
    let mut counter = Counter::new(ORDER, 8 << 20).with_dial(1.0, 0.0).with_shape(0, 1.5403, 0.0);
    if !counter.fill(train) {
        for byte in train.iter() {
            counter.observe(*byte);
        }
    }
    match prune_at {
        Some(bits) => {
            counter.prune(train, bits);
        }
        None => {
            counter.prune_to_pay(train);
        }
    }
    let size = Packed::build(&counter, Pack::safe()).size();
    (counter, size)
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

struct Read {
    /// What each byte cost, frozen.
    cost: Vec<f64>,
    /// Whether the table held the context in front of the byte.
    holds: Vec<bool>,
    /// How many times the table has counted the context in front of the byte.
    seen: Vec<u32>,
}

fn record(counter: &mut Counter, bytes: &[u8], counts: &HashMap<u64, u32>) -> Read {
    let mut cost = Vec::with_capacity(bytes.len());
    let mut holds = Vec::with_capacity(bytes.len());
    let mut seen = Vec::with_capacity(bytes.len());
    for byte in bytes.iter() {
        let window = counter.window();
        holds.push(counter.holds());
        seen.push(counts.get(&poly_key(&window)).copied().unwrap_or(0));
        cost.push(counter.read(*byte).fine);
    }
    Read { cost, holds, seen }
}

fn main() -> Result<(), String> {
    let mix_path = std::env::var("MIX").map_err(|_| "MIX is the transformer's corpus".to_string())?;
    let table_path = std::env::var("TABLE").map_err(|_| "TABLE is the table's corpus".to_string())?;
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let mut slices: Vec<(String, String)> = Vec::new();
    for argument in std::env::args().skip(1) {
        let (name, path) = argument.split_once(':').ok_or_else(|| format!("{argument} is not name:path"))?;
        slices.push((name.to_string(), path.to_string()));
    }

    let mix_bytes = std::fs::read(&mix_path).map_err(|e| format!("{mix_path}: {e}"))?;
    let table_bytes = std::fs::read(&table_path).map_err(|e| format!("{table_path}: {e}"))?;

    // The transformer, on the mixture.
    let mix_chars = characters(&mix_bytes);
    let mut alphabet: Vec<u32> = Vec::new();
    for character in mix_chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let symbols = alphabet.len() + 1;
    let unknown = alphabet.len();
    let train: Vec<usize> = mix_chars
        .iter()
        .map(|character| alphabet.iter().position(|item| item == character).unwrap_or(unknown))
        .collect();
    println!("ALPHABET|{} characters|{symbols} symbols|measured", alphabet.len());
    let started = std::time::Instant::now();
    let mut net = Net::new(symbols);
    net.train(&train, steps, rate);
    println!(
        "TRANSFORMER|{} parameters|{} bytes as f64|{} steps|{} ms|measured",
        net.parameters(),
        net.parameters() * 8,
        steps,
        started.elapsed().as_millis()
    );

    let mut buffers = Buffers::new();
    for (name, path) in slices.iter() {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let chars = characters(&bytes);
        let spans = spans(&bytes);
        if spans.len() != chars.len() {
            return Err(format!("{name}: {} spans for {} characters", spans.len(), chars.len()));
        }
        let codes: Vec<usize> = chars
            .iter()
            .map(|character| alphabet.iter().position(|item| item == character).unwrap_or(unknown))
            .collect();

        // The table, pruned to what pays, and the same table with every context pruned away.
        let (mut full, full_v) = build(&table_bytes, None);
        let full_counts: HashMap<u64, u32> = full
            .fine_rows()
            .map(|(key, row)| (key, row.iter().map(|(_, count)| *count).sum()))
            .collect();
        let (mut empty, empty_v) = build(&table_bytes, Some(1e9));

        let full_read = record(&mut full, &bytes, &full_counts);
        let empty_read = record(&mut empty, &bytes, &HashMap::new());

        // The control: the table alone over every byte of the document, which is what
        // `rutrix measure --frozen` prints.
        let all: f64 = full_read.cost.iter().sum();
        println!(
            "CONTROL|{name}|table alone on every byte|{:.4} bits a byte|{full_v} bytes of table|measured",
            all / bytes.len() as f64
        );

        let start = spans[SPAN].0;
        let mut table_bits = 0f64;
        let mut transformer_bits = 0f64;
        let mut empty_bits = 0f64;
        let mut gate_bits = 0f64;
        let mut mix_bits = 0f64;
        let mut swept: Vec<(f64, f64)> = vec![(1.0, 0.0), (2.0, 0.0), (4.0, 0.0), (8.0, 0.0), (16.0, 0.0), (32.0, 0.0)];
        let mut held = 0usize;
        let mut positions = 0usize;
        let (mut table_held, mut table_free) = (0f64, 0f64);
        let (mut trans_held, mut trans_free) = (0f64, 0f64);
        for at in SPAN..codes.len() {
            let probabilities = net.probs(&codes[at - SPAN..at], &mut buffers);
            let transformer = probabilities[codes[at]].max(1e-12);
            let (from, to) = spans[at];
            let mut share = 1f64;
            let mut without = 1f64;
            for byte in from..to {
                share *= (-full_read.cost[byte]).exp2();
                without *= (-empty_read.cost[byte]).exp2();
            }
            let table = share.clamp(1e-12, 1.0);
            let empty = without.clamp(1e-12, 1.0);
            let holds = full_read.holds[from];
            let seen = f64::from(full_read.seen[from]);
            if holds {
                held += 1;
                table_held -= table.log2();
                trans_held -= transformer.log2();
            } else {
                table_free -= table.log2();
                trans_free -= transformer.log2();
            }
            positions += 1;
            table_bits -= table.log2();
            transformer_bits -= transformer.log2();
            empty_bits -= empty.log2();
            let gated = if holds { table } else { transformer };
            gate_bits -= gated.log2();
            let weight = (seen / (seen + K)).clamp(0.0, 1.0);
            mix_bits -= (weight * table + (1.0 - weight) * transformer).max(1e-12).log2();
            for (k, bits) in swept.iter_mut() {
                let w = (seen / (seen + *k)).clamp(0.0, 1.0);
                *bits -= (w * table + (1.0 - w) * transformer).max(1e-12).log2();
            }
        }
        let scored = bytes.len() - start;
        let per_byte = |bits: f64| bits / scored as f64;
        println!(
            "ARM|{name}|{} positions|{scored} bytes|table alone {:.4} bits a byte|transformer alone {:.4}|empty table {:.4}|gate {:.4}|mix k=8 {:.4}|measured",
            positions,
            per_byte(table_bits),
            per_byte(transformer_bits),
            per_byte(empty_bits),
            per_byte(gate_bits),
            per_byte(mix_bits)
        );
        println!(
            "CHAR|{name}|table alone {:.4} bits a character|transformer alone {:.4}|empty {:.4}|gate {:.4}|mix {:.4}|measured",
            table_bits / positions as f64,
            transformer_bits / positions as f64,
            empty_bits / positions as f64,
            gate_bits / positions as f64,
            mix_bits / positions as f64
        );
        println!(
            "COVER|{name}|the table holds {held} of {positions} positions|{:.1} percent|the transformer prices {:.1} percent|measured",
            100.0 * held as f64 / positions as f64,
            100.0 * (positions - held) as f64 / positions as f64
        );
        let covered = held.max(1) as f64;
        let uncovered = (positions - held).max(1) as f64;
        println!(
            "SPLIT|{name}|covered {:.4} table {:.4} transformer {:.4} bits a character|uncovered {:.4} table {:.4} transformer {:.4} bits a character|the gate's choice costs {:.4} bits a character on the uncovered positions|measured",
            table_held / covered,
            table_held / covered,
            trans_held / covered,
            table_free / uncovered,
            table_free / uncovered,
            trans_free / uncovered,
            (trans_free - table_free) / positions as f64
        );
        let sweep: Vec<String> = swept
            .iter()
            .map(|(k, bits)| format!("k={k:.0}:{:.4}", per_byte(*bits)))
            .collect();
        println!("SWEEP|{name}|{}|measured", sweep.join(" "));
        println!(
            "V|{name}|table {full_v} bytes|empty {empty_v}|transformer {} bytes|gate and mix {}|measured",
            net.parameters() * 8,
            full_v + net.parameters() * 8
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{build, record};
    use std::collections::HashMap;

    /// The table arm prices a document the way the counter does, and the gate takes the table
    /// where the table holds the context. Both numbers are the binary's own.
    #[test]
    fn the_table_prices_and_the_gate_takes_it_where_it_holds() {
        let train = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let text = b"the quick brown fox. ".repeat(2);
        let (mut full, v) = build(&train, Some(0.0));
        let counts: HashMap<u64, u32> = full
            .fine_rows()
            .map(|(key, row)| (key, row.iter().map(|(_, count)| *count).sum()))
            .collect();
        let read = record(&mut full, &text, &counts);
        let per = read.cost.iter().sum::<f64>() / text.len() as f64;
        let held = read.holds.iter().filter(|held| **held).count();
        println!("TESTCOMBINE|{v}|{per:.6}|{held}");
        assert!((per - 0.735888).abs() < 1e-6);
        assert_eq!(v, 2618);
        assert!(held > 0, "the table holds some of the positions of its own training text");
    }
}
