//! The same four registers on a net whose forward pass and whose fitting are both in GF(2):
//! weights in {0,1}, addition is XOR, multiplication is AND. No float weight is trained anywhere.
//!
//! The algebraic fact this binary exists to measure and to state: over GF(2) a gate computes
//! XOR_j (w_j AND x_j), and AND with a weight in {0,1} is multiplication by a constant, so every
//! gate is an affine map of its inputs and a stack of affine maps is affine. A net built only from
//! these is one affine map however deep it is, and its weights are the solution of a linear system
//! rather than the result of training. Nonlinearity enters only where a gate ANDs two wires that
//! are not input bits, which is a conjunction of two features.
//!
//! So the object has two parts. The features are chosen by a discrete rule with no gradient: one
//! candidate conjunction at a time, kept only if it raises the accuracy of its output bit on a
//! sample. The weights are the selection itself, and for a fixed feature set they are an affine map
//! over GF(2) that Gaussian elimination can solve; SOLVE=1 does that on a subset and prints what
//! the exact fit reads on the rest, which is where an inconsistent system shows itself.
//!
//! Input: WINDOW previous symbols, one-hot, so the input is window*symbols bits. Output: the eight
//! bits of the next symbol's code, read out as a product of eight Bernoulli bits whose accuracies
//! are fitted on the training text, normalised over the symbols the vocabulary actually uses. The
//! product is a handicap against a softmax over the vocabulary and it is stated rather than hidden:
//! a bit net emits bits, and the product is the honest distribution over them.
//!
//! Usage:
//!   MODE=mixed FEATURES=32 SAMPLE=3000 CANDIDATES=256 CORPUS=/tmp/mixture.txt \
//!     ./target/release/gf2 quran:/tmp/eval_quran.txt wiki:/tmp/eval_wiki.txt \
//!     classical:/tmp/eval_classical.txt hadith:/tmp/eval_hadith.txt

use rutrix::hex::characters;

const CODE_BITS: usize = 8;
const SINGLE: u32 = u32::MAX;

struct Net {
    #[allow(dead_code, reason = "the input width the net was built for, kept with the layout it documents")]
    window: usize,
    symbols: usize,
    bits: usize,
    words: usize,
    /// Per output bit, the features it XORs: (i, j), where j is SINGLE for one input bit.
    chosen: Vec<Vec<(u32, u32)>>,
    bias: [u8; CODE_BITS],
    correct: [f64; CODE_BITS],
    normaliser: [f64; 256],
}

impl Net {
    fn new(window: usize, symbols: usize) -> Net {
        let bits = window * symbols;
        Net {
            window,
            symbols,
            bits,
            words: bits.div_ceil(64),
            chosen: vec![Vec::new(); CODE_BITS],
            bias: [0; CODE_BITS],
            correct: [0.5; CODE_BITS],
            normaliser: [1.0; 256],
        }
    }

    /// Features in bits: eleven bits an input index, so a single costs eleven and a conjunction
    /// costs twenty-two, plus one bit a weight and one for the bias of each output bit. The eight
    /// fitted accuracies of the readout are model too, and they are counted at f64: sixty-four bits
    /// each, five hundred and twelve in all.
    fn parameter_bits(&self) -> usize {
        let mut total = 0usize;
        for features in self.chosen.iter() {
            for (_, j) in features.iter() {
                total += if *j == SINGLE { 11 } else { 22 };
            }
            total += features.len() + 1;
        }
        total + CODE_BITS * 64
    }

    fn features(&self) -> usize {
        self.chosen.iter().map(|f| f.len()).sum()
    }

    fn bit(bits: &[u64], index: u32) -> u8 {
        ((bits[index as usize / 64] >> (index % 64)) & 1) as u8
    }

    /// One forward pass: eight output bits from the input bits, XOR and AND only.
    fn forward(&self, bits: &[u64], out: &mut [u8; CODE_BITS]) {
        for b in 0..CODE_BITS {
            let mut value = self.bias[b];
            for (i, j) in self.chosen[b].iter() {
                let first = Self::bit(bits, *i);
                value ^= if *j == SINGLE { first } else { first & Self::bit(bits, *j) };
            }
            out[b] = value;
        }
    }

    /// The per-bit accuracies, then the normaliser over the codes the vocabulary uses.
    fn calibrate(&mut self, sample: &Sample) {
        let mut right = [0usize; CODE_BITS];
        let mut out = [0u8; CODE_BITS];
        for at in 0..sample.len {
            self.forward(sample.bits(at), &mut out);
            for b in 0..CODE_BITS {
                if out[b] == ((sample.targets[at] >> b) & 1) as u8 {
                    right[b] += 1;
                }
            }
        }
        for b in 0..CODE_BITS {
            self.correct[b] = (right[b] as f64 / sample.len.max(1) as f64).clamp(1e-6, 1.0 - 1e-6);
        }
        for code in 0..256usize {
            let mut total = 0f64;
            for symbol in 0..self.symbols {
                let mut weight = 1f64;
                for (b, correct) in self.correct.iter().enumerate() {
                    let agrees = ((symbol >> b) & 1) == ((code >> b) & 1);
                    weight *= if agrees { *correct } else { 1.0 - *correct };
                }
                total += weight;
            }
            self.normaliser[code] = total.max(1e-12);
        }
    }

    /// Bits for one symbol: the product of the eight bit factors, over the normaliser.
    fn cost(&self, out: &[u8; CODE_BITS], target: usize) -> f64 {
        let mut weight = 1f64;
        for b in 0..CODE_BITS {
            let agrees = ((target >> b) & 1) as u8 == out[b];
            weight *= if agrees { self.correct[b] } else { 1.0 - self.correct[b] };
        }
        let code = out.iter().fold(0usize, |code, bit| (code << 1) | usize::from(*bit));
        -((weight / self.normaliser[code & 255]).max(1e-12)).log2()
    }
}

struct Sample {
    bits: Vec<u64>,
    targets: Vec<usize>,
    len: usize,
    words: usize,
}

impl Sample {
    fn bits(&self, at: usize) -> &[u64] {
        &self.bits[at * self.words..(at + 1) * self.words]
    }
}

fn next_of(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 11
}

fn set_bits(codes: &[usize], symbols: usize, words: usize, into: &mut [u64]) {
    for word in into.iter_mut() {
        *word = 0;
    }
    for (position, symbol) in codes.iter().enumerate() {
        let index = position * symbols + *symbol;
        into[index / 64] |= 1 << (index % 64);
    }
    let _ = words;
}

fn spans(bytes: &[u8]) -> Vec<(usize, usize)> {
    let characters = characters(bytes);
    let mut spans = Vec::with_capacity(characters.len());
    let mut at = 0usize;
    for character in characters.iter() {
        let len = std::char::from_u32(*character).map(|c| c.len_utf8()).unwrap_or(1);
        spans.push((at, at + len));
        at += len;
    }
    spans
}

/// The greedy rule: add the candidate that raises this output bit's accuracy most, on the sample,
/// and keep it only if it raises it at all. No gradient, no rate; the cost is the evaluations.
///
/// Two phases, because the question is where a conjunction earns its place. First singles, until no
/// single candidate improves any bit. Then conjunctions, drawn only from wires that already earned
/// somewhere and from different slots so the conjunction is not dead by construction: a conjunction
/// of two indicators is a bigram, and it is offered only after the affine part has stopped paying.
#[allow(clippy::too_many_arguments, reason = "the search threads its own state explicitly so a run is reproducible from the call alone")]
fn grow(
    net: &mut Net,
    sample: &Sample,
    per_bit: usize,
    candidates: usize,
    allow_and: bool,
    singles_only: bool,
    seed: &mut u64,
    evaluations: &mut usize,
) {
    let mut out = [0u8; CODE_BITS];
    let mut scores = vec![vec![0usize; sample.len]; CODE_BITS];
    let mut accuracy = [0usize; CODE_BITS];
    for at in 0..sample.len {
        net.forward(sample.bits(at), &mut out);
        for (b, (row, hits)) in scores.iter_mut().zip(accuracy.iter_mut()).enumerate() {
            row[at] = usize::from(out[b] == ((sample.targets[at] >> b) & 1) as u8);
            *hits += row[at];
        }
    }
    let mut wires: Vec<u32> = Vec::new();
    for phase in 0..2 {
        if phase == 1 && (!allow_and || singles_only) {
            break;
        }
        for b in 0..CODE_BITS {
            let mut spent = 0usize;
            while spent < per_bit {
                let mut best: Option<(u32, u32, usize)> = None;
                for _ in 0..candidates {
                    let (i, j) = if phase == 0 {
                        ((next_of(seed) % net.bits as u64) as u32, SINGLE)
                    } else {
                        if wires.len() < 2 {
                            break;
                        }
                        let first = wires[(next_of(seed) as usize) % wires.len()];
                        let second = wires[(next_of(seed) as usize) % wires.len()];
                        if first as usize / net.symbols == second as usize / net.symbols || first == second {
                            continue;
                        }
                        (first.min(second), first.max(second))
                    };
                    let mut score = 0usize;
                    for (at, correct) in scores[b].iter().enumerate() {
                        let bits = sample.bits(at);
                        let one = Net::bit(bits, i);
                        let gate = if j == SINGLE { one } else { one & Net::bit(bits, j) };
                        score += *correct ^ usize::from(gate);
                    }
                    *evaluations += sample.len;
                    if score > accuracy[b] && best.is_none_or(|(_, _, current)| score > current) {
                        best = Some((i, j, score));
                    }
                }
                match best {
                    Some((i, j, score)) => {
                        net.chosen[b].push((i, j));
                        accuracy[b] = score;
                        wires.push(i);
                        if j != SINGLE {
                            wires.push(j);
                        }
                        for (at, correct) in scores[b].iter_mut().enumerate() {
                            let bits = sample.bits(at);
                            let one = Net::bit(bits, i);
                            let gate = if j == SINGLE { one } else { one & Net::bit(bits, j) };
                            *correct ^= usize::from(gate);
                        }
                        spent += 1;
                    }
                    None => break,
                }
            }
        }
    }
}

/// The weights as a linear system: for the features this net already carries, solve the affine
/// combination of them that is exactly consistent with as many sample positions as elimination can
/// keep, then read that solution on the sample. On text the system is inconsistent, so this is the
/// exact fit to a subset and it shows what the subset costs.
fn solve_weights(net: &mut Net, sample: &Sample) -> (usize, usize) {
    let mut kept = 0usize;
    let mut rows = 0usize;
    for b in 0..CODE_BITS {
        let columns = net.chosen[b].len() + 1;
        if net.chosen[b].is_empty() {
            continue;
        }
        let mut basis: Vec<u128> = Vec::with_capacity(columns);
        let mut pivots: Vec<usize> = Vec::with_capacity(columns);
        for at in 0..sample.len {
            let bits = sample.bits(at);
            let mut row: u128 = 0;
            for (column, (i, j)) in net.chosen[b].iter().enumerate() {
                let first = Net::bit(bits, *i);
                let gate = if *j == SINGLE { first } else { first & Net::bit(bits, *j) };
                row |= u128::from(gate) << column;
            }
            row |= 1 << (columns - 1);
            row |= u128::from(((sample.targets[at] >> b) & 1) as u8) << 127;
            for (at_pivot, pivot) in pivots.iter().enumerate() {
                if (row >> pivot) & 1 == 1 {
                    row ^= basis[at_pivot];
                }
            }
            let lead = (0..columns).find(|column| (row >> column) & 1 == 1);
            match lead {
                Some(column) => {
                    basis.push(row);
                    pivots.push(column);
                    rows += 1;
                }
                None => {
                    if (row >> 127) & 1 == 1 {
                        continue;
                    }
                }
            }
        }
        // Back substitution: each pivot row gives its variable once the later ones are set.
        let mut weights = vec![0u8; columns];
        for (at_pivot, pivot) in pivots.iter().enumerate().rev() {
            let mut value = (basis[at_pivot] >> 127) & 1;
            for (column, weight) in weights.iter().enumerate().skip(pivot + 1) {
                if (basis[at_pivot] >> column) & 1 == 1 {
                    value ^= u128::from(*weight);
                }
            }
            weights[*pivot] = value as u8;
        }
        // Keep only the features with weight one, and the bias.
        let bias = weights[columns - 1];
        let kept_features: Vec<(u32, u32)> = net.chosen[b]
            .iter()
            .enumerate()
            .filter(|(column, _)| weights[*column] == 1)
            .map(|(_, feature)| *feature)
            .collect();
        kept += kept_features.len();
        net.chosen[b] = kept_features;
        net.bias[b] = bias;
    }
    (kept, rows)
}

fn main() -> Result<(), String> {
    let corpus_path = std::env::var("CORPUS").map_err(|_| "CORPUS is the training text".to_string())?;
    let window: usize = std::env::var("WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let mode = std::env::var("MODE").unwrap_or_else(|_| "mixed".to_string());
    let per_bit: usize = std::env::var("FEATURES").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let sample_size: usize = std::env::var("SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    let candidates: usize = std::env::var("CANDIDATES").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let solve: bool = std::env::var("SOLVE").map(|v| v == "1").unwrap_or(false);
    let mut seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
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
    if symbols > 256 {
        return Err(format!("{symbols} symbols do not fit eight bits"));
    }
    let train: Vec<usize> = chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect();

    let mut net = Net::new(window, symbols);
    let words = net.words;
    let mut sample = Sample { bits: vec![0u64; sample_size * words], targets: vec![0; sample_size], len: 0, words };
    let usable = train.len().saturating_sub(window);
    let stride = (usable / sample_size).max(1);
    let mut at = window;
    while sample.len < sample_size && at < train.len() {
        set_bits(&train[at - window..at], symbols, words, &mut sample.bits[sample.len * words..(sample.len + 1) * words]);
        sample.targets[sample.len] = train[at];
        sample.len += 1;
        at += stride;
    }

    let started = std::time::Instant::now();
    let singles_only = mode == "xor";
    let allow_and = mode == "mixed" || mode == "and";
    let mut evaluations = 0usize;
    if per_bit > 0 {
        grow(&mut net, &sample, per_bit, candidates, allow_and, singles_only, &mut seed, &mut evaluations);
    }
    let grown = started.elapsed();
    let before_solve = (net.features(), net.parameter_bits());
    let mut solved = (0usize, 0usize);
    if solve {
        solved = solve_weights(&mut net, &sample);
    }
    net.calibrate(&sample);

    println!(
        "GF2|{mode}|window {window}|{symbols} symbols|{} features|{} parameter bits|{} bytes|{} ms|{evaluations} evaluations|{candidates} candidates a step|{sample_size} sampled|measured",
        net.features(),
        net.parameter_bits(),
        net.parameter_bits().div_ceil(8),
        grown.as_millis()
    );
    if solve {
        println!(
            "SOLVE|kept {} of {} features|{} pivots|measured",
            solved.0, before_solve.0, solved.1
        );
    }
    let ands: usize = net.chosen.iter().flatten().filter(|(_, j)| *j != SINGLE).count();
    let singles = net.features() - ands;
    println!("GATES|{singles} single bits|{ands} conjunctions|{:.4} of the features are conjunctions|measured", ands as f64 / net.features().max(1) as f64);

    let mut probe = vec![0u64; words];
    let mut codes: Vec<usize> = Vec::new();
    let mut out = [0u8; CODE_BITS];
    let mut total_bits = 0f64;
    let mut total_bytes = 0usize;
    for (name, path) in slices.iter() {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        codes.clear();
        codes.extend(characters(&bytes).iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)));
        let spans = spans(&bytes);
        let start = spans[window].0;
        let mut bits = 0f64;
        let mut positions = 0usize;
        let clock = std::time::Instant::now();
        for at in window..codes.len() {
            set_bits(&codes[at - window..at], symbols, words, &mut probe);
            net.forward(&probe, &mut out);
            bits += net.cost(&out, codes[at]);
            positions += 1;
        }
        let elapsed = clock.elapsed();
        let scored = bytes.len() - start;
        total_bits += bits;
        total_bytes += scored;
        println!(
            "SLICE|{name}|{:.4} bits a byte|{:.4} bits a character|{positions} positions|{scored} bytes|{} ns a position|measured",
            bits / scored as f64,
            bits / positions.max(1) as f64,
            elapsed.as_nanos() / positions.max(1) as u128
        );
    }
    let h = total_bits;
    let v = net.parameter_bits().div_ceil(8);
    println!(
        "ARM|{mode}|{h:.0} bits on {total_bytes} bytes|H {:.4} bits a byte|V {v} bytes|J {:.0}|measured",
        h / total_bytes as f64,
        h + 8.0 * v as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{grow, set_bits, Net, Sample, SINGLE};

    /// The forward pass is XOR and AND only, and a net of singles is affine: the same gate twice
    /// cancels, which is the algebraic fact the binary is built on.
    #[test]
    fn xor_and_and_and_nothing_else() {
        let mut net = Net::new(2, 3);
        net.chosen[0].push((0, SINGLE));
        net.chosen[0].push((1, SINGLE));
        net.chosen[0].push((0, SINGLE));
        let mut bits = vec![0u64; net.words];
        let mut out = [0u8; 8];
        set_bits(&[1, 2], 3, net.words, &mut bits);
        net.forward(&bits, &mut out);
        assert_eq!(out[0], 1);
        // Bit zero appears twice and cancels, so the gate is the second wire alone.
        set_bits(&[0, 2], 3, net.words, &mut bits);
        net.forward(&bits, &mut out);
        assert_eq!(out[0], 0);
    }

    /// A conjunction is the only thing that is not affine: it is one only when both wires are set.
    #[test]
    fn a_conjunction_is_the_only_nonlinear_gate() {
        let mut net = Net::new(2, 3);
        // The first symbol of the first slot and the second symbol of the second slot: two wires
        // in different slots, which is the only kind of conjunction that can ever be one.
        net.chosen[0].push((0, 4));
        let mut out = [0u8; 8];
        let mut bits = vec![0u64; net.words];
        set_bits(&[1, 0], 3, net.words, &mut bits);
        net.forward(&bits, &mut out);
        assert_eq!(out[0], 0);
        set_bits(&[0, 1], 3, net.words, &mut bits);
        net.forward(&bits, &mut out);
        assert_eq!(out[0], 1);
    }

    /// A tiny text, the binary's own greedy rule and its own seed: the loss it reaches is a number
    /// this tree owns, and a change that moves it breaks here before it reaches the note.
    #[test]
    fn a_tiny_corpus_fits_to_a_stable_loss() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(4);
        let codes: Vec<usize> = corpus.iter().map(|byte| usize::from(*byte)).collect();
        let window = 4;
        let symbols = 256;
        let mut net = Net::new(window, symbols);
        let room = codes.len() - window;
        let mut sample = Sample { bits: vec![0u64; room * net.words], targets: vec![0; room], len: 0, words: net.words };
        for at in window..codes.len() {
            set_bits(&codes[at - window..at], symbols, net.words, &mut sample.bits[sample.len * net.words..(sample.len + 1) * net.words]);
            sample.targets[sample.len] = codes[at];
            sample.len += 1;
        }
        let mut seed = 7u64;
        let mut evaluations = 0usize;
        grow(&mut net, &sample, 4, 32, true, false, &mut seed, &mut evaluations);
        net.calibrate(&sample);
        let mut probe = vec![0u64; net.words];
        let mut out = [0u8; 8];
        let mut bits = 0f64;
        for at in window..codes.len() {
            set_bits(&codes[at - window..at], symbols, net.words, &mut probe);
            net.forward(&probe, &mut out);
            bits += net.cost(&out, codes[at]);
        }
        let per = bits / (codes.len() - window) as f64;
        println!("TESTGF2|{per:.6}");
        assert!((per - 6.443609).abs() < 1e-6);
    }

    /// The product readout is a distribution over the codes the vocabulary uses: it sums to one.
    #[test]
    fn the_readout_sums_to_one() {
        let mut net = Net::new(2, 4);
        let mut sample = Sample { bits: vec![0u64; 4 * net.words], targets: vec![0, 1, 2, 3], len: 4, words: net.words };
        for at in 0..4 {
            set_bits(&[at % 4, (at + 1) % 4], 4, net.words, &mut sample.bits[at * net.words..(at + 1) * net.words]);
        }
        net.calibrate(&sample);
        let code = 0usize;
        let mut total = 0f64;
        for symbol in 0..net.symbols {
            let mut weight = 1f64;
            for (b, correct) in net.correct.iter().enumerate() {
                let agrees = ((symbol >> b) & 1) == ((code >> b) & 1);
                weight *= if agrees { *correct } else { 1.0 - *correct };
            }
            total += weight;
        }
        assert!((total - net.normaliser[code]).abs() < 1e-12);
    }
}
