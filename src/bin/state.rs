//! **The state table measured against the history written out at the same length.**
//!
//! Two models, one price. Both are the counts path: the unigram with its floor under everything, one
//! rank of counts above it, backed off to the unigram where the context was never seen, and the two
//! mixed at weights fitted on the last tenth of the learning text. The only difference is what the
//! rank above is keyed by:
//!
//! * the **history**, `k` symbols written out: the packed key of the window ending at the position;
//! * the **state**, the pair in the ring folded from the same `k` symbols: `s <- w*s + point(x)`,
//!   both coordinates kept modulo `m`, so the state space is `m*m` whatever `k` is.
//!
//! `k = 1` is the bigram, and the state at `k = 1` is the previous symbol's own point, so the two rows
//! at `k = 1` are the same model up to the point's own collisions. Every row after that is the price
//! of compressing `k` symbols into `m*m` states against the price of writing them out.
//!
//! Nothing here is trained: the counts are the corpus's and the only learned numbers are the two
//! mixture weights.
//!
//! ```text
//! CORPUS=/downloads/enpt_train.txt EVAL=/downloads/enpt_eval.txt EVAL_CHARS=12800 SEQ=64 \
//!   cargo run --release --bin state
//! ```
//!
//! `K` and `M` are comma-separated lists and default to `1,2,3,4,5,6,7,8` and `16,64,256`. Every line
//! carries the positions it was measured on and the states or contexts the run actually visited, so a
//! row cannot be read as a claim about a space the text never entered.
//!
//! `SIZES` is the same price with the table cut: for the lengths in `SIZE_K` (1, 2 and 3 by default)
//! only the `SIZES` most frequent contexts are kept, the rest read the unigram, and each row prints the
//! cells the kept contexts actually carry. It is the answer to "how small can the table be and still
//! beat a model of this many weights", and it is measured, not argued:
//!
//! ```text
//! SIZES=128,256,512,1024,2048 cargo run --release --bin state
//! ```

use rutrix::knobs::number;
use std::collections::{HashMap, HashSet};
use std::env;

/// How far the mixture's weights move a step.
const RATE: f64 = 0.02;
/// The steps the weights are fitted for.
const STEPS: usize = 60;
/// The positions the weights are fitted on, sampled from the last tenth of the learning text.
const SAMPLE: usize = 40000;
/// The floor under the unigram rank, the tree's own.
const SMOOTH: f64 = 0.5;

/// The corpus, the eval slice, the alphabet of the learning text and the point of every symbol.
struct Ground {
    corpus: Vec<u32>,
    held: Vec<Option<u32>>,
    alphabet: usize,
    /// The point of a symbol: the low nine bits of its code, six in the value part and three in the
    /// coefficient.
    points: Vec<(i64, i64)>,
}

fn required(key: &str) -> String {
    env::var(key).unwrap_or_else(|_| {
        eprintln!("{key} is not set: the run names its learning text and its eval by path");
        std::process::exit(2);
    })
}

fn list(key: &str, default: &[usize]) -> Vec<usize> {
    match env::var(key) {
        Ok(text) => text
            .split(',')
            .filter_map(|piece| piece.trim().parse().ok())
            .collect(),
        Err(_) => default.to_vec(),
    }
}

fn load() -> Ground {
    let corpus_path = required("CORPUS");
    let eval_path = required("EVAL");
    let eval_chars = number("EVAL_CHARS", 12800).max(2);
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|error| {
        eprintln!("{corpus_path}: {error}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|error| {
        eprintln!("{eval_path}: {error}");
        std::process::exit(2);
    });
    let corpus_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let eval_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &corpus_text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(symbols.len() as u32);
            symbols.push(*character);
        }
    }
    let points: Vec<(i64, i64)> = symbols
        .iter()
        .map(|character| {
            let code = i64::from(*character as u32);
            (code & 0b111111, (code >> 6) & 0b111)
        })
        .collect();
    let codes: Vec<u32> = corpus_text.iter().map(|character| index[character]).collect();
    let held: Vec<Option<u32>> = eval_text
        .iter()
        .take(eval_chars)
        .map(|character| index.get(character).copied())
        .collect();
    Ground {
        corpus: codes,
        held,
        alphabet: symbols.len(),
        points,
    }
}

/// The packed key of the `k` symbols before every position in `k..len`, the tree's own packing.
fn packed(codes: &[u32], k: usize, base: u64) -> Vec<u64> {
    let mut out = Vec::with_capacity(codes.len().saturating_sub(k));
    for at in k..codes.len() {
        let mut key = 0u64;
        for code in &codes[at - k..at] {
            key = key.wrapping_mul(base).wrapping_add(u64::from(*code));
        }
        out.push(key);
    }
    out
}

/// The same over the eval slice, where a symbol the learning text never showed makes the context
/// something no key can name.
fn packed_held(held: &[Option<u32>], k: usize, base: u64) -> Vec<Option<u64>> {
    let mut out = Vec::with_capacity(held.len().saturating_sub(k));
    for at in k..held.len() {
        let mut key = 0u64;
        let mut whole = true;
        for slot in &held[at - k..at] {
            match slot {
                Some(code) => key = key.wrapping_mul(base).wrapping_add(u64::from(*code)),
                None => whole = false,
            }
        }
        out.push(if whole { Some(key) } else { None });
    }
    out
}

/// The state of the `k` symbols before every position in `k..len`: `s <- w*s + point(x)`, both
/// coordinates kept modulo `m`.
fn states(codes: &[u32], k: usize, m: i64, points: &[(i64, i64)]) -> Vec<u64> {
    let mut out = Vec::with_capacity(codes.len().saturating_sub(k));
    for at in k..codes.len() {
        let mut value = 0i64;
        let mut coefficient = 0i64;
        for code in &codes[at - k..at] {
            let (a, b) = points[*code as usize];
            let turned = (-coefficient, value - coefficient);
            value = (turned.0 + a).rem_euclid(m);
            coefficient = (turned.1 + b).rem_euclid(m);
        }
        out.push((value * m + coefficient) as u64);
    }
    out
}

fn states_held(held: &[Option<u32>], k: usize, m: i64, points: &[(i64, i64)]) -> Vec<Option<u64>> {
    let mut out = Vec::with_capacity(held.len().saturating_sub(k));
    for at in k..held.len() {
        let mut value = 0i64;
        let mut coefficient = 0i64;
        let mut whole = true;
        for slot in &held[at - k..at] {
            match slot {
                Some(code) => {
                    let (a, b) = points[*code as usize];
                    let turned = (-coefficient, value - coefficient);
                    value = (turned.0 + a).rem_euclid(m);
                    coefficient = (turned.1 + b).rem_euclid(m);
                }
                None => whole = false,
            }
        }
        out.push(if whole {
            Some((value * m + coefficient) as u64)
        } else {
            None
        });
    }
    out
}

/// The counts of every wanted context in the learning text, and of the cell each one leads to. The
/// prefix is the first nine tenths and is what the weights are fitted on; the whole text is what the
/// price reads.
struct Counts {
    prefix_contexts: HashMap<u64, u32>,
    prefix_cells: HashMap<(u64, u32), u32>,
    contexts: HashMap<u64, u32>,
    cells: HashMap<(u64, u32), u32>,
}

fn count(ids: &[u64], codes: &[u32], k: usize, wanted: &HashSet<u64>, cut: usize) -> Counts {
    let mut counts = Counts {
        prefix_contexts: HashMap::new(),
        prefix_cells: HashMap::new(),
        contexts: HashMap::new(),
        cells: HashMap::new(),
    };
    for at in k..codes.len() {
        let id = ids[at - k];
        if !wanted.contains(&id) {
            continue;
        }
        *counts.contexts.entry(id).or_insert(0) += 1;
        *counts.cells.entry((id, codes[at])).or_insert(0) += 1;
        if at < cut {
            *counts.prefix_contexts.entry(id).or_insert(0) += 1;
            *counts.prefix_cells.entry((id, codes[at])).or_insert(0) += 1;
        }
    }
    counts
}

/// The unigram's own price of a symbol, and the rank above it backed off to that price.
fn component(
    unigrams: &[u32],
    total: f64,
    alphabet: usize,
    context: u32,
    cell: u32,
    code: Option<u32>,
) -> (f64, f64) {
    let seen = code.map_or(0.0, |symbol| f64::from(unigrams[symbol as usize]));
    let p1 = (seen + SMOOTH) / (total + SMOOTH * alphabet as f64);
    let p2 = if context > 0 {
        (f64::from(cell) + p1) / (f64::from(context) + 1.0)
    } else {
        p1
    };
    (p1, p2)
}

/// Everything one row needs that is the same for every context: the texts, the positions priced, the
/// length of the context, and the unigram the rank above backs off to.
struct Measure<'a> {
    corpus: &'a [u32],
    held: &'a [Option<u32>],
    positions: &'a [usize],
    k: usize,
    alphabet: usize,
    unigrams: &'a [u32],
    prefix_unigrams: &'a [u32],
    total: f64,
    cut: usize,
}

/// What one row carries: the price, how many positions had their context seen, and the two numbers
/// that say how big the table the price was read from actually is.
struct Price {
    bits: f64,
    /// The standard deviation of the per-position bits: one number cannot say whether it came from one point or many.
    spread: f64,
    /// How many positions the mean was taken over, on the line, so a single measurement cannot pass for an average.
    points: usize,
    covered: usize,
    contexts: usize,
    cells: usize,
}

impl Measure<'_> {
    /// The positions the weights are fitted on: the last tenth of the learning text, strided down.
    fn sample(&self) -> Vec<usize> {
        let span = self.corpus.len().saturating_sub(self.cut).max(1);
        let stride = (span / SAMPLE).max(1);
        (self.cut.max(self.k)..self.corpus.len())
            .step_by(stride)
            .take(SAMPLE)
            .collect()
    }

    /// The price of the eval positions with the table holding the eval's own contexts and the fitting
    /// sample's: the whole history and the whole state space.
    fn price(&self, train_ids: &[u64], eval_ids: &[Option<u64>]) -> Price {
        let mut wanted: HashSet<u64> = HashSet::new();
        for at in self.positions {
            if let Some(id) = eval_ids[*at - self.k] {
                wanted.insert(id);
            }
        }
        for at in &self.sample() {
            wanted.insert(train_ids[*at - self.k]);
        }
        self.price_with(train_ids, eval_ids, &wanted)
    }

    /// The same price with only `wanted` contexts allowed in the table. A context outside it reads no
    /// counts, so its rank falls back to the unigram: the table cut to the contexts it keeps.
    fn price_with(&self, train_ids: &[u64], eval_ids: &[Option<u64>], wanted: &HashSet<u64>) -> Price {
        let sample = self.sample();
        let counts = count(train_ids, self.corpus, self.k, wanted, self.cut);
        let prefix_total = self.cut as f64;
        let mut fitting: Vec<(f64, f64)> = Vec::with_capacity(sample.len());
        for at in &sample {
            let id = train_ids[*at - self.k];
            let context = counts.prefix_contexts.get(&id).copied().unwrap_or(0);
            let cell = counts.prefix_cells.get(&(id, self.corpus[*at])).copied().unwrap_or(0);
            fitting.push(component(
                self.prefix_unigrams,
                prefix_total,
                self.alphabet,
                context,
                cell,
                Some(self.corpus[*at]),
            ));
        }
        let mut weights = [0.5f64, 0.5];
        for _ in 0..STEPS {
            let mut gradient = [0.0f64; 2];
            for (p1, p2) in &fitting {
                let mix = (weights[0] * *p1 + weights[1] * *p2).max(1e-12);
                gradient[0] -= p1 / mix;
                gradient[1] -= p2 / mix;
            }
            let n = fitting.len().max(1) as f64;
            for rank in 0..2 {
                weights[rank] = (weights[rank] - RATE * gradient[rank] / n).max(1e-9);
            }
            let sum = weights[0] + weights[1];
            weights[0] /= sum;
            weights[1] /= sum;
        }
        let mut bits = 0.0f64;
        let mut squares = 0.0f64;
        let mut covered = 0usize;
        for at in self.positions {
            let context = eval_ids[*at - self.k]
                .map(|id| counts.contexts.get(&id).copied().unwrap_or(0))
                .unwrap_or(0);
            let cell = match eval_ids[*at - self.k] {
                Some(id) => match self.held[*at] {
                    Some(code) => counts.cells.get(&(id, code)).copied().unwrap_or(0),
                    None => 0,
                },
                None => 0,
            };
            if context > 0 {
                covered += 1;
            }
            let (p1, p2) = component(
                self.unigrams,
                self.total,
                self.alphabet,
                context,
                cell,
                self.held[*at],
            );
            let mix = (weights[0] * p1 + weights[1] * p2).max(1e-12);
            let at_bits = -mix.log2();
            bits += at_bits;
            squares += at_bits * at_bits;
        }
        // **The spread as well as the mean.** One number cannot say whether it came from one point or from many, so the
        // price carries the standard deviation over the positions it read and the count of them.
        let n = self.positions.len().max(1) as f64;
        let mean = bits / n;
        Price {
            bits: mean,
            spread: (squares / n - mean * mean).max(0.0).sqrt(),
            points: self.positions.len(),
            covered,
            contexts: counts.contexts.len(),
            cells: counts.cells.len(),
        }
    }
}

/// How many of the ids the text actually entered.
fn visited(ids: &[u64], size: usize) -> usize {
    let mut seen = vec![false; size];
    let mut count = 0usize;
    for id in ids {
        let at = *id as usize;
        if at < size && !seen[at] {
            seen[at] = true;
            count += 1;
        }
    }
    count
}

fn visited_held(ids: &[Option<u64>], size: usize) -> usize {
    let mut seen = vec![false; size];
    let mut count = 0usize;
    for id in ids.iter().flatten() {
        let at = *id as usize;
        if at < size && !seen[at] {
            seen[at] = true;
            count += 1;
        }
    }
    count
}

fn main() {
    let ground = load();
    let seq = number("SEQ", 64).max(2);
    let ks = list("K", &[1, 2, 3, 4, 5, 6, 7, 8]);
    let ms = list("M", &[16, 64, 256]);
    // The size sweep: for these k, the table cut to its `SIZES` most frequent contexts. Empty runs none.
    let sizes = list("SIZES", &[]);
    let size_ks = list("SIZE_K", &[1, 2, 3]);
    if ground.held.len() <= seq {
        eprintln!(
            "the eval slice is {} symbols and the window is {seq}: there is no position to price",
            ground.held.len()
        );
        std::process::exit(2);
    }
    let positions: Vec<usize> = (seq..ground.held.len()).collect();
    let mut unigrams = vec![0u32; ground.alphabet];
    for code in &ground.corpus {
        unigrams[*code as usize] += 1;
    }
    let mut prefix_unigrams = vec![0u32; ground.alphabet];
    let cut = ground.corpus.len() * 9 / 10;
    for code in &ground.corpus[..cut] {
        prefix_unigrams[*code as usize] += 1;
    }
    let total = ground.corpus.len() as f64;
    let base = ground.alphabet as u64 + 1;
    println!(
        "GROUND|alphabet {}|log2 {:.4}|corpus {} symbols|eval slice {} symbols|positions {}|first {} last {}|smoothing {SMOOTH}",
        ground.alphabet,
        (ground.alphabet as f64).log2(),
        ground.corpus.len(),
        ground.held.len(),
        positions.len(),
        positions[0],
        positions[positions.len() - 1]
    );
    for k in ks {
        if k == 0 || k >= ground.corpus.len() {
            continue;
        }
        let measure = Measure {
            corpus: &ground.corpus,
            held: &ground.held,
            positions: &positions,
            k,
            alphabet: ground.alphabet,
            unigrams: &unigrams,
            prefix_unigrams: &prefix_unigrams,
            total,
            cut,
        };
        let train_keys = packed(&ground.corpus, k, base);
        let eval_keys = packed_held(&ground.held, k, base);
        let history = measure.price(&train_keys, &eval_keys);
        println!(
            "HISTORY|k {k}|price {:.4}|spread {:.4}|points {}|contexts seen at eval {} of {}|contexts {}|cells {}|positions {}|measured",
            history.bits,
            history.spread,
            history.points,
            history.covered,
            positions.len(),
            history.contexts,
            history.cells,
            positions.len()
        );
        for m in &ms {
            if *m == 0 {
                continue;
            }
            let size = m * m;
            let ids = states(&ground.corpus, k, *m as i64, &ground.points);
            let eval_ids = states_held(&ground.held, k, *m as i64, &ground.points);
            let state = measure.price(&ids, &eval_ids);
            println!(
                "STATE|m {m}|k {k}|price {:.4}|spread {:.4}|points {}|states visited {} of {size}|eval states {}|contexts seen at eval {} of {}|cells {}|measured",
                state.bits,
                state.spread,
                state.points,
                visited(&ids, size),
                visited_held(&eval_ids, size),
                state.covered,
                positions.len(),
                state.cells
            );
        }
        if !sizes.is_empty() && size_ks.contains(&k) {
            let mut all: HashMap<u64, u32> = HashMap::new();
            for id in &train_keys {
                *all.entry(*id).or_insert(0) += 1;
            }
            let mut ranked: Vec<(u64, u32)> = all.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            println!(
                "SIZES|k {k}|contexts in the learning text {}|the table cut to its most frequent contexts|measured",
                ranked.len()
            );
            for keep in &sizes {
                let keep = (*keep).min(ranked.len());
                let kept: HashSet<u64> = ranked[..keep].iter().map(|(id, _)| *id).collect();
                let cut_price = measure.price_with(&train_keys, &eval_keys, &kept);
                println!(
                    "SIZE|k {k}|contexts kept {keep}|contexts seen {}|cells {}|price {:.4}|positions {}|measured",
                    cut_price.contexts, cut_price.cells, cut_price.bits, positions.len()
                );
            }
        }
    }
}
