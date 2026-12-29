//! The model in one file, and three parts in it and nothing else: the **encoder**, a symbol to its point on the
//! ring; the **attention and the matrix**, the state of a context and the weights that say what follows it; and the
//! **softmax**, the row of weights read as a probability.
//!
//! The symbols are the distinct characters the corpus turns out to hold, discovered from the text and not written down: 117
//! of them on `slice24`. The point of a symbol is built out of the bits of its own code - the even bits are the value part,
//! the odd bits the coefficient - so nothing is written but the base two the bits are read in.
//!
//! Every position of a context gets an attention weight by its closeness to the point of the whole context, the weights are
//! divided so they come to one, and the state is the weighted sum of the positions' points. The row is `W·x`, where `x` is the
//! closeness of every symbol to that state and `W` is the alphabet by the alphabet, learned by the outer product `W += y·x` at
//! every position. The row is read as a probability by the model's own exponential, built by squaring.
//!
//!     ./target/release/rutrix
//!     printf 'وقال إن' | SAY=80 ./target/release/rutrix talk
//!
//! Every number printed here carries the slice it was measured on and the seed on the same line. The log beside this file holds
//! every experiment that was tried and lost, and the numbers of the paths that came before.



pub use rutrix::compute;

mod representation {
//! The encoder and the decoder: a symbol to its six numbers, and the six numbers back to the symbol.

/// **Law 4, the encoder.** The six numbers are three free and three forced: the point's first two carry the code's low
/// nine bits - six and three - and its third is minus their sum, while the dual's first two carry the twelve bits above
/// them and the number of one bits among them, and its third is minus their sum. Both triples sum to zero by
/// construction, and the six numbers carry exactly the code's twenty one bits. The decoder reads the three free ones
/// back into their places, so `symbol_of_point(symbol_point(c)) = c` for every scalar value `c`, and the encoder is a
/// bijection from the scalar values onto the points. The machine checks it by exhaustion over all 1,112,064 scalar
/// values in `law_four`.
/// What the law says about size: the alphabet is 117 symbols and `2^6 < 117 <= 2^7`, so seven bits hold it, while the
/// encoder carries twenty one - it carries the code point itself, not the alphabet's index. That is a property of the
/// encoder alone: the price reads the symbol's index, not its point (entry 70), so the twenty one bits never enter the
/// price.
///
/// The point of a symbol: six numbers in two triples, each of which sums to zero, and every one of them cut out of the
/// code's own bits with no arithmetic but the negation that makes a triple sum to zero. The point takes the low nine bits
/// of the code, six in its value part and three in its coefficient; the dual takes the twelve bits above them in its value
/// part, and the number of one bits among those twelve as its coefficient. The decoder needs the point alone, because the
/// dual never held a bit the point did not.
pub fn symbol_point(code: u32) -> (i64, i64, i64, i64, i64, i64) {
    let low = i64::from(code & 0b111111);
    let middle = i64::from((code >> 6) & 0b111);
    let high = i64::from((code >> 9) & 0xFFF);
    let ones = i64::from(((code >> 9) & 0xFFF).count_ones());
    (low, middle, -low - middle, high, ones, -high - ones)
}

/// The symbol a point came from: the point's two free numbers are put back together into the low nine bits of the code and
/// the dual's value part into the twelve above them, so the twenty one bits come back with nothing lost. The run reads points
/// and never writes them back, so the decoder is built for the test that checks the encoder and for nothing else.
#[cfg(test)]
pub fn symbol_of_point(
    value: i64,
    coefficient: i64,
    dual_value: i64,
    _dual_coefficient: i64,
) -> Option<char> {
    let code = (value as u32 & 0b111111)
        | ((coefficient as u32 & 0b111) << 6)
        | ((dual_value as u32 & 0xFFF) << 9);
    char::from_u32(code)
}
}

mod model {

use std::collections::HashMap;

/// The context the run reads: four symbols, the depth the counts path settled on and the shared path kept.
const DEFAULT_DEPTH: usize = 4;
/// How much `talk` says unless it is told otherwise.
const DEFAULT_SAY: usize = 200;
/// How much of a file or a command's result the agent keeps.
const KEPT_CHARACTERS: usize = 2000;
/// The divisor that keeps a timing from dividing by zero.
const TINY: f64 = 1e-9;

/// **A path the run needs, and no default.** A default under `/tmp` is a file that is gone the next
/// day, so a run that names nothing is told which variable is missing and leaves instead of reading a
/// corpus the tree does not carry.
pub fn required(key: &str) -> String {
    match std::env::var(key) {
        Ok(value) if !value.is_empty() => value,
        _ => {
            eprintln!(
                "{key} is not set: this binary carries no default path, because a file under /tmp is not a corpus the tree can reproduce. Set {key}=/path/to/text and run again."
            );
            std::process::exit(2);
        }
    }
}

pub fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bits = (bytes.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The corpus and the eval, read from `CORPUS` and `EVAL`, with the seed the measurements are labelled
/// with. One definition, so every command reads the same two texts the same way.
fn texts() -> (String, Vec<u8>, String, Vec<u8>, u64) {
    let corpus_path = crate::model::required("CORPUS");
    let eval_path = crate::model::required("EVAL");
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    (corpus_path, corpus, eval_path, eval, seed)
}

/// Law 13: **attention by multiplication in the ring and nothing else.** Every position is a point of the ring - the two
/// free numbers of its symbol's six - and the score between two positions is their product in the ring,
/// `(a + b·w)(a' + b'·w) = (a·a' - b·b') + (a·b' + b·a' - b·b')·w`, aggregated by summing the products over the context's
/// positions. The weight a depth carries is the metric of that sum, `a² - a·b + b²` - the point times its conjugate, the
/// conjugate being the swap of `w` for `w²` - which is never negative. No exponential, no learned table, no gradient; the
/// only division is in the price.
/// **The price backs off to shorter contexts, and the weights of the ranks are learned.** A context the corpus never showed
/// gives no information on its own, so the price of a symbol is the mixture `p(s) = sum_r lambda_r p_r(s)` over ranks
/// `1..order`, each `p_r` itself a whole distribution (an unseen context inside it falls back to the rank below, not to
/// zero). The mixture of distributions is a distribution, so `lambda` sums to one. The only variables are the `order`
/// numbers of `lambda`; every count is the corpus's own and is not a weight.
pub fn backoff_price(
    train: &[u32],
    held: &[Option<u32>],
    alphabet: usize,
    order: usize,
    sample: usize,
    smoothing: f64,
) -> (Vec<f64>, f64, f64, usize, usize, f64) {
    use std::collections::HashMap;
    let base = (alphabet + 1) as u64;
    let key = |window: &[u32]| -> u64 {
        let mut packed = 0u64;
        for code in window {
            packed = packed * base + *code as u64;
        }
        packed
    };
    // **The tables, from whatever slice of text is handed in.** They are counted twice: once from the first nine tenths of
    // the learning text to fit the weights, and once over all of it for the price. Counting them once and fitting the
    // weights by the likelihood of the same text always walked the mixture toward its highest rank, because a context that
    // occurs once carries its own symbol with probability one.
    let count = |text: &[u32]| -> (Vec<u32>, Vec<HashMap<u64, u32>>) {
        let mut unigrams = vec![0u32; alphabet];
        for code in text {
            unigrams[*code as usize] += 1;
        }
        let mut ranks: Vec<HashMap<u64, u32>> = vec![HashMap::new(); order + 1];
        for at in 0..text.len() {
            *ranks[1].entry(key(&text[at..at + 1])).or_insert(0) += 1;
        }
        for rank in 2..=order {
            let table = &mut ranks[rank];
            for at in rank - 1..text.len() {
                *table.entry(key(&text[at + 1 - rank..at + 1])).or_insert(0) += 1;
            }
        }
        (unigrams, ranks)
    };
    // **The rank below the first.** Rank 2's context is one symbol, so `ranks[1]` is the count of every symbol standing as a
    // context. It was never filled here: rank 2 read a context count of zero at every position, fell back to the unigram at
    // every position, and the mixture was priced without its bigram. The block's teacher was given the line and this path
    // was not, so the counts path and the teacher it is compared with were two different mixtures.
    // **The component probabilities of one position**, the first rank that knows the context and every shorter one after it.
    // The context is packed as the loop walks back instead of being collected into a vector, and the answer is written into
    // the caller's buffer: a price is read once per position over the whole eval, and a vector per rank per position is
    // the whole cost of the pass. `None` anywhere in a context is a symbol the learning text never showed, and a rank whose
    // context holds one falls to the rank below.
    let components_into = |unigrams: &[u32],
                           total: f64,
                           ranks: &[HashMap<u64, u32>],
                           buffer: &[Option<u32>],
                           at: usize,
                           out: &mut [f64]| {
        let mut carried = 0.0f64;
        let mut packed = 0u64;
        let mut power = 1u64;
        let mut whole = true;
        for rank in 1..=order {
            if at + 1 < rank {
                out[rank - 1] = carried;
                continue;
            }
            // The window is `buffer[at + 1 - rank..=at]`, so the new symbol is the low term of the key and the symbols
            // already packed are shifted up by one place: `packed += code * base^(rank - 1)`.
            match buffer[at + 1 - rank] {
                Some(code) => packed += code as u64 * power,
                None => whole = false,
            }
            power = power.wrapping_mul(base);
            if !whole && rank > 1 {
                out[rank - 1] = carried;
                continue;
            }
            let price = if rank == 1 {
                // **The floor is regular over the alphabet.** Every symbol, seen or not, keeps `smoothing` of the count before
                // the division, so no symbol costs infinity and a symbol the corpus never showed costs the floor's own price
                // instead of the clamp. `additive smoothing` with a small alpha, written once and used by every rank below.
                let seen = match buffer[at] {
                    Some(code) => unigrams[code as usize] as f64,
                    None => 0.0,
                };
                (seen + smoothing) / (total + smoothing * alphabet as f64)
            } else {
                // The rank's own context is the window without its last symbol - the `rank - 1` symbols ending at `at - 1` -
                // so its key is the packed one with the symbol at `at` taken off the bottom and the rest shifted down.
                let context = match buffer[at] {
                    Some(last) if whole => ranks[rank - 1]
                        .get(&((packed - last as u64) / base))
                        .copied()
                        .unwrap_or(0),
                    _ => 0,
                };
                let seen = if whole {
                    ranks[rank].get(&packed).copied().unwrap_or(0)
                } else {
                    0
                };
                // **The rank below is the smoothing, not a fallback.** Handing the lower rank's probability over whole
                // for a symbol this context never showed leaves the rank's probabilities summing to more than one, and this
                // path did not even divide the mixture at the end: the price could come out below the text's own entropy,
                // which is a number no model can beat. `(count + p_lower) / (context + 1)` is a distribution whenever the
                // rank below is one, and a context with no count falls back to the lower rank exactly as before.
                if context > 0 {
                    (seen as f64 + carried) / (context as f64 + 1.0)
                } else {
                    carried
                }
            };
            out[rank - 1] = price;
            carried = price;
        }
    };
    let mut buffer_of_ranks = vec![0.0f64; order];
    let cut = if train.len() > order * 8 {
        train.len() * 9 / 10
    } else {
        train.len()
    };
    let (prefix_unigrams, prefix_ranks) = count(&train[..cut]);
    let prefix_total = cut as f64;
    let as_optional: Vec<Option<u32>> = train.iter().map(|code| Some(*code)).collect();
    let mut fitting: Vec<(Vec<f64>, f64)> = Vec::new();
    let span = train.len().saturating_sub(cut).max(1);
    let stride = (span / sample.max(1)).max(1);
    let mut at = cut.max(order);
    while at < train.len() && fitting.len() < sample {
        let mut probs = vec![0.0f64; order];
        components_into(&prefix_unigrams, prefix_total, &prefix_ranks, &as_optional, at, &mut probs);
        fitting.push((probs, train[at] as f64));
        at += stride;
    }
    let mut weights = vec![1.0f64 / order as f64; order];
    let mut steps = 0usize;
    for _ in 0..60 {
        let mut gradient = vec![0.0f64; order];
        for (probs, target) in &fitting {
            let mut mix = 0.0f64;
            for rank in 0..order {
                mix += weights[rank] * probs[rank];
            }
            if mix <= 0.0 {
                mix = 1e-12;
            }
            let _ = target;
            for rank in 0..order {
                gradient[rank] -= probs[rank] / mix;
            }
        }
        for rank in 0..order {
            weights[rank] -= 0.02 * gradient[rank] / fitting.len().max(1) as f64;
            if weights[rank] < 1e-9 {
                weights[rank] = 1e-9;
            }
        }
        let sum: f64 = weights.iter().sum();
        for weight in weights.iter_mut() {
            *weight /= sum;
        }
        steps += 1;
    }
    // The tables the price reads cover the whole learning text; the weights above were fitted on text these did not see.
    let (unigrams, ranks) = count(train);
    let total: f64 = train.len() as f64;
    let price_of = |buffer: &[Option<u32>], at: usize, probs: &mut [f64]| -> f64 {
        components_into(&unigrams, total, &ranks, buffer, at, probs);
        let mut mix = 0.0f64;
        for rank in 0..order {
            mix += weights[rank] * probs[rank];
        }
        if mix <= 0.0 {
            1e-12
        } else {
            mix
        }
    };
    let mut train_bits = 0.0f64;
    let mut counted = 0usize;
    for (probs, target) in &fitting {
        let mut mix = 0.0f64;
        for rank in 0..order {
            mix += weights[rank] * probs[rank];
        }
        let _ = target;
        train_bits += -mix.max(1e-12).log2();
        counted += 1;
    }
    // **The ground at the window this arm reads.** `CLEAN=1` prices only the positions whose `order`-symbol context is
    // absent from the learning text: a context the counts have already read is a position the counts cannot be wrong
    // about for a reason that is the counts' own, and the block's ground is already cleaned the same way.
    // **The window the clean set is counted at is its own.** `CLEAN` used the order being priced, so a unigram was priced
    // on the positions whose one-symbol context was new and a seven-rank mixture on the positions whose seven-symbol
    // context was new: two different sets, and a unigram compared with the transformer on them is a comparison of two
    // grounds. `CLEAN_ORDER` is the window of the set, seven unless it is said otherwise, and the order being priced is
    // free to be anything.
    let clean_order: usize = std::env::var("CLEAN_ORDER")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(order);
    let clean: Option<std::collections::HashSet<u64>> = if std::env::var("CLEAN").is_ok() {
        let mut seen = std::collections::HashSet::new();
        if train.len() >= clean_order {
            for start in 0..=train.len() - clean_order {
                seen.insert(key(&train[start..start + clean_order]));
            }
        }
        Some(seen)
    } else {
        None
    };
    let clean_at = |at: usize| -> bool {
        match &clean {
            None => true,
            // **The context, and not the answer.** The slice ended at `at` and so carried the symbol being priced into
            // the test of whether its context was seen: a context seen two hundred times in the training text counted as
            // unseen the moment the symbol after it changed, and `CLEAN=1` priced the very positions it exists to skip.
            // **A position without a whole window is not priced.** The loop starts at the order being priced, which can be
            // smaller than the window the clean set is counted at: `at - clean_order` underflowed and the run panicked on
            // the first position. A position with no clean window behind it is not a position the filter can pass.
            Some(_) if at < clean_order => false,
            Some(seen) => match held[at - clean_order..at]
                .iter()
                .copied()
                .collect::<Option<Vec<u32>>>()
            {
                Some(window) => !seen.contains(&key(&window)),
                None => false,
            },
        }
    };
    let mut eval_bits = 0.0f64;
    let mut eval_counted = 0usize;
    for at in order..held.len() {
        if !clean_at(at) {
            continue;
        }
        let price = price_of(held, at, &mut buffer_of_ranks);
        eval_bits += -price.max(1e-12).log2();
        eval_counted += 1;
    }
    // **INIT: the price before any learning.** The same positions priced with the weights flat at `1/order`, so a run's
    // movement can be read against where it started instead of against nothing.
    let flat = vec![1.0f64 / order as f64; order];
    let mut initial_bits = 0.0f64;
    let mut initial_counted = 0usize;
    for at in order..held.len() {
        if !clean_at(at) {
            continue;
        }
        components_into(&unigrams, total, &ranks, held, at, &mut buffer_of_ranks);
        let mut mix = 0.0f64;
        for rank in 0..order {
            mix += flat[rank] * buffer_of_ranks[rank];
        }
        initial_bits += -mix.max(1e-12).log2();
        initial_counted += 1;
    }
    // **The table, as it would be written.** The price alone is not a judgement: `J = H N + 8 V` needs the bytes the
    // table costs, and the cells and the contexts that appeared once say whether a rank's gain is a generalisation or a
    // memorised context. The bytes are the serialised size of the `MIX1` section this table would be saved as: four bytes
    // a unigram, eight a mixture weight, and twelve a cell (an eight-byte key and a four-byte count) behind an eight-byte
    // length for the rank.
    let per_rank: Vec<String> = (1..=order)
        .map(|rank| {
            let cells = ranks[rank].len();
            let once = ranks[rank].values().filter(|count| **count == 1).count();
            let contexts = if rank == 1 {
                alphabet
            } else {
                ranks[rank - 1].len()
            };
            let share = if cells == 0 {
                0.0
            } else {
                100.0 * once as f64 / cells as f64
            };
            format!(
                "rank {rank} {cells} cells {contexts} contexts {once} once {share:.1}% of its cells"
            )
        })
        .collect();
    let cells: usize = (1..=order).map(|rank| ranks[rank].len()).sum();
    let once: usize = (1..=order)
        .map(|rank| ranks[rank].values().filter(|count| **count == 1).count())
        .sum();
    let table_bytes: usize = 4 * alphabet
        + 8 * order
        + (1..=order)
            .map(|rank| 8 + 12 * ranks[rank].len())
            .sum::<usize>();
    let per = eval_bits / eval_counted.max(1) as f64;
    let positions_of_corpus = train.len();
    let j = per * positions_of_corpus as f64 + 8.0 * table_bytes as f64;
    println!(
        "TABLE|order {order}|cells {cells}|cells seen once {once}|table bytes {table_bytes}|bits a symbol {per:.4}|J {j:.0} on {positions_of_corpus} positions of the corpus|{}|measured",
        per_rank.join("|")
    );
    (
        weights,
        train_bits / counted.max(1) as f64,
        per,
        eval_counted,
        steps,
        initial_bits / initial_counted.max(1) as f64,
    )
}

fn point_of(code: u32) -> (i64, i64) {
    let (value, coefficient, _, _, _, _) = crate::representation::symbol_point(code);
    (value, coefficient)
}

/// **Law 2, the state.** The state at a position is the `d` symbols before it, and the model reads the state only
/// through the row it addresses: the multiset of `(symbol, count)` pairs whose context is that state, the row's total
/// `T`, and its `D` distinct symbols. Three things follow and each is checked by the machine in `depth`.
/// (a) **The rows partition the corpus**: every position after the first `d` belongs to exactly one row and to exactly
/// one cell of it, so the row totals sum to the number of positions, and each row's cells sum to its own total with the
/// number of non-zero cells equal to `D`. Proof: the map position -> (its `d` symbols, the symbol after them) is a
/// function, and grouping the positions by the first coordinate gives the rows and by both the cells.
/// (b) **The partitions refine with depth**: an occurrence of a context of `d` symbols is an occurrence of its suffix of
/// `d - 1` symbols, so a row of depth `d` can only be smaller than the row of its suffix, `T_(d) <= T_(d-1)`. Proof:
/// inject the occurrences of the longer context into those of the shorter one by forgetting the first symbol.
/// (c) **The price of a row is a probability**, which is Law 3 below.
/// What the law does not say is which `d` is the model. That is **Law 5, the depth**, and it is an inequality and not a
/// choice: a model at depth `d` costs the bits it spends on the data plus the bits it takes to write itself down,
/// `J(d) = H(d)·N + 8·V(d)` with `H` the bits a byte, `N` the bytes the model is meant to compress and `V` the table's
/// bytes, and the useful depth is the argmin of `J`. By Law 2 the table can only grow with `d` - the rows refine, so
/// `rows_(d+1) >= rows_d` and `cells_(d+1) >= cells_d`, and every new row and cell is written down in bits - while the
/// bits a byte can only fall, so a deeper table pays only while the bits it saves on the data outweigh the bits it costs
/// in the table. The law gives a depth for every scale of `N`, and the machine prints both: the eval's 100,000 bytes and
/// the corpus's 23,900,000. What it does not do is make the depth free: whichever `N` is the model's job, the argmin is
/// a number the measurement has to reach and not one written into the run.
/// **Law 6, the table.** Whatever the table's shape, it has to hold two things and no more: which row each cell belongs
/// to, and how many times each cell was seen. A row is a context of `d` symbols of a `symbols`-letter alphabet, so naming
/// it costs `d·log2(symbols)` bits; a cell of a row of total `T` needs `log2(symbols)` bits for the symbol and
/// `log2(count)` for the count. So the table's information is at least
/// `rows·d·log2(symbols) + sum over cells (log2(symbols) + log2(count))` bits, and the bytes the run prints are what the
/// shape actually spends. The inequality is the whole law: a table can be larger than its information and never smaller.
/// **Law 7, the bits.** The price is a probability (Law 3), so `-log2 P(x|s)` is a code length, and for any distribution
/// `P` the expected code length is at least the empirical entropy of the data: `sum c·log2(T/c) <= the bits the model
/// spends`, with equality exactly when the model's estimate is the empirical one. So the empirical conditional entropy at
/// the depth is a floor under the bits a character, and the gap between them is what the discount and the escape cost.
/// Law 17: **the score is a multiplication, the exponential is repeated squaring, and the row is normalised by its own
/// conjugate.** A position's aggregate is the sum of the ring products of the positions before it with the one just seen.
/// The score of a symbol is its row's count times the aggregate's product with the symbol's own point: a multiplication.
/// The exponential is `(1 + y/2^shift)^(2^shift)` at a fixed scale of 2^40, built by squaring `shift` times and shifting
/// back each time - multiplication and shifts only, no table and no library - applied to each of the point's two numbers.
/// The sum of the exponentials is a point of the ring, and multiplying it by its conjugate gives the single integer
/// `a² - a·b + b²`: the row's one denominator, and every probability is a multiplication by the conjugate.
/// A dual number over the ring: a value and a part whose square is zero, so a product carries the derivative with it.
#[derive(Clone, Copy, Default)]
struct Dual {
    value: (f64, f64),
    part: (f64, f64),
}

/// The ring's product of two points.
fn ring_product(one: (f64, f64), other: (f64, f64)) -> (f64, f64) {
    (
        one.0 * other.0 - one.1 * other.1,
        one.0 * other.1 + one.1 * other.0 - one.1 * other.1,
    )
}

/// **The turn a position carries.** The position `k` before the one being read is turned by `(-ω)^k`, so the order of the
/// context is in the number and not only in the set: `-ω` is a unit of ℤ[ω] - its magnitude is one, so the turn is a rotation
/// and never a change of size - and its order is six, which tells the first six positions apart. A turn by `ω` alone has order
/// three and gives the first and the fourth position the same unit, which is exactly the pair a context of four cannot tell
/// apart.
fn turned(point: (f64, f64), position: usize) -> (f64, f64) {
    let unit = match position % 6 {
        0 => (1.0, 0.0),
        1 => (0.0, -1.0),
        2 => (-1.0, -1.0),
        3 => (-1.0, 0.0),
        4 => (0.0, 1.0),
        _ => (1.0, 1.0),
    };
    ring_product(point, unit)
}

impl Dual {
    /// The product of two dual numbers: the values multiply, and the parts add through the rule `ε² = 0`.
    fn times(self, other: Dual) -> Dual {
        let value = ring_product(self.value, other.value);
        let first = ring_product(self.part, other.value);
        let second = ring_product(self.value, other.part);
        Dual {
            value,
            part: (first.0 + second.0, first.1 + second.1),
        }
    }
}

/// **The claims.** Every named constant in this file is a claim that its value is the right one, and the counter reports how
/// many there are. This list is the count, and it names itself, because a counter that forgets a claim is a claim too.
const CLAIMS: [&str; 6] = [
    "DEFAULT_DEPTH",
    "DEFAULT_SAY",
    "KEPT_CHARACTERS",
    "TINY",
    "RATE",
    "CLAIMS",
];

/// **The knobs.** The environment keys the binary reads, every one of them but `RATE`, which is a claim with an override and
/// is counted among the claims: inputs and not claims about the model, so they are reported beside the claims and not inside
/// them. The count is the eighteen `var` reads less `RATE`, and a key added without a line here makes the count a false
/// claim.
const KNOBS: [&str; 17] = [
    "CORPUS", "EVAL", "SEED", "TRAIN", "MATRIX", "PLAIN", "SAVE", "LOAD", "QUANT", "DEPTH", "HOLD", "SAMPLE",
    "PROBE", "SAY", "BACKOFF", "BYTES", "SMOOTH",
];

/// **The step.** The weight moves against the derivative of the loss, by subtraction, at this rate. `RATE` in the environment
/// overrides it for a sweep, and the rate the run used is printed with the numbers. The rate is entry 112's own: the numbers the
/// log records were measured at a thousandth, and the run starts there so the default reproduces them.
const RATE: f64 = 0.001;

/// **The state of a learned tensor, written out and read back.** The weights as they stand, the number of positions already
/// learned, and the rate they were learned at, so a run can stop and the next can carry on from the same place. A state that
/// cannot be written, or cannot be read, or is not this model's, is **refused with the file and the reason and the run leaves by
/// exit code two** - never a panic, because a saved file is an input and an input can be wrong.
pub fn save_state(path: &str, tensor: &[f64], trained: usize, rate: f64) -> Result<u64, String> {
    save_state_extra(path, tensor, trained, rate, &[])
}

/// The same state with a section of the caller's own bytes after the weights, so a run can carry the thing it learned
/// against as well as the thing it learned: a mixture fitted on a prefix is not a function of the weights, and a state
/// that leaves it out resumes against a different teacher.
pub fn save_state_extra(
    path: &str,
    tensor: &[f64],
    trained: usize,
    rate: f64,
    extra: &[u8],
) -> Result<u64, String> {
    let mut bytes = format!(
        "RUTRIX2 {trained} {rate} {} {}\n",
        tensor.len(),
        extra.len()
    )
    .into_bytes();
    for weight in tensor {
        bytes.extend_from_slice(&weight.to_le_bytes());
    }
    bytes.extend_from_slice(extra);
    std::fs::write(path, bytes).map_err(|error| format!("{path}: {error}"))?;
    std::fs::metadata(path)
        .map(|data| data.len())
        .map_err(|error| format!("{path}: {error}"))
}

/// The state read back: the weights, the positions learned, and the rate, or the reason it is refused.
pub fn load_state(path: &str) -> Result<(Vec<f64>, usize, f64), String> {
    let (tensor, trained, rate, _) = load_state_extra(path)?;
    Ok((tensor, trained, rate))
}

/// The state read back with the caller's own section, which is empty in a `RUTRIX1` file.
pub fn load_state_extra(path: &str) -> Result<(Vec<f64>, usize, f64, Vec<u8>), String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    let end = bytes
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or_else(|| format!("{path}: the file has no header line"))?;
    let header = String::from_utf8_lossy(&bytes[..end]).to_string();
    let parts: Vec<&str> = header.split(' ').collect();
    let two = parts.len() == 5 && parts[0] == "RUTRIX2";
    if !two && (parts.len() != 4 || parts[0] != "RUTRIX1") {
        return Err(format!(
            "{path}: {header:?} is not a RUTRIX1 header of four fields or a RUTRIX2 header of five"
        ));
    }
    let trained: usize = parts[1]
        .parse()
        .map_err(|error| format!("{path}: the positions {parts:?}: {error}"))?;
    let rate: f64 = parts[2]
        .parse()
        .map_err(|error| format!("{path}: the rate {parts:?}: {error}"))?;
    let length: usize = parts[3]
        .parse()
        .map_err(|error| format!("{path}: the length {parts:?}: {error}"))?;
    let extra_length: usize = if two {
        parts[4]
            .parse()
            .map_err(|error| format!("{path}: the extra length {parts:?}: {error}"))?
    } else {
        0
    };
    let body = &bytes[end + 1..];
    if body.len() != length * 8 + extra_length {
        return Err(format!(
            "{path}: {length} weights and {extra_length} extra bytes want {} bytes and the file has {} after the header",
            length * 8 + extra_length,
            body.len()
        ));
    }
    let mut tensor = Vec::with_capacity(length);
    for at in 0..length {
        let mut word = [0u8; 8];
        word.copy_from_slice(&body[at * 8..at * 8 + 8]);
        tensor.push(f64::from_le_bytes(word));
    }
    let extra = body[length * 8..].to_vec();
    Ok((tensor, trained, rate, extra))
}

/// The fingerprint of the weights as they stand: the same bytes the state is written from, hashed, so a run that carries a state
/// in can print the fingerprint it read and the run that wrote it has a fingerprint to compare against.
fn weights_sha(tensor: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(tensor.len() * 8);
    for weight in tensor {
        bytes.extend_from_slice(&weight.to_le_bytes());
    }
    sha256(&bytes)
}

/// A number kept in `bits` bits: the sign, the exponent, and the highest bits of the mantissa, the rest rounded away.
pub fn round_to(number: f64, bits: u32) -> f64 {
    // **Zero bits is no quantisation, not a shift of sixty-four.** `QUANT=0` reached `1u64 << 64` and stopped the run with
    // an overflow; the key reads as "keep every bit", which is the number unchanged.
    if bits == 0 || bits >= 64 || number == 0.0 {
        return number;
    }
    let whole = number.to_bits();
    let sign = whole & (1u64 << 63);
    let magnitude = whole & !(1u64 << 63);
    let keep = 64 - bits;
    let mask = (1u64 << keep) - 1;
    f64::from_bits(sign | ((magnitude + (mask >> 1) + 1) & !mask))
}

/// The rate this run steps at: the constant, unless the environment names another.
fn rate() -> f64 {
    std::env::var("RATE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(RATE)
}

/// The weights of the second path, and the alphabet they are written in.
struct Weights {
    index: HashMap<char, u32>,
    symbols: Vec<char>,
    points: Vec<(f64, f64)>,
    matrix: Vec<f64>,
}

/// The closeness of a point to the state, by `a² - a·b + b²` on the difference.
fn closeness_of(point: (f64, f64), state: (f64, f64)) -> f64 {
    let value = point.0 - state.0;
    let coefficient = point.1 - state.1;
    -(value * value - value * coefficient + coefficient * coefficient)
}

/// **The state of a context: the attention over its positions, and the weighted sum of their points.** Every position gets a
/// weight by its closeness to the point of the whole context, the weights are divided so they come to one, and the state is the
/// weighted sum of the points. A context that is not whole has no state.
fn attention_state(points: &[(f64, f64)], held: &[Option<u32>], end: usize, depth: usize) -> (f64, f64) {
    let mut centre = (0.0f64, 0.0f64);
    let mut known = 0usize;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let point = turned(points[code as usize], back - 1);
            centre = (centre.0 + point.0, centre.1 + point.1);
            known += 1;
        }
    }
    if known == 0 {
        // Nothing of the context is in the alphabet - a word the corpus never held, or the line's own newline. The state falls
        // back to the alphabet's own share, the mean of its points, so the speaker still has something to say.
        let mut mean = (0.0f64, 0.0f64);
        for point in points {
            mean = (mean.0 + point.0, mean.1 + point.1);
        }
        let count = points.len().max(1) as f64;
        return (mean.0 / count, mean.1 / count);
    }
    let mut weights = vec![0.0f64; depth];
    let mut low = f64::INFINITY;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let span = -closeness_of(turned(points[code as usize], back - 1), centre);
            weights[back - 1] = span;
            low = low.min(span);
        }
    }
    let mut total = 0.0f64;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if held[end - back].is_some() {
            weights[back - 1] = weights[back - 1] - low + 1.0;
            total += weights[back - 1];
        }
    }
    let mut state = (0.0f64, 0.0f64);
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let point = turned(points[code as usize], back - 1);
            let weight = weights[back - 1] / total;
            state = (state.0 + weight * point.0, state.1 + weight * point.1);
        }
    }
    state
}

/// The alphabet of a text, its symbols' points, and the matrix learned on it by the outer product.
fn weights_of(corpus: &[u8], depth: usize) -> Weights {
    let text: Vec<char> = String::from_utf8_lossy(corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            let next = symbols.len() as u32;
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let alphabet = symbols.len();
    let points: Vec<(f64, f64)> = (0..alphabet as u32)
        .map(|code| {
            let (value, coefficient) = point_of(code);
            (value as f64, coefficient as f64)
        })
        .collect();
    let held: Vec<Option<u32>> = text.iter().map(|c| index.get(c).copied()).collect();
    let mut matrix = vec![0.0f64; alphabet * alphabet];
    let mut closeness = vec![0.0f64; alphabet];
    for at in depth..held.len() {
        let state = attention_state(&points, &held, at, depth);
        for (symbol, point) in points.iter().enumerate() {
            closeness[symbol] = closeness_of(*point, state);
        }
        let next = held[at].expect("the text's own symbol") as usize;
        let row = &mut matrix[next * alphabet..next * alphabet + alphabet];
        for (weight, value) in row.iter_mut().zip(closeness.iter()) {
            *weight += *value;
        }
    }
    Weights {
        index,
        symbols,
        points,
        matrix,
    }
}

/// **The rank of a set of rows.** Gram-Schmidt over the rows as they come, counting the ones that add a direction the
/// earlier ones did not span: the number is how many numbers the rows actually carry, and it is the measurement that says
/// whether a path's scores are a function of two coordinates or of the whole alphabet.
fn rank_of(rows: &[Vec<f64>]) -> usize {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for row in rows {
        let mut work = row.clone();
        for axis in &basis {
            let dot: f64 = work.iter().zip(axis.iter()).map(|(a, b)| a * b).sum();
            for (value, b) in work.iter_mut().zip(axis.iter()) {
                *value -= dot * b;
            }
        }
        let length: f64 = work.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale: f64 = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        if length > 1e-7 * scale {
            basis.push(work.iter().map(|v| v / length).collect());
        }
    }
    basis.len()
}

/// **The speaker of the second path.** The prompt is read into the state, and then one symbol at a time the state is the
/// attention over the last positions, the row is `W·x`, and the symbol said is the one the row puts highest.
/// `METRICS=1` prints what the path's own numbers are - the state's length against the points', the spread of the scores,
/// how many rows have a single live symbol, and the rank of the score vectors - so the path's limits are read off a run
/// and not off a reconstruction of it.
fn say_with_weights(weights: &Weights, prompt: &str, say: usize, depth: usize) -> String {
    let alphabet = weights.symbols.len();
    let mut held: Vec<Option<u32>> = prompt
        .chars()
        .map(|character| weights.index.get(&character).copied())
        .collect();
    let mut closeness = vec![0.0f64; alphabet];
    let mut scores = vec![0.0f64; alphabet];
    let mut said = String::new();
    let metrics = std::env::var("METRICS").is_ok();
    let mut spread_sum = 0.0f64;
    let mut state_sum = 0.0f64;
    let mut one_live = 0usize;
    let mut steps = 0usize;
    let mut samples: Vec<Vec<f64>> = Vec::new();
    for _ in 0..say {
        let end = held.len();
        let state = attention_state(&weights.points, &held, end, depth);
        for (symbol, point) in weights.points.iter().enumerate() {
            closeness[symbol] = closeness_of(*point, state);
        }
        let mut best = 0usize;
        let mut most = f64::NEG_INFINITY;
        for symbol in 0..alphabet {
            let row = &weights.matrix[symbol * alphabet..symbol * alphabet + alphabet];
            let mut score = 0.0f64;
            for (weight, value) in row.iter().zip(closeness.iter()) {
                score += *weight * *value;
            }
            scores[symbol] = score;
            if score > most {
                most = score;
                best = symbol;
            }
        }
        if metrics {
            let top = most;
            let low = scores.iter().cloned().fold(f64::INFINITY, f64::min);
            spread_sum += top - low;
            state_sum += (state.0 * state.0 - state.0 * state.1 + state.1 * state.1).max(0.0).sqrt();
            let live = scores.iter().filter(|score| (*score - top).exp() > 0.0).count();
            if live <= 1 {
                one_live += 1;
            }
            steps += 1;
            if samples.len() < 64 {
                samples.push(scores.clone());
            }
        }
        said.push(weights.symbols[best]);
        held.push(Some(best as u32));
    }
    if metrics && steps > 0 {
        let point_length: f64 = weights
            .points
            .iter()
            .map(|p| (p.0 * p.0 - p.0 * p.1 + p.1 * p.1).max(0.0).sqrt())
            .sum::<f64>()
            / weights.points.len().max(1) as f64;
        println!(
            "METRICS|state length {:.4}|point length {point_length:.4}|score spread {:.4e}|rows with one live symbol {one_live} of {steps}|rank of the scores {} of {}|measured",
            state_sum / steps as f64,
            spread_sum / steps as f64,
            rank_of(&samples),
            alphabet
        );
    }
    said
}

/// **The second path: attention, a matrix and a softmax, together.** The owner asked for the three of them in one path. Every
/// position of the context gets a weight - its closeness to the point of the whole context, by `a² - a·b + b²` - and the
/// weights are divided so they come to one; the state is the weighted sum of the positions' points; `x` is the closeness of
/// every symbol to that state; `W` is the alphabet by the alphabet, learned by the outer product `W += y·x` at every position
/// with `y` the row of the symbol that came next; and the output is `W·x` under the model's own softmax. The learning has no
/// descent and no exponential in it; the price has one, built by squaring, from no table and no library.
pub fn learn() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let depth: usize = std::env::var("DEPTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_DEPTH);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|{depth} symbols of context, the run's default|every position of the context gets an attention weight by its closeness to the context's point, the weights are divided to come to one, the state is the weighted sum of the positions' points, x is the closeness of every symbol to the state, W is the pairs of the context by the alphabet, learned by the ordinary gradient of the loss - the derivative carried by the dual numbers and the step a subtraction at the rate the run prints - and the output W·x is taken under the model's own softmax|the step is a subtraction and not an addition or a turn, and the price is the model's own exponential, built by squaring, which is the only exponential in this path|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &train_text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            let next = symbols.len() as u32;
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let alphabet = symbols.len();
    let plain = std::env::var("PLAIN").is_ok();
    // The rank three tensor is the path; MATRIX=1 keeps the matrix it grew from for the comparison.
    let tensor_mode = std::env::var("MATRIX").is_err();
    let train: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    // **A text shorter than its own context is refused, not subtracted.** `train.len() - depth` on a text of five symbols
    // with a context of sixteen stopped the run with a subtraction overflow.
    if train.len() <= depth {
        eprintln!(
            "the text is {} symbols and the context is {depth}: there is no position with a context before it, so there is nothing to learn or to price",
            train.len()
        );
        std::process::exit(2);
    }
    let held: Vec<Option<u32>> = held_text.iter().map(|c| index.get(c).copied()).collect();
    // **The backoff path.** `BACKOFF=n` prices with the ranks `1..n` and the learned mixture, and leaves the tensor untouched:
    // the counts are the corpus's own, the only variables are the `n` weights, and `BYTES=1` counts the files' bytes instead
    // of their characters so the price is on the same unit as a byte-level reference.
    if let Ok(order_text) = std::env::var("BACKOFF") {
        // **The first order is the unigram.** `max(2)` refused `BACKOFF=1`, so the floor of the ladder could not be
        // priced on the same positions as the rest of it, and a model compared with a bigram has to be compared with the
        // unigram behind it too. One rank is a whole distribution: the unigram with its own smoothing.
        let order: usize = order_text.parse().unwrap_or(5).max(1);
        let as_bytes = std::env::var("BYTES").is_ok();
        // **The key has to fit.** Nine ranks over a byte alphabet is `257^9`, past a `u64`: the packing wrapped in release and
        // two different contexts shared a key. The run refuses the order instead.
        if !packing_fits(if as_bytes { 256 } else { alphabet }, order) {
            eprintln!(
                "the order is {order} over an alphabet of {}: a context of that rank does not fit in the sixty-four bits a key is packed into",
                if as_bytes { 256 } else { alphabet }
            );
            std::process::exit(2);
        }
        let (train_symbols, held_symbols, alphabet_of) = if as_bytes {
            let train_symbols: Vec<u32> = corpus.iter().map(|byte| *byte as u32).collect();
            let held_symbols: Vec<Option<u32>> = eval.iter().map(|byte| Some(*byte as u32)).collect();
            (train_symbols, held_symbols, 256usize)
        } else {
            (train.clone(), held.clone(), alphabet)
        };
        let smoothing: f64 = std::env::var("SMOOTH")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0.5);
        let began = std::time::Instant::now();
        let (weights, train_bits, eval_bits, positions, steps, initial_bits) =
            backoff_price(&train_symbols, &held_symbols, alphabet_of, order, 40000, smoothing);
        println!(
            "INIT|order {order}|smoothing {smoothing}|the price before any learning {initial_bits:.4} bits on {positions} positions"
        );
        let elapsed = began.elapsed().as_secs_f64();
        let named: Vec<String> = weights.iter().map(|weight| format!("{weight:.4}")).collect();
        println!(
            "BACKOFF|order {order}|weights {}|train {train_bits:.4} bits|eval {eval_bits:.4} bits per {} on {positions} positions|variables {order}|seconds {elapsed:.3}",
            named.join(","),
            if as_bytes { "byte" } else { "symbol" }
        );
        let uniform = (alphabet_of as f64).log2();
        let knowledge_bits = (uniform - eval_bits) * positions as f64;
        let knowledge = knowledge_bits / (order.max(1) as f64 / 1000.0);
        println!(
            "COUNTER|alphabet {alphabet_of}|free variables {order}|named constants {}|env knobs {}|steps {steps}|positions {positions}|bits per {} {eval_bits:.4}|log2({alphabet_of}) {uniform:.4}|knowledge {knowledge_bits:.0}|knowledge per 1000 variables {knowledge:.4}",
            CLAIMS.len(),
            KNOBS.len(),
            if as_bytes { "byte" } else { "char" }
        );
        println!(
            "SPEED|positions per second {:.0}|operations per position {}|threads 1",
            positions as f64 / elapsed.max(1e-9),
            order * 2
        );
        return;
    }
    let points: Vec<(f64, f64)> = (0..alphabet as u32)
        .map(|code| {
            let (value, coefficient) = point_of(code);
            (value as f64, coefficient as f64)
        })
        .collect();
    let distance = |first: (f64, f64), second: (f64, f64)| -> f64 {
        let value = first.0 - second.0;
        let coefficient = first.1 - second.1;
        value * value - value * coefficient + coefficient * coefficient
    };
    // The attention and the state, for the context that ends at `end`.
    let attend = |end: usize, codes: &[Option<u32>]| -> Option<(f64, f64)> {
        let mut centre = (0.0f64, 0.0f64);
        for back in 1..=depth {
            let code = codes[end - back]?;
            let point = turned(points[code as usize], back - 1);
            centre = (centre.0 + point.0, centre.1 + point.1);
        }
        let mut weights = vec![0.0f64; depth];
        let mut low = f64::INFINITY;
        for back in 1..=depth {
            let code = codes[end - back]?;
            let span = distance(turned(points[code as usize], back - 1), centre);
            weights[back - 1] = span;
            low = low.min(span);
        }
        let mut total = 0.0f64;
        for weight in weights.iter_mut() {
            *weight = *weight - low + 1.0;
            total += *weight;
        }
        let mut state = (0.0f64, 0.0f64);
        for back in 1..=depth {
            let code = codes[end - back]?;
            let point = turned(points[code as usize], back - 1);
            let weight = weights[back - 1] / total;
            state = (state.0 + weight * point.0, state.1 + weight * point.1);
        }
        Some(state)
    };
    let mut closeness = vec![0.0f64; alphabet];
    let train_codes: Vec<Option<u32>> = train.iter().map(|code| Some(*code)).collect();
    let began = std::time::Instant::now();
    let mut matrix = vec![0.0f64; alphabet * alphabet];
    // The tensor is held a pair of the context first and the symbol being predicted after it, so the row of a pair over the
    // alphabet is one after another in memory and a position walks the whole tensor once. Every weight is a number: `x` is
    // the difference of a symbol's point from the state, which is a point too, the pair's product is the ring product of two
    // of them, and the weight is what that product is worth for the symbol being predicted.
    let square = alphabet * alphabet;
    // The pairs of a context, in the order they are held: the first symbol and the second, with the second never before it.
    let mut pair_list: Vec<(usize, usize)> = Vec::with_capacity(square / 2 + 1);
    for first in 0..alphabet {
        for second in first..alphabet {
            pair_list.push((first, second));
        }
    }
    let pairs = pair_list.len();
    let mut tensor = vec![0.0f64; if tensor_mode { pairs * alphabet } else { 0 }];
    let mut trained = 0usize;
    let save_to = std::env::var("SAVE").ok();
    if let Ok(path) = std::env::var("LOAD") {
        let (saved, positions, saved_rate) = match load_state(&path) {
            Ok(state) => state,
            Err(reason) => {
                eprintln!("STATE|the saved state is refused|{reason}");
                std::process::exit(2);
            }
        };
        if saved.len() != tensor.len() {
            eprintln!(
                "STATE|the saved state is refused|{path}: {} weights against this model's {}",
                saved.len(),
                tensor.len()
            );
            std::process::exit(2);
        }
        tensor = saved;
        trained = positions;
        println!(
            "RESUME|{positions} positions carried in from the saved state|learned at rate {saved_rate}|{} bytes of weights|sha256 {}|measured",
            tensor.len() * std::mem::size_of::<f64>(),
            weights_sha(&tensor)
        );
    }
    let mut held_points = vec![(0.0f64, 0.0f64); alphabet];
    let mut products = vec![0.0f64; pairs];
    let mut scores = vec![0.0f64; alphabet];
    let mut chances = vec![0.0f64; alphabet];
    // The score is the sum of the pairs divided by their count, so it stays a number of order one.
    let scale = 1.0 / pairs as f64;
    let rate = rate();
    // HOLD keeps the last characters of the slice out of the learning, so the price on them is a price on positions the
    // weights never saw. SAMPLE prices every n-th position of a range, so a range of a million can be priced.
    let hold: usize = std::env::var("HOLD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let sample: usize = std::env::var("SAMPLE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(50);
    // TRAIN caps how much of the corpus is learned from, so a run that would take minutes can be measured in a slice.
    let cap: usize = std::env::var("TRAIN")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(train.len())
        .min(train.len());
    let already = trained;
    // The learning covers the slice less its held out tail, and the price on the tail is the price on what it never saw.
    let held_out = hold.min(cap.saturating_sub(depth + 1));
    let learned_to = cap - held_out;
    for (at, next) in train
        .iter()
        .enumerate()
        .skip(depth + already)
        .take(learned_to.saturating_sub(depth + already))
    {
        let state = attend(at, &train_codes).expect("the training context is whole");
        for (symbol, point) in points.iter().enumerate() {
            held_points[symbol] = (point.0 - state.0, point.1 - state.1);
            closeness[symbol] = -distance(*point, state);
        }
        trained += 1;
        let next = *next as usize;
        if tensor_mode {
            // The pair's products, once a position, carried by the dual numbers: the value is the ring product of the two
            // held points and the part is its derivative against the first of them.
            for (k, (first, second)) in pair_list.iter().enumerate() {
                let one = Dual {
                    value: held_points[*first],
                    part: (1.0, 0.0),
                };
                let other = Dual {
                    value: held_points[*second],
                    part: (0.0, 0.0),
                };
                let twice = if first == second { 1.0 } else { 2.0 };
                let held = one.times(other).value;
                products[k] = twice * (held.0 + held.1) * scale;
            }
            // The scores: the weights of the context's pairs, each pair's row read over the alphabet.
            for score in scores.iter_mut() {
                *score = 0.0;
            }
            for (k, product) in products.iter().enumerate() {
                let base = k * alphabet;
                for (symbol, score) in scores.iter_mut().enumerate() {
                    *score += *product * tensor[base + symbol];
                }
            }
            // The softmax, and the derivative of the loss against every score: the chance the model gave the symbol less the
            // one the corpus gave it.
            let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for (chance, score) in chances.iter_mut().zip(scores.iter()) {
                *chance = (score - top).exp();
                sum += *chance;
            }
            for chance in chances.iter_mut() {
                *chance /= sum;
            }
            chances[next] -= 1.0;
            // The step, by subtraction. The derivative of the score against a weight is the pair's product, because the
            // weight's own dual part is one; the loss's derivative against the score is the chance above.
            for (k, product) in products.iter().enumerate() {
                let step = rate * *product;
                let base = k * alphabet;
                for (symbol, against) in chances.iter().enumerate() {
                    tensor[base + symbol] -= step * *against;
                }
            }
        } else {
            let row = &mut matrix[next * alphabet..next * alphabet + alphabet];
            for (weight, value) in row.iter_mut().zip(closeness.iter()) {
                *weight += *value;
            }
        }
    }
    let learned = began.elapsed().as_secs_f64();
    if let (Some(path), true) = (&save_to, tensor_mode) {
        let written = match save_state(path, &tensor, trained, rate) {
            Ok(bytes) => bytes,
            Err(reason) => {
                eprintln!("STATE|the saved state is refused|{reason}");
                std::process::exit(2);
            }
        };
        println!(
            "SAVE|{trained} positions and {} weights written|{written} bytes on disk|sha256 {}|measured",
            tensor.len(),
            weights_sha(&tensor)
        );
    }
    // QUANT=n keeps every weight in n bits before the price, so the size and the price move together.
    if let Some(bits) = std::env::var("QUANT").ok().and_then(|value| value.parse::<u32>().ok()) {
        for weight in tensor.iter_mut() {
            *weight = round_to(*weight, bits);
        }
        println!(
            "QUANT|every weight kept in {bits} bits|{} bytes of weights|measured",
            tensor.len() * bits as usize / 8
        );
    }
    if tensor_mode {
        let largest = tensor.iter().map(|weight| weight.abs()).fold(0.0f64, f64::max);
        let moved = tensor.iter().filter(|weight| **weight != 0.0).count();
        let square = tensor.iter().map(|weight| weight * weight).sum::<f64>() / tensor.len().max(1) as f64;
        let over_one = tensor.iter().filter(|weight| weight.abs() > 1.0).count();
        println!(
            "GRADIENT|the step is a subtraction|rate {rate}|largest weight {largest:.4}|mean square {square:.6}|{over_one} weights over one|{moved} weights moved off zero|{} bytes of weights",
            tensor.len() * std::mem::size_of::<f64>()
        );
    }
    println!(
        "{}|{} positions|{}|{} bytes|{learned:.2} s to learn|measured",
        if tensor_mode { "TENSOR" } else { "MATRIX" },
        train.len().saturating_sub(depth),
        if tensor_mode {
            format!("{alphabet} by {alphabet} by {alphabet} weights")
        } else {
            format!("{alphabet} by {alphabet} weights")
        },
        if tensor_mode {
            tensor.len() * std::mem::size_of::<f64>()
        } else {
            matrix.len() * std::mem::size_of::<f64>()
        }
    );
    // **The price of a range of positions**: the same attention, the same score at the same scale the learning read it at,
    // and the row normalised once, over every `stride`th position of `codes` between `from` and `to`.
    // PROBE=1 asks the price whether it is a distribution at all: the sum of 2^-cost over the alphabet must be one at every
    // position, and the line prints the least and the most of the first twenty it measures, beside log2(alphabet) and the
    // price itself, so a number can never be read as knowledge without the uniform price standing next to it.
    let probe = std::env::var("PROBE").is_ok();
    let price = |codes: &[Option<u32>], from: usize, to: usize, stride: usize, stage: &str| -> (f64, usize, usize) {
        let began = std::time::Instant::now();
        let _ = began;
        let mut bits = 0.0f64;
        let mut picks = 0usize;
        let mut measured = 0usize;
        let mut sums: Vec<f64> = Vec::new();
        let mut scores = vec![0.0f64; alphabet];
        let mut held_points = vec![(0.0f64, 0.0f64); alphabet];
        let mut closeness = vec![0.0f64; alphabet];
        for at in (from..to).step_by(stride.max(1)) {
            let target = match codes[at] {
                Some(code) => code as usize,
                None => continue,
            };
            let state = match attend(at, codes) {
                Some(state) => state,
                None => continue,
            };
            measured += 1;
            for (symbol, point) in points.iter().enumerate() {
                closeness[symbol] = -distance(*point, state);
            }
            let mut top = f64::NEG_INFINITY;
            let mut low = f64::INFINITY;
            if tensor_mode {
                for (symbol, point) in points.iter().enumerate() {
                    held_points[symbol] = (point.0 - state.0, point.1 - state.1);
                }
                for score in scores.iter_mut() {
                    *score = 0.0;
                }
                for (k, (first, second)) in pair_list.iter().enumerate() {
                    let one = held_points[*first];
                    let other = held_points[*second];
                    // **The score reads the ring the learning wrote**, both parts of it, so the price of a weight is the
                    // product the weight was moved by.
                    let held = ring_product(one, other);
                    let twice = if first == second { 1.0 } else { 2.0 };
                    let base = k * alphabet;
                    for (symbol, score) in scores.iter_mut().enumerate() {
                        *score += twice * (held.0 + held.1) * tensor[base + symbol];
                    }
                }
                for score in scores.iter_mut() {
                    *score *= scale;
                }
                for score in scores.iter() {
                    top = top.max(*score);
                    low = low.min(*score);
                }
            } else {
                for symbol in 0..alphabet {
                    let row = &matrix[symbol * alphabet..symbol * alphabet + alphabet];
                    let mut score = 0.0f64;
                    for (weight, value) in row.iter().zip(closeness.iter()) {
                        score += *weight * *value;
                    }
                    scores[symbol] = score;
                    top = top.max(score);
                    low = low.min(score);
                }
            }
            // **The price's exponential is the learning's exponential.** The same `exp` on the same scores at the same
            // temperature, so a weight is measured by the distribution it was trained against.
            let mut row_total = 0.0f64;
            let mut row_chosen = 0.0f64;
            for (symbol, score) in scores.iter().enumerate() {
                let chance = (*score - top).exp();
                row_total += chance;
                if symbol == target {
                    row_chosen = chance;
                }
            }
            let cost = if plain {
                let mut total = 0.0f64;
                for score in scores.iter_mut() {
                    *score = *score - low + 1.0;
                    total += *score;
                }
                (total.log2()) - scores[target].log2()
            } else if row_chosen > 0.0 && row_total > 0.0 {
                row_total.log2() - row_chosen.log2()
            } else {
                (alphabet as f64).log2()
            };
            bits += cost;
            if probe && sums.len() < 20 && row_total > 0.0 {
                let mut sum = 0.0f64;
                for score in scores.iter() {
                    let chance = (*score - top).exp();
                    if chance > 0.0 {
                        let price_of = row_total.log2() - chance.log2();
                        sum += 2.0f64.powf(-price_of);
                    }
                }
                sums.push(sum);
            }
            let reached = scores[target];
            let mut better = 0u32;
            for (symbol, score) in scores.iter().enumerate() {
                if symbol != target && (*score > reached || (*score == reached && symbol < target)) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
        }
        if probe && stage == "eval" && !sums.is_empty() {
            let least = sums.iter().cloned().fold(f64::INFINITY, f64::min);
            let most = sums.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            println!(
                "PROBE|{} positions|the sum of 2^-cost over {alphabet} symbols|least {least:.12}|most {most:.12}|bits per char {:.4}|log2({alphabet}) {:.4}|the price is a distribution when the sum is one|measured",
                sums.len(),
                bits / measured.max(1) as f64,
                (alphabet as f64).log2()
            );
        }
        (bits, picks, measured)
    };
    let began = std::time::Instant::now();
    let (bits, picks, measured) = price(&held, depth, held.len(), 1, "eval");
    let priced = began.elapsed().as_secs_f64();
    if tensor_mode {
        let (on_bits, on_picks, on_seen) = price(&train_codes, depth, learned_to, sample, "trained");
        let (off_bits, off_picks, off_seen) = price(&train_codes, learned_to, cap, sample, "holdout");
        println!(
            "PRICES|{cap} characters of the slice|learned on {} positions|held out {held_out} positions|every {sample}th position priced|trained {:.4} bits a character|top-1 {on_picks} of {on_seen}|holdout {:.4} bits a character|top-1 {off_picks} of {off_seen}|measured",
            learned_to.saturating_sub(depth),
            on_bits / on_seen.max(1) as f64,
            off_bits / off_seen.max(1) as f64
        );
    }
    // **The counter line.** One line per run, the same fields in the same order, so two numbers can be compared without reading
    // two entries: the alphabet, the variables that moved off zero, the claims and the knobs the file carries, and the price
    // beside the uniform price of the same alphabet in `knowledge per 1000 variables`.
    let free = if tensor_mode {
        tensor.iter().filter(|weight| **weight != 0.0).count()
    } else {
        matrix.iter().filter(|weight| **weight != 0.0).count()
    };
    let per_character = bits / measured.max(1) as f64;
    let uniform = (alphabet as f64).log2();
    let knowledge_bits = (uniform - per_character) * measured as f64;
    let knowledge = knowledge_bits / (free.max(1) as f64 / 1000.0);
    println!(
        "COUNTER|alphabet {alphabet}|free variables {free}|named constants {}|env knobs {}|steps {trained}|positions {measured}|bits per char {per_character:.4}|log2({alphabet}) {uniform:.4}|knowledge {knowledge_bits:.0}|knowledge per 1000 variables {knowledge:.4}",
        CLAIMS.len(),
        KNOBS.len()
    );
    let characters = held.len() as f64;
    let bytes = eval.len() as f64;
    println!(
        "LEARN|{}|{}|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|{} bytes of weights|{} positions a second|measured",
        if tensor_mode {
            format!("{alphabet} by {alphabet} by {alphabet} weights")
        } else {
            format!("{alphabet} by {alphabet} weights")
        },
        if plain { "the row divided once" } else { "the model's own softmax" },
        bits / measured.max(1) as f64,
        bits / measured.max(1) as f64 * characters / bytes,
        if tensor_mode {
            tensor.len() * std::mem::size_of::<f64>()
        } else {
            matrix.len() * std::mem::size_of::<f64>()
        },
        (measured as f64 / priced.max(TINY)) as u64
    );
}

/// The command line that speaks: a prompt on stdin, the model's continuation on stdout.
pub fn talk() {
    let (corpus_path, corpus, _, _, _) = texts();
    let say: usize = std::env::var("SAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_SAY);
    println!(
        "SETTINGS|the text {corpus_path} sha {} {} bytes|{DEFAULT_DEPTH} symbols of context|the prompt comes from stdin|attention, the matrix and the softmax|measured",
        sha256(&corpus),
        corpus.len()
    );
    let mut prompt = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut prompt).is_err() {
        return;
    }
    let depth = DEFAULT_DEPTH;
    let weights = weights_of(&corpus, depth);
    println!(
        "PATH|attention, the matrix and the softmax|{} symbols|{} by {} weights|measured",
        weights.symbols.len(),
        weights.symbols.len(),
        weights.symbols.len()
    );
    println!("SAID|{}", say_with_weights(&weights, &prompt, say, depth));
}

/// The agent loop: a request on stdin, an action chosen by rules and not by training, the action's result put back into the
/// context, and a reply in the model's own words. Three actions and no more - read a file, run a command, reply - and the
/// rule that picks one is a word in the request: `read` or `اقرأ` takes the word after it as a path, `run` or `شغّل` takes
/// the rest of the line as a command. Whatever comes back joins the context, and the model speaks from the whole of it.
/// **What a request asks for, and nothing it only looks like.** The rule was a substring search on a lowercased copy of the
/// request, and the index it found was used to cut the original: `İ` lowercases to two bytes, so `İ read hello` cut the
/// wrong place and `İ read سلام` panicked on a byte that is not a character boundary. The search was not anchored either,
/// so `bread /file` opened a file and `rerun echo hi` ran a command, and what it ran went to `sh -c`, where a semicolon or
/// a backtick in the request is another command.
///
/// The needle has to start a word now, the index is found in the request itself so the cut is always a boundary, and a
/// command is split into words and run without a shell, so nothing in it is read as syntax.
pub enum Action {
    Read(String),
    Run(Vec<String>),
}

/// Where `needle` starts a word in `text`, case-insensitively, as a byte index of `text`.
fn find_word(text: &str, needle: &str) -> Option<usize> {
    let wanted: Vec<char> = needle.chars().collect();
    for (at, _) in text.char_indices() {
        let before_ok = at == 0
            || !text[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric());
        if !before_ok {
            continue;
        }
        let mut here = text[at..].chars();
        let matched = wanted
            .iter()
            .all(|w| here.next().is_some_and(|c| c.eq_ignore_ascii_case(w)));
        if matched {
            return Some(at);
        }
    }
    None
}

pub fn action_of(request: &str) -> Option<Action> {
    for needle in ["read ", "اقرأ "] {
        if let Some(at) = find_word(request, needle) {
            let rest = &request[at + needle.len()..];
            let path = rest.split_whitespace().next().unwrap_or("");
            if !path.is_empty() {
                return Some(Action::Read(path.to_string()));
            }
        }
    }
    for needle in ["run ", "شغّل "] {
        if let Some(at) = find_word(request, needle) {
            let rest = request[at + needle.len()..].trim();
            let words: Vec<String> = rest.split_whitespace().map(|w| w.to_string()).collect();
            if !words.is_empty() {
                return Some(Action::Run(words));
            }
        }
    }
    None
}

pub fn agent() {
    let (_, corpus, _, _, _) = texts();
    let say: usize = std::env::var("SAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_SAY);
    let mut request = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut request).is_err() {
        return;
    }
    let request = request.trim().to_string();
    println!(
        "SETTINGS|the text sha {} {} bytes|{DEFAULT_DEPTH} symbols of context|the request comes from stdin|the action is chosen by a rule and the words come from the model|measured",
        sha256(&corpus),
        corpus.len()
    );
    let mut context = request.clone();
    let mut step = 0usize;
    let action = action_of(&request);
    if let Some(Action::Read(path)) = &action {
        step += 1;
        match std::fs::read(path).map(|bytes| String::from_utf8_lossy(&bytes).to_string()) {
            Ok(content) => {
                let kept: String = content.chars().take(KEPT_CHARACTERS).collect();
                println!(
                    "STEP|{step}|the rule read the file {path}|{} bytes came back, {} characters kept|measured",
                    content.len(),
                    kept.chars().count()
                );
                context.push_str("\n[read ");
                context.push_str(path);
                context.push_str("] ");
                context.push_str(&kept);
            }
            Err(error) => {
                println!("STEP|{step}|the rule read the file {path}|it could not be read: {error}");
                context.push_str("\n[read ");
                context.push_str(path);
                context.push_str("] nothing");
            }
        }
    }
    if let Some(Action::Run(words)) = &action {
        step += 1;
        let command = words.join(" ");
        let mut run = std::process::Command::new(&words[0]);
        run.args(&words[1..]);
        match run.output() {
            Ok(output) => {
                let text = String::from_utf8_lossy(&output.stdout).to_string();
                let kept: String = text.chars().take(KEPT_CHARACTERS).collect();
                let errors = String::from_utf8_lossy(&output.stderr).to_string();
                let kept_errors: String = errors.chars().take(KEPT_CHARACTERS).collect();
                println!(
                    "STEP|{step}|the rule ran the command {command}|{} bytes came back, {} of them stdout, {} of them stderr",
                    output.stdout.len() + output.stderr.len(),
                    output.stdout.len(),
                    output.stderr.len()
                );
                context.push_str("\n[run ");
                context.push_str(&command);
                context.push_str("] ");
                context.push_str(&kept);
                // **The error stream is what the command said when it went wrong**, and the length of it was counted in the
                // line above while the text itself was thrown away: a command that failed said nothing to the model.
                if !kept_errors.trim().is_empty() {
                    context.push_str("\n[run stderr] ");
                    context.push_str(&kept_errors);
                }
            }
            Err(error) => {
                println!("STEP|{step}|the rule ran the command {command}|it could not run: {error}");
                context.push_str("\n[run ");
                context.push_str(&command);
                context.push_str("] it could not run");
            }
        }
    }
    if step == 0 {
        println!("STEP|1|no rule found an action in the request|the model replies on its own");
    }
    context.push_str("\nقال: ");
    let depth = DEFAULT_DEPTH;
    let weights = weights_of(&corpus, depth);
    println!(
        "PATH|attention, the matrix and the softmax|{} symbols|{} by {} weights|measured",
        weights.symbols.len(),
        weights.symbols.len(),
        weights.symbols.len()
    );
    let reply = say_with_weights(&weights, &context, say, depth);
    println!("SAID|{reply}");
}



/// **The key has to fit.** A context is packed into a `u64` as `sum code * base^i` with `base = alphabet + 1`, so a rank of
/// nine over a byte alphabet asks for `257^9`, which is larger than a `u64`: the multiplication wrapped in release and two
/// different contexts landed on one key, which is a count that is wrong and a price that looks fine. The run refuses the
/// order instead of packing it.
pub fn packing_fits(alphabet: usize, order: usize) -> bool {
    (alphabet as u64 + 1).checked_pow(order as u32).is_some()
}

/// The corpus: the pairs file cut into the two texts the measurements run on. `CUT` pairs in a
/// hundred go to the learning and the rest to the price, each pair's two sides on their own line, and
/// the two files' shas are printed so a number measured on them names the text it was measured on.
pub fn corpus() {
    let pairs_path = required("PAIRS");
    let train_out = required("TRAIN_OUT");
    let eval_out = required("EVAL_OUT");
    // **Assumed, not measured.** The evaluation's cut. What would measure it: the price at two cuts on the same eval, which
    // says whether the number is the ground's or the cut's.
    let cut: usize = std::env::var("CUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(90)
        .min(100);
    let bytes = std::fs::read(&pairs_path).unwrap_or_else(|e| {
        eprintln!("{pairs_path}: {e}");
        std::process::exit(2);
    });
    let text = String::from_utf8_lossy(&bytes);
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        if let (Some(english), Some(portuguese)) = (fields.next(), fields.next())
            && !english.is_empty()
            && !portuguese.is_empty()
        {
            pairs.push((english, portuguese));
        }
    }
    let split = pairs.len() * cut / 100;
    let mut train = String::new();
    let mut eval = String::new();
    for (at, (english, portuguese)) in pairs.iter().enumerate() {
        let out = if at < split { &mut train } else { &mut eval };
        out.push_str(english);
        out.push('\n');
        out.push_str(portuguese);
        out.push('\n');
    }
    for (path, body) in [(&train_out, &train), (&eval_out, &eval)] {
        if let Err(error) = std::fs::write(path, body.as_bytes()) {
            eprintln!("{path}: {error}");
            std::process::exit(2);
        }
    }
    println!(
        "CORPUS|{pairs_path} sha {} {} bytes|{} pairs|{cut} in a hundred to the learning, {} pairs, {} bytes, sha {}|the rest to the price, {} pairs, {} bytes, sha {}|measured",
        sha256(&bytes),
        bytes.len(),
        pairs.len(),
        split,
        train.len(),
        sha256(train.as_bytes()),
        pairs.len() - split,
        eval.len(),
        sha256(eval.as_bytes())
    );
}

}

/// The block: one tensor in three dimensions, the slices and the extension it carries, and the
/// backoff mixture as a loss. `block` is its command and `src/bin/block.rs` its file.
/// **The environment readers the library owns**, reachable from this binary as `crate::knobs`.
pub use rutrix::knobs;

mod commits;
mod coverage;
mod transformer;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("talk") => model::talk(),
        Some("agent") => model::agent(),
        Some("transformer") => transformer::run(),
        Some("coverage") => coverage::run(),
        Some("commits") => commits::run(),
        Some("corpus") => model::corpus(),
        _ => model::learn(),
    }

}

#[cfg(test)]
mod tests {
    use super::representation::{symbol_of_point, symbol_point};

    /// **The request that opens a file, runs a command, or panics.** Three things went wrong in one rule: the search was a
    /// substring of a lowercased copy and its index cut the original, so `İ` moved the cut by a byte; the needle was not
    /// anchored, so `bread` read and `rerun` ran; and what it ran went to `sh -c`, where the rest of the request is syntax.
    /// The cases here are the ones that were wrong.
    #[test]
    fn a_request_is_read_as_a_word_and_never_as_syntax() {
        // `İ` is two bytes in lowercase and one in the request: the old rule cut one byte past it and panicked on the
        // Arabic path, and read `ello` on the Latin one.
        assert!(matches!(action_of("İ read سلام"), Some(Action::Read(p)) if p == "سلام"));
        assert!(matches!(action_of("İ read hello"), Some(Action::Read(p)) if p == "hello"));
        // A word that ends in the needle is not the needle.
        assert!(action_of("bread /no_such_file").is_none());
        assert!(action_of("rerun echo hi").is_none());
        assert!(action_of("overrun now").is_none());
        // The command is words, and a shell is never asked to read them.
        match action_of("run echo hi; rm -rf /") {
            Some(Action::Run(words)) => {
                assert_eq!(words[0], "echo");
                assert!(words.contains(&"hi;".to_string()), "{words:?}");
            }
            other => panic!("a run request became {:?}", other.is_some()),
        }
        assert!(matches!(action_of("اقرأ /tmp/x"), Some(Action::Read(p)) if p == "/tmp/x"));
        assert!(action_of("tell me a story").is_none());
    }
    use crate::model::{backoff_price, action_of, round_to, Action};

    /// **Zero bits is every bit kept.** `round_to` took `64 - bits` as a shift, so zero asked for a shift of sixty-four:
    /// a panic in a debug build, and in a release one the shift is masked to nothing and the number is moved by one unit in
    /// the last place, which is a weight the run did not ask to change.
    #[test]
    fn zero_bits_of_quantisation_keeps_every_bit() {
        for number in [2.0f64, -0.5, 1.0 / 3.0, 1e-30, 1234.5678] {
            assert_eq!(
                round_to(number, 0).to_bits(),
                number.to_bits(),
                "rounding {number} to zero bits moved it"
            );
        }
        // And a number that is rounded at all still is: the key is not ignored where it means something.
        assert_ne!(round_to(1234.5678, 8).to_bits(), 1234.5678f64.to_bits());
    }

    /// The second rank has to read a context count. On a text where `b` always follows `a` the two-symbol rank prices the
    /// next symbol at almost nothing, and a path whose `ranks[1]` is empty prices it as the unigram, which is about one bit.
    #[test]
    fn the_second_rank_reads_a_context_count() {
        let train: Vec<u32> = (0..400).map(|i| (i % 2) as u32).collect();
        let held: Vec<Option<u32>> = (0..200).map(|i| Some((i % 2) as u32)).collect();
        let (weights, _, eval_bits, positions, _, _) = backoff_price(&train, &held, 2, 2, 64, 0.5);
        println!(
            "SECOND|weights {}|eval {eval_bits:.4} bits on {positions} positions|the bigram the rank two rank is",
            weights.iter().map(|w| format!("{w:.4}")).collect::<Vec<_>>().join(",")
        );
        assert!(positions > 100, "the eval is {positions} positions, too few to price");
        assert!(
            eval_bits < 0.45,
            "the second rank priced the alternating text at {eval_bits:.4} bits, which is the unigram's 1.0: its context count is not being read"
        );
    }

    /// The encoder and the decoder: every symbol comes back from its six numbers, and both triples sum to zero.
    #[test]
    fn a_symbol_comes_back_from_its_six_numbers() {
        for code in [0x0627u32, 0x0643, 0x064e, 0x0628, 0x0629, 0x20, 0x0a, 0x41, 0x31, 0x1F600] {
            let (a, b, c, da, db, dc) = symbol_point(code);
            assert_eq!(a + b + c, 0, "the first triple sums to zero for {code:#x}");
            assert_eq!(da + db + dc, 0, "the second triple sums to zero for {code:#x}");
            assert_eq!(
                symbol_of_point(a, b, da, db),
                char::from_u32(code),
                "the symbol {code:#x} comes back from its six numbers"
            );
        }
    }
}

