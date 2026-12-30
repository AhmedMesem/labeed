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
/// **The encoder, kept as a check.** Nothing in the binary walks it any more - the two-level run has its own input - so it is
/// compiled only for the suite, where `a_symbol_comes_back_from_its_six_numbers` still holds it to its round trip.
#[cfg(test)]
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

/// The path reader and the sha, from the library, where `hier` reaches them too.
pub use rutrix::model::{required, sha256};

/// **The count baseline, kept as a check.** The numbers it produced are in the log; the binary no longer prices anything with
/// it, so it is compiled only for the suite, where `the_second_rank_reads_a_context_count` holds its second rank to a text it
/// knows the answer to.
#[cfg(test)]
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
    // **Two prices and not one.** `train bits a symbol` is `F_plugin`, measured on the fitting positions the walk
    // counted, and `bits a symbol` is `per`, the held-out figure the price is judged on. They are printed together
    // because the gap between them is the difference between a table that generalises and one that memorised, and a
    // line carrying `per` alone cannot show it. `cells` and `cells seen once` are printed for the same reason: a cell
    // seen once is a memorised context and not a rank's gain.
    let train_per = train_bits / counted.max(1) as f64;
    let positions_of_corpus = train.len();
    let j = per * positions_of_corpus as f64 + 8.0 * table_bytes as f64;
    println!(
        "TABLE|order {order}|cells {cells}|cells seen once {once}|table bytes {table_bytes}|train bits a symbol {train_per:.4}|bits a symbol {per:.4}|J {j:.0} on {positions_of_corpus} positions of the corpus|{}|measured",
        per_rank.join("|")
    );
    (
        weights,
        train_per,
        per,
        eval_counted,
        steps,
        initial_bits / initial_counted.max(1) as f64,
    )
}

}

/// The block: one tensor in three dimensions, the slices and the extension it carries, and the
/// backoff mixture as a loss. `block` is its command and `src/bin/block.rs` its file.
/// **The environment readers the library owns**, reachable from this binary as `crate::knobs`.
pub use rutrix::knobs;

mod commits;
mod coverage;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("coverage") => coverage::run(),
        Some("commits") => commits::run(),
        _ => {
            eprintln!(
                "rutrix carries the two checks that are not a model: `coverage` and `commits`. The model's own commands - talk, agent, corpus, and the run itself - are `hier`."
            );
            std::process::exit(2);
        }
    }

}

#[cfg(test)]
mod tests {
    use super::representation::{symbol_of_point, symbol_point};

    use crate::model::backoff_price;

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

