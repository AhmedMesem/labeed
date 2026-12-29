//! **The floor the price is walking toward.** The two-level model prices a symbol at 2.45 bits on our ground, and bzip2
//! reads 2.2455 on the same kind of text. A price says nothing about how much room is left unless the floor under it is
//! known, and the floor is a property of the text: the conditional entropy of the next symbol given the `k` symbols before
//! it, read on a slice the counts were not built from.
//!
//! **The estimator, written down because the number depends on it.** The orders are walked from one to `MAXK` and every
//! order mixes into the estimate the order before it, so a context the training slice never showed is priced by the longest
//! suffix of it that it did show, and not by the unigram:
//!
//! ```text
//! p_0(s)   = (count(s) + 1) / (N + A)                              the add-one unigram
//! p_j(s)   = (max(count(ctx_j, s) - D, 0) + D * distinct(ctx_j) * p_{j-1}(s)) / count(ctx_j)
//! H(k)     = mean over the positions of -log2 p_k(s)
//! ```
//!
//! That is absolute discounting with `D = 0.75`: a context's own counts are discounted, and the mass that comes off - the
//! discount times the number of symbols the context was seen with - is the weight the shorter order gets. A context seen
//! twice with another symbol halves the estimate instead of dividing it, and a context never seen leaves the shorter
//! order's estimate untouched, which is the backoff. `coverage` is
//! the share of positions whose own `k`-context the training slice carries - the column that says whether a number is a
//! floor or a backoff wearing one - and it is printed beside every number.
//!
//! **Why the counting is a sort and not a map.** A hash map of `10^7` contexts at order sixteen is more memory than this
//! machine has, and it was: the map version died at `k = 15` on ten million characters. The counts here come from a radix
//! sort of the training positions by their context (one stable counting pass per symbol, least significant first) and a
//! merge join against the evaluation positions sorted the same way, so the cost is `O(N * k)` time and `O(N)` memory, and
//! nothing is hashed and nothing is dropped.
//!
//! **The alphabet is the model's.** The characters the training slice carries, in sorted order, plus one unknown class that
//! every other character falls into - the same rule `learning_slice` gives the two-level model, so a floor and a price are
//! counted over the same symbols and can be subtracted from each other.
//!
//! ```text
//! CORPUS=... EVAL=... MAXK=16 TRAIN_CHARS=11000000 EVAL_CHARS=20000 cargo run --release --bin entropy
//! ```

use std::cmp::Ordering;

use rutrix::model::{required, sha256};

/// **A count from the environment, or the fallback the call names.** A missing key is a shape and not an error: this run
/// has no input file it can default, and every other number it reads is a length.
fn number(name: &str, fallback: usize) -> usize {
    rutrix::knobs::number(name, fallback)
}

/// **Positions sorted by the `order` symbols in front of them.** A stable counting sort per symbol, from the symbol
/// furthest back to the one nearest the position, which leaves the list in lexicographic order of the context. `codes` is
/// the slice the positions index into, so the same routine sorts the training positions and the evaluation ones.
fn sort_by_context(codes: &[u32], order: usize, positions: &mut [u32], alphabet: usize) {
    let mut scratch = vec![0u32; positions.len()];
    let mut buckets = vec![0usize; alphabet + 1];
    // The symbol nearest the position is the least significant one, so it is the first pass; the one `order` back is the
    // last. `back` counts backwards from the position, which is also the order `compare` reads them in.
    for back in 1..=order {
        buckets.iter_mut().for_each(|slot| *slot = 0);
        for position in positions.iter() {
            buckets[codes[*position as usize - back] as usize + 1] += 1;
        }
        for symbol in 0..alphabet {
            buckets[symbol + 1] += buckets[symbol];
        }
        for position in positions.iter() {
            let symbol = codes[*position as usize - back] as usize;
            scratch[buckets[symbol]] = *position;
            buckets[symbol] += 1;
        }
        positions.copy_from_slice(&scratch);
    }
}

/// **One context against another.** Both are the `order` symbols in front of a position, compared left to right, which is
/// the order the sort leaves them in.
fn compare(left: &[u32], right: &[u32], order: usize, a: u32, b: u32) -> Ordering {
    for step in 0..order {
        let x = left[a as usize - order + step];
        let y = right[b as usize - order + step];
        if x != y {
            return x.cmp(&y);
        }
    }
    Ordering::Equal
}

fn main() {
    let corpus_path = required("CORPUS");
    let eval_path = required("EVAL");
    let maxk = number("MAXK", 16).max(1);
    let train_chars = number("TRAIN_CHARS", 4_000_000);
    let eval_chars = number("EVAL_CHARS", 20_000);
    let train: String = std::fs::read_to_string(&corpus_path)
        .unwrap_or_else(|error| {
            eprintln!("{corpus_path}: {error}");
            std::process::exit(2);
        })
        .chars()
        .take(train_chars)
        .collect();
    let eval: String = std::fs::read_to_string(&eval_path)
        .unwrap_or_else(|error| {
            eprintln!("{eval_path}: {error}");
            std::process::exit(2);
        })
        .chars()
        .take(eval_chars)
        .collect();
    let train_sha = sha256(train.as_bytes());
    let eval_sha = sha256(eval.as_bytes());
    // The alphabet the model would speak on this slice, and the unknown class that carries everything else.
    let mut letters: Vec<char> = train.chars().collect();
    letters.sort_unstable();
    letters.dedup();
    let alphabet = letters.len() + 1;
    let unknown = letters.len();
    let index = |character: char| letters.binary_search(&character).unwrap_or(unknown);
    let train_codes: Vec<u32> = train.chars().map(|c| index(c) as u32).collect();
    let eval_codes: Vec<u32> = eval.chars().map(|c| index(c) as u32).collect();
    let mut unigram = vec![0u64; alphabet];
    for code in &train_codes {
        unigram[*code as usize] += 1;
    }
    let counted = train_codes.len() as f64;
    let unigram_price: Vec<f64> = (0..alphabet)
        .map(|symbol| (unigram[symbol] as f64 + 1.0) / (counted + alphabet as f64))
        .collect();
    // **One set of positions for every order**, so the curve's points are read on the same symbols: every position that has
    // `MAXK` symbols in front of it. A curve whose k-th point dropped the positions the k-th order could not reach would
    // fall because it stopped pricing the hard ones.
    let positions: Vec<u32> = (maxk..eval_codes.len()).map(|at| at as u32).collect();
    if positions.is_empty() || train_codes.len() <= maxk {
        eprintln!("the slices are shorter than MAXK: train {}, eval {}", train_codes.len(), eval_codes.len());
        std::process::exit(2);
    }
    println!(
        "SHAPE|alphabet {alphabet}|letters {}|train chars {}|eval chars {}|max k {maxk}|positions {}|train sha {train_sha}|eval sha {eval_sha}|measured",
        letters.len(),
        train_codes.len(),
        eval_codes.len(),
        positions.len()
    );
    let mut price = vec![0.0f64; eval_codes.len()];
    for &at in positions.iter() {
        price[at as usize] = unigram_price[eval_codes[at as usize] as usize];
    }
    for order in 1..=maxk {
        let mut train_positions: Vec<u32> = (order..train_codes.len()).map(|at| at as u32).collect();
        sort_by_context(&train_codes, order, &mut train_positions, alphabet);
        let mut eval_positions = positions.clone();
        sort_by_context(&eval_codes, order, &mut eval_positions, alphabet);
        let mut histogram = vec![0u32; alphabet];
        let mut seen = 0usize;
        let mut at = 0usize;
        let mut next = 0usize;
        while next < eval_positions.len() {
            let target = eval_positions[next];
            while at < train_positions.len()
                && compare(&train_codes, &eval_codes, order, train_positions[at], target) == Ordering::Less
            {
                at += 1;
            }
            if at < train_positions.len()
                && compare(&train_codes, &eval_codes, order, train_positions[at], target) == Ordering::Equal
            {
                // The group's own histogram, built once: every evaluation position that shares this context reads the same
                // counts, and a context that fills a third of the text costs one pass and not one pass per position.
                histogram.iter_mut().for_each(|slot| *slot = 0);
                let begin = at;
                while at < train_positions.len()
                    && compare(&train_codes, &eval_codes, order, train_positions[at], target) == Ordering::Equal
                {
                    histogram[train_codes[train_positions[at] as usize] as usize] += 1;
                    at += 1;
                }
                let total = (at - begin) as f64;
                let distinct = histogram.iter().filter(|count| **count > 0).count() as f64;
                // **Absolute discounting**: every count the context has is discounted by three quarters, and the mass that
                // comes off - `0.75 * distinct` - is what the shorter order is trusted with. A context seen twice with
                // another symbol therefore halves the estimate and does not divide it by three, which is the difference
                // between a backoff and a penalty for having looked.
                let discount = 0.75;
                while next < eval_positions.len()
                    && compare(&train_codes, &eval_codes, order, train_positions[begin], eval_positions[next])
                        == Ordering::Equal
                {
                    let symbol = eval_positions[next] as usize;
                    let hits = histogram[eval_codes[symbol] as usize] as f64;
                    let own = (hits - discount).max(0.0);
                    price[symbol] = (own + discount * distinct * price[symbol]) / total;
                    seen += 1;
                    next += 1;
                }
            } else {
                // The context is not in the training slice: the estimate stays at the longest suffix that is.
                next += 1;
            }
        }
        let mut bits = 0.0f64;
        for &at in positions.iter() {
            bits -= price[at as usize].log2();
        }
        let h = bits / positions.len() as f64;
        let coverage = seen as f64 / positions.len() as f64;
        println!("ENTROPY|{order}|{h:.4}|{coverage:.4}|{}|measured|{train_sha}|{eval_sha}", positions.len());
        println!(
            "TABLE|k {order}|contexts {}|positions {}|priced from a context {seen}|measured",
            train_positions.len(),
            positions.len()
        );
    }
}
