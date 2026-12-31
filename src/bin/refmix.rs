//! **A plain count on our own alphabet, so the table has a row between bzip2 and the log.**
//!
//! The model reads text as symbols on an alphabet of 28 and is priced in bits a position. Every compressor we compared
//! it with is priced on bytes, and a byte alphabet is not this one, so there was no row for "what a plain count of the
//! same symbols reaches". This is that row: a mixture of context models, orders 0 to `ORDERS`, each counting the symbols
//! seen after the same context so far, mixed in the probability domain with weights that learn online.
//!
//! Nothing leaks: every position is predicted from the counts before it and counted after it, so the whole slice can be
//! priced. `WARM=n` prices only the positions after the first `n`, which is the stricter reading and the one to quote
//! when the question is how the model does on text it has not counted yet.
//!
//! ```text
//! EVAL=/downloads/moby-squeezed.txt EVAL_CHARS=1192560 ORDERS=6 WARM=0 cargo run --release --bin refmix
//! ```

/// **The table's size, and the one value here no run has picked.** `1 << 22` is 4,194,304 slots, which is 4,194,304
/// keys of eight bytes and the same number of counts of four: 50 MB a table, times one per order. **The run that decides
/// it is the engine's memory ceiling** (`todo-01M9Q0M2ZTF6RHQJPP4E7BTM6M`), and until that run the number is an
/// assumption and not a measurement.
const SLOTS: usize = 1 << 22;
/// **The empty slot's mark**, and not a quantity: a key of all ones is a slot nothing has written.
const EMPTY: u64 = u64::MAX;
/// **The hash's multiplier**, and not a quantity: the odd constant that spreads a key over the table.
const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;

/// One open-addressed table of counts: a key is either a context's own total or one context-and-symbol count, told
/// apart by the top bits of the key.
struct Counts {
    keys: Vec<u64>,
    vals: Vec<u32>,
}

impl Counts {
    fn new() -> Self {
        Counts { keys: vec![EMPTY; SLOTS], vals: vec![0; SLOTS] }
    }

    #[inline]
    fn home(&self, key: u64) -> usize {
        let mut h = key.wrapping_mul(GOLD);
        h ^= h >> 31;
        (h as usize) & (SLOTS - 1)
    }

    #[inline]
    fn get(&self, key: u64) -> u32 {
        let mut at = self.home(key);
        loop {
            if self.keys[at] == key {
                return self.vals[at];
            }
            if self.keys[at] == EMPTY {
                return 0;
            }
            at = (at + 1) & (SLOTS - 1);
        }
    }

    #[inline]
    fn bump(&mut self, key: u64) {
        let mut at = self.home(key);
        loop {
            if self.keys[at] == key {
                self.vals[at] = self.vals[at].saturating_add(1);
                return;
            }
            if self.keys[at] == EMPTY {
                self.keys[at] = key;
                self.vals[at] = 1;
                return;
            }
            at = (at + 1) & (SLOTS - 1);
        }
    }
}

fn number(name: &str, fallback: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn main() {
    let path = labeed::knobs::path_of("EVAL", "corpus/eval.txt");
    let take = number("EVAL_CHARS", 1_192_560);
    let orders = number("ORDERS", 6).max(1);
    let warm = number("WARM", 0);
    let alpha = std::env::var("ALPHA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.15f64);
    let step = std::env::var("STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02f64);

    let text: Vec<char> = std::fs::read_to_string(&path).unwrap_or_default().chars().take(take).collect();
    let mut table_chars: Vec<char> = text.clone();
    table_chars.sort_unstable();
    table_chars.dedup();
    let alphabet = table_chars.len();
    let symbols: Vec<usize> = text
        .iter()
        .map(|c| table_chars.binary_search(c).unwrap_or(alphabet.saturating_sub(1)))
        .collect();
    println!(
        "REF|file {path}|chars {}|alphabet {alphabet}|orders {orders}|warm {warm}|alpha {alpha}|step {step}|measured",
        symbols.len()
    );

    let mut counts: Vec<Counts> = (0..=orders).map(|_| Counts::new()).collect();
    let mut weights = vec![1.0f64; orders + 1];
    let mut bits = 0.0f64;
    let mut counted = 0usize;
    let mut hist: Vec<usize> = Vec::with_capacity(orders);

    for (at, &symbol) in symbols.iter().enumerate() {
        // **The context of every order, hashed from the symbols before this one.** Order 0 has no context and is the
        // unigram, which is also the floor the higher orders escape to.
        let mut context = vec![0u64; orders + 1];
        for order in 1..=orders {
            if hist.len() < order {
                context[order] = u64::MAX - order as u64;
                continue;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ order as u64;
            for &symbol in hist[hist.len() - order..].iter() {
                h ^= symbol as u64 + 0x100;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            context[order] = h;
        }

        let mut predicted = vec![0.0f64; orders + 1];
        for order in 0..=orders {
            let total = counts[order].get(context[order]) as f64;
            let seen = counts[order].get(context[order] ^ ((symbol as u64 + 1).wrapping_mul(GOLD))) as f64;
            predicted[order] = (seen + alpha) / (total + alpha * alphabet as f64);
        }

        if at >= warm {
            let norm: f64 = weights.iter().sum();
            let mixed: f64 = (0..=orders).map(|order| weights[order] * predicted[order]).sum::<f64>() / norm;
            bits -= mixed.max(1e-12).log2();
            counted += 1;
            for order in 0..=orders {
                weights[order] *= 1.0 + step * (predicted[order] / mixed - 1.0);
                weights[order] = weights[order].max(1e-6);
            }
            if counted % 200_000 == 0 {
                let share: Vec<String> = weights.iter().map(|w| format!("{w:.3}")).collect();
                println!(
                    "REFAT|at {at}|bits per position {:.4}|counted {counted}|weights {}|measured",
                    bits / counted as f64,
                    share.join(",")
                );
            }
        }

        for order in 0..=orders {
            counts[order].bump(context[order]);
            counts[order].bump(context[order] ^ ((symbol as u64 + 1).wrapping_mul(GOLD)));
        }
        hist.push(symbol);
        if hist.len() > orders {
            hist.remove(0);
        }
    }

    println!(
        "REFP|bits per position {:.4}|positions {counted}|alphabet {alphabet}|orders {orders}|warm {warm}|measured",
        bits / counted.max(1) as f64
    );
}
