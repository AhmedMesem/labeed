//! The counter's size frontier: what the table holds, and what it reads when it holds less.
//!
//! ```text
//! TRAIN=... TEST=... cargo run --release --bin frontier
//! TRAIN=... TEST=... PACKS=64:8:0:1,32:8:4:2 cargo run --release --bin frontier
//! ```
//!
//! Every line is a pair: the bytes the encoded table holds and the bits a byte it reads on a
//! document it never counted. A bits figure without the bytes beside it is not a result.

use rutrix::hex::{noise_gate, Counter, Pack, Packed, STREAM_ORDER};

fn main() {
    let path = |name: &str, fallback: &str| -> String {
        std::env::var(name).unwrap_or_else(|_| fallback.to_string())
    };
    let train = std::fs::read(path("TRAIN", "/downloads/arabic_train_clean.txt")).expect("train");
    let test = std::fs::read(path("TEST", "/downloads/arabic_test_clean.txt")).expect("test");
    let order: usize = std::env::var("ORDER").ok().and_then(|v| v.parse().ok()).unwrap_or(STREAM_ORDER);
    let mut counter = Counter::new(order, 4 << 20);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    // What the hashed table is made of, so the frontier can be read against it: rows are most of
    // the table, so the number of rows and how often each was seen is the thing to know first.
    let mut by_total = [0usize; 6];
    let mut entries = 0usize;
    let mut symbols_by_row = [0usize; 5];
    for (_, row) in counter.fine_rows() {
        let total: u32 = row.iter().map(|(_, seen)| *seen).sum();
        entries += row.len();
        by_total[match total {
            1 => 0,
            2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            9..=16 => 4,
            _ => 5,
        }] += 1;
        symbols_by_row[match row.len() {
            1 => 0,
            2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            _ => 4,
        }] += 1;
    }
    let coarse_rows = counter.coarse_rows().count();
    let coarse_entries: usize = counter.coarse_rows().map(|(_, row)| row.len()).sum();
    println!(
        "STATS|{} bytes trained|{} bytes priced|order {order}|{} contexts|{entries} entries|{} coarse rows|{coarse_entries} coarse entries|{} bytes held (hashed)|measured",
        train.len(),
        test.len(),
        counter.contexts(),
        coarse_rows,
        counter.held()
    );
    println!(
        "STATS|rows by total|1: {}|2: {}|3-4: {}|5-8: {}|9-16: {}|17+: {}|measured",
        by_total[0], by_total[1], by_total[2], by_total[3], by_total[4], by_total[5]
    );
    println!(
        "STATS|rows by symbols|1: {}|2: {}|3-4: {}|5-8: {}|9+: {}|measured",
        symbols_by_row[0], symbols_by_row[1], symbols_by_row[2], symbols_by_row[3], symbols_by_row[4]
    );

    let packs: Vec<Pack> = match std::env::var("PACKS") {
        Ok(list) => list
            .split(',')
            .filter_map(|item| {
                let parts: Vec<u32> = item.split(':').filter_map(|v| v.parse().ok()).collect();
                (parts.len() >= 4).then(|| {
                    let mut pack = Pack::new(parts[0], parts[1], parts[2] as usize, parts[3]);
                    if parts.len() >= 5 {
                        pack = pack.with_total(parts[4]);
                    }
                    if parts.len() >= 6 {
                        pack = pack.with_excess(parts[5]);
                    }
                    pack
                })
            })
            .collect(),
        Err(_) => vec![Pack::default()],
    };
    for pack in packs {
        let mut packed = Packed::build(&counter, pack);
        if std::env::var("DAG").is_ok() {
            let (rows, distinct, bytes) = packed.deduplicated();
            println!(
                "DAG|key {}|count {}|tail {}|min {}|total {}|excess {}|{rows} rows|{distinct} distinct bodies|{bytes} bytes if shared|{} bytes as stored|measured",
                pack.key_bits,
                pack.count_bits,
                pack.tail,
                pack.min_total,
                pack.total_bits,
                pack.excess_bits,
                packed.size()
            );
        }
        if std::env::var("MISS").is_ok() {
            let (held, held_count, missing, missing_count) = packed.held_out_split(&test);
            println!(
                "MISS|key {}|count {}|tail {}|min {}|total {}|held rows: {held_count} positions, {held:.4} bits|missing rows: {missing_count} positions, {missing:.4} bits|{:.4} bits a position held|{:.4} bits a position missing|measured",
                pack.key_bits,
                pack.count_bits,
                pack.tail,
                pack.min_total,
                pack.total_bits,
                held / held_count.max(1) as f64,
                missing / missing_count.max(1) as f64
            );
        }
        let (bits, worst, checked) = packed.held_out(&test);
        let (gate, unigram) = noise_gate(pack);
        println!(
            "FRONTIER|key {}|count {}|tail {}|min {}|total {}|excess {}|{} contexts|{} entries|{} coarse rows|{} coarse entries|{} bytes|{:.4} bits a byte|sums to 1 within {:.1e} on {checked}|gate {gate:.4} against {unigram:.4}|measured",
            pack.key_bits,
            pack.count_bits,
            pack.tail,
            pack.min_total,
            pack.total_bits,
            pack.excess_bits,
            packed.contexts(),
            packed.entries(),
            packed.coarse_rows(),
            packed.coarse_entries(),
            packed.size(),
            bits,
            worst
        );
    }
}
