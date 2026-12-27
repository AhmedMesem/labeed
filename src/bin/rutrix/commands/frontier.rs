//! The counter's size frontier, as a command: what the table holds, and what it reads when it holds
//! less. This is the harness that measured the frontier binary, kept line for line.

use rutrix::hex::{noise_gate, Counter, Pack, Packed, STREAM_ORDER};

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train = read(flags.need("train")?)?;
    let test = read(flags.need("test")?)?;
    let order = flags.number("order", STREAM_ORDER)?;
    let packs_flag = flags.value("packs").map(|value| value.to_string());
    let dag = flags.switch("dag");
    let miss = flags.switch("miss");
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
    say!(
        "STATS|{} bytes trained|{} bytes priced|order {order}|{} contexts|{entries} entries|{} coarse rows|{coarse_entries} coarse entries|{} bytes held (hashed)|measured",
        train.len(),
        test.len(),
        counter.contexts(),
        coarse_rows,
        counter.held()
    );
    say!(
        "STATS|rows by total|1: {}|2: {}|3-4: {}|5-8: {}|9-16: {}|17+: {}|measured",
        by_total[0], by_total[1], by_total[2], by_total[3], by_total[4], by_total[5]
    );
    say!(
        "STATS|rows by symbols|1: {}|2: {}|3-4: {}|5-8: {}|9+: {}|measured",
        symbols_by_row[0], symbols_by_row[1], symbols_by_row[2], symbols_by_row[3], symbols_by_row[4]
    );

    let packs: Vec<Pack> = match packs_flag.clone() {
        // The flag is the list the binary read out of PACKS; absent means the default pack.
        Some(list) => list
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
        None => vec![Pack::default()],
    };
    for pack in packs {
        let mut packed = Packed::build(&counter, pack);
        if dag {
            let (rows, distinct, bytes) = packed.deduplicated();
            say!(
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
        if miss {
            let (held, held_count, missing, missing_count) = packed.held_out_split(&test);
            say!(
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
        say!(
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
    Ok(true)
}
