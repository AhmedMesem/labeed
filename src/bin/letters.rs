//! Per-letter statistics on the training text: how many rows end in each byte, and what those rows
//! earn over the level below. The build-time rule criterion has to discriminate between letters, so
//! this prints what it would be reading.

use rutrix::hex::{Counter, Pack, Packed};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut train_path = String::new();
    let mut at = 0;
    while at < args.len() {
        match args[at].as_str() {
            "--train" => { train_path = args[at + 1].clone(); at += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let train = std::fs::read(&train_path).map_err(|e| format!("{e}"))?;
    let mut counter = Counter::new(6, 8 << 20);
    assert!(counter.fill(&train));
    let contexts = counter.contexts();
    let packed = Packed::build(&counter, Pack::safe()).size();
    let threshold = 8.0 * packed as f64 / contexts as f64;
    let earnings = counter.contributions(&train);
    let mut rows = [0usize; 256];
    let mut bits = [0f64; 256];
    let mut above = [0usize; 256];
    for (key, _) in counter.fine_rows() {
        let letter = usize::from((key % 257) as u8);
        rows[letter] += 1;
        let earned = earnings.get(&key).copied().unwrap_or(0.0);
        bits[letter] += earned;
        if earned >= threshold {
            above[letter] += 1;
        }
    }
    println!("THRESHOLD|{threshold:.2} bits a context|{contexts} contexts|V {packed}|measured");
    for letter in 0..256 {
        if rows[letter] == 0 {
            continue;
        }
        println!(
            "LETTER|{letter}|{} rows|mean {:.1} bits|{} above the threshold, {:.1}%|measured",
            rows[letter],
            bits[letter] / rows[letter] as f64,
            above[letter],
            100.0 * above[letter] as f64 / rows[letter] as f64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rutrix::hex::{Counter, Pack, Packed};

    /// The threshold is the table's bytes spread over its contexts, and the rows a letter ends are
    /// counted from the table itself.
    #[test]
    fn the_threshold_is_the_table_spread_over_its_contexts() {
        let train = b"the quick brown fox jumps over the lazy dog. ".repeat(3);
        let mut counter = Counter::new(4, 8 << 20);
        assert!(counter.fill(&train));
        let contexts = counter.contexts();
        let packed = Packed::build(&counter, Pack::safe()).size();
        let threshold = 8.0 * packed as f64 / contexts as f64;
        println!("TESTLETTERS|{contexts}|{packed}|{threshold:.6}");
        assert_eq!(contexts, 47);
        assert_eq!(packed, 2606);
        assert!((threshold - 443.574468).abs() < 1e-6);
    }
}
