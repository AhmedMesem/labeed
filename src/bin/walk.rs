//! The same text priced by the two walks: one that counts what it reads and one that does not.

use rutrix::hex::{Counter, Pack, Packed};

fn build(train: &[u8], order: usize) -> Counter {
    let mut counter = Counter::new(order, 8 << 20);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    counter.prune_to_pay(train);
    counter
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut train_path, mut doc_path) = (String::new(), String::new());
    let mut order = 6usize;
    let mut limit = 10_000usize;
    let mut at = 0;
    while at < args.len() {
        match args[at].as_str() {
            "--train" => { train_path = args[at + 1].clone(); at += 2; }
            "--doc" => { doc_path = args[at + 1].clone(); at += 2; }
            "--order" => { order = args[at + 1].parse().map_err(|_| "order")?; at += 2; }
            "--limit" => { limit = args[at + 1].parse().map_err(|_| "limit")?; at += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let train = std::fs::read(&train_path).map_err(|e| format!("{e}"))?;
    let document = std::fs::read(&doc_path).map_err(|e| format!("{e}"))?;
    let text = &document[..limit.min(document.len())];

    let mut adapting = build(&train, order);
    let mut frozen = build(&train, order);
    let mut packed = Packed::build(&build(&train, order), Pack::safe());
    let (adapting_sum, frozen_sum, packed_sum) = (0f64, 0f64, 0f64);
    let mut sums = (adapting_sum, frozen_sum, packed_sum);
    for (index, byte) in text.iter().enumerate() {
        let a = adapting.observe(*byte).fine;
        let f = frozen.read(*byte).fine;
        let p = packed.read(*byte).fine;
        sums.0 += a;
        sums.1 += f;
        sums.2 += p;
        if index < 10 || index % 1000 == 0 {
            println!("BYTE|{index}|adapting {a:.4}|frozen {f:.4}|pack {p:.4}|measured");
        }
    }
    let n = text.len() as f64;
    println!(
        "MEAN|{} bytes|adapting {:.4} bits a byte|frozen {:.4}|pack {:.4}|measured",
        text.len(),
        sums.0 / n,
        sums.1 / n,
        sums.2 / n
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::build;

    /// The frozen walk prices the same context the same way twice, and the adapting walk ends
    /// below it because it counts what it reads. The exact number is the binary's own arithmetic
    /// and a change to it has to be a change that moves the note.
    #[test]
    fn the_frozen_walk_holds_and_the_adapting_walk_learns() {
        let train = b"the quick brown fox jumps over the lazy dog. ".repeat(3);
        let text = b"the quick brown fox. ".repeat(2);
        let mut adapting = build(&train, 4);
        let mut frozen = build(&train, 4);
        let (mut a, mut f) = (0f64, 0f64);
        for byte in text.iter() {
            a += adapting.observe(*byte).fine;
            f += frozen.read(*byte).fine;
        }
        let per = f / text.len() as f64;
        println!("TESTWALK|{per:.6}");
        assert!((per - 0.939261).abs() < 1e-6);
        assert!(a < f, "adapting {a} should end below frozen {f}");
        let mut again = build(&train, 4);
        let mut twice = build(&train, 4);
        for byte in text.iter() {
            assert!((again.read(*byte).fine - twice.read(*byte).fine).abs() < 1e-12);
        }
    }
}
