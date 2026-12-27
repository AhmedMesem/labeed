//! The model's own output, position by position.

use rutrix::hex::{Counter, STREAM_ORDER};

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train = read(flags.need("train")?)?;
    let input = read(flags.need("input")?)?;
    let order = flags.number("order", STREAM_ORDER)?;
    let cells = flags.number("cells", 8 << 20)?;
    let top = flags.number("top", 1)?;
    let mut counter = Counter::new(order, cells);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    let mut worst = 0f64;
    let mut bits = 0f64;
    for (at, byte) in input.iter().enumerate() {
        let mut distribution: Vec<(f64, u8)> = (0..=255u8).map(|symbol| ((-counter.cost(symbol).fine).exp2(), symbol)).collect();
        distribution.sort_by(|one, other| other.0.partial_cmp(&one.0).unwrap_or(std::cmp::Ordering::Equal));
        worst = worst.max((distribution.iter().map(|(share, _)| share).sum::<f64>() - 1.0).abs());
        let guess = distribution[0].1;
        let shown: Vec<String> = distribution
            .iter()
            .take(top.max(1))
            .map(|(share, symbol)| format!("{}:{share:.4}", escape(*symbol)))
            .collect();
        say!("POS|{at}|{}|cost {:.4}|guess {}|{}|measured", escape(*byte), counter.cost(*byte).fine, escape(guess), shown.join(" "));
        bits += counter.observe(*byte).fine;
    }
    say!("TOTAL|{} bytes|{:.4} bits a byte|sums to 1 within {worst:.1e}|measured", input.len(), bits / input.len().max(1) as f64);
    Ok(worst < 1e-9)
}

/// A byte as it can be read in a diff: printable ASCII as itself, anything else as its hex.
fn escape(byte: u8) -> String {
    if (0x20..0x7f).contains(&byte) {
        format!("'{}'", byte as char)
    } else {
        format!("\\x{byte:02x}")
    }
}
