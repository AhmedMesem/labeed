//! The counter's numbers on a document it never counted.

use rutrix::hex::{Counter, STREAM_ORDER};

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train = read(flags.need("train")?)?;
    let test = read(flags.need("test")?)?;
    let wiki = flags.value("wiki").map(read).transpose()?;
    let order = flags.number("order", STREAM_ORDER)?;
    let cells = flags.number("cells", 8 << 20)?;
    let frozen = flags.switch("frozen");
    let mode = if frozen { "frozen" } else { "adapting" };

    let mut counter = Counter::new(order, cells);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    let contexts = counter.contexts();
    let held = counter.held();
    say!("TABLE|order {order}|{contexts} contexts|{held} bytes held|measured");

    let mut claims = true;
    for (name, document) in [("test", Some(&test)), ("wiki", wiki.as_ref())] {
        let Some(document) = document else { continue };
        // Each document is read by its own counter: a counter that has read the test document has
        // counted it, and pricing the second document with it would be pricing text it has seen.
        let mut counter = Counter::new(order, cells);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let mut bits = 0f64;
        let mut worst = 0f64;
        let mut checked = 0usize;
        let mut positions = 0usize;
        for byte in document.iter() {
            if positions % 64 == 0 {
                let total: f64 = (0..=255u8).map(|symbol| (-counter.cost(symbol).fine).exp2()).sum();
                worst = worst.max((total - 1.0).abs());
                checked += 1;
            }
            let cost = if frozen { counter.read(*byte) } else { counter.observe(*byte) };
            bits += cost.fine;
            positions += 1;
        }
        let bits = bits / positions.max(1) as f64;
        say!(
            "BITS|{name}|{mode}|{bits:.4} bits a byte|sums to 1 within {worst:.1e} on {checked} positions|{positions} bytes|measured"
        );
        claims &= worst < 1e-9;
    }
    Ok(claims)
}
