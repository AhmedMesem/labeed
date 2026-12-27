//! What the table holds, and which encoding.

use rutrix::hex::{Counter, Pack, Packed, STREAM_ORDER};

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train = read(flags.need("train")?)?;
    let order = flags.number("order", STREAM_ORDER)?;
    let cells = flags.number("cells", 8 << 20)?;
    let encoding = flags.value("encoding").unwrap_or("safe");
    let pack = match encoding {
        "safe" => Pack::safe(),
        "counts" => Pack::known_register(),
        other => return Err(format!("there is no encoding called {other}; safe or counts")),
    };
    let mut counter = Counter::new(order, cells);
    for byte in train.iter() {
        counter.observe(*byte);
    }
    let mut observations = 0u64;
    let mut symbols = 0usize;
    for (_, row) in counter.fine_rows() {
        symbols += row.len();
        observations += row.iter().map(|(_, seen)| u64::from(*seen)).sum::<u64>();
    }
    let packed = Packed::build(&counter, pack);
    say!("TABLE|order {order}|encoding {encoding}|{} contexts|{symbols} symbols|{observations} observations|{cells} cells at most|measured", counter.contexts());
    say!(
        "PACKED|encoding {encoding}|{} contexts|{} entries|{} bytes|measured",
        packed.contexts(),
        packed.entries(),
        packed.size()
    );
    Ok(counter.contexts() > 0 && packed.contexts() > 0)
}
