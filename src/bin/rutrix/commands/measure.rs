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
    // The dial on the weight a row gives its own counts, and how far it moves per bit of the position
    // just priced. One is the discount as it stands; 1.8 is inside the flat region the held-out text
    // wants, which the counter's own note records.
    let dial = real(flags, "dial", 1.0)?;
    let rate = real(flags, "dial-rate", 0.0)?;
    // A row's weight on the level below, taken from the Dirichlet shape rather than from the
    // discount, scaled by one constant and optionally fitted per position.
    let shape = flags.number("shape", 0)?;
    if shape > 1 {
        return Err(format!(
            "there is no shape {shape}: zero is the discount as it stands, one is the Dirichlet shape"
        ));
    }
    let shape = shape as u8;
    let constant = real(flags, "shape-c", 1.5403)?;
    let shape_rate = real(flags, "shape-rate", 0.0)?;
    // Prune the contexts that earn less than the bits they occupy. `--prune` uses the threshold the
    // packed table's own arithmetic gives; `--prune-at N` sets it in bits a context, which is what
    // makes the sweep and the empty table reproducible from the command line rather than from a
    // binary that lives outside the tree.
    let pruning = flags.switch("prune");
    let prune_at = match flags.value("prune-at") {
        Some(text) => Some(text.parse::<f64>().map_err(|_| format!("prune-at is not a number: {text}"))?),
        None => None,
    };
    let prune = |counter: &mut Counter| -> (usize, f64) {
        match prune_at {
            Some(bits) => (counter.prune(&train, bits), bits),
            None => counter.prune_to_pay(&train),
        }
    };

    let mut counter = Counter::new(order, cells)
        .with_dial(dial, rate)
        .with_shape(shape, constant, shape_rate);
    // The table from a sort over the contexts rather than a hash of every window: the same table,
    // and the incremental walk is what runs when the sort cannot answer for this counter.
    if !counter.fill(&train) {
        for byte in train.iter() {
            counter.observe(*byte);
        }
    }
    let contexts = counter.contexts();
    let held = counter.held();
    say!("TABLE|order {order}|{contexts} contexts|{held} bytes held|measured");
    if pruning || prune_at.is_some() {
        let (gone, bits) = prune(&mut counter);
        let packed = rutrix::hex::Packed::build(&counter, rutrix::hex::Pack::safe()).size();
        say!("PRUNE|{gone} of {contexts} contexts dropped|threshold {bits:.1} bits a context|V {packed} bytes|measured");
    }

    let mut claims = true;
    for (name, document) in [("test", Some(&test)), ("wiki", wiki.as_ref())] {
        let Some(document) = document else { continue };
        // Each document is read by its own counter: a counter that has read the test document has
        // counted it, and pricing the second document with it would be pricing text it has seen.
        let mut counter = Counter::new(order, cells)
            .with_dial(dial, rate)
            .with_shape(shape, constant, shape_rate);
        if !counter.fill(&train) {
            for byte in train.iter() {
                counter.observe(*byte);
            }
        }
        if pruning || prune_at.is_some() {
            prune(&mut counter);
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
            "BITS|{name}|{mode}|{bits:.4} bits a byte|dial {:.3}|shape {} c {:.4}|sums to 1 within {worst:.1e} on {checked} positions|{positions} bytes|measured",
            counter.dial(),
            shape,
            counter.shape_constant()
        );
        claims &= worst < 1e-9;
    }
    Ok(claims)
}

fn real(flags: &Flags, name: &str, fallback: f64) -> Result<f64, String> {
    match flags.value(name) {
        Some(text) => text.parse().map_err(|_| format!("{name} is not a number: {text}")),
        None => Ok(fallback),
    }
}
