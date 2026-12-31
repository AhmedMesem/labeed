//! **The variables the run reads, priced by the tree.** `hier matrix` prints one row for every key in `KNOBS`: what it
//! is now, a value that turns its path on, and what that value moves in the shape a run builds - `k` in cells, `k active`
//! in cells, and `V` in bytes.
//!
//! **Nothing here is a second copy of a number.** The keys are the macro's own table, the shape is `Weights::zeros` built
//! again with one key moved, and `V` is `Weights::store_bytes` - the same function the `J` line reads, so the two cannot
//! disagree about what a byte is. A row whose three differences are zero is a key that is not in the shape path; it is
//! printed and not dropped, because a key missing from the table reads as a key that moves nothing.
//!
//! **Anything generated is printed, not saved.** This tool had a `MATRIX.md` beside it for one evening: the table was
//! written once, its `LAMBDA` row already disagreed with the tool's own, and it carried a section the tool did not print.
//! A file that says it is a program's output and is not is worse than no file, because a reader checks neither. The
//! matrix is a command, and the command is the only copy.
//!
//! **The probe runs in a child process.** `share`, `tied` and the JEPA mode are read once into a `OnceLock`, so a second
//! walk in the same process answers with the first one's answer and every key behind a cached switch would print a zero
//! it did not earn. `hier matrix` runs itself, `hier matrix shape`, once a key, and reads the one line it prints.

use std::process::Command;

use super::{KNOBS, Weights, dormant, number, real};

/// **One shape, counted.** The three numbers the table differences: the cells the walk carries, the cells the forward
/// reads, and the store in bytes.
struct Shape {
    k: usize,
    active: usize,
    v: usize,
}

/// **One line of the table.** The three differences as text, because a key that was not built prints a dash and not a
/// zero: a zero is the claim that the key moves nothing, and only a shape that was built can make it.
struct Row {
    key: String,
    current: String,
    value: String,
    dk: String,
    dactive: String,
    dv: String,
    moved: bool,
    bytes: usize,
    cells: usize,
}

/// **The shape a run of this environment builds**, at the alphabet, depth and word length it was handed. `Weights::zeros`
/// is the builder a run calls, so the count is the count a run carries and not a second model of it.
fn shape_of(alphabet: usize, d: usize, max_len: usize) -> Shape {
    let w = Weights::zeros(alphabet, d, max_len);
    let k: usize = w.fields().iter().map(|field| field.len()).sum();
    Shape { k, active: k - dormant(&w), v: w.store_bytes() }
}

/// The line the child prints, and the only thing the parent reads.
fn shape_line(alphabet: usize, d: usize, max_len: usize) -> String {
    let shape = shape_of(alphabet, d, max_len);
    format!(
        "SHAPE|A {alphabet}|d {d}|maxlen {max_len}|k {}|k active {}|V {} bytes|measured",
        shape.k, shape.active, shape.v
    )
}

/// **The three counts, read back out of that line.** A field that does not parse is a shape that was not built, and the
/// row says so rather than printing a zero: a zero here means the key moves nothing, which is a claim.
fn read_shape(text: &str) -> Option<Shape> {
    let mut k = None;
    let mut active = None;
    let mut v = None;
    for field in text.trim().split('|') {
        let count = |prefix: &str| {
            field.strip_prefix(prefix).and_then(|rest| rest.split_whitespace().next()).and_then(|number| number.parse::<usize>().ok())
        };
        // **`k active` before `k`.** The two names differ by a space, and a reader that matched the shorter one first
        // would parse the word `active` as the count and report a shape that was never built.
        if let Some(count) = count("k active ") {
            active = Some(count);
        } else if let Some(count) = count("k ") {
            k = Some(count);
        } else if let Some(count) = count("V ") {
            v = Some(count);
        }
    }
    Some(Shape { k: k?, active: active?, v: v? })
}

/// **The shape with one key moved.** The child is this binary, so the key is read through the same `number`, `real` and
/// `on` a run reads it through - a probe that re-implemented the reader would be measuring the probe.
fn probe(key: &str, value: &str) -> Option<Shape> {
    let exe = std::env::current_exe().ok()?;
    let out = Command::new(exe).args(["matrix", "shape"]).env(key, value).output().ok()?;
    if !out.status.success() {
        return None;
    }
    read_shape(&String::from_utf8_lossy(&out.stdout))
}

/// **A value that turns a path on**, from the declared fallback alone: a count one higher, a real that is zero set to
/// one and any other real doubled, and anything that is not a number set to `1`. The rule is printed with the table so a
/// reader can judge a row instead of trusting it.
fn probe_value(default: &str) -> String {
    if let Ok(count) = default.parse::<usize>() {
        return (count + 1).to_string();
    }
    if let Ok(real) = default.parse::<f64>() {
        return if real == 0.0 { "1".to_string() } else { format!("{}", real * 2.0) };
    }
    "1".to_string()
}

/// The value the key carries now: the environment's, or the fallback its declaration names.
fn now(key: &str, default: &str) -> String {
    match std::env::var(key) {
        Ok(value) if !value.is_empty() => value,
        _ => default.to_string(),
    }
}

/// The difference as a signed number, because a key that lowers `k` is a key that lowers `k`.
fn delta(after: usize, before: usize) -> String {
    if after == before { "0".to_string() } else { format!("{:+}", after as i64 - before as i64) }
}

/// **The table, and the price it is read at.** `V` is `8` bytes for every cell no quantizer touched plus the values and
/// the scales a quantizer wrote, which is `store_bytes` and is the field `J` is charged on: `J = H*N + 8*V`.
pub fn run(alphabet: usize) {
    let d = number("D");
    let max_len = number("MAXLEN");
    if std::env::args().nth(2).as_deref() == Some("shape") {
        println!("{}", shape_line(alphabet, d, max_len));
        return;
    }
    let base = shape_of(alphabet, d, max_len);
    let loose: usize = {
        let w = Weights::zeros(alphabet, d, max_len);
        w.fields_ref().iter().filter(|field| field.packed.is_none()).map(|field| field.data.len()).sum()
    };
    let (_, values, scales, _) = Weights::zeros(alphabet, d, max_len).packed_size();
    println!("# The variables the run reads, priced by the tree");
    println!();
    println!(
        "`cargo run --release --bin hier matrix` — A {alphabet} · D {d} · MAXLEN {max_len} · k {} cell · k active {} cell · V {} byte",
        base.k, base.active, base.v
    );
    println!();
    println!("The line that built it, so the table is re-runnable: ");
    println!();
    println!("```");
    println!(
        "ALPHABET={alphabet} D={} FF={} MAXLEN={} CONV={} GATE={} SHARE={} LAYERS={} RELBIAS={} SPAN={} JEPA={} LAMBDA={}",
        number("D"),
        number("FF"),
        number("MAXLEN"),
        number("CONV"),
        number("GATE"),
        number("SHARE"),
        number("LAYERS"),
        number("RELBIAS"),
        number("SPAN"),
        number("JEPA"),
        real("LAMBDA")
    );
    println!("```");
    println!();
    println!(
        "The price, once: `V = 8·loose_cells + packed_values + packed_scales = 8·{loose} + {values} + {scales} = {} byte`, which is `Weights::store_bytes` — the field `J = H*N + 8*V` is charged on. A quantized field is `6` bits a cell plus a `64`-bit scale a group, and the shape path is priced before a quantizer runs.",
        base.v
    );
    println!();
    println!("The probe: a count one higher, a real that is zero set to `1` and any other real doubled, anything else `1`. Each row is a child process, so a key behind a `OnceLock` is read fresh.");
    println!();
    println!("| key | now | probe | Δk cell | Δk active cell | ΔV byte | price |");
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    let mut rows: Vec<Row> = Vec::new();
    for (key, default) in KNOBS {
        let value = probe_value(default);
        let after = probe(key, &value);
        rows.push(match &after {
            Some(after) => Row {
                moved: after.k != base.k || after.active != base.active || after.v != base.v,
                bytes: after.v.abs_diff(base.v),
                cells: after.k.abs_diff(base.k),
                dk: delta(after.k, base.k),
                dactive: delta(after.active, base.active),
                dv: delta(after.v, base.v),
                key: (*key).to_string(),
                current: now(key, default),
                value,
            },
            None => Row {
                moved: false,
                bytes: 0,
                cells: 0,
                dk: "—".to_string(),
                dactive: "—".to_string(),
                dv: "—".to_string(),
                key: (*key).to_string(),
                current: now(key, default),
                value,
            },
        });
    }
    // **The keys that move the shape first, and the largest move first inside them.** The rest keep the declaration
    // order of the table, so two runs of the same tree print the same file.
    rows.sort_by(|a, b| b.moved.cmp(&a.moved).then(b.bytes.cmp(&a.bytes)).then(b.cells.cmp(&a.cells)).then(a.key.cmp(&b.key)));
    for row in &rows {
        let Row { key, current, value, dk, dactive, dv, .. } = row;
        println!("| `{key}` | `{current}` | `{value}` | {dk} | {dactive} | {dv} | 8 B/cell |");
    }
    println!();
    println!("A key that is only read behind another key's switch prints a zero here, because this table moves one key at a time: `SPAN` is read only when `RELBIAS` is on, so `SPAN` at `RELBIAS=0` moves nothing and the interaction is not in this table.");
    println!();
    println!("A `ΔV` of `0` with a `Δk` of `0` is a key the shape path does not read. It is not a key that does nothing: the price path, the text and the optimiser read keys the shape does not, and this table prices the shape.");
    ladder(alphabet, d, max_len);
}

/// **The alphabet, priced as a ladder.** `hier matrix 95 256` prices two alphabets against each other: a text of `95`
/// symbols and a byte of `256` are one model with one counter and one `J`, and the only thing that changes is the two
/// tables that are a row a symbol - `embed` and `head` - so the difference is `2*d` cells a symbol and it is the whole
/// cost of carrying a wider medium.
///
/// **The cost is the tree's and the gain is not.** `8*ΔV` bits is the store's price, and it pays for itself when
/// `ΔH > 8*ΔV/N`, which is `N > 8*ΔV/ΔH`; `N` and `ΔH` are a run's two numbers and neither is in the tree, so the
/// column stops at bits and the inequality is printed with the two names still in it. A break-even `N` here would be a
/// number with no run behind it.
fn ladder(first: usize, d: usize, max_len: usize) {
    let mut alphabets: Vec<usize> = vec![first];
    for argument in std::env::args().skip(2) {
        if let Ok(alphabet) = argument.parse::<usize>()
            && alphabet > 1
            && !alphabets.contains(&alphabet)
        {
            alphabets.push(alphabet);
        }
    }
    // **The ladder is the default and not an argument.** A section a reader has to know to ask for is a section that is
    // not there: the file this used to live in printed these three rows and the tool printed none of them, which is how
    // a document and its program start disagreeing. `95` is a text's symbols and `256` is a byte's, and both are priced
    // against whatever the run's own alphabet is; an argument on the command line is still read and still deduplicated.
    for alphabet in [95usize, 256] {
        if !alphabets.contains(&alphabet) {
            alphabets.push(alphabet);
        }
    }
    let base = shape_of(alphabets[0], d, max_len);
    println!();
    println!("## The alphabet, priced");
    println!();
    println!("| A | k cell | k active cell | V byte | Δk cell | ΔV byte | 8·ΔV bit | 8·ΔV/N bit a position |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- |");
    for &alphabet in &alphabets {
        let shape = shape_of(alphabet, d, max_len);
        println!(
            "| {alphabet} | {} | {} | {} | {} | {} | {} | {} |",
            shape.k,
            shape.active,
            shape.v,
            delta(shape.k, base.k),
            delta(shape.v, base.v),
            delta(shape.v * 8, base.v * 8),
            format!("{}/N", delta(shape.v * 8, base.v * 8)).replace('+', "")
        );
    }
    println!();
    println!("`8·ΔV` is the store's cost in bits and it is the tree's: `store_bytes` is the field `J = H*N + 8*V` is charged on. It pays for itself when `ΔH > 8·ΔV/N`, so the break-even is `N > 8·ΔV/ΔH` — and `ΔH` is a run's number and `N` is a run's number, so the last column is the division and not its value.");
}
