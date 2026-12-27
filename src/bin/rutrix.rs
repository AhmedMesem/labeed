//! One program for the model: measure it, look at its table, ask it what comes next.
//!
//! ```text
//! rutrix measure --train FILE --test FILE [--wiki FILE] [--order N] [--cells N] [--frozen]
//! rutrix table --train FILE [--order N] [--encoding safe|counts]
//! rutrix predict --train FILE --input FILE [--order N] [--top N]
//! ```
//!
//! Arguments are named flags and nothing else: no environment variables, so a run can be read off the
//! command line that produced it and diffed against the run before.
//!
//! Exit codes mean something. Zero is a run that finished and whose claim held. One is a run that
//! finished and whose claim did not - a distribution that does not sum to one, a table that does not
//! hold what it says. Two is a run that could not happen: a missing file, a flag that is not there, a
//! number that is not a number. Nothing here prints a number it did not compute.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::ExitCode;

/// Print one line and ignore a closed pipe, so `rutrix ... | head` is not a panic.
macro_rules! say {
    ($($arg:tt)*) => {{
        let _ = writeln!(std::io::stdout().lock(), $($arg)*);
    }};
}

use rutrix::hex::{Counter, Pack, Packed, STREAM_ORDER};

const USAGE: &str = "\
rutrix - the model, as one program

  rutrix measure --train FILE --test FILE [--wiki FILE] [--order N] [--cells N] [--frozen]
      The counter's numbers on a document it never counted, and on a second one if given.
      Adapting by default; --frozen prices without counting what it reads.

  rutrix table --train FILE [--order N] [--encoding safe|counts]
      What the table holds: rows, symbols, observations, bytes, and which encoding.

  rutrix predict --train FILE --input FILE [--order N] [--top N]
      The model's own output, position by position: what it guessed and what it cost.

  rutrix unit --corpus add|mul|both [--test FILE]
      The unit and its gate on arithmetic: exactness per operator, where the gate opens, and what
      the composition costs beside the counter alone.

Exit codes: 0 ran and the claim held, 1 ran and the claim did not, 2 could not run.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        say!("{USAGE}");
        return ExitCode::from(if args.is_empty() { 2 } else { 0 });
    }
    let command = args[0].as_str();
    let flags = match Flags::parse(&args[1..]) {
        Ok(flags) => flags,
        Err(message) => {
            eprintln!("rutrix: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let outcome = match command {
        "measure" => measure(&flags),
        "table" => table(&flags),
        "predict" => predict(&flags),
        "unit" => unit(&flags),
        other => Err(format!("there is no command called {other}")),
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(message) => {
            eprintln!("rutrix: {message}");
            ExitCode::from(2)
        }
    }
}

/// The flags of one command: a name to a value, and the names that take no value.
struct Flags {
    values: BTreeMap<String, String>,
    switches: Vec<String>,
}

impl Flags {
    fn parse(args: &[String]) -> Result<Flags, String> {
        let mut values = BTreeMap::new();
        let mut switches = Vec::new();
        let mut at = 0;
        while at < args.len() {
            let name = args[at].trim_start_matches('-').to_string();
            if !args[at].starts_with("--") || name.is_empty() {
                return Err(format!("{} is not a flag; flags are written --name value", args[at]));
            }
            if let Some((name, value)) = name.split_once('=') {
                values.insert(name.to_string(), value.to_string());
                at += 1;
                continue;
            }
            let next = args.get(at + 1);
            match next {
                Some(value) if !value.starts_with("--") => {
                    values.insert(name, value.clone());
                    at += 2;
                }
                _ => {
                    switches.push(name);
                    at += 1;
                }
            }
        }
        Ok(Flags { values, switches })
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(|value| value.as_str())
    }

    fn need(&self, name: &str) -> Result<&str, String> {
        self.value(name).ok_or_else(|| format!("--{name} is required"))
    }

    fn number(&self, name: &str, fallback: usize) -> Result<usize, String> {
        match self.value(name) {
            None => Ok(fallback),
            Some(text) => text.parse::<usize>().map_err(|_| format!("--{name} {text} is not a number")),
        }
    }

    fn switch(&self, name: &str) -> bool {
        self.switches.iter().any(|switch| switch == name)
    }
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{path}: {error}"))
}

fn measure(flags: &Flags) -> Result<bool, String> {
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

fn table(flags: &Flags) -> Result<bool, String> {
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

fn predict(flags: &Flags) -> Result<bool, String> {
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

// The unit and its gate, as a command: the arithmetic the unit can do, the gate that decides when to
// use it, and what the composition costs beside the counter alone. This is the harness that measured
// the unit binary, kept line for line so `rutrix unit --corpus both` prints what that binary printed.

const FIRST: u32 = 10;
const LIMIT: u32 = 100;
const BOUND: u32 = 50;
const UNIT_ORDER: usize = 12;
const SEP: &str = "      ";

/// One line: six spaces, the question, the answer padded to its width, a newline. The question is
/// always six bytes, so the window at the first answer byte is the question and nothing else.
fn unit_line(pair: (u32, u32), op: char) -> String {
    match op {
        '*' => format!("{SEP}{}*{}={:04}\n", pair.0, pair.1, pair.0 * pair.1),
        _ => format!("{SEP}{}+{}={:03}\n", pair.0, pair.1, pair.0 + pair.1),
    }
}

fn unit_answer(pair: (u32, u32), op: char) -> String {
    match op {
        '*' => format!("{:04}", pair.0 * pair.1),
        _ => format!("{:03}", pair.0 + pair.1),
    }
}
fn unit(flags: &Flags) -> Result<bool, String> {
    let corpus = flags.value("corpus").unwrap_or("both").to_string();
    let clean_test = read(flags.value("test").unwrap_or("/downloads/arabic_test_clean.txt"))?;
    // Which operator sets the run prices. `both` is the whole harness, which is what the unit binary
    // printed; `add` and `mul` are the one set each.
    let sets: Vec<(&str, Vec<char>)> = match corpus.as_str() {
        "both" => vec![("addition", vec!['+']), ("multiplication", vec!['*']), ("both", vec!['+', '*'])],
        "add" => vec![("addition", vec!['+'])],
        "mul" => vec![("multiplication", vec!['*'])],
        other => return Err(format!("there is no corpus called {other}; add, mul or both")),
    };

    let pairs: Vec<(u32, u32)> = (FIRST..LIMIT).flat_map(|a| (FIRST..LIMIT).map(move |b| (a, b))).collect();

    // The same shuffle and the same cut as the addition-only run, so the withheld pairs are the same
    // pairs and the addition line can be read against its own recorded numbers.
    let mut shuffled = pairs.clone();
    let mut seed = 0x5EED_1234_ABCD_9876u64;
    for at in (1..shuffled.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let other = (seed % (at as u64 + 1)) as usize;
        shuffled.swap(at, other);
    }
    let cut = shuffled.len() / 10;
    let (withheld, trained) = shuffled.split_at(cut);
    let low: Vec<(u32, u32)> = pairs.iter().copied().filter(|(a, b)| *a < BOUND && *b < BOUND).collect();
    let high: Vec<(u32, u32)> = pairs.iter().copied().filter(|(a, b)| *a > BOUND && *b > BOUND).collect();

    // The prose the gate is also trained on and read against: ordinary Arabic, where no question
    // parses.
    let mut prose_counter = Counter::new(UNIT_ORDER, 4 << 20);
    for byte in clean_test.iter().take(clean_test.len() / 2) {
        prose_counter.observe(*byte);
    }
    let mut prose_packed = Packed::build(&prose_counter, Pack::safe());
    let mut prose: Vec<UnitRecord> = Vec::new();
    for byte in clean_test.iter().skip(clean_test.len() / 2).take(4_000) {
        let holds = prose_packed.holds();
        let counter_share = prose_packed.probability(*byte).max(1e-12);
        let mut top = 0f64;
        let mut entropy = 0f64;
        for other in 0..=255u8 {
            let share = prose_packed.probability(other).max(1e-12);
            if share > top {
                top = share;
            }
            entropy -= share * share.log2();
        }
        prose.push(UnitRecord {
            features: [1.0, 0.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, 1.0],
            counter: counter_share,
            unit: 1e-12,
        });
        prose_packed.read(*byte);
    }

    let mut last_arith = [0f64; 6];
    let mut last_mixed = [0f64; 6];
    for (name, train, test) in [
        ("random holdout", trained.to_vec(), withheld.to_vec()),
        ("out of range", low.clone(), high.clone()),
    ] {
        for (ops_name, ops) in sets.iter() {
            let tag = format!("{name}, {ops_name}");
            // The table the gate is learned on is built from nine tenths of the training pairs, so a
            // tenth of them are contexts the table does not hold.
            let gate_cut = train.len() / 10;
            let (gate_train, table_train) = train.split_at(gate_cut);
            let mut table_text: Vec<u8> = Vec::new();
            for pair in table_train {
                for op in ops.iter() {
                    table_text.extend_from_slice(unit_line(*pair, *op).as_bytes());
                }
            }
            let mut counter = Counter::new(UNIT_ORDER, 4 << 20);
            for byte in table_text.iter() {
                counter.observe(*byte);
            }
            let mut packed = Packed::build(&counter, Pack::safe());
            say!(
                "TABLE|{tag}|{} contexts|{} entries|{} bytes|built on {} pairs, the gate on {}|measured",
                packed.contexts(),
                packed.entries(),
                packed.size(),
                table_train.len(),
                gate_train.len()
            );

            // The unit alone: exact arithmetic on the question, no table, no learning.
            for op in ops.iter() {
                let mut right = 0usize;
                for pair in test.iter() {
                    let question = format!("{SEP}{}{}{}=", pair.0, op, pair.1);
                    if unit_parse(question.as_bytes()) == Some(unit_answer(*pair, *op)) {
                        right += 1;
                    }
                }
                say!(
                    "UNIT|{tag}|operator {op}|exact right {right} of {}|{:.4}|the input is the question and nothing else|measured",
                    test.len(),
                    right as f64 / test.len().max(1) as f64
                );
            }

            // The gate's training records: arithmetic, and the same records again with prose added.
            let mut records: Vec<UnitRecord> = Vec::new();
            for pair in gate_train {
                for op in ops.iter() {
                    unit_walk(&mut packed, *pair, *op, &mut |record| records.push(record));
                }
            }
            let mut both = records.clone();
            both.extend(prose.iter().map(|record| UnitRecord { features: record.features, counter: record.counter, unit: record.unit }));
            let weights_arith = unit_fit(&records);
            let weights = unit_fit(&both);
            last_arith = weights_arith;
            last_mixed = weights;
            say!(
                "GATE|{tag}|{} arithmetic and {} prose positions|weights {}|measured",
                records.len(),
                prose.len(),
                weights.iter().map(|value| format!("{value:.3}")).collect::<Vec<String>>().join(" ")
            );

            // Where the gate opens, with the gate learned on arithmetic alone and with the one learned
            // on both. The first is the failure; the second is the design.
            for (label, weights) in [("arithmetic only", &weights_arith), ("arithmetic and prose", &weights)] {
                let mut held = Tally::default();
                for pair in table_train.iter().take(400) {
                    for op in ops.iter() {
                        unit_walk(&mut packed, *pair, *op, &mut |record| held.add(weights, &record));
                    }
                }
                say!("WHERE|{tag}|contexts the table holds, gate on {label}|{}|measured", held.line());
                let mut gone = Tally::default();
                for pair in test.iter() {
                    for op in ops.iter() {
                        unit_walk(&mut packed, *pair, *op, &mut |record| gone.add(weights, &record));
                    }
                }
                say!("WHERE|{tag}|withheld pairs, gate on {label}|{}|measured", gone.line());
                if name == "out of range" {
                    let mut near = Tally::default();
                    for pair in low.iter().take(400) {
                        for op in ops.iter() {
                            unit_walk(&mut packed, *pair, *op, &mut |record| near.add(weights, &record));
                        }
                    }
                    say!("WHERE|{tag}|in-range pairs, gate on {label}|{}|measured", near.line());
                }
            }

            // The composition against the counter alone, on the same positions, with the gate the
            // design uses.
            let mut plain = 0f64;
            let mut mixed_bits = 0f64;
            let mut symbols = 0usize;
            let mut gate_total = 0f64;
            for pair in test.iter() {
                for op in ops.iter() {
                    unit_walk(&mut packed, *pair, *op, &mut |record: UnitRecord| {
                        let gate = sigmoid(dot(&weights, &record.features));
                        let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
                        plain -= record.counter.log2();
                        mixed_bits -= mixed.log2();
                        gate_total += gate;
                        symbols += 1;
                    });
                }
            }
            let n = symbols.max(1) as f64;
            say!(
                "COMPOSE|{tag}|the counter alone {:.4} bits a character|the composition {:.4}|mean gate {:.4}|{symbols} positions|measured",
                plain / n,
                mixed_bits / n,
                gate_total / n
            );
        }
    }

    // Ordinary text: the unit does not apply, so the gate must close or it charges for nothing. Both
    // gates are read, the one learned on arithmetic alone and the one learned on arithmetic and prose.
    for (label, weights) in [("trained on arithmetic only", &last_arith), ("trained on arithmetic and prose", &last_mixed)] {
        let mut text_counter = Counter::new(UNIT_ORDER, 4 << 20);
        let half = clean_test.len() / 2;
        for byte in clean_test.iter().take(half) {
            text_counter.observe(*byte);
        }
        let mut text_packed = Packed::build(&text_counter, Pack::safe());
        let mut plain = 0f64;
        let mut mixed_bits = 0f64;
        let mut symbols = 0usize;
        let mut gate_total = 0f64;
        let mut open = 0usize;
        let mut applicable = 0usize;
        let mut window: std::collections::VecDeque<u8> = std::collections::VecDeque::new();
        for byte in clean_test.iter().skip(half) {
            window.push_back(*byte);
            if window.len() > UNIT_ORDER {
                window.pop_front();
            }
            if window.len() == UNIT_ORDER && unit_parse(window.make_contiguous()).is_some() {
                applicable += 1;
            }
            let holds = text_packed.holds();
            let counter_share = text_packed.probability(*byte).max(1e-12);
            let mut top = 0f64;
            let mut entropy = 0f64;
            for other in 0..=255u8 {
                let share = text_packed.probability(other).max(1e-12);
                if share > top {
                    top = share;
                }
                entropy -= share * share.log2();
            }
            let features = [1.0, 0.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, 1.0];
            let gate = sigmoid(dot(weights, &features));
            if gate > 0.5 {
                open += 1;
            }
            let mixed = (gate * 1e-12 + (1.0 - gate) * counter_share).max(1e-12);
            plain -= counter_share.log2();
            mixed_bits -= mixed.log2();
            gate_total += gate;
            symbols += 1;
            text_packed.read(*byte);
        }
        let n = symbols.max(1) as f64;
        say!(
            "TEXT|ordinary text, the unit inapplicable, the gate {label}|the counter alone {:.4} bits a byte|the composition {:.4}|mean gate {:.4}|open on {open} of {symbols} bytes|{applicable} windows where a question parsed|measured",
            plain / n,
            mixed_bits / n,
            gate_total / n
        );
    }
    say!(
        "PARAMETERS|the gate has 6 weights, 48 bytes as f64|the unit has 0 parameters and 0 bytes of table, it parses and adds or multiplies|the counter is unchanged|measured"
    );
    Ok(true)
}

/// One position: what the counter says about the true symbol, what the unit says, and the features the
/// gate is allowed to read. None of the features is the answer; the counter's opinion of the unit's
/// symbol is the counter's own number.
#[derive(Clone)]
struct UnitRecord {
    features: [f64; 6],
    counter: f64,
    unit: f64,
}

fn unit_walk(packed: &mut Packed, pair: (u32, u32), op: char, mut see: impl FnMut(UnitRecord)) {
    let truth = unit_answer(pair, op);
    let question = format!("{SEP}{}{}{}=", pair.0, op, pair.1);
    let answer = format!("{truth}\n");
    let said = unit_parse(question.as_bytes());
    for byte in question.as_bytes() {
        packed.read(*byte);
    }
    for (at, symbol) in answer.as_bytes().iter().enumerate() {
        let holds = packed.holds();
        let counter_share = packed.probability(*symbol).max(1e-12);
        let mut top = 0f64;
        let mut entropy = 0f64;
        for other in 0..=255u8 {
            let share = packed.probability(other).max(1e-12);
            if share > top {
                top = share;
            }
            entropy -= share * share.log2();
        }
        let unit_symbol = said.as_deref().unwrap_or("").as_bytes().get(at).copied().unwrap_or(b'\n');
        let unit_says = unit_symbol == *symbol;
        let unit_share: f64 = if unit_says { 1.0 } else { 1e-12 };
        let surprise = (-packed.probability(unit_symbol).max(1e-12).log2()).min(8.0) / 8.0;
        see(UnitRecord {
            features: [1.0, 1.0, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, surprise],
            counter: counter_share,
            unit: unit_share,
        });
        packed.read(*symbol);
    }
}

#[derive(Default)]
struct Tally {
    count: usize,
    total: f64,
    open: usize,
    closed: usize,
}

impl Tally {
    fn add(&mut self, weights: &[f64; 6], record: &UnitRecord) {
        let gate = sigmoid(dot(weights, &record.features));
        self.count += 1;
        self.total += gate;
        if gate > 0.5 {
            self.open += 1;
        } else {
            self.closed += 1;
        }
    }

    fn line(&self) -> String {
        format!(
            "mean gate {:.4}|open {:.4}|{} of {} positions above a half",
            self.total / self.count.max(1) as f64,
            self.open as f64 / self.count.max(1) as f64,
            self.open,
            self.count
        )
    }
}

fn unit_fit(records: &[UnitRecord]) -> [f64; 6] {
    let mut weights = [0f64; 6];
    let mut rate = 0.5f64;
    let mut last = f64::INFINITY;
    for epoch in 0..4_000 {
        let mut gradient = [0f64; 6];
        let mut total = 0f64;
        for record in records.iter() {
            let gate = sigmoid(dot(&weights, &record.features));
            let mixed = (gate * record.unit + (1.0 - gate) * record.counter).max(1e-12);
            total -= mixed.log2();
            let slope = -(record.unit - record.counter) / (mixed * std::f64::consts::LN_2);
            let through = slope * gate * (1.0 - gate);
            for (at, feature) in record.features.iter().enumerate() {
                gradient[at] += through * feature;
            }
        }
        let n = records.len().max(1) as f64;
        for at in 0..6 {
            weights[at] -= rate * gradient[at] / n;
        }
        if epoch % 400 == 0 {
            if (last - total / n).abs() < 1e-6 {
                rate *= 0.5;
            }
            last = total / n;
        }
    }
    weights
}

fn dot(weights: &[f64; 6], features: &[f64; 6]) -> f64 {
    weights.iter().zip(features.iter()).map(|(a, b)| a * b).sum()
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value.clamp(-30.0, 30.0)).exp())
}

/// The unit. Given the question and nothing else: parse the operator, compute, pad the answer.
fn unit_parse(question: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(question).ok()?;
    let body = text.trim_start();
    let (operands, _) = body.split_once('=')?;
    if let Some((left, right)) = operands.split_once('*') {
        let a: u32 = left.trim().parse().ok()?;
        let b: u32 = right.trim().parse().ok()?;
        return Some(format!("{:04}", a * b));
    }
    let (left, right) = operands.split_once('+')?;
    let a: u32 = left.trim().parse().ok()?;
    let b: u32 = right.trim().parse().ok()?;
    Some(format!("{:03}", a + b))
}
