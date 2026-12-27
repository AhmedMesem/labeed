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
