//! One program for the model: measure it, look at its table, ask it what comes next, and price the
//! arithmetic the unit can do.
//!
//! Arguments are named flags and nothing else: no environment variables, so a run can be read off the
//! command line that produced it and diffed against the run before.
//!
//! Exit codes mean something. Zero is a run that finished and whose claim held. One is a run that
//! finished and whose claim did not - a distribution that does not sum to one, a table that does not
//! hold what it says. Two is a run that could not happen: a missing file, a flag that is not there, a
//! number that is not a number. Nothing here prints a number it did not compute.
//!
//! This file is the parser and the dispatch and nothing else. Each command's harness lives in its own
//! file under `commands`, next to the binary it replaces, so that when that binary is retired the file
//! is the only copy of the harness left and the next person has one thing to read rather than all of
//! them.

use std::process::ExitCode;

mod commands;
mod flags;
mod util;

use flags::Flags;

/// Print one line and ignore a closed pipe, so `rutrix ... | head` is not a panic.
#[macro_export]
macro_rules! say {
    ($($arg:tt)*) => {
        $crate::util::say(format_args!($($arg)*))
    };
}

const USAGE: &str = "\
rutrix - the model, as one program

  rutrix measure --train FILE --test FILE [--wiki FILE] [--order N] [--cells N] [--frozen]
                 [--dial F] [--dial-rate F] [--shape N] [--shape-c F] [--shape-rate F]
      The counter's numbers on a document it never counted, and on a second one if given.
      Adapting by default; --frozen prices without counting what it reads. --shape 1 prices a row
      with the Dirichlet shape instead of the discount, and makes --dial inert, because it replaces
      the arithmetic the dial corrects; --shape-c is the one constant it is scaled by, 1.5403, fitted
      on a tail of the training text and then held.

  rutrix table --train FILE [--order N] [--encoding safe|counts]
      What the table holds: rows, symbols, observations, bytes, and which encoding.

  rutrix predict --train FILE --input FILE [--order N] [--top N]
      The model's own output, position by position: what it guessed and what it cost.

  rutrix modulus [--test FILE]
      The unit with a modulus: the residue computed, and the control that does not reduce it.

  rutrix mix --train FILE --test FILE [--wiki FILE] [--dim N] [--window N] [--steps N] [--rate F]
      The counter and the transformer on the same positions, blended at a fitted weight.

  rutrix rank --train FILE --test FILE [--dim N] [--window N] [--steps N] [--rate F]
      The same transformer at 100, 200, 400 and 710 KB: bits, effective rank, and what it has seen.

  rutrix memory --train FILE --test FILE [--wiki FILE] [--order N]
      The training text in doubling slices and repeated: rows, bytes, bits and time at every point.

  rutrix frontier --train FILE --test FILE [--order N] [--packs LIST] [--dag] [--miss]
      The table's size frontier: bytes held against bits a byte, pack by pack.

  rutrix crawl --seed URL [--pages N] [--depth N] [--checkpoint FILE] ...
      A crawl that trains the counter on what it reads; --help lists every flag.

  rutrix reference [--train FILE] [--test FILE] [--lengths LIST] [--start N] [--stride N] [--split NAME] [--test-bytes N]
      The reference ladder: the table priced on the test text at each context length.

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
        "measure" => commands::measure::run(&flags),
        "table" => commands::table::run(&flags),
        "predict" => commands::predict::run(&flags),
        "unit" => commands::unit::run(&flags),
        "modulus" => commands::modulus::run(&flags),
        "mix" => commands::mix::run(&flags),
        "rank" => commands::rank::run(&flags),
        "memory" => commands::memory::run(&flags),

        "frontier" => commands::frontier::run(&flags),

        "crawl" => commands::crawl::run(&flags),

        "reference" => commands::reference::run(&flags),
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
