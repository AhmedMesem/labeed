//! The round trip, over a whole file: encode every byte, decode every symbol, compare.
//!
//!     CORPUS=/tmp/corpus/mix6_cap400.txt ./target/release/encode
//!
//! The file is not in the repository and is never written to it. One differing byte is a broken
//! encoder, and the run exits non zero so a script cannot miss it.
use rutrix::encode::Encoder;

fn main() {
    let path = std::env::args().nth(1).or_else(|| std::env::var("CORPUS").ok()).unwrap_or_else(|| {
        eprintln!("give a corpus: encode <path> or CORPUS=<path>");
        std::process::exit(2);
    });
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{path}: {error}");
            std::process::exit(2);
        }
    };
    let encoder = Encoder::learn(&bytes);
    let started = std::time::Instant::now();
    let symbols = encoder.encode(&bytes);
    let back = encoder.decode(&symbols);
    let seconds = started.elapsed().as_secs_f64();
    let identical = back == bytes;
    let bytes_covered: usize = symbols
        .iter()
        .map(|id| if *id < 256 { 1 } else { encoder.bytes_of(*id).len() })
        .sum();
    println!(
        "ROUNDTRIP|{path}|{} bytes|{} symbols|{} types|{} bytes covered|{} symbols a byte|identical {}|{:.3} s|measured",
        bytes.len(),
        symbols.len(),
        encoder.symbols(),
        bytes_covered,
        symbols.len() as f64 / bytes.len() as f64,
        identical,
        seconds
    );
    if let Ok(eval) = std::env::var("EVAL")
        && let Ok(text) = std::fs::read(&eval)
    {
        let codes = encoder.encode(&text);
        let spelled = codes.iter().filter(|id| **id < 256).count();
        println!(
            "EVAL|{eval}|{} bytes|{} symbols|{} bytes as single symbols|{:.4} of the symbols|measured",
            text.len(),
            codes.len(),
            spelled,
            spelled as f64 / codes.len() as f64
        );
    }
    if !identical {
        std::process::exit(1);
    }
}
