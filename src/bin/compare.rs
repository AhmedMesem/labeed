//! **Three models, one held-out text, one number each.**
//!
//! The run trains the map of `latent.rs` on the training text, counts the bigram on the same text, loads the
//! transformer a walk left in a checkpoint, and prices all three on a held-out text none of them trained on.
//! `H` is bits a bit for all three, so the comparison is one column and not three units, and `J` is printed
//! for the two whose store is weights.
//!
//! The threshold line is the law's own answer to "is it worth it": `N > 8·ΔV/|ΔH|` positions. A model whose
//! `H` is better and whose store is bigger pays at an `N`, and the line says which `N`, so the question is
//! never whether the transformer is better but from how much text.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::bigram::Bigram;
use labeed::latent::{self, Map};
use labeed::transformer::{self, Ablate, Net};
use labeed::{objective, threshold, BITS};

fn env_number<T: FromStr>(key: &str, fallback: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| {
        eprintln!("{path}: {error}");
        std::process::exit(2);
    })
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let train = read(&text_path);
    let held = read(&held_path);
    let epochs: usize = env_number("EPOCHS", 40);
    let cap: usize = env_number("CAP", 2048);
    let rate: f64 = env_number("RATE", 0.1);
    let map_bytes: usize = env_number("MAP_BYTES", 120_000);

    println!(
        "HELD|train {text_path}|bytes {}|held {held_path}|bytes {}|measured",
        train.len(),
        held.len()
    );

    // The bigram: the cheapest model that reads the order of the text.
    let mut bigram = Bigram::new(0.1);
    bigram.train(&train);
    let (h_bigram, n_bigram) = bigram.bits_per_bit(&held);
    println!(
        "BASE|bigram|order 1|H {h_bigram:.6}|N {}|table {} bytes|not priced|measured",
        n_bigram * BITS,
        bigram.bytes()
    );

    // The map: the model this tree carried before the transformer, trained the way its own binary trains it.
    let d = 16usize;
    let mut map = Map::new(11, d);
    map.quantize();
    let steps = latent::depth(d);
    let map_text = &train[..map_bytes.min(train.len())];
    let stride = latent::train(&mut map, map_text, epochs, rate, steps, cap, 1.0);
    map.quantize();
    let (h_map, n_map) = latent::bits_per_position(&map, &held, steps, true);
    println!(
        "MAP|d {d}|depth {steps}|bytes {map_bytes}|epochs {epochs}|cap {cap}|rate {rate}|stride {stride}|V {} bytes|H {h_map:.6}|N {n_map}|bits a bit|measured",
        map.bytes()
    );

    // The transformer: whatever the walk left in the checkpoint.
    let load = std::env::var("LOAD").unwrap_or_default();
    if load.is_empty() {
        eprintln!("LOAD names the checkpoint a walk left; there is no default");
        return ExitCode::from(2);
    }
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let (h_net, n_net) = transformer::price_text(&net, &held, Ablate::None);
    let n_net = transformer::positions(n_net);
    println!(
        "TRANSFORMER|d {}|layers {}|heads {}|ff {}|ctx {}|step {step}|V {} bytes|H {h_net:.6}|N {n_net}|bits a bit|measured",
        net.cfg.d, net.cfg.layers, net.cfg.heads, net.cfg.ff, net.cfg.ctx, net.bytes()
    );

    let m_map = steps + 1;
    let m_net = net.cfg.vocab;
    let j_map = objective(h_map, n_map, map.bytes(), m_map);
    let j_net = objective(h_net, n_net, net.bytes(), m_net);
    println!(
        "PRICE|model map|H {h_map:.6}|N {n_map}|8V {:.4}|log2M {:.4}|J {j_map:.4} bits|J per position {:.6}|computed",
        map.store_bits(),
        (m_map as f64).log2(),
        j_map / n_map as f64
    );
    println!(
        "PRICE|model transformer|H {h_net:.6}|N {n_net}|8V {:.4}|log2M {:.4}|J {j_net:.4} bits|J per position {:.6}|computed",
        net.store_bits(),
        (m_net as f64).log2(),
        j_net / n_net as f64
    );

    // The law's threshold: the positions the transformer's store has to be measured on before its `H` pays
    // for it. The bytes are the ones the transformer carries that the map does not; a negative `ΔH` is a
    // model that is dearer at every `N` and the line says so instead of printing a threshold.
    let dv = net.bytes().saturating_sub(map.bytes());
    let dh = h_map - h_net;
    match threshold(dv, dh) {
        Some(at) => println!(
            "THRESHOLD|dV {dv} bytes|dH {dh:.6} bits a bit|N pays {at:.0}|positions|N pays in text {:.0} bytes|computed",
            at / BITS as f64
        ),
        None => println!("THRESHOLD|dV {dv} bytes|dH {dh:.6} bits a bit|N pays never|positions|computed"),
    }
    println!(
        "GAIN|bigram H {h_bigram:.6}|map H {h_map:.6}|transformer H {h_net:.6}|vs bigram {:.6}|vs map {:.6}|bits a bit|computed",
        h_bigram - h_net,
        h_map - h_net
    );
    ExitCode::SUCCESS
}
