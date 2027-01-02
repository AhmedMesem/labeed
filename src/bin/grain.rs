//! **Two bits a weight against a byte a weight, priced the same way.**
//!
//! `8V` is the store at eight bits a byte, and a weight does not need eight bits: four levels over the
//! tensor's own range is two bits a weight, a quarter of the store, and the question is whether the accuracy
//! it costs is more than the quarter it saves. That question is `J`'s, and this run answers it with the two
//! numbers it needs: `H` on the same held-out text at each grain, and `V` at each grain. The corpus size at
//! which the cheaper store stops being the cheaper description is `N = 8·ΔV/|ΔH|`, printed from the same two
//! measurements and not chosen.
//!
//! The transformer is quantised in place from its checkpoint and the map is trained, quantised at each grain,
//! and priced; the map's own `1/8` grain is one of its two settings, so the comparison there is 1/8 against
//! two bits and not against nothing.

use std::process::ExitCode;
use std::str::FromStr;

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
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    let cap: usize = env_number("CAP", 20_000);
    let eval = &held[..cap.min(held.len())];
    let sample_len: usize = env_number("SAMPLE", 200);
    let temperature: f64 = env_number("TEMP", 0.8);
    let seed: u64 = env_number("SEED", 7);
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "The ".to_string()).into_bytes();

    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    println!(
        "CONFIG|checkpoint {load}|step {step}|d {}|layers {}|heads {}|ff {}|ctx {}|eval {held_path}|slice {}|measured",
        net.cfg.d,
        net.cfg.layers,
        net.cfg.heads,
        net.cfg.ff,
        net.cfg.ctx,
        eval.len()
    );

    // **The transformer at a byte and at two bits**, priced and sampled at each.
    let mut prices = Vec::new();
    for levels in [256usize, 4] {
        let mut stored = net.clone();
        stored.quantize_levels(levels);
        let (h, n) = transformer::price_text(&stored, eval, Ablate::None);
        let n = transformer::positions(n);
        let v = stored.bytes_at(levels);
        let j = objective(h, n, v, stored.cfg.vocab);
        let mut tokens: Vec<u16> = prompt.iter().map(|byte| *byte as u16).collect();
        let mut out = prompt.clone();
        for at in 0..sample_len {
            let start = tokens.len().saturating_sub(stored.cfg.ctx);
            let window = &tokens[start..];
            let trace = transformer::forward_with(&stored, window, Ablate::None);
            let next = transformer::draw(&trace.p[window.len() - 1], temperature, seed, at as u64);
            tokens.push(next as u16);
            out.push(next as u8);
        }
        println!(
            "TRANSFORMER|levels {levels}|bits {}|V {v} bytes|8V {:.4}|H {h:.6}|N {n}|J {j:.4} bits|J per position {:.6}|measured",
            (levels as f64).log2().ceil() as usize,
            8.0 * v as f64,
            j / n as f64
        );
        println!("SAMPLE|levels {levels}|{}", String::from_utf8_lossy(&out).escape_debug());
        prices.push((levels, h, v, j));
    }
    let (_levels_a, h_a, v_a, _) = prices[0];
    let (levels_b, h_b, v_b, _) = prices[1];
    let dv = v_a.saturating_sub(v_b);
    let dh = h_b - h_a;
    match threshold(dv, dh) {
        Some(at) => println!(
            "CROSSOVER|transformer|{levels_b} levels cheaper from {at:.0} positions|{} bytes of text|dV {dv} bytes|dH {dh:.6} bits a bit|computed",
            at / BITS as f64
        ),
        None => println!("CROSSOVER|transformer|{levels_b} levels never pays|dV {dv}|dH {dh:.6}|computed"),
    }

    // **The map at its own grain and at two bits.**
    let d: usize = env_number("D", 16);
    let map_bytes: usize = env_number("MAP_BYTES", 120_000);
    let epochs: usize = env_number("EPOCHS", 40);
    let rate: f64 = env_number("RATE", 0.5);
    let map_cap: usize = env_number("MAP_CAP", 2048);
    let mut map = Map::new(11, d);
    map.quantize();
    let steps = latent::depth(d);
    latent::train(&mut map, &text[..map_bytes.min(text.len())], epochs, rate, steps, map_cap, 1.0);
    let mut map_prices = Vec::new();
    for levels in [0usize, 4] {
        let mut stored = map.clone();
        if levels == 0 {
            stored.quantize();
        } else {
            stored.quantize_levels(levels);
        }
        let (h, n) = latent::bits_per_position(&stored, eval, steps, true);
        let v = if levels == 0 { stored.bytes() } else { stored.bytes_at(levels) };
        let j = objective(h, n * BITS, v, steps + 1);
        println!(
            "MAP|levels {}|bits {}|V {v} bytes|8V {:.4}|H {h:.6}|N {}|J {j:.4} bits|measured",
            if levels == 0 { 256 } else { levels },
            if levels == 0 { 8 } else { 2 },
            8.0 * v as f64,
            n * BITS,
        );
        map_prices.push((levels, h, v));
    }
    let (_, h_map_a, v_map_a) = map_prices[0];
    let (_, h_map_b, v_map_b) = map_prices[1];
    let dv = v_map_a.saturating_sub(v_map_b);
    let dh = h_map_b - h_map_a;
    match threshold(dv, dh) {
        Some(at) => println!(
            "CROSSOVER|map|4 levels cheaper from {at:.0} positions|{} bytes of text|dV {dv} bytes|dH {dh:.6} bits a bit|computed",
            at / BITS as f64
        ),
        None => println!("CROSSOVER|map|4 levels never pays|dV {dv}|dH {dh:.6}|computed"),
    }
    ExitCode::SUCCESS
}
