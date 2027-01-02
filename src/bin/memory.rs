//! **The store in one file, measured both sides of the round trip.**
//!
//! `LOAD` is a text checkpoint and `SAVE` is where `memory.bin` goes. The run reads the checkpoint, writes the
//! store, reads it back, and prices the model before and after on the same text: the two `J` are the claim,
//! and the file's size against the checkpoint's is what the binary form costs.
//!
//! `FACTS` is a text the fact table is written on before the save, so the file carries rows and the round trip
//! covers them: a store is the weights, the blocks, the optimiser and the table, and a file that dropped the
//! table would still round-trip the weights.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::bigram::Bigram;
use labeed::facts::Facts;
use labeed::store::{Store, VERSION};
use labeed::token::VOCAB;
use labeed::transformer::{self, Ablate, Net};
use labeed::{objective, BITS};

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
    let save = std::env::var("SAVE").unwrap_or_else(|_| "corpus/memory.bin".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let held = read(&held_path);

    let (net, step, adam) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };

    // The table, written on the text the run is given: the rows are the part of the store the weights do not
    // hold, and a round trip that dropped them would still pass every weight it compared.
    let k: usize = env_number("K", 4);
    let sure: f64 = env_number("SURE", 0.25);
    let facts_text = std::env::var("FACTS").ok().map(|path| read(&path));
    let mut facts = Facts::new(k, sure);
    if let Some(text) = facts_text {
        let mut bigram = Bigram::new(0.1);
        bigram.train(&text);
        for t in k..text.len() {
            let previous = text[t - 1] as usize * VOCAB;
            let total: f64 = bigram.counts[previous..previous + VOCAB].iter().sum();
            let model_bits = -((bigram.counts[previous + text[t] as usize] + bigram.k) / (total + bigram.k * VOCAB as f64)).log2();
            // The margin is the model's confidence; here the run has no scores to rank, so it reads the table
            // where the bigram's own chance for the byte is low, which is the same "not sure" and a number the
            // file does not depend on.
            let chance = (bigram.counts[previous + text[t] as usize] + bigram.k) / (total + bigram.k * VOCAB as f64);
            if chance < sure {
                facts.observe(&text[t - k..t], text[t], model_bits, t, chance);
            }
        }
    }

    let store = Store { net, step, adam, facts };
    let written = match store.save(&save) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{save}: {error}");
            return ExitCode::from(2);
        }
    };
    let back = match Store::load(&save) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{save}: {error}");
            return ExitCode::from(2);
        }
    };

    let (h_before, n_before) = transformer::price_text(&store.net, &held, Ablate::None);
    let (h_after, n_after) = transformer::price_text(&back.net, &held, Ablate::None);
    if n_after != n_before {
        eprintln!("the round trip changed the number of positions: {n_before} against {n_after}");
        return ExitCode::from(1);
    }
    let n_bits = transformer::positions(n_before);
    let v_before = store.net.bytes() + store.facts.bytes();
    let v_after = back.net.bytes() + back.facts.bytes();
    let j_before = objective(h_before, n_bits, v_before, VOCAB);
    let j_after = objective(h_after, n_bits, v_after, VOCAB);

    println!(
        "MEMORY|file {save}|version {VERSION}|bytes {written}|checkpoint {load}|bytes {}|step {}|tensors {}|rows {}|measured",
        std::fs::metadata(&load).map(|m| m.len()).unwrap_or(0),
        store.step,
        store.net.tensors().len(),
        store.facts.written(),
    );
    println!(
        "ROUNDTRIP|H before {h_before:.9}|H after {h_after:.9}|N {n_bits}|V before {v_before}|V after {v_after}|J before {j_before:.6}|J after {j_after:.6}|{}|measured",
        if j_before.to_bits() == j_after.to_bits() && h_before.to_bits() == h_after.to_bits() { "equal" } else { "differs" }
    );
    println!(
        "STORE|weights {} bytes|blocks {}|table {} bytes|optimiser {} bytes|file {written} bytes|BITS {BITS}|computed",
        store.net.bytes(),
        store.net.cfg.layers,
        store.facts.bytes(),
        store.adam.m.iter().map(|m| m.len() * 8).sum::<usize>() * 2,
    );
    if h_before.to_bits() != h_after.to_bits() {
        eprintln!("the round trip changed the model: {h_before} against {h_after}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
