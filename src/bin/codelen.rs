//! **What each store costs to write down, and whether the ranking changes when it is charged that way.**
//!
//! The run prices the map, the transformer, the bigram's table and the fact table twice: once at eight bits a
//! byte, which is what `J` charges today, and once at the code length of [`crate::code`], which is the
//! dictionary the store can actually be written in. `H` is measured on the same held-out slice for all of
//! them, so the two `J` differ in `V` and in nothing else, and the line says which model is cheaper under
//! each price and from how much text.

use std::process::ExitCode;
use std::str::FromStr;

use labeed::bigram::Bigram;
use labeed::code::{self, bits_bytes, code, code_bytes, Code, Price};
use labeed::latent::{self, Map};
use labeed::store::Store;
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

/// A store's line: what it holds, what it costs flat, what it costs coded.
fn line(name: &str, store: Price, h: f64, n_bits: usize, m: usize, flat: usize, coded: &Code) -> f64 {
    let coded_bits = coded.bits();
    let coded_bytes = (coded_bits / 8.0).ceil() as usize;
    // **A store is written the cheaper of the two ways**, so the coded price is the smaller of the flat size
    // and the code length: a store whose code is dearer than its bytes is a store written as bytes.
    let charged = store.bytes(coded, flat);
    let j_flat = objective(h, n_bits, flat, m);
    let j_coded = code::objective(store, h, n_bits, coded, flat, m);
    println!(
        "STORE|{name}|price {}|H {h:.6}|N {n_bits}|values {}|distinct {}|ref {} bits|entropy {:.4} bits a value|V flat {flat} bytes|V coded {coded_bytes} bytes|V charged {charged} bytes|8V flat {:.4}|code {coded_bits:.4} bits|J flat {j_flat:.4}|J charged {j_coded:.4}|saved {:.4} bits|measured",
        store.name(),
        coded.values,
        coded.distinct,
        coded.ref_bits,
        coded.entropy,
        8.0 * flat as f64,
        j_flat - j_coded,
    );
    j_coded
}

fn main() -> ExitCode {
    let text_path = std::env::var("TEXT").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let held_path = std::env::var("EVAL").unwrap_or_else(|_| "corpus/held.txt".to_string());
    let text = read(&text_path);
    let held = read(&held_path);
    // **The whole held file by default.** A slice is faster and it is a trap: a report that prices a slice and
    // another that prices the file give two `N`s, and reading one line's `H` against the other's `J` looks like a
    // defect in the pricing. `CAP` still takes a slice when a run needs one, and every line prints its own `N`.
    let cap: usize = env_number("CAP", usize::MAX);
    let eval = &held[..cap.min(held.len())];
    let n_bits = eval.len() * BITS;

    let mut bigram = Bigram::new(0.1);
    bigram.train(&text);
    let (h_bigram, _) = bigram.bits_per_bit(eval);

    // The map: trained the way `compare.rs` trains it, on a prefix, and quantized to the grain it is written at.
    let map_bytes: usize = env_number("MAP_BYTES", 60_000);
    let epochs: usize = env_number("EPOCHS", 20);
    let d = 16usize;
    let mut map = Map::new(11, d);
    map.quantize();
    let steps = latent::depth(d);
    let _stride = latent::train(&mut map, &text[..map_bytes.min(text.len())], epochs, 0.1, steps, 2048, 1.0);
    map.quantize();
    let (h_map, _n_map) = latent::bits_per_position(&map, eval, steps, true);
    let mut map_values = Vec::new();
    map_values.extend_from_slice(&map.w);
    map_values.extend_from_slice(&map.b);
    map_values.extend_from_slice(&map.out);
    map_values.push(map.eta);
    let map_code = code(&map_values);

    // The transformer: whatever checkpoint the run names, at the width it is stored at.
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let (net, step, _) = match Net::load(&load) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("{load}: {error}");
            return ExitCode::from(2);
        }
    };
    let (h_net, n_net) = transformer::price_text(&net, eval, Ablate::None);
    let n_net = transformer::positions(n_net);
    let mut net_values: Vec<f64> = Vec::new();
    for tensor in net.tensors() {
        net_values.extend_from_slice(tensor);
    }
    let net_code = code(&net_values);
    // The same store quantized to the grid it would be written at, so the dictionary has something to name.
    let mut stored = net.clone();
    stored.quantize();
    let mut stored_values: Vec<f64> = Vec::new();
    for tensor in stored.tensors() {
        stored_values.extend_from_slice(tensor);
    }
    let stored_code = code(&stored_values);
    let (h_stored, n_stored) = transformer::price_text(&stored, eval, Ablate::None);
    let n_stored = transformer::positions(n_stored);

    println!(
        "HELD|text {text_path}|bytes {}|eval {held_path}|slice {}|N {n_bits}|checkpoint {load}|step {step}|measured",
        text.len(),
        eval.len()
    );

    // **The store as a file, and as a packed file.** `Config::bytes()` counts the weights and their scales;
    // the file carries a header as well, and the packed length is what a general-purpose compressor finds in the
    // same bytes. The smaller of the two is the store that is actually carried.
    let int8 = labeed::int8::Int8Store::from_net(&net);
    let packed = int8.compress();
    // **The order-0 ceiling.** LZ77 finds repeats and weights have none; an entropy coder exploits a skewed
    // value distribution, which heavy-tailed int8 weights do have. The entropy of the store's byte histogram is
    // the ceiling on any order-0 coder, so it says whether a coder can beat the file before one is written.
    let store_bytes = int8.encode();
    let histogram = labeed::code::code_bytes(&store_bytes);
    let entropy = histogram.entropy;
    let ceiling = (entropy * store_bytes.len() as f64 / 8.0).ceil() as usize;
    let huffman = labeed::int8::huffman_encode(&store_bytes);
    println!(
        "ENTROPY|bytes {}|distinct {}|entropy {entropy:.4} bits a byte|order-0 ceiling {ceiling} bytes|ceiling over store {:.4}|huffman {} bytes|huffman over store {:.4}|measured",
        store_bytes.len(),
        histogram.distinct,
        ceiling as f64 / store_bytes.len() as f64,
        huffman.len(),
        huffman.len() as f64 / store_bytes.len() as f64
    );
    println!(
        "V8|store {} bytes|header {}|payload {}|packed {} bytes|packed over store {:.4}|8V store {:.4}|8V packed {:.4}|measured",
        int8.bytes(),
        labeed::int8::HEADER,
        int8.payload(),
        packed.len(),
        packed.len() as f64 / int8.bytes() as f64,
        int8.bits(),
        (packed.len() * labeed::BITS) as f64
    );

    // **The shipped container.** One file with the sections a store ships, and its length is what `V` becomes
    // when the artifact is one file. The working checkpoint is not in it: it is scratch, eight bytes a weight,
    // and pricing it would be pricing the walk rather than the description.
    let mut container = labeed::container::Container::new();
    container.push("weights", int8.encode()).expect("one weights section");
    println!(
        "CONTAINER|sections {}|payload {} bytes|container {} bytes|header {}|8V container {:.4}|measured",
        container.names().len(),
        container.payload(),
        container.bytes(),
        container.bytes() - container.payload(),
        container.bits()
    );

    let store = Price::from_env();
    let j_bigram = line("bigram", store, h_bigram, n_bits, VOCAB, bigram.bytes(), &code(&bigram.counts));
    let j_map = line("map", store, h_map, n_bits, steps + 1, map.bytes(), &map_code);
    let j_net = line("transformer", store, h_net, n_net, net.cfg.vocab, net.bytes(), &net_code);
    let j_stored = line("transformer quantized", store, h_stored, n_stored, net.cfg.vocab, stored.bytes(), &stored_code);

    // **The fact table**: its rows are bytes, so its dictionary is a byte a entry and its references are over
    // the byte's values. The store is the one `memory.bin` carries, if the run has it.
    if let Ok(store) = Store::load("corpus/memory.bin") {
        let mut rows: Vec<u8> = Vec::new();
        for (context, next) in store.facts.rows.iter() {
            rows.extend_from_slice(context);
            rows.push(*next);
        }
        let table = code_bytes(&rows);
        // **The artifact with the facts in it.** One file, two sections, and `V` its length: the weights as
        // they are carried (the packed form when that is shorter) and the fact rows as their own bytes. The
        // section headers are counted, because a reader needs them.
        let packed_weights = int8.compress();
        let weights_bytes = int8.encode();
        let weights_section = if packed_weights.len() < weights_bytes.len() { packed_weights } else { weights_bytes };
        let mut shipped = labeed::container::Container::new();
        shipped.push("weights", weights_section.clone()).expect("one weights section");
        shipped.push("facts", rows.clone()).expect("one facts section");
        let shipped_weights = shipped.bytes();
        // The facts' coded form is written and read back, not projected: its length is the file's, and the
        // container with that section in it is built the same way as the one above.
        let facts_file = labeed::code::encode_bytes(&rows);
        let mut coded_container = labeed::container::Container::new();
        coded_container.push("weights", weights_section.clone()).expect("one weights section");
        coded_container.push("facts", facts_file.clone()).expect("one facts section");
        let facts_coded = facts_file.len();
        let shipped_coded = coded_container.bytes();
        println!(
            "SHIPPED|sections 2|weights {} bytes|facts {} bytes|container {} bytes|facts coded {} bytes|container coded {} bytes|8V container {:.4}|8V coded {:.4}|measured",
            weights_section.len(),
            rows.len(),
            shipped_weights,
            facts_coded,
            shipped_coded,
            8.0 * shipped_weights as f64,
            8.0 * shipped_coded as f64
        );
        println!(
            "STORE|fact table|rows {}|V flat {} bytes|values {}|distinct {}|ref {} bits|V coded {:.4} bytes|code {:.4} bits|8V flat {:.4}|measured",
            store.facts.rows.len(),
            store.facts.bytes(),
            table.values,
            table.distinct,
            table.ref_bits,
            bits_bytes(&table) / 8.0,
            bits_bytes(&table),
            8.0 * store.facts.bytes() as f64,
        );
    }

    // **The ranking.** `J` for the map and for the transformer, at both prices, and the text at which the
    // transformer's better `H` pays for its bigger store.
    let map_flat = map.bytes();
    let map_coded = ((map_code.bits() / 8.0).ceil() as usize).min(map_flat);
    let net_flat = net.bytes();
    let net_coded = ((net_code.bits() / 8.0).ceil() as usize).min(net_flat);
    for (name, v_map, v_net) in [
        ("flat", map_flat, net_flat),
        ("charged", map_coded, net_coded),
    ] {
        let dh = h_map - h_net;
        let dv = v_net as f64 - v_map as f64;
        let pays = if dh > 0.0 { 8.0 * dv / (dh * BITS as f64) } else { f64::INFINITY };
        println!(
            "RANK|{name}|map V {v_map}|transformer V {v_net}|dH {dh:.6} bits a bit|dN pays {pays:.0} positions|dN pays in text {:.0} bytes|{}|computed",
            pays / BITS as f64,
            if j_net < j_map { "transformer cheaper at N" } else { "map cheaper at N" }
        );
    }
    println!(
        "GAIN|J bigram {j_bigram:.4}|J map {j_map:.4}|J transformer {j_net:.4}|J transformer quantized {j_stored:.4}|computed"
    );
    ExitCode::SUCCESS
}
