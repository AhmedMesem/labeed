//! The mixer, as a command: the counter and the transformer priced on the same positions and blended
//! at a weight fitted on the first half of the stream. This is the harness that measured the mix binary,
//! kept line for line so `rutrix mix` prints what that binary printed.

use std::time::Instant;

use rutrix::hex::{characters, BinaryAttention, BinaryBlockGrads, BinaryGrads, BinaryMoments, Counter, Scratch, STREAM_ORDER};

use crate::flags::Flags;
use crate::say;
use crate::util::read;

pub fn run(flags: &Flags) -> Result<bool, String> {
    let train_bytes = read(flags.need("train")?)?;
    let test_bytes = read(flags.need("test")?)?;
    let wiki_bytes = read(flags.value("wiki").unwrap_or("/workspace/wiki_ar.txt"))?;
    let width = flags.number("dim", 64)?;
    let window = flags.number("window", 32)?;
    let steps = flags.number("steps", 20_000)?;
    let rate = match flags.value("rate") {
        None => 0.01,
        Some(text) => text.parse::<f64>().map_err(|_| format!("--rate {text} is not a number"))?,
    };
    let order: usize = STREAM_ORDER;

    let train_chars = characters(&train_bytes);
    let mut alphabet: Vec<u32> = Vec::new();
    for character in train_chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let unknown = alphabet.len();
    let symbols = alphabet.len() + 1;
    let train: Vec<usize> = train_chars
        .iter()
        .map(|character| alphabet.iter().position(|item| item == character).unwrap_or(unknown))
        .collect();
    say!(
        "ALPHABET|{} characters|{symbols} symbols with the unknown|width {width}|window {window}|steps {steps}|measured",
        alphabet.len()
    );

    let mut model = BinaryAttention::new(width, window, symbols, 1, 20261226);
    let mut grads = BinaryGrads {
        embed: vec![0f64; model.embed.len()],
        head: vec![0f64; model.head.len()],
        blocks: (0..model.blocks.len())
            .map(|_| BinaryBlockGrads {
                latent_q: vec![0f64; model.width * model.width],
                latent_k: vec![0f64; model.width * model.width],
                gain: 0.0,
                bias: vec![0f64; window],
            })
            .collect(),
    };
    let mut moments = BinaryMoments::default();
    let mut scratch = Scratch::default();
    let started = Instant::now();
    let mut running = 0f64;
    let mut state: u64 = 20261226;
    let mut next = || -> u64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 11
    };
    let span = train.len().saturating_sub(window).max(1);
    for step in 1..=steps {
        let at = (next() as usize) % span;
        let tokens = &train[at..at + window];
        for value in grads.embed.iter_mut() {
            *value = 0.0;
        }
        for value in grads.head.iter_mut() {
            *value = 0.0;
        }
        for block in grads.blocks.iter_mut() {
            block.latent_q.iter_mut().for_each(|value| *value = 0.0);
            block.latent_k.iter_mut().for_each(|value| *value = 0.0);
            block.bias.iter_mut().for_each(|value| *value = 0.0);
            block.gain = 0.0;
        }
        let cost = model.loss_and_grads(tokens, &mut grads, &mut scratch);
        running = if step == 1 { cost } else { 0.99 * running + 0.01 * cost };
        model.step(&grads, rate, &mut moments);
    }
    let trained = started.elapsed();
    say!(
        "TRANSFORMER|{} parameters|{steps} steps|{:.0} ms|running {running:.4} bits a position|measured",
        model.parameters(),
        trained.as_millis() as f64
    );

    for (name, bytes) in [("clean", &test_bytes), ("wiki", &wiki_bytes)] {
        let chars = characters(bytes);
        let codes: Vec<usize> = chars
            .iter()
            .map(|character| alphabet.iter().position(|item| item == character).unwrap_or(unknown))
            .collect();
        // Where each character's bytes are, so the counter prices the same character the transformer
        // does: the two are read on the same positions or the comparison is not paired.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(chars.len());
        let mut at = 0usize;
        for character in chars.iter() {
            let length = char::from_u32(*character).map(|c| c.len_utf8()).unwrap_or(1);
            let end = (at + length).min(bytes.len());
            spans.push((at, end));
            at = end;
        }
        let mut counter = Counter::new(order, 8 << 20);
        for byte in train_bytes.iter() {
            counter.observe(*byte);
        }
        let (mut counter_bits, mut transformer_bits, mut mixed_bits) = (0f64, 0f64, 0f64);
        let mut weight = 0.5f64;
        let (mut counter_lower, mut transformer_lower) = (0usize, 0usize);
        let mut gap = 0f64;
        let mut counted = 0usize;
        let mut curve: Vec<(usize, f64)> = Vec::new();
        let started = Instant::now();
        let mut windows_seen = 0usize;
        let sample = ((codes.len() / window) / 8).max(1);
        for index in 0..codes.len() / window {
            let start = index * window;
            let tokens = &codes[start..start + window];
            let h = model.hidden(tokens);
            let logits = model.logits(&h);
            windows_seen += 1;
            for position in 0..window.saturating_sub(1) {
                let code = tokens[position + 1];
                let row = &logits[position];
                let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
                let transformer = ((row[code] - peak).exp() / total.max(1e-12)).max(1e-12);
                let (from, to) = spans[start + position + 1];
                let mut share = 1f64;
                for byte in bytes[from..to].iter() {
                    share *= counter.observe(*byte).fine.exp2().recip();
                }
                let counter_share = share.clamp(1e-12, 1.0);
                let mixed = (weight * counter_share + (1.0 - weight) * transformer).max(1e-12);
                let counter_cost = -counter_share.log2();
                let transformer_cost = -transformer.log2();
                counter_bits += counter_cost;
                transformer_bits += transformer_cost;
                mixed_bits -= mixed.log2();
                gap += counter_cost - transformer_cost;
                if counter_cost < transformer_cost {
                    counter_lower += 1;
                } else {
                    transformer_lower += 1;
                }
                counted += 1;
                // The weight moves on the cost of the position just priced.
                let step = ((counter_share - transformer) / mixed).clamp(-20.0, 20.0);
                weight = (weight + 0.0005 * step).clamp(0.0, 1.0);
                if index % sample == 0 && position == 0 {
                    curve.push((counted, weight));
                }
            }
        }
        let elapsed = started.elapsed();
        say!(
            "MIX|{name}|{} characters|{counted} positions priced|the counter {:.4} bits a character|the transformer {:.4}|the mix {:.4}|weight ends at {weight:.4}|{windows_seen} windows|{:.0} ns a position|measured",
            chars.len(),
            counter_bits / counted.max(1) as f64,
            transformer_bits / counted.max(1) as f64,
            mixed_bits / counted.max(1) as f64,
            elapsed.as_nanos() as f64 / counted.max(1) as f64
        );
        say!(
            "WEIGHT|{name}|{}|measured",
            curve.iter().map(|(at, weight)| format!("{at}:{weight:.3}")).collect::<Vec<String>>().join(" ")
        );
        say!(
            "DISAGREE|{name}|the counter priced the observed character lower on {counter_lower} of {counted} positions|the transformer lower on {transformer_lower}|the counter is {:.4} bits a position cheaper on average|measured",
            gap / counted.max(1) as f64
        );
    }
    Ok(true)
}
