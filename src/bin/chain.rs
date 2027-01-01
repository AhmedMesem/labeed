//! **A gate whose key is another gate's output.**
//!
//! The model the tree has now is eight gates, one a bit, each reading two bits of the byte before it. Its key is two
//! context bits and nothing else, so a bit that needs a third one cannot be read by it at all. Here one source of a gate
//! may name another output's value instead of a context bit, so the key of one gate is the output of another, and the
//! question is the one the brief names: does that composition pay for itself, and where?
//!
//! **The price is the tree's own.** `J = H*N + 8V + log2 M` through `labeed::objective`. `V` is the state in bytes: nine
//! for the flat wiring, eleven for the chained one, because a source that may name an output needs four bits where a
//! context bit needs three. The chain's whole cost is those sixteen bits of store and the bits of selection that come with
//! the wider candidate set; what it buys is a bit the flat wiring cannot read.
//!
//! **The expectation, written before the run.** On `chainable` one output of eight is a three-input XOR whose third input
//! is another output's own bit, so the flat wiring prices that bit at a coin and the chained wiring prices it at nothing.
//! The chain is expected to win by about `N` bits against sixteen, and to pay from the `N` where one bit a position covers
//! sixteen bits of store. On `plain` every output reads two context bits, so the chain is expected to be refused, and the
//! refusal is expected to be exact: the same `H`, and a `J` higher by the sixteen bits of store and the selection term.
//!
//! **The arithmetic.** A gate is a boolean operation on two bits, a fit is a count and a comparison of two sums, and the
//! price is `H*N + 8V + log2 M`. Nothing is subtracted in the law; the differences the lines print are between two prices.

#![allow(clippy::needless_range_loop)]

use labeed::{BITS, objective};
use std::process::ExitCode;

/// **Where a gate's input comes from**: a bit of the byte before, or the value of another output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Context(usize),
    Output(usize),
}

impl Source {
    fn read(self, context: u8, outputs: u8) -> u8 {
        match self {
            Source::Context(k) => (context >> k) & 1,
            Source::Output(o) => (outputs >> o) & 1,
        }
    }
}

/// One output's gate: the operation, the two sources it reads, and how sharp it is.
#[derive(Clone, Copy)]
struct Gate {
    op: u8,
    a: Source,
    b: Source,
    sharp: bool,
}

fn answer(gate: Gate, context: u8, outputs: u8) -> u8 {
    let a = gate.a.read(context, outputs);
    let b = gate.b.read(context, outputs);
    match gate.op {
        0 => a ^ b,
        1 => a & b,
        2 => a | b,
        _ => 0,
    }
}

/// **The chance a gate gives the bit one.** `coin` is a half; the others are `sigmoid(s * (2g - 1))` on the gate's
/// answer, the two sharpnesses the class carries.
fn chance(gate: Gate, context: u8, outputs: u8) -> f64 {
    if gate.op == 3 {
        return 0.5;
    }
    let scale = if gate.sharp { 8.0 } else { 2.0 };
    let value = answer(gate, context, outputs);
    1.0 / (1.0 + (-scale * (2.0 * value as f64 - 1.0)).exp())
}

fn bit_cost(gate: Gate, context: u8, outputs: u8, came: u8) -> f64 {
    let p = chance(gate, context, outputs);
    let chance = if came == 1 { p } else { 1.0 - p };
    -chance.log2()
}

/// **`H` for a whole wiring**, the bits a position, and the positions it was measured on. Output `o` may read an output
/// below it, so the eight are computed in order.
fn price(gates: &[Gate; BITS], text: &[u8]) -> (f64, usize) {
    let mut bits = 0.0;
    for at in 1..text.len() {
        let context = text[at - 1];
        let actual = text[at];
        let mut outputs = 0u8;
        for o in 0..BITS {
            let gate = gates[o];
            bits += bit_cost(gate, context, outputs, (actual >> o) & 1);
            outputs |= answer(gate, context, outputs) << o;
        }
    }
    let positions = text.len().saturating_sub(1);
    (bits / positions.max(1) as f64, positions)
}

/// **The outputs below `o`, as a gate above them would see them.** Computed once an output and reused by every candidate
/// for the next one, so a candidate costs one comparison a position and not a pass over the wiring.
fn below(gates: &[Gate; BITS], o: usize, text: &[u8]) -> Vec<u8> {
    (1..text.len())
        .map(|at| {
            let context = text[at - 1];
            let mut outputs = 0u8;
            for k in 0..o {
                outputs |= answer(gates[k], context, outputs) << k;
            }
            outputs
        })
        .collect()
}

/// **The fit, one output at a time and in order.** A gate is chosen by the bits it costs on the training text; an output
/// may read the outputs already chosen below it, which is what makes the chain a chain and not a longer window.
fn fit(text: &[u8], chained: bool) -> ([Gate; BITS], usize) {
    let mut gates = [Gate { op: 3, a: Source::Context(0), b: Source::Context(1), sharp: false }; BITS];
    let mut measured = 0usize;
    for o in 0..BITS {
        let mut sources: Vec<Source> = (0..BITS).map(Source::Context).collect();
        if chained {
            sources.extend((0..o).map(Source::Output));
        }
        let seen = below(&gates, o, text);
        let mut best: Option<(f64, Gate)> = None;
        for op in 0..4u8 {
            for a in &sources {
                for b in &sources {
                    for sharp in [false, true] {
                        let gate = Gate { op, a: *a, b: *b, sharp };
                        measured += 1;
                        let mut cost = 0.0;
                        for (at, outputs) in seen.iter().enumerate() {
                            cost += bit_cost(gate, text[at], *outputs, (text[at + 1] >> o) & 1);
                        }
                        if best.as_ref().map(|(held, _)| cost < *held).unwrap_or(true) {
                            best = Some((cost, gate));
                        }
                    }
                }
            }
        }
        gates[o] = best.expect("a gate is always found").1;
    }
    (gates, measured)
}

/// **The world**: output `o` of the next byte is an operation on the bits of the byte before it. `chainable` gives output
/// zero the value the third input of output seven needs, which is the only way a chained gate can reach it.
fn world(kind: &str, prev: u8) -> u8 {
    let bit = |k: usize| (prev >> k) & 1;
    let mut out = 0u8;
    for o in 0..BITS {
        let (op, sources): (u8, Vec<usize>) = match (kind, o) {
            ("chainable", 0) => (0, vec![0, 1]),
            ("chainable", 7) => (0, vec![7, 0, 1]),
            (_, o) if o % 2 == 0 => (0, vec![o, (o + 1) % BITS]),
            (_, o) => (1, vec![o, (o + 1) % BITS]),
        };
        let mut value = bit(sources[0]);
        for k in &sources[1..] {
            value = match op {
                0 => value ^ bit(*k),
                1 => value & bit(*k),
                _ => value | bit(*k),
            };
        }
        out |= value << o;
    }
    out
}

/// **One stream**, so a run is the same sequence on every machine. The law on its own collapses to a two-cycle in a few
/// steps, and a text of two contexts teaches nothing: the noise is what makes the law a law and not a coincidence of the
/// start byte.
struct Rng(u64);

impl Rng {
    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// One text of the law, from a start byte, `chars` bytes long, with a bit flipped on the way at the noise's rate.
fn walk(kind: &str, start: u8, chars: usize, noise: f64, rng: &mut Rng) -> Vec<u8> {
    let mut text = Vec::with_capacity(chars + 1);
    let mut byte = start;
    text.push(byte);
    let threshold = (noise * 1024.0) as u64;
    for _ in 0..chars {
        byte = world(kind, byte);
        if threshold > 0 && rng.draw() % 1024 < threshold {
            byte ^= 1 << (rng.draw() % BITS as u64);
        }
        text.push(byte);
    }
    text
}

fn main() -> ExitCode {
    let chars: usize = std::env::var("CHARS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
    let noise: f64 = std::env::var("NOISE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);
    println!(
        "SETUP|chars {chars}|noise rate {noise}|seed {seed}|train start 5a|eval start a5|the same law, two walks|V 9 bytes flat|V 11 bytes chained|measured"
    );

    for (at, kind) in ["chainable", "plain"].into_iter().enumerate() {
        let mut rng = Rng(seed.wrapping_add(at as u64));
        let train = walk(kind, 0x5a, chars, noise, &mut rng);
        let eval = walk(kind, 0xa5, chars, noise, &mut rng);
        let (flat, flat_measured) = fit(&train, false);
        let (chained, chained_measured) = fit(&train, true);
        let (flat_h, n) = price(&flat, &eval);
        let (chain_h, _) = price(&chained, &eval);
        let flat_j = objective(flat_h, n, 9, flat_measured);
        let chain_j = objective(chain_h, n, 11, chained_measured);
        println!(
            "ARM|{kind}|flat|H {flat_h:.4}|N {n}|V 9|M {flat_measured}|J {flat_j:.0}|measured"
        );
        println!(
            "ARM|{kind}|chain|H {chain_h:.4}|N {n}|V 11|M {chained_measured}|J {chain_j:.0}|measured"
        );
        // **What the chain's store buys, and from which N.** Sixteen bits of store against the bits a position it saves:
        // the link pays from the `N` where the two are equal, and that `N` is the number a reader checks the bet on.
        let saved = flat_h - chain_h;
        let pays = if saved > 0.0 { format!("{:.0}", 16.0 / saved) } else { "never".to_string() };
        println!(
            "VERDICT|{kind}|flat J {flat_j:.0}|chain J {chain_j:.0}|the chain wins {}|the chain saves {saved:.4} bits a position|the chain pays from N {pays}|measured",
            chain_j < flat_j
        );
    }
    ExitCode::SUCCESS
}

