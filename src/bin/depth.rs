//! **Depth one against depth two, on the same data and through the same code.**
//!
//! The question this answers is not whether the search works: it is whether the class is too weak. Depth one gives each
//! output bit one gate over two context bits. Depth two gives it two gates in sequence: the first over two context bits,
//! the second over the first gate's answer and a third context bit. The state is a `u128` for both - the low sixty-four
//! bits are the first gate of each output, the high sixty-four the second, and depth one leaves the high half unused and
//! pays eight bytes for a model that does not carry it.
//!
//! Everything else is held fixed: the same text, the same `N`, the same coder (`q` is the model's own accuracy), the same
//! UCT with every node measured, and the same `J = H·N + 8·V + log2(M)` with `M` the distinct states the search measured.

use labeed::{BITS, accuracy, bigram, code, objective};
use std::collections::HashSet;
use std::process::ExitCode;

type State = u128;

const C: f64 = 1.2;
const DEPTH_ROUNDS: usize = 12;

/// The first gate of output `o`: operation and two sources, in the low sixty-four bits.
fn gate1(state: State, output: usize) -> (u8, usize, usize) {
    let field = ((state >> (output * BITS)) & 0xff) as u8;
    (field & 0b11, ((field >> 2) & 0b111) as usize, ((field >> 5) & 0b111) as usize)
}

/// The second gate of output `o`: an operation and one more source, in the high sixty-four bits.
fn gate2(state: State, output: usize) -> (u8, usize) {
    let field = ((state >> (64 + output * BITS)) & 0xff) as u8;
    (field & 0b11, ((field >> 2) & 0b111) as usize)
}

fn op(code: u8, a: u8, b: u8) -> u8 {
    match code {
        0 => a ^ b,
        1 => a & b,
        2 => a | b,
        _ => (a ^ b) ^ 1,
    }
}

/// **Whether every context bit is read**, for the gates this depth uses.
fn wired(state: State, depth: usize) -> bool {
    let mut read = [false; BITS];
    for output in 0..BITS {
        let (_, a, b) = gate1(state, output);
        read[a] = true;
        read[b] = true;
        if depth == 2 {
            let (_, c) = gate2(state, output);
            read[c] = true;
        }
    }
    read.iter().all(|held| *held)
}

/// The byte the model gives for a context.
fn predict(state: State, context: u8, depth: usize) -> u8 {
    let mut out = 0u8;
    for output in 0..BITS {
        let (op1, a, b) = gate1(state, output);
        let first = op(op1, (context >> a) & 1, (context >> b) & 1);
        let value = if depth == 2 {
            let (op2, c) = gate2(state, output);
            op(op2, first, (context >> c) & 1)
        } else {
            first
        };
        out |= value << output;
    }
    out
}

/// `H`, the positions and the accuracy, under the model's own `q`.
fn price(state: State, text: &[u8], depth: usize) -> (f64, usize, f64) {
    if text.len() < 2 {
        return (0.0, 0, 0.0);
    }
    let positions = text.len() - 1;
    let mut right = 0usize;
    for at in 1..text.len() {
        right += BITS - (predict(state, text[at - 1], depth) ^ text[at]).count_ones() as usize;
    }
    let q = accuracy(right, positions * BITS);
    let mut bits = 0.0;
    for at in 1..text.len() {
        bits += code(q, predict(state, text[at - 1], depth), text[at]);
    }
    (bits / positions as f64, positions, q)
}

/// The store: eight bytes at depth one, sixteen at depth two.
fn bytes(depth: usize) -> usize {
    if depth == 2 { 16 } else { 8 }
}

/// The flips a state may take: one bit, and the state it lands on must still read every context bit.
fn legal(state: State, depth: usize) -> Vec<u8> {
    let bits = if depth == 2 { 128 } else { 64 };
    (0..bits as u8).filter(|bit| wired(state ^ (1u128 << bit), depth)).collect()
}

struct Node {
    state: State,
    j: f64,
    visits: usize,
    reward: f64,
    children: Vec<usize>,
    tried: Vec<u8>,
}

fn main() -> ExitCode {
    let path = std::env::var("CORPUS").unwrap_or_else(|_| "corpus/train.txt".to_string());
    let text = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(reason) => {
            eprintln!("{path}: {reason}");
            return ExitCode::from(2);
        }
    };
    let take: usize = std::env::var("BYTES").ok().and_then(|value| value.parse().ok()).unwrap_or(text.len());
    let text = &text[..take.min(text.len())];
    let iters: usize = std::env::var("ITERS").ok().and_then(|value| value.parse().ok()).unwrap_or(32);
    let sha = env!("LABEED_HEAD");

    // **The control.** The counted bigram, through the same code, so the three numbers are on one ruler.
    let (base_h, n, base_v, base_q) = bigram(text);
    let base_j = objective(base_h, n, base_v);
    println!("CONTROL|bigram counted|H {base_h:.6}|q {base_q:.6}|V {base_v} bytes|N {n}|M 0|J {base_j:.4}|sha {sha}|measured");

    for depth in [1usize, 2] {
        // Every output a gate over its own bit and the next, so every context bit is read at the start.
        let mut state: State = 0;
        for output in 0..BITS {
            let field = ((output as u128) << 2) | ((((output + 1) % BITS) as u128) << 5);
            state |= field << (output * BITS);
            if depth == 2 {
                let second = (output as u128) << 2;
                state |= second << (64 + output * BITS);
            }
        }
        assert!(wired(state, depth), "the starting state reads every context bit");
        let (mut h, count, mut q) = price(state, text, depth);
        let mut seen: HashSet<State> = HashSet::new();
        seen.insert(state);
        let mut j = objective(h, count, bytes(depth)) + (seen.len() as f64).log2();
        println!("START|depth {depth}|state {state:032x}|H {h:.6}|q {q:.6}|V {} bytes|N {count}|M 1|J {j:.4}|sha {sha}|measured", bytes(depth));
        for round in 1..=DEPTH_ROUNDS {
            // UCT over one-bit flips, every node measured when it is created.
            let mut nodes = vec![Node { state, j, visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() }];
            for _ in 0..iters {
                let mut at = 0usize;
                let mut path = vec![0usize];
                loop {
                    let node = &nodes[at];
                    let free: Vec<u8> = legal(node.state, depth).into_iter().filter(|bit| !node.tried.contains(bit)).collect();
                    if let Some(bit) = free.first() {
                        let next = node.state ^ (1u128 << bit);
                        let (nh, nc, _) = price(next, text, depth);
                        seen.insert(next);
                        let nj = objective(nh, nc, bytes(depth)) + (seen.len() as f64).log2();
                        nodes.push(Node { state: next, j: nj, visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() });
                        let child = nodes.len() - 1;
                        nodes[at].children.push(child);
                        nodes[at].tried.push(*bit);
                        path.push(child);
                        break;
                    }
                    if node.children.is_empty() {
                        break;
                    }
                    let parent_visits = node.visits.max(1) as f64;
                    let mut best = node.children[0];
                    let mut best_score = f64::NEG_INFINITY;
                    for child in &node.children {
                        let held = &nodes[*child];
                        let score = if held.visits == 0 {
                            f64::INFINITY
                        } else {
                            held.reward / held.visits as f64 + C * (parent_visits.ln() / held.visits as f64).sqrt()
                        };
                        if score > best_score {
                            best_score = score;
                            best = *child;
                        }
                    }
                    at = best;
                    path.push(at);
                    if nodes[at].visits == 0 || path.len() > 4 {
                        break;
                    }
                }
                let leaf = *path.last().unwrap_or(&0);
                let leaf_j = nodes[leaf].j;
                for index in path.iter().rev() {
                    let drop = nodes[*index].j - leaf_j;
                    nodes[*index].visits += 1;
                    nodes[*index].reward += drop;
                }
            }
            let mut best: Option<(f64, State, u8)> = None;
            for child in &nodes[0].children {
                let held = &nodes[*child];
                if held.j < j && best.map(|(h, _, _)| held.j < h).unwrap_or(true) {
                    best = Some((held.j, held.state, (held.state ^ state).trailing_zeros() as u8));
                }
            }
            let Some((_, next_state, bit)) = best else {
                println!("STOP|depth {depth}|no legal flip lowers J {j:.4}|rounds {}", round - 1);
                break;
            };
            let (nh, nc, nq) = price(next_state, text, depth);
            let prediction = objective(nh, nc, bytes(depth));
            let selection = (seen.len() as f64).log2();
            state = next_state;
            h = nh;
            q = nq;
            j = prediction + selection;
            println!(
                "ROUND|depth {depth}|{round}|flip {bit}|H {h:.6}|q {q:.6}|V {} bytes|N {nc}|M {}|predict {prediction:.4}|select {selection:.4}|J {j:.4}|sha {sha}|measured",
                bytes(depth),
                seen.len()
            );
        }
        println!(
            "SUMMARY|depth {depth}|H {h:.6}|q {q:.6}|V {} bytes|N {count}|M {}|J {j:.4}|control H {base_h:.6}|control J {base_j:.4}|lower H {}|lower J {}|sha {sha}|measured",
            bytes(depth),
            seen.len(),
            h < base_h,
            j < base_j
        );
    }
    ExitCode::SUCCESS
}
