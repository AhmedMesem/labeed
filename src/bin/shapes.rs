//! **A tree whose moves are shapes, not bits.**
//!
//! Every search in this chain decided one bit's read set at a time. The user's design has two things in it and nothing else:
//! a transformer that steers, and a tree that tries. So the moves here are shapes: a node picks a shape and its parameter,
//! the shape is fitted on the trajectory, and `J` decides.
//!
//! **The shapes available**: a table a position, a table shared by every position, a stack of two shared tables, the
//! relational shape, and softmax. **All five are moves in one list and all five are fitted from the trajectory** - none of
//! them is a matrix written down and left alone - so nothing sits outside the competition and there is no fixed number to
//! beat.
//!
//! * **`shared`**, a table shared by every position over `w` bits: `2^w` entries.
//! * **`compose`**, two shared tables stacked, the second reading the hidden bit and two raw neighbours.
//! * **`relational`**, four ternary weights a ring offset and a table a bit over the sum, trained by a hill climb.
//! * **`softmax`**, `q` and `k` a position, the weight computed, the attended value as the probability.
//!
//! `J = L(rule) + H + ops` in `k_B T ln2`, `H` is `sum of -log2 P(actual)`, and the ops are one key read a layer a bit a
//! transition. **The strict reading is the point**: the best shape is reported against the runner up, because that is the
//! only comparison that does not privilege one of them, and a shape that wins by being written down cheaper than the others
//! would be winning on the accounting and not on the law.

use std::process::ExitCode;
use labeed::world::{Rng, Trajectory};
use labeed::knobs;

const FLOOR: f64 = 1e-6;
/// **What the program costs, and how it was measured.** `PROGRAM_BITS` is the table routine's size, measured through
/// `xz -9` net of the container. A byte count of code is a measurement and not a choice.
#[allow(dead_code)]
const CLAIMS: [&str; 1] = ["PROGRAM_BITS"];

const PROGRAM_BITS: f64 = 2048.0;

fn window_key(n: usize, w: usize, state: u16, bit: usize) -> usize {
    let mut key = 0usize;
    for at in 0..w {
        let source = (bit + n + at).wrapping_sub(w / 2) % n;
        key = (key << 1) | ((state >> source) & 1) as usize;
    }
    key
}

fn surprise(ones: usize, zeros: usize, actual: bool) -> f64 {
    let total = (ones + zeros) as f64;
    let probability = ((if actual { ones } else { zeros }) as f64 + 0.5) / (total + 1.0);
    -(probability.max(FLOOR)).log2()
}

/// A shape's answer: what it costs, what it explains, and what it takes to run it.
struct Worth {
    name: String,
    bits: f64,
    h: f64,
    ops: f64,
    wrong: usize,
}

impl Worth {
    fn j(&self) -> f64 {
        self.bits + self.h + self.ops
    }
}

/// A table shared by every position.
fn shared(n: usize, w: usize, pairs: &[(u16, u16)], per_position: bool) -> Worth {
    let tables = if per_position { n } else { 1 };
    let mut counts = vec![vec![(0usize, 0usize); 1usize << w]; tables];
    for (state, next) in pairs {
        for bit in 0..n {
            let slot = if per_position { bit } else { 0 };
            let key = window_key(n, w, *state, bit);
            if ((*next >> bit) & 1) == 1 {
                counts[slot][key].1 += 1;
            } else {
                counts[slot][key].0 += 1;
            }
        }
    }
    let mut h = 0.0;
    let mut wrong = 0;
    for (state, next) in pairs {
        let mut out = 0u16;
        for bit in 0..n {
            let slot = if per_position { bit } else { 0 };
            let (zeros, ones) = counts[slot][window_key(n, w, *state, bit)];
            out |= ((ones > zeros) as u16) << bit;
            h += surprise(ones, zeros, ((*next >> bit) & 1) == 1);
        }
        if out != *next {
            wrong += 1;
        }
    }
    let entries = (tables * (1usize << w)) as f64;
    // **The assignment of a per-position table is free, and `classkey` already says so**: position `i` reads table `i`,
    // so which table it reads is the position itself and costs nothing. This line charged `n·log2(n)` for it - `64` bits
    // at `n = 16` - and that is the one object in the tree with two prices: `classkey`'s `POSITION` line charges the
    // table and nothing for the assignment, and this one charged the table and the assignment. A shared table is the
    // other case: it is one table every position reads, so the only thing left to say is its width, `log2(n)`.
    let assignment = if per_position { 0.0 } else { (n as f64).log2() };
    let bits = entries + assignment + (n as f64).log2() + PROGRAM_BITS;
    Worth {
        name: if per_position { format!("per-position table w{w}") } else { format!("shared table w{w}") },
        bits,
        h,
        ops: (pairs.len() * n) as f64,
        wrong,
    }
}

/// Two shared tables stacked: the hidden one over `w1` bits, the second over the hidden bit and two raw neighbours.
fn compose(n: usize, w1: usize, pairs: &[(u16, u16)]) -> Worth {
    let hidden = shared(n, w1, pairs, false);
    let mut hidden_counts = vec![(0usize, 0usize); 1usize << w1];
    for (state, next) in pairs {
        for bit in 0..n {
            let key = window_key(n, w1, *state, bit);
            if ((*next >> bit) & 1) == 1 {
                hidden_counts[key].1 += 1;
            } else {
                hidden_counts[key].0 += 1;
            }
        }
    }
    let hidden_out = |state: u16| -> u16 {
        let mut out = 0u16;
        for bit in 0..n {
            let (zeros, ones) = hidden_counts[window_key(n, w1, state, bit)];
            out |= ((ones > zeros) as u16) << bit;
        }
        out
    };
    let mut counts = [(0usize, 0usize); 8];
    for (state, next) in pairs {
        let hidden_state = hidden_out(*state);
        for bit in 0..n {
            let mut key = ((hidden_state >> bit) & 1) as usize;
            for offset in [n - 2, 2] {
                key = (key << 1) | ((*state >> ((bit + offset) % n)) & 1) as usize;
            }
            if ((*next >> bit) & 1) == 1 {
                counts[key].1 += 1;
            } else {
                counts[key].0 += 1;
            }
        }
    }
    let mut h = 0.0;
    let mut wrong = 0;
    for (state, next) in pairs {
        let hidden_state = hidden_out(*state);
        let mut out = 0u16;
        for bit in 0..n {
            let mut key = ((hidden_state >> bit) & 1) as usize;
            for offset in [n - 2, 2] {
                key = (key << 1) | ((*state >> ((bit + offset) % n)) & 1) as usize;
            }
            let (zeros, ones) = counts[key];
            out |= ((ones > zeros) as u16) << bit;
            h += surprise(zeros, ones, ((*next >> bit) & 1) == 1);
        }
        if out != *next {
            wrong += 1;
        }
    }
    let bits = hidden.bits + 8.0 + (n as f64).log2();
    Worth { name: format!("compose w1={w1}"), bits, h, ops: (2 * pairs.len() * n) as f64, wrong }
}


/// The relational shape: four ternary weights a ring offset, shared by every position, and a table a bit over the sum.
fn rel_score(weights: &[i8], n: usize, state: u16, bit: usize) -> usize {
    let own = ((state >> bit) & 1) as usize;
    let mut total = 0isize;
    for offset in 1..n {
        let source = (bit + offset) % n;
        let value = ((state >> source) & 1) as usize;
        total += weights[(own * 2 + value) * n + offset] as isize;
    }
    (total + n as isize - 1) as usize
}

fn rel_fit(weights: &[i8], n: usize, pairs: &[(u16, u16)]) -> Vec<Vec<(usize, usize)>> {
    let mut counts = vec![vec![(0usize, 0usize); 2 * n - 1]; n];
    for (bit, slot) in counts.iter_mut().enumerate() {
        let mut votes = vec![(0usize, 0usize); 2 * n - 1];
        for (state, next) in pairs {
            let key = rel_score(weights, n, *state, bit);
            if ((*next >> bit) & 1) == 1 {
                votes[key].1 += 1;
            } else {
                votes[key].0 += 1;
            }
        }
        *slot = votes;
    }
    counts
}

fn rel_h(weights: &[i8], n: usize, pairs: &[(u16, u16)], counts: &[Vec<(usize, usize)>]) -> f64 {
    let mut total = 0.0;
    for (state, next) in pairs {
        for bit in 0..n {
            let (zeros, ones) = counts[bit][rel_score(weights, n, *state, bit)];
            total += surprise(zeros, ones, ((*next >> bit) & 1) == 1);
        }
    }
    total
}

fn rel_wrong(weights: &[i8], n: usize, pairs: &[(u16, u16)], counts: &[Vec<(usize, usize)>]) -> usize {
    let mut wrong = 0;
    for (state, next) in pairs {
        let mut out = 0u16;
        for bit in 0..n {
            let (zeros, ones) = counts[bit][rel_score(weights, n, *state, bit)];
            out |= ((ones > zeros) as u16) << bit;
        }
        if out != *next {
            wrong += 1;
        }
    }
    wrong
}

fn relational(n: usize, pairs: &[(u16, u16)]) -> Worth {
    let mut weights = vec![0i8; 4 * n];
    let mut counts = rel_fit(&weights, n, pairs);
    let mut best_h = rel_h(&weights, n, pairs, &counts);
    for _ in 0..3 {
        let mut improved = false;
        for own in 0..2 {
            for value in 0..2 {
                for offset in 1..n {
                    let held = weights[(own * 2 + value) * n + offset];
                    let mut best = (best_h, held);
                    for candidate in [-1i8, 0, 1] {
                        weights[(own * 2 + value) * n + offset] = candidate;
                        let fitted = rel_fit(&weights, n, pairs);
                        let h = rel_h(&weights, n, pairs, &fitted);
                        if h < best.0 {
                            best = (h, candidate);
                        }
                    }
                    weights[(own * 2 + value) * n + offset] = best.1;
                    counts = rel_fit(&weights, n, pairs);
                    if best.0 < best_h {
                        best_h = best.0;
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    let mut distinct: Vec<&Vec<(usize, usize)>> = Vec::new();
    for table in &counts {
        if !distinct.contains(&table) {
            distinct.push(table);
        }
    }
    let entries: f64 = distinct.iter().map(|table| table.len() as f64).sum();
    let bits = (4 * (n - 1)) as f64 * 3f64.log2()
        + entries
        + (n as f64) * (distinct.len() as f64).log2()
        + (n as f64).log2()
        + PROGRAM_BITS;
    Worth {
        name: "relational".to_string(),
        bits,
        h: best_h,
        ops: (pairs.len() * n) as f64,
        wrong: rel_wrong(&weights, n, pairs, &counts),
    }
}

/// The softmax shape: `q` and `k` a position, the weight computed, the attended value as the probability.
fn softmax_shape(n: usize, pairs: &[(u16, u16)], rng: &mut Rng) -> Worth {
    let draw = |rng: &mut Rng| (rng.below(5) as i8) - 2;
    let mut q: Vec<[i8; 2]> = (0..n).map(|_| [draw(rng), draw(rng)]).collect();
    let mut k: Vec<[i8; 2]> = (0..n).map(|_| [draw(rng), draw(rng)]).collect();
    let attend = |q: &Vec<[i8; 2]>, k: &Vec<[i8; 2]>, state: u16, bit: usize| -> f64 {
        let mut scores = vec![0.0f64; n];
        let mut best = f64::NEG_INFINITY;
        for (source, slot) in scores.iter_mut().enumerate() {
            *slot = (q[bit][0] * k[source][0] + q[bit][1] * k[source][1]) as f64;
            if *slot > best {
                best = *slot;
            }
        }
        let total: f64 = scores.iter().map(|score| (score - best).exp()).sum();
        let mut value = 0.0;
        for (source, score) in scores.iter().enumerate() {
            value += (score - best).exp() / total * ((state >> source) & 1) as f64;
        }
        value
    };
    let h_of = |q: &Vec<[i8; 2]>, k: &Vec<[i8; 2]>| -> f64 {
        let mut total = 0.0;
        for (state, next) in pairs {
            for bit in 0..n {
                let attended = attend(q, k, *state, bit);
                let probability = if ((*next >> bit) & 1) == 1 { attended } else { 1.0 - attended };
                total += -(probability.max(FLOOR)).log2();
            }
        }
        total
    };
    let mut best_h = h_of(&q, &k);
    for _ in 0..2 {
        let mut improved = false;
        for position in 0..n {
            for axis in 0..2 {
                let held = q[position][axis];
                let mut best = (best_h, held);
                for candidate in -2i8..=2 {
                    q[position][axis] = candidate;
                    let h = h_of(&q, &k);
                    if h < best.0 {
                        best = (h, candidate);
                    }
                }
                q[position][axis] = best.1;
                if best.0 < best_h {
                    best_h = best.0;
                    improved = true;
                }
                let held = k[position][axis];
                let mut best = (best_h, held);
                for candidate in -2i8..=2 {
                    k[position][axis] = candidate;
                    let h = h_of(&q, &k);
                    if h < best.0 {
                        best = (h, candidate);
                    }
                }
                k[position][axis] = best.1;
                if best.0 < best_h {
                    best_h = best.0;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    let mut wrong = 0;
    for (state, next) in pairs {
        let mut out = 0u16;
        for bit in 0..n {
            out |= ((attend(&q, &k, *state, bit) > 0.5) as u16) << bit;
        }
        if out != *next {
            wrong += 1;
        }
    }
    // **Its program is its own routine**: 336 bytes through `xz -9` less the 32-byte container, `2432` bits, measured the
    // same way as the table routine's `2048`. The two are not made equal: each is charged what its own source costs.
    let bits = ((n * 2 * 2) as f64) * 5f64.log2() + 2432.0;
    Worth { name: "softmax".to_string(), bits, h: best_h, ops: (pairs.len() * n * n) as f64, wrong }
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 16);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    println!("SETUP|n {n}|steps {steps}|noise rate {noise}|moves are shapes|J = L(rule) + H + ops, unit k_B T ln2|every shape is a move, the per-position table among them|measured");

    for world_kind in ["parity", "single"] {
        for planted_w in [4usize, 6] {
            let mut rng = Rng::new(seed);
            let width = 1usize << planted_w;
            let mut rule_a = vec![0u8; width];
            let mut rule_b = vec![0u8; width];
            for entry in rule_a.iter_mut() {
                *entry = rng.below(2) as u8;
            }
            for entry in rule_b.iter_mut() {
                *entry = rng.below(2) as u8;
            }
            let mut fixed = vec![0u8; n * width];
            for bit in 0..n {
                let rule = if world_kind == "parity" && bit % 2 == 1 { &rule_b } else { &rule_a };
                fixed[bit * width..(bit + 1) * width].copy_from_slice(rule);
            }
            let start = rng.below(1u64 << n) as u16;
            let world = Trajectory::walk_local(
                |state| {
                    let mut out = 0u16;
                    for bit in 0..n {
                        out |= ((fixed[bit * width + window_key(n, planted_w, state, bit)] & 1) as u16) << bit;
                    }
                    out
                },
                n,
                start,
                steps,
                noise,
                &mut rng,
            );
            let pairs = world.pairs();

            // **The moves**: a shape and its parameter.
            let mut moves: Vec<Worth> = Vec::new();
            // **The table is the smallest transformer**: a lookup, which is a transformer with its weights written out.
            // It competes like every other shape, and the per-position one is the shape that carries a table a position.
            for w in 2..=7 {
                moves.push(shared(n, w, &pairs, false));
                moves.push(shared(n, w, &pairs, true));
            }
            for w1 in 2..=4 {
                moves.push(compose(n, w1, &pairs));
            }
            moves.push(relational(n, &pairs));
            moves.push(softmax_shape(n, &pairs, &mut rng));
            // **The shape that wins was chosen out of the ones that competed, and that choice is part of describing it.**
            // A winner's `J` that does not say which of the moves it is is a shape picked for free: `log2` of the number
            // tried, `log2(19) = 4.25` bits at the default grid, charged to every move alike so the order does not move
            // and the number a shape is judged on does. This is the same rule `classkey` charges its splits by, and the
            // table shape was the one place in the tree where a search cost nothing.
            let selection = (moves.len() as f64).log2();
            for shape in moves.iter_mut() {
                shape.bits += selection;
            }
            println!(
                "SELECTION|moves {}|each shape pays log2({}) = {selection:.2} bits for being the one chosen|measured",
                moves.len(),
                moves.len()
            );
            let mut best: Option<(usize, f64)> = None;
            let mut nodes_before_best = 0;
            for (at, shape) in moves.iter().enumerate() {
                println!(
                    "NODE|world {world_kind}|window {planted_w}|{at}|{}|L {:.0}|H {:.0}|J {:.0}|wrong {}|measured",
                    shape.name,
                    shape.bits,
                    shape.h,
                    shape.j(),
                    shape.wrong
                );
                if best.as_ref().map(|(_, held)| shape.j() < *held).unwrap_or(true) {
                    best = Some((at, shape.j()));
                    nodes_before_best = at + 1;
                }
            }
            let (at, j) = best.expect("a move");
            let runner_up = moves.iter().filter(|shape| shape.j() > j).map(|shape| shape.j()).fold(f64::INFINITY, f64::min);
            println!(
                "BEST|world {world_kind}|window {planted_w}|{}|J {j:.0}|nodes before the best {nodes_before_best}|runner up J {runner_up:.0}|the best shape is {:.0} bits under it|measured",
                moves[at].name,
                runner_up - j
            );
        }
    }
    ExitCode::SUCCESS
}
