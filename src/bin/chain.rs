//! **The search: a chain of rules, built by flipping bits, checked by running it.**
//!
//! The measure is steps and variables and not bits: a chain is better when it reaches the output in fewer steps with
//! fewer variables. The search is UCT over one-bit flips of the chain, every node's value is the chain run on the input,
//! and only a chain that reaches the output can be the answer - there is no "almost" here, because a chain that does not
//! reach is not a chain.
//!
//! The search may move onto a chain that does not reach yet: a search that may only step onto a finished chain never
//! leaves the empty one. Every round prints where it is, with `reaches true` or `reaches false` said out loud, and the
//! answer at the end is a chain that reaches or the words that say none was found.

use labeed::chain::{Op, SLOTS, SLOT_BITS, State, VARS, cost, reaches, run, step};
use std::collections::HashSet;
use std::process::ExitCode;

const C: f64 = 1.2;

struct Node {
    state: State,
    value: f64,
    visits: usize,
    reward: f64,
    children: Vec<usize>,
    tried: Vec<u8>,
}

/// **What a chain is worth to the search.** A chain that reaches is worth one and a little for being cheap; a chain that
/// does not reach is worth a fraction of one, and the fraction is how close its numbers land. The fraction is a guide and
/// not a claim: it is never printed as a result, and a chain that does not reach is never reported as one.
fn value(state: State, input: &[i64; VARS], output: &[i64; VARS]) -> f64 {
    if reaches(state, input, output) {
        let (steps, vars) = cost(state);
        return 1.0 + 1.0 / (1.0 + (steps + vars) as f64);
    }
    if cost(state) == (0, 0) {
        // The empty chain is worth nothing: a chain of no rules is not a step toward the output, and a search that scored
        // it the same as a chain that already lands one number would sit on it forever.
        return 0.0;
    }
    let got = run(state, input);
    let mut near = 0.0;
    for index in 0..VARS {
        let distance = (got[index] as f64 - output[index] as f64).abs();
        near += 1.0 / (1.0 + distance);
    }
    0.5 * near / VARS as f64
}

fn describe(state: State) -> String {
    let mut out = Vec::new();
    for index in 0..SLOTS {
        let held = step(state, index);
        if held.op == Op::Nop {
            continue;
        }
        out.push(format!("{:?}(a={},b={},c={})", held.op, held.a, held.b, held.c));
    }
    out.join(" -> ")
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    // **The first problem**: two numbers in and two numbers out, and nothing else in the vector.
    let input: [i64; VARS] = [2, 3, 0, 0];
    let output: [i64; VARS] = [6, 9, 0, 0];
    println!("PROBLEM|input {input:?}|output {output:?}|sha {sha}|set");

    let bits = (SLOTS * SLOT_BITS) as u8;
    let iters: usize = std::env::var("ITERS").ok().and_then(|value| value.parse().ok()).unwrap_or(5000);
    let mut state: State = 0;
    let mut seen: HashSet<State> = HashSet::new();
    seen.insert(state);
    let mut search_best: Option<(usize, usize, State)> = None;

    for rounds in 1..=12 {
        let mut nodes = vec![Node { state, value: value(state, &input, &output), visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() }];
        for _ in 0..iters {
            let mut at = 0usize;
            let mut path = vec![0usize];
            loop {
                let node = &nodes[at];
                let free: Vec<u8> = (0..bits).filter(|bit| !node.tried.contains(bit)).collect();
                if let Some(bit) = free.first() {
                    let next = node.state ^ (1u64 << bit);
                    seen.insert(next);
                    nodes.push(Node { state: next, value: value(next, &input, &output), visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() });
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
                let mut chosen = node.children[0];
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
                        chosen = *child;
                    }
                }
                at = chosen;
                path.push(at);
                if nodes[at].visits == 0 {
                    break;
                }
            }
            let leaf = *path.last().unwrap_or(&0);
            let leaf_value = nodes[leaf].value;
            for index in path.iter().rev() {
                nodes[*index].visits += 1;
                nodes[*index].reward += leaf_value;
            }
        }

        // **Where the next round starts**: the best chain this round measured, reaching or not.
        let mut climb: Option<(f64, State)> = None;
        // **What may be the answer**: only a chain that reaches.
        let mut answer: Option<(usize, usize, State)> = None;
        for node in &nodes {
            if climb.map(|(held, _)| node.value > held).unwrap_or(true) {
                climb = Some((node.value, node.state));
            }
            if reaches(node.state, &input, &output) {
                let (steps, vars) = cost(node.state);
                if answer.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                    answer = Some((steps, vars, node.state));
                }
            }
        }
        if let Some((_, found)) = climb {
            state = found;
        }
        if let Some((steps, vars, found)) = answer {
            let cheaper = search_best.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true);
            if cheaper {
                search_best = Some((steps, vars, found));
            }
        }
        let (steps, vars) = cost(state);
        println!(
            "ROUND|{rounds}|{steps} steps|{vars} vars|reaches {}|{}|states measured {}|sha {sha}|measured",
            reaches(state, &input, &output),
            describe(state),
            seen.len()
        );
        if search_best.map(|(steps, vars, _)| steps + vars <= 2).unwrap_or(false) {
            break;
        }
    }

    // **The floor of the search**: every chain of one and every chain of two slots, run and compared. The search above
    // is what finds a chain, and this is what says whether a shorter one exists, because a chain of two rules is cheap
    // enough to exhaust and a claim that nothing shorter reaches is worth measuring and not asserting.
    let mut best = search_best;
    let mut swept = 0usize;
    let fields: Vec<u64> = (0..(1u64 << SLOT_BITS)).collect();
    for first in 0..SLOTS {
        for one in &fields {
            let single = one << (first * SLOT_BITS);
            swept += 1;
            if reaches(single, &input, &output) {
                let (steps, vars) = cost(single);
                if best.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                    best = Some((steps, vars, single));
                }
            }
            for second in (first + 1)..SLOTS {
                for two in &fields {
                    let pair = single | (two << (second * SLOT_BITS));
                    swept += 1;
                    if reaches(pair, &input, &output) {
                        let (steps, vars) = cost(pair);
                        if best.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                            best = Some((steps, vars, pair));
                        }
                    }
                }
            }
        }
    }
    match search_best {
        Some((steps, vars, state)) => println!("SEARCH|{steps} steps|{vars} vars|{}|sha {sha}|measured", describe(state)),
        None => println!("SEARCH|none|no chain the search built reaches the output|states measured {}|sha {sha}|measured", seen.len()),
    }
    println!("SWEPT|chains of one and two rules|states measured {swept}|sha {sha}|measured");

    match best {
        Some((steps, vars, state)) => println!(
            "BEST|{steps} steps|{vars} vars|{}|result {:?}|the output {:?}|sha {sha}|measured",
            describe(state),
            run(state, &input),
            output
        ),
        None => println!("BEST|none|no chain reaches the output|states measured {}|sha {sha}|measured", seen.len() + swept),
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chain `x[0] *= 3; x[1] += x[0]`, the answer the search settles on.
    fn answer() -> State {
        let mut state: State = 0;
        state = labeed::chain::with_step(state, 0, labeed::chain::Step { op: Op::Mul, a: 0, b: 3, c: 3 });
        labeed::chain::with_step(state, 1, labeed::chain::Step { op: Op::Add, a: 1, b: 0, c: 0 })
    }

    /// A chain that does not reach: it doubles both numbers and stops.
    fn wrong() -> State {
        let mut state: State = 0;
        state = labeed::chain::with_step(state, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 0, c: 0 });
        labeed::chain::with_step(state, 1, labeed::chain::Step { op: Op::Add, a: 1, b: 1, c: 0 })
    }

    #[test]
    fn a_chain_that_reaches_is_worth_more_than_one_that_does_not() {
        let input: [i64; VARS] = [2, 3, 0, 0];
        let output: [i64; VARS] = [6, 9, 0, 0];
        assert!(reaches(answer(), &input, &output));
        assert!(!reaches(wrong(), &input, &output));
        // The distortion: if a chain that misses scored as high as one that lands, the search would have no reason to
        // prefer the answer, and this test would be green for the wrong reason.
        assert!(value(answer(), &input, &output) > value(wrong(), &input, &output));
        assert!(value(wrong(), &input, &output) > 0.0, "a chain that lands numbers is worth something as a guide");
    }

    #[test]
    fn the_empty_chain_is_worth_nothing_so_the_search_leaves_it() {
        let input: [i64; VARS] = [2, 3, 0, 0];
        let output: [i64; VARS] = [6, 9, 0, 0];
        assert_eq!(value(0, &input, &output), 0.0);
        assert!(value(wrong(), &input, &output) > value(0, &input, &output));
    }

    #[test]
    fn a_reaching_chain_is_preferred_to_a_cheaper_one_that_misses() {
        let input: [i64; VARS] = [2, 3, 0, 0];
        let output: [i64; VARS] = [6, 9, 0, 0];
        // `wrong` costs two steps and `answer` costs two, so the step count is not what decides this.
        assert_eq!(cost(wrong()).0, cost(answer()).0);
        assert!(value(answer(), &input, &output) > 1.0, "reaching is worth more than one, and a guide is worth less");
        assert!(value(wrong(), &input, &output) < 1.0);
    }
}
