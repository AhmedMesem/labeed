//! **The search: a chain of rules, built by flipping bits, checked by running it, and weighted by what it learned.**
//!
//! The measure is steps and variables and not bits: a chain is better when it reaches the output in fewer steps with
//! fewer variables. The search is UCT over one-bit flips of the chain, every node's value is the chain run on the input,
//! and only a chain that reaches the output can be the answer - there is no "almost" here, because a chain that does not
//! reach is not a chain.
//!
//! **The weights are the memory.** A rule carries a weight, the search tries the heaviest rule's bits first, and a chain
//! that reaches raises the weight of every rule it used. Nothing is stored anywhere else: no table, no file, no second
//! structure. A run teaches on one problem and then solves a second problem of the same kind twice - once with the
//! weights the first problem left and once with none - and prints both step counts, because the only reason to keep a
//! weight is that it makes the next problem cheaper, and a weight that does not is a printed result and not a hope.

use labeed::chain::{Op, SLOTS, SLOT_BITS, State, VARS, Weights, cost, preferred, reaches, run, slots, step};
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

/// **One problem, solved.** The search runs rounds until a round finds a chain that reaches, and the first such chain is
/// the answer: cheaper chains are the search's next job and not this one. The chain's rules are strengthened as soon as
/// it is found, which is the whole of what this tree calls learning.
fn solve(
    label: &str,
    input: &[i64; VARS],
    output: &[i64; VARS],
    weights: &mut Weights,
    iters: usize,
    sha: &str,
) -> (Option<(usize, usize, State)>, usize) {
    // **How long a chain this run looks for**: what the weights describe, or every slot when nothing is learned.
    let length = slots(weights);
    let bits = (length * SLOT_BITS) as u8;
    println!("{label}|SLOTS|chains of {length} rules|sha {sha}|measured");
    let mut state: State = 0;
    let mut seen: HashSet<State> = HashSet::new();
    seen.insert(state);
    let mut found: Option<(usize, usize, State)> = None;

    for rounds in 1..=12 {
        let mut nodes = vec![Node { state, value: value(state, input, output), visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() }];
        for _ in 0..iters {
            let mut at = 0usize;
            let mut path = vec![0usize];
            loop {
                let node = &nodes[at];
                let free: Vec<u8> = (0..bits).filter(|bit| !node.tried.contains(bit)).collect();
                // **The weight is read here**: the heaviest rule's bits are tried before the rest, so a rule that paid
                // off in an earlier problem is the first thing this one tries.
                let free = preferred(&free, weights);
                if let Some(bit) = free.first() {
                    let next = node.state ^ (1u64 << bit);
                    seen.insert(next);
                    nodes.push(Node { state: next, value: value(next, input, output), visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() });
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

        // **What may be the answer**: only a chain that reaches.
        let mut answer: Option<(usize, usize, State)> = None;
        let mut climb: Option<(f64, State)> = None;
        for node in &nodes {
            if climb.map(|(held, _)| node.value > held).unwrap_or(true) {
                climb = Some((node.value, node.state));
            }
            if reaches(node.state, input, output) {
                let (steps, vars) = cost(node.state);
                if answer.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                    answer = Some((steps, vars, node.state));
                }
            }
        }
        let (steps, vars) = climb.map(|(_, state)| cost(state)).unwrap_or((0, 0));
        let here = climb.map(|(_, state)| state).unwrap_or(0);
        println!(
            "{label}|ROUND|{rounds}|{steps} steps|{vars} vars|reaches {}|{}|states measured {}|sha {sha}|measured",
            reaches(here, input, output),
            describe(here),
            seen.len()
        );
        if let Some((steps, vars, chain)) = answer {
            found = Some((steps, vars, chain));
            break;
        }
        if let Some((_, climbed)) = climb {
            state = climbed;
        }
    }
    if let Some((steps, vars, chain)) = found {
        let raised = weights.strengthen(chain);
        println!(
            "{label}|FOUND|{steps} steps|{vars} vars|{}|result {:?}|the output {:?}|rules raised {raised}|sha {sha}|measured",
            describe(chain),
            run(chain, input),
            output
        );
    } else {
        println!("{label}|NOTFOUND|no chain reaches the output|states measured {}|sha {sha}|measured", seen.len());
    }
    (found, seen.len())
}

/// **The floor**: every chain of one rule and every chain of two rules, run and compared. The search finds a chain and
/// this says whether a shorter one exists, because a chain of two rules is cheap enough to exhaust and a claim that
/// nothing shorter reaches is worth measuring and not asserting.
fn floor(input: &[i64; VARS], output: &[i64; VARS]) -> Option<(usize, usize, State)> {
    let mut best: Option<(usize, usize, State)> = None;
    let fields: Vec<u64> = (0..(1u64 << SLOT_BITS)).collect();
    for first in 0..SLOTS {
        for one in &fields {
            let single = one << (first * SLOT_BITS);
            for second in (first + 1)..SLOTS {
                for two in &fields {
                    let pair = single | (two << (second * SLOT_BITS));
                    if reaches(pair, input, output) {
                        let (steps, vars) = cost(pair);
                        if best.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                            best = Some((steps, vars, pair));
                        }
                    }
                }
            }
            if reaches(single, input, output) {
                let (steps, vars) = cost(single);
                if best.map(|(s, v, _)| (steps, vars) < (s, v)).unwrap_or(true) {
                    best = Some((steps, vars, single));
                }
            }
        }
    }
    best
}

/// A problem from the environment, so a run can be pointed at a second problem without a rebuild.
fn numbers(name: &str) -> Option<[i64; VARS]> {
    let text = std::env::var(name).ok()?;
    let mut out = [0i64; VARS];
    let mut count = 0;
    for piece in text.split(',') {
        if count == VARS {
            return None;
        }
        out[count] = piece.trim().parse().ok()?;
        count += 1;
    }
    if count == VARS { Some(out) } else { None }
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let iters: usize = std::env::var("ITERS").ok().and_then(|value| value.parse().ok()).unwrap_or(5000);

    // **The first problem**: two numbers in and two numbers out, and nothing else in the vector. This is the one the tree
    // learns from.
    let first_in: [i64; VARS] = [2, 3, 0, 0];
    let first_out: [i64; VARS] = [6, 9, 0, 0];
    // **The second problem, of the same kind**: the same rules reach it, and the question is whether the weights the
    // first problem left make it cheaper.
    let second_in: [i64; VARS] = numbers("IN2").unwrap_or([4, 5, 0, 0]);
    let second_out: [i64; VARS] = numbers("OUT2").unwrap_or([10, 15, 0, 0]);
    println!("PROBLEM|first|input {first_in:?}|output {first_out:?}|sha {sha}|set");
    println!("PROBLEM|second|input {second_in:?}|output {second_out:?}|sha {sha}|set");

    // **The weights start with nothing learned**, so this is the number before any learning.
    let mut flat = Weights::new();
    let (before, before_states) = solve("BEFORE", &second_in, &second_out, &mut flat, iters, sha);

    // **Then the first problem is solved**, and solving it raises the weight of every rule the chain used.
    let mut taught = Weights::new();
    let (first, _first_states) = solve("TEACH", &first_in, &first_out, &mut taught, iters, sha);
    println!("WEIGHTS|raised by the first problem|{:.0} in total|sha {sha}|measured", taught.total());

    // **And the second problem again, with the weights.** Same search, same budget, same everything but the weights.
    let mut with = taught.clone();
    let (after, after_states) = solve("AFTER", &second_in, &second_out, &mut with, iters, sha);

    if let Some((steps, vars, chain)) = floor(&second_in, &second_out) {
        println!("FLOOR|{steps} steps|{vars} vars|{}|the cheapest chain of one or two rules|sha {sha}|measured", describe(chain));
    } else {
        println!("FLOOR|none|no chain of one or two rules reaches the output|sha {sha}|measured");
    }

    let steps_before = before.map(|(steps, _, _)| steps);
    let steps_after = after.map(|(steps, _, _)| steps);
    match (steps_before, steps_after) {
        (Some(b), Some(a)) => println!(
            "STEPS|before {b}|after {a}|lower {}|states before {before_states}|states after {after_states}|sha {sha}|measured",
            a < b
        ),
        (Some(b), None) => println!("STEPS|before {b}|after none|the weights lost the chain|states before {before_states}|states after {after_states}|sha {sha}|measured"),
        (None, Some(a)) => println!("STEPS|before none|after {a}|the weights found what the search did not|states before {before_states}|states after {after_states}|sha {sha}|measured"),
        (None, None) => println!("STEPS|before none|after none|no chain either way|states before {before_states}|states after {after_states}|sha {sha}|measured"),
    }
    if let Some((steps, vars, chain)) = first {
        println!("LEARNED|{steps} steps|{vars} vars|{}|sha {sha}|measured", describe(chain));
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
