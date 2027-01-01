//! **The search: UCT over one-bit flips, with every node's value measured and none of it guessed.**
//!
//! A node is a state, and a state is a wiring (see `labeed`). A child is the state one legal flip away. There are no
//! rollouts: a node's value is `J` measured on the text the run was given, which is the same arithmetic the decision is
//! made on, so the search spends its time measuring and not sampling.
//!
//! The reward of a move is `J(parent) - J(child)`: the search is looking for the flip that lowers `J`, and `H` alone is
//! not the thing it is looking for.
//!
//! It stops when no legal flip lowers `J`, or when `J` is under the unigram baseline the run prints first. Either way the
//! best state it reached is printed with the tree's sha, and a run that did not beat the baseline prints that too.

use labeed::{BITS, Law, State, legal, objective, price};
use std::process::ExitCode;

/// How far below the current state a round may look. A round is a search over sequences of up to this many flips, and the
/// first flip of the best sequence it finds is the one it takes.
const DEPTH: usize = 4;

/// The exploration weight of UCT. A child nobody has visited is tried before a child with a bad mean, and after that the
/// balance is this constant against the mean reward.
const C: f64 = 1.2;

struct Node {
    state: State,
    j: f64,
    visits: usize,
    reward: f64,
    children: Vec<usize>,
    tried: Vec<u8>,
}

struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn new(state: State, text: &[u8]) -> Tree {
        let (h, n) = price(&Law::fit(state, text), text);
        let j = objective(h, n, Law::fit(state, text).bytes());
        Tree { nodes: vec![Node { state, j, visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() }] }
    }

    /// The state a flip leads to, measured.
    fn measure(&self, state: State, text: &[u8]) -> (f64, f64, usize, usize) {
        let law = Law::fit(state, text);
        let (h, n) = price(&law, text);
        let v = law.bytes();
        (objective(h, n, v), h, v, n)
    }

    /// One descent and back, expanding at most one node.
    fn iterate(&mut self, text: &[u8]) {
        let mut at = 0usize;
        let mut path = vec![0usize];
        loop {
            let node = &self.nodes[at];
            let free: Vec<u8> = legal(node.state).into_iter().filter(|bit| !node.tried.contains(bit)).collect();
            if node.children.is_empty() || !free.is_empty() {
                // **One flip is expanded here and the walk stops.** A node that has never been visited is worth one
                // measurement, and a node whose flips are all tried is a node to choose inside.
                if let Some(bit) = free.first() {
                    let next = node.state ^ (1u64 << bit);
                    let (j, _, _, _) = self.measure(next, text);
                    let parent = at;
                    self.nodes.push(Node { state: next, j, visits: 0, reward: 0.0, children: Vec::new(), tried: Vec::new() });
                    let child = self.nodes.len() - 1;
                    self.nodes[parent].children.push(child);
                    self.nodes[parent].tried.push(*bit);
                    path.push(child);
                }
                break;
            }
            // A leaf with nothing left to try, or a node to choose inside.
            if node.children.is_empty() {
                break;
            }
            at = self.choose(at);
            path.push(at);
            if self.nodes[at].visits == 0 || path.len() > DEPTH {
                break;
            }
        }
        // **The reward is the drop in `J`, and it is read at the leaf.** Back up the path: a parent's reward is the best
        // drop any of its children found, because the question at a parent is which flip to take and not what the whole
        // subtree averaged.
        let leaf = *path.last().unwrap_or(&0);
        let leaf_j = self.nodes[leaf].j;
        for index in path.iter().rev() {
            let drop = self.nodes[*index].j - leaf_j;
            let node = &mut self.nodes[*index];
            node.visits += 1;
            node.reward += drop;
        }
    }

    /// UCT: the unvisited child first, then the mean reward against the exploration term.
    fn choose(&self, at: usize) -> usize {
        let parent = &self.nodes[at];
        let mut best = parent.children[0];
        let mut best_score = f64::NEG_INFINITY;
        for child in &parent.children {
            let node = &self.nodes[*child];
            let score = if node.visits == 0 {
                f64::INFINITY
            } else {
                node.reward / node.visits as f64 + C * ((parent.visits.max(1) as f64).ln() / node.visits as f64).sqrt()
            };
            if score > best_score {
                best_score = score;
                best = *child;
            }
        }
        best
    }
}

/// **The unigram baseline on the same text**, so the number the run has to beat is measured here and not quoted from
/// somewhere else: order zero, one table of 256 entries, and the same `J` formula.
fn unigram(text: &[u8]) -> (f64, f64, usize) {
    let mut counts = [0usize; 256];
    for byte in text {
        counts[*byte as usize] += 1;
    }
    let total = text.len().max(1) as f64;
    let h: f64 = counts
        .iter()
        .filter(|held| **held > 0)
        .map(|held| {
            let p = *held as f64 / total;
            -p * p.log2()
        })
        .sum();
    (h, objective(h, text.len(), 256 / 8), text.len())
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
    let sha = env!("LABEED_HEAD");
    let (base_h, base_j, n) = unigram(text);
    println!("BASELINE|unigram|H {base_h:.6}|N {n}|J {base_j:.4}|sha {sha}|measured");

    // **The state the search starts from**: every output reads the bit in its own place, which is a wiring that describes
    // a model and is the identity of the eight outputs. A start that were not `wired` would be a state `legal` refuses.
    let mut state: State = 0;
    for output in 0..BITS {
        state |= 1u64 << (output * BITS + output);
    }
    assert!(labeed::wired(state), "the starting wiring reads something in every output and every input");

    let law = Law::fit(state, text);
    let (mut h, mut count) = price(&law, text);
    let mut v = law.bytes();
    let mut j = objective(h, count, v);
    println!("START|state {state:016x}|H {h:.6}|V {v} bytes|N {count}|J {j:.4}|sha {sha}|measured");

    let mut rounds = 0usize;
    loop {
        if j < base_j {
            println!("STOP|J {j:.4} is under the baseline {base_j:.4}|rounds {rounds}|sha {sha}|measured");
            break;
        }
        let mut tree = Tree::new(state, text);
        let budget: usize = std::env::var("ITERS").ok().and_then(|value| value.parse().ok()).unwrap_or(64);
        for _ in 0..budget {
            tree.iterate(text);
        }
        // **The flip the round takes**: the child with the lowest `J`, and only if it is lower than where the round began.
        let mut best: Option<(f64, State, u8)> = None;
        for child in &tree.nodes[0].children {
            let node = &tree.nodes[*child];
            let bit = (node.state ^ state).trailing_zeros() as u8;
            if node.j < j && best.map(|(held, _, _)| node.j < held).unwrap_or(true) {
                best = Some((node.j, node.state, bit));
            }
        }
        let Some((_next_j, next_state, bit)) = best else {
            println!("STOP|no legal flip lowers J {j:.4}|rounds {rounds}|sha {sha}|measured");
            break;
        };
        let next_law = Law::fit(next_state, text);
        let (next_h, next_count) = price(&next_law, text);
        let next_v = next_law.bytes();
        let next_j = objective(next_h, next_count, next_v);
        rounds += 1;
        println!(
            "ROUND|{rounds}|flip {bit}|state {next_state:016x}|H {next_h:.6}|V {next_v} bytes|N {next_count}|J {next_j:.4}|sha {sha}|measured"
        );
        state = next_state;
        h = next_h;
        count = next_count;
        v = next_v;
        j = next_j;
        if rounds >= 64 {
            println!("STOP|round budget spent|rounds {rounds}|sha {sha}|measured");
            break;
        }
    }
    println!(
        "BEST|state {state:016x}|H {h:.6}|V {v} bytes|N {count}|J {j:.4}|under baseline {}|sha {sha}|measured",
        j < base_j
    );
    ExitCode::SUCCESS
}
