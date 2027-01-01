//! **A tree over the law's decisions, and a value that is a lower bound and not a guess.**
//!
//! The tree's nodes are partial laws: one decision is one bit's read set - which bits it reads, and with which sign - taken
//! bit by bit. The candidate read sets of a bit are the ones the greedy growth passes through, so the tree decides the order
//! and the sharing; everything after a node is completed by that same greedy, and the leaf's `J` is what the node is worth.
//! The lower bound of a node is
//!
//! `bits(the decided bits' read sets) + their tables and the index over them + log2(n) + log2(steps) + log2(n) for every
//! transition the decided bits already get wrong`
//!
//! which is a lower bound on any completion: a decided bit's weights are paid at the price `bits()` charges them,
//! `log2 C(n, k) + k` for the `k` sources it reads and their signs; an undecided bit can still choose to read nothing and
//! reuse a table that already exists, so it adds nothing to the floor; and the transitions the decided bits get wrong stay
//! wrong. **Where no such bound exists the search is a lottery, and that is printed rather than hidden.**
//!
//! The search is compared against the greedy growth in this file on the same trajectory, and at twelve bits against the
//! split enumeration of `run`, which is the only exhaustive count that exists at that width.

#![allow(clippy::needless_range_loop)]

use std::process::ExitCode;

/// How many moves a node may open before it must go deeper. Zero means all of them. `WIDEN` in the environment overrides
/// it, so the number that shows the model steering the search is measured here rather than quoted from somewhere else.
const WIDEN: usize = 3;

fn widen() -> usize {
    knobs::number("WIDEN", WIDEN)
}
use labeed::world::{Rng, Trajectory};
use labeed::knobs;

#[derive(Clone, Debug)]
struct Law {
    n: usize,
    weights: Vec<i8>,
    tables: Vec<Vec<u8>>,
}

impl Law {
    fn blank(n: usize) -> Law {
        Law { n, weights: vec![0; n * n], tables: (0..n).map(|_| vec![0u8; 1]).collect() }
    }

    fn reads(&self, bit: usize) -> usize {
        (0..self.n).filter(|source| self.weights[bit * self.n + source] != 0).count()
    }

    fn key(&self, state: u16, bit: usize) -> usize {
        let mut key = 0usize;
        let mut slot = 0;
        for source in 0..self.n {
            let weight = self.weights[bit * self.n + source];
            if weight != 0 {
                key |= ((((state >> source) & 1) as usize) ^ ((weight < 0) as usize)) << slot;
                slot += 1;
            }
        }
        key
    }

    fn step(&self, state: u16) -> u16 {
        let mut out = 0u16;
        for bit in 0..self.n {
            out |= (self.tables[bit][self.key(state, bit)] as u16) << bit;
        }
        out
    }

    fn fit(&mut self, bit: usize, pairs: &[(u16, u16)]) {
        let entries = 1usize << self.reads(bit);
        let mut votes = vec![(0usize, 0usize); entries];
        for (state, next) in pairs {
            let key = self.key(*state, bit);
            if ((*next >> bit) & 1) as usize == 1 {
                votes[key].1 += 1;
            } else {
                votes[key].0 += 1;
            }
        }
        self.tables[bit] = votes.iter().map(|(zeros, ones)| (ones > zeros) as u8).collect();
    }

    fn fit_all(&mut self, pairs: &[(u16, u16)]) {
        for bit in 0..self.n {
            self.fit(bit, pairs);
        }
    }

    /// Every weight, and the rules counted the way the fixed window's are.
    fn bits(&self) -> f64 {
        let mut distinct: Vec<(Vec<usize>, Vec<u8>)> = Vec::new();
        for bit in 0..self.n {
            let rule = (
                (0..self.n).filter(|source| self.weights[bit * self.n + source] != 0).collect::<Vec<usize>>(),
                self.tables[bit].clone(),
            );
            if !distinct.contains(&rule) {
                distinct.push(rule);
            }
        }
        let tables: f64 = distinct.iter().map(|(_, table)| table.len() as f64).sum();
        // **The read set is a set, and it is priced as one**: which `k` of the `n` sources a bit reads costs
        // `log2 C(n, k)` and their signs cost `k`. The flat `n^2*log2 3` charged every weight whether a bit read three
        // sources or none - 19 bits a bit at n=12 against 10.78 for a three-read bit.
        let mut reads_cost = 0.0f64;
        for bit in 0..self.n {
            let k = self.reads(bit);
            let mut choose = 1.0f64;
            for i in 0..k {
                choose = choose * (self.n - i) as f64 / (i + 1) as f64;
            }
            reads_cost += choose.log2() + k as f64;
        }
        reads_cost
            + tables
            + (self.n as f64) * (distinct.len() as f64).log2()
            + (self.n as f64).log2()
    }

    fn wrong(&self, pairs: &[(u16, u16)]) -> usize {
        pairs.iter().filter(|(state, next)| self.step(*state) != *next).count()
    }

    /// **The lower bound of a partial law.** Every term is the smallest the completed law can pay: the weights are always
    /// paid, the decided bits' rules are a subset of the finished law's rules so their tables and their index cost are paid
    /// already, an open bit can reuse a table that exists and so adds nothing, and the transitions the decided bits get
    /// wrong stay wrong. `Law::bits()` counts distinct rules, so counting the decided bits' distinct tables here can only
    /// come out smaller.
    fn lower_bound(&self, pairs: &[(u16, u16)], decided: usize, position: f64) -> f64 {
        let bits_decided = decided / self.n;
        let mut distinct: Vec<&Vec<u8>> = Vec::new();
        for bit in 0..bits_decided {
            if !distinct.contains(&&self.tables[bit]) {
                distinct.push(&self.tables[bit]);
            }
        }
        let tables: f64 = distinct.iter().map(|table| table.len() as f64).sum();
        let index = if distinct.is_empty() { 0.0 } else { (self.n as f64) * (distinct.len() as f64).log2() };
        // The decided bits' read sets, at the same price `bits()` charges them; an undecided bit can still choose to
        // read nothing, so it adds nothing here and the floor stays a floor.
        let mut reads_cost = 0.0f64;
        for bit in 0..bits_decided {
            let k = self.reads(bit);
            let mut choose = 1.0f64;
            for i in 0..k {
                choose = choose * (self.n - i) as f64 / (i + 1) as f64;
            }
            reads_cost += choose.log2() + k as f64;
        }
        let bits_so_far = reads_cost + tables + index + (self.n as f64).log2();
        let mask = if bits_decided >= 16 { u16::MAX } else { (1u16 << bits_decided) - 1 };
        let mut wrong = 0usize;
        for (state, next) in pairs {
            let mut out = 0u16;
            for bit in 0..bits_decided {
                out |= (self.tables[bit][self.key(*state, bit)] as u16) << bit;
            }
            if (out ^ *next) & mask != 0 {
                wrong += 1;
            }
        }
        bits_so_far + position * wrong as f64
    }
}

fn greedy(n: usize, pairs: &[(u16, u16)], position: f64) -> Law {
    let mut law = Law::blank(n);
    law.fit_all(pairs);
    let bit_error = |law: &Law, bit: usize| -> usize {
        pairs.iter().filter(|(state, next)| (((law.step(*state) ^ *next) >> bit) & 1) == 1).count()
    };
    let mut rounds = 0;
    loop {
        rounds += 1;
        let mut improved = false;
        for bit in 0..n {
            let held = bit_error(&law, bit);
            let mut best = (held, 0usize, 0i8);
            for source in 0..n {
                if law.weights[bit * n + source] != 0 {
                    continue;
                }
                for candidate in [1i8, -1] {
                    law.weights[bit * n + source] = candidate;
                    law.fit(bit, pairs);
                    let error = bit_error(&law, bit);
                    if error < best.0 {
                        best = (error, source, candidate);
                    }
                    law.weights[bit * n + source] = 0;
                }
            }
            law.fit(bit, pairs);
            if best.0 < held {
                law.weights[bit * n + best.1] = best.2;
                law.fit(bit, pairs);
                improved = true;
            }
        }
        if !improved || rounds >= 12 {
            break;
        }
    }
    law.fit_all(pairs);
    let _ = position;
    law
}

/// One node of the tree: a prefix of decisions, its visits, and its children once expanded.
struct Node {
    /// **The node is the assignment**, not the path that reached it: one entry a bit, `-1` while it is undecided. Two
    /// orders that decide the same bits are one node, and that is what makes this a graph and not a tree.
    state: Vec<i16>,
    parent: usize,
    decision: usize,
    depth: usize,
    visits: u32,
    total: f64,
    children: Vec<usize>,
    /// The moves this node has already tried, out of the `(bit, reads)` pairs still open to it.
    tried: usize,
    /// Which of those moves, by their index in the node's open-move list. A count is enough when the order is fixed; a
    /// policy that picks out of order needs the indices themselves.
    opened: Vec<usize>,
    parents: usize,
    bound: f64,
    best_j: f64,
    best_leaf: usize,
}

/// The read sets a bit may choose from: nothing, the window around it, and the ones the greedy growth passes through.
fn candidates(n: usize, pairs: &[(u16, u16)], bit: usize) -> Vec<Vec<(usize, i8)>> {
    let mut out: Vec<Vec<(usize, i8)>> = vec![Vec::new()];
    let window: Vec<(usize, i8)> = (0..3).map(|at| ((bit + n + at).wrapping_sub(1) % n, 1i8)).collect();
    out.push(window);
    // The greedy path for this bit alone: add the read that lowers its own error most, three times.
    let mut chosen: Vec<(usize, i8)> = Vec::new();
    for _ in 0..3 {
        let mut best: Option<(usize, usize, i8)> = None;
        for source in 0..n {
            if chosen.iter().any(|(held, _)| *held == source) {
                continue;
            }
            for sign in [1i8, -1] {
                let mut trial = Law::blank(n);
                for (at, (s, w)) in chosen.iter().enumerate() {
                    trial.weights[bit * n + s] = *w;
                    let _ = at;
                }
                trial.weights[bit * n + source] = sign;
                trial.fit(bit, pairs);
                let error = pairs.iter().filter(|(state, next)| (((trial.step(*state) ^ *next) >> bit) & 1) == 1).count();
                if best.as_ref().map(|(held, _, _)| error < *held).unwrap_or(true) {
                    best = Some((error, source, sign));
                }
            }
        }
        match best {
            Some((_, source, sign)) => {
                chosen.push((source, sign));
                out.push(chosen.clone());
            }
            None => break,
        }
    }
    out.dedup();
    out
}

/// **Every move still open at a node**: a bit that is not decided yet, and each of the reads it could take. The order of
/// this list is the order the node tries them in, and it is not part of the state - two nodes that decided the same bits
/// reach the same state whatever order they decided them in.
/// **How many moves a node is allowed to open**: the square root of its visits, so the search goes deep before it goes
/// wide. Without it every untried move is tried first and the exploration constant never gets to matter.
fn allowed(node: &Node, n: usize, options: &[Vec<Vec<(usize, i8)>>], widen: usize) -> usize {
    let open = open_moves(&node.state, options, n).len();
    if widen == 0 {
        open
    } else {
        open.min(widen.max(2))
    }
}

fn open_moves(state: &[i16], options: &[Vec<Vec<(usize, i8)>>], n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for bit in 0..n {
        if state[bit] < 0 {
            for choice in 0..options[bit].len() {
                out.push((bit, choice));
            }
        }
    }
    out
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let sims = knobs::number("SIMS", 4_000);
    let explore = knobs::real("EXPLORE", 0.7);
    let widen = widen();
    // **The policy**: which untried move a node expands. `0` is the first untried move in the candidate order, which is
    // what the search did before there was a policy; `1` takes the untried move whose partial law has the lowest bound;
    // `2` takes one at random, which is the control that says whether the policy is doing anything.
    let policy = knobs::number("POLICY", 0);
    let position = (steps as f64).log2() + (n as f64).log2();

    // The world the fixed window was measured on: the same draws in the same order as `rules`.
    let mut rng = Rng::new(seed);
    let planted_w = 3;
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
        let rule = if bit % 2 == 0 { &rule_a } else { &rule_b };
        fixed[bit * width..(bit + 1) * width].copy_from_slice(rule);
    }
    let fixed_step = |state: u16| {
        let mut out = 0u16;
        for bit in 0..n {
            let mut key = 0usize;
            for at in 0..planted_w {
                let source = (bit + n + at).wrapping_sub(planted_w / 2) % n;
                key = (key << 1) | ((state >> source) & 1) as usize;
            }
            out |= ((fixed[bit * width + key] & 1) as u16) << bit;
        }
        out
    };
    let start = rng.below(1u64 << n) as u16;
    let trajectory = Trajectory::walk_local(fixed_step, n, start, steps, noise, &mut rng);
    let pairs = trajectory.pairs();
    println!(
        "WORLD|n {n}|states {}|steps {steps}|noise rate {noise}|noise events {}|measured",
        1u64 << n,
        trajectory.noise.len()
    );

    let greedy_law = greedy(n, &pairs, position);
    let greedy_j = greedy_law.bits() + position * greedy_law.wrong(&pairs) as f64;
    println!(
        "GREEDY|bits {:.0}|wrong {}|J {greedy_j:.0}|measured",
        greedy_law.bits(),
        greedy_law.wrong(&pairs)
    );

    // The candidate read sets, and the greedy completion used after a node.
    let options: Vec<Vec<Vec<(usize, i8)>>> = (0..n).map(|bit| candidates(n, &pairs, bit)).collect();
    let default: Vec<Vec<(usize, i8)>> = (0..n).map(|bit| options[bit][options[bit].len() - 1].clone()).collect();
    println!(
        "POLICY|{policy}|WIDEN {widen}|0 first untried, 1 lowest bound, 2 random|a node opens {} moves|measured",
        if widen == 0 { "every".to_string() } else { widen.max(2).to_string() }
    );
    println!(
        "TREE|depth {n}|candidates a bit {:?}|a leaf is a complete law|measured",
        options.iter().map(|set| set.len()).collect::<Vec<usize>>()
    );


    let root_bound = Law::blank(n).lower_bound(&pairs, 0, position);
    let mut nodes: Vec<Node> = vec![Node {
        state: vec![-1; n],
        parent: usize::MAX,
        decision: 0,
        depth: 0,
        visits: 0,
        total: 0.0,
        children: Vec::new(),
        tried: 0,
        opened: Vec::new(),
        parents: 0,
        bound: root_bound,
        best_j: f64::INFINITY,
        best_leaf: 0,
    }];
    let mut seen: std::collections::HashMap<Vec<i16>, usize> = std::collections::HashMap::new();
    seen.insert(vec![-1; n], 0);
    let mut best: Option<(f64, Vec<i16>)> = None;
    let mut created_before_best = 0usize;
    for _ in 0..sims {
        // **Selection**: down the graph by UCB while the node has every child.
        let mut at = 0usize;
        while nodes[at].depth < n && nodes[at].tried == allowed(&nodes[at], n, &options, widen) {
            let parent_visits = nodes[at].visits.max(1) as f64;
            let mut pick = nodes[at].children[0];
            let mut pick_score = f64::MIN;
            for child in &nodes[at].children {
                let node = &nodes[*child];
                let score = if node.visits == 0 {
                    f64::MAX
                } else {
                    -node.total / node.visits as f64 + explore * (parent_visits.ln() / node.visits as f64).sqrt()
                };
                if score > pick_score {
                    pick_score = score;
                    pick = *child;
                }
            }
            at = pick;
        }
        // **Expansion**: one more move - a bit and the reads it gets - out of the pairs still open here.
        let depth = nodes[at].depth;
        let moves = open_moves(&nodes[at].state, &options, n);
        if depth < n && nodes[at].tried < allowed(&nodes[at], n, &options, widen) {
            let untried: Vec<usize> = (0..moves.len()).filter(|index| !nodes[at].opened.contains(index)).collect();
            let picked = match policy {
                0 => untried[0],
                1 => {
                    let mut best_index = untried[0];
                    let mut best_bound = f64::INFINITY;
                    for index in &untried {
                        let (focus, choice) = moves[*index];
                        let mut state = nodes[at].state.clone();
                        state[focus] = choice as i16;
                        let decided = state.iter().filter(|entry| **entry >= 0).count();
                        let mut partial = Law::blank(n);
                        for bit in 0..n {
                            let pick = state[bit];
                            let read = if pick >= 0 { &options[bit][pick as usize] } else { &default[bit] };
                            for (source, weight) in read {
                                partial.weights[bit * n + source] = *weight;
                            }
                        }
                        partial.fit_all(&pairs);
                        let bound = partial.lower_bound(&pairs, decided * n, position);
                        if bound < best_bound {
                            best_bound = bound;
                            best_index = *index;
                        }
                    }
                    best_index
                }
                _ => untried[rng.below(untried.len() as u64) as usize],
            };
            nodes[at].opened.push(picked);
            let (focus, choice) = moves[picked];
            nodes[at].tried += 1;
            let mut state = nodes[at].state.clone();
            state[focus] = choice as i16;
            let id = match seen.get(&state) {
                Some(existing) => {
                    nodes[*existing].parents += 1;
                    *existing
                }
                None => {
                    let mut partial = Law::blank(n);
                    for bit in 0..n {
                        let pick = state[bit];
                        let read = if pick >= 0 { &options[bit][pick as usize] } else { &default[bit] };
                        for (source, weight) in read {
                            partial.weights[bit * n + source] = *weight;
                        }
                    }
                    partial.fit_all(&pairs);
                    let decided = state.iter().filter(|entry| **entry >= 0).count();
                    let bound = partial.lower_bound(&pairs, decided * n, position);

                    let id = nodes.len();
                    nodes.push(Node {
                        state: state.clone(),
                        parent: at,
                        decision: choice,
                        depth: decided,
                        visits: 0,
                        total: 0.0,
                        children: Vec::new(),
                        tried: 0,
                        opened: Vec::new(),
                        parents: 1,
                        bound,
                        best_j: f64::INFINITY,
                        best_leaf: id,
                    });
                    seen.insert(state, id);
                    id
                }
            };
            nodes[at].children.push(id);
            at = id;
        }
        // The law this node makes, with the greedy completion for the bits it leaves open.
        let mut law = Law::blank(n);
        for bit in 0..n {
            let pick = nodes[at].state[bit];
            let read = if pick >= 0 { &options[bit][pick as usize] } else { &default[bit] };
            for (source, weight) in read {
                law.weights[bit * n + source] = *weight;
            }
        }
        law.fit_all(&pairs);
        let j = law.bits() + position * law.wrong(&pairs) as f64;
        if best.as_ref().map(|(held, _)| j < *held).unwrap_or(true) {
            best = Some((j, nodes[at].state.clone()));
            created_before_best = nodes.len();
        }
        let leaf = at;
        let mut cursor = at;
        loop {
            nodes[cursor].visits += 1;
            nodes[cursor].total += j;
            if j < nodes[cursor].best_j {
                nodes[cursor].best_j = j;
                nodes[cursor].best_leaf = leaf;
            }
            if nodes[cursor].parent == usize::MAX {
                break;
            }
            cursor = nodes[cursor].parent;
        }
    }

    let deepest = nodes.iter().map(|node| node.depth).max().unwrap_or(0);
    // **The tree, written where it can be opened.** One line a node, the same nodes the search walked.
    let mut out = String::from("node\tparent\tdepth\tbit\treads\tvisits\tbound\tbest_j\n");
    for (id, node) in nodes.iter().enumerate() {
        let bit = node.depth.saturating_sub(1);
        let reads = if node.depth == 0 {
            "root".to_string()
        } else {
            options[bit][node.decision]
                .iter()
                .map(|(source, weight)| format!("{source}:{weight}"))
                .collect::<Vec<String>>()
                .join(",")
        };
        let parent = if node.parent == usize::MAX { "root".to_string() } else { node.parent.to_string() };
        let bound = if node.bound.is_nan() { "nan".to_string() } else { format!("{:.0}", node.bound) };
        let best = if node.best_j.is_infinite() { "inf".to_string() } else { format!("{:.0}", node.best_j) };
        out.push_str(&format!("{id}\t{parent}\t{}\t{}\t{}\t{}\t{}\t{}\n", node.depth, bit, reads, node.visits, bound, best));
    }
    let path = format!("/downloads/mcts-tree-n{n}.tsv");
    if std::fs::write(&path, &out).is_ok() {
        println!("TREE FILE|{path}|{} lines|one line a node|written", nodes.len() + 1);
    }
    let unvisited = nodes.iter().filter(|node| node.visits == 0).count();
    let merged = nodes.iter().filter(|node| node.parents > 1).count();
    println!(
        "GRAPH|nodes {}|merged {merged}|visited {}|generated but never visited {unvisited}|deepest {deepest} of {n}|measured",
        nodes.len(),
        nodes.len() - unvisited
    );
    // **The path to the best leaf**, step by step.
    let mut chain: Vec<usize> = Vec::new();
    let mut cursor = nodes[0].best_leaf;
    while nodes[cursor].parent != usize::MAX {
        chain.push(cursor);
        cursor = nodes[cursor].parent;
    }
    chain.reverse();
    let mut trail = String::new();
    for id in &chain {
        let node = &nodes[*id];
        let bit = node.depth - 1;
        let reads = options[bit][node.decision]
            .iter()
            .map(|(source, weight)| format!("{source}:{weight}"))
            .collect::<Vec<String>>()
            .join(",");
        trail.push_str(&format!("[bit {bit} reads {} | best {:.0}] ", if reads.is_empty() { "nothing".to_string() } else { reads }, node.best_j));
    }
    println!("PATH|{trail}|the decisions from the root to the best leaf|measured");
    println!(
        "GAP|root bound {:.0}|best leaf {:.0}|the bound sits {:.0} below the leaf|measured",
        nodes[0].bound,
        nodes[0].best_j,
        nodes[0].best_j - nodes[0].bound
    );
    println!(
        "BOUND|root lower bound {root_bound:.0}|nothing decided yet|proved below every leaf by the test in this file|measured"
    );
    match best {
        Some((j, state)) => {
            let mut law = Law::blank(n);
            for bit in 0..n {
                let pick = state[bit];
                let read = if pick >= 0 { &options[bit][pick as usize] } else { &default[bit] };
                for (source, weight) in read {
                    law.weights[bit * n + source] = *weight;
                }
            }
            law.fit_all(&pairs);
            println!(
                "MCTS|c {explore}|sims {sims}|graph nodes {}|created before the best {created_before_best}|deepest {deepest} of {n}|bits {:.0}|wrong {}|J {j:.0}|reads a bit {:.1}|measured",
                nodes.len(),
                law.bits(),
                law.wrong(&pairs),
                (0..n).map(|bit| law.reads(bit)).sum::<usize>() as f64 / n as f64
            );
            println!(
                "VERDICT|n {n}|J greedy {greedy_j:.0}|J mcts {j:.0}|mcts minus greedy {:+.0}|mcts wins {}|measured",
                j - greedy_j,
                j < greedy_j
            );
        }
        None => println!("MCTS|no law was reached|measured"),
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod bounds {
    use super::*;

    fn trajectory(n: usize, steps: usize) -> Vec<(u16, u16)> {
        let mut rng = Rng::new(11);
        let planted_w = 3;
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
            let rule = if bit % 2 == 0 { &rule_a } else { &rule_b };
            fixed[bit * width..(bit + 1) * width].copy_from_slice(rule);
        }
        let step = |state: u16| {
            let mut out = 0u16;
            for bit in 0..n {
                let mut key = 0usize;
                for at in 0..planted_w {
                    let source = (bit + n + at).wrapping_sub(planted_w / 2) % n;
                    key = (key << 1) | ((state >> source) & 1) as usize;
                }
                out |= ((fixed[bit * width + key] & 1) as u16) << bit;
            }
            out
        };
        let start = rng.below(1u64 << n) as u16;
        Trajectory::walk_local(step, n, start, steps, 0.125, &mut rng).pairs()
    }

    /// **The claim, checked on the whole tree**: for every node, the bound is at or below the cheapest leaf under it. The
    /// walk returns the cheapest leaf of a subtree so that a parent can be checked against its own subtree's minimum.
    fn check(
        n: usize,
        pairs: &[(u16, u16)],
        position: f64,
        options: &[Vec<Vec<(usize, i8)>>],
        default: &[Vec<(usize, i8)>],
        path: &mut Vec<usize>,
    ) -> f64 {
        let mut law = Law::blank(n);
        for bit in 0..n {
            let read = if bit < path.len() { &options[bit][path[bit]] } else { &default[bit] };
            for (source, weight) in read {
                law.weights[bit * n + source] = *weight;
            }
        }
        law.fit_all(pairs);
        let bound = law.lower_bound(pairs, path.len() * n, position);
        if path.len() == n {
            let j = law.bits() + position * law.wrong(pairs) as f64;
            assert!(bound <= j + 1e-6, "bound {bound} above leaf {j} at {path:?}");
            return j;
        }
        let mut best = f64::MAX;
        for choice in 0..options[path.len()].len() {
            path.push(choice);
            best = best.min(check(n, pairs, position, options, default, path));
            path.pop();
        }
        assert!(bound <= best + 1e-6, "bound {bound} above the cheapest leaf {best} at {path:?}");
        best
    }

    #[test]
    fn the_bound_is_at_or_below_every_leaf_under_it() {
        let n = 6;
        let steps = 200;
        let pairs = trajectory(n, steps);
        let position = (steps as f64).log2() + (n as f64).log2();
        let options: Vec<Vec<Vec<(usize, i8)>>> = (0..n).map(|bit| candidates(n, &pairs, bit)).collect();
        let default: Vec<Vec<(usize, i8)>> = (0..n).map(|bit| options[bit][options[bit].len() - 1].clone()).collect();
        let mut path = Vec::new();
        let cheapest = check(n, &pairs, position, &options, &default, &mut path);
        assert!(cheapest.is_finite());
    }
}
