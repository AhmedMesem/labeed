//! **One problem, one model, before and after it learns.**
//!
//! There is no list of rules and no blind arm to compare against: the network says what to do in the state it is in, the
//! chain is built from what it says, and the chain is run. What is printed is the chain, its steps and variables, and how
//! many actions were actually tried - before learning and after it, on the same model.

use labeed::scorer::{Scorer, Value};
use labeed::net::{
    ANSWERS, Action, CHANNELS, DIRS, FILTER, IN, LEVELS, LEVELS_AT, MOVE_FLOOR, Net, OUT, PATCH, PIXEL,
    Painter, Place, PyramidNet, REPEATS, SHARE_CEILING, SIDE, STEPS, VARS, Window, WindowNet, cost,
    cumulative, ends, judge, run, splitmix64,
};

/// One state of an epoch: the state, the output, the step, the move the model would take, and the move that is right.
type EpochState = ([i64; VARS], [i64; VARS], usize, Action, Action);

/// How many actions the search follows at each step, and how many chains it keeps open.
const BEAM: usize = 8;

/// How much the model's prior is worth against what a node has shown: the `c` in `Q + c·P·√N/(1+n)`.
const EXPLORE: f64 = 1.4;
use std::collections::HashSet;
use std::process::ExitCode;

use std::sync::atomic::{AtomicU64, Ordering};

/// **The same search on the same model, with the model taken out of the prior.** The measurement needs the two priors
/// on one net and not on two runs, so the arm is a switch here and not an environment read that a whole process is
/// started under.
static UNIFORM_ARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Where the run's time goes, when a run asks.** `PROFILE=1` puts a clock on the boundaries of a problem's work: the
/// planner, the model alone, the credit and the update, and the rest of the loop. The share of the run in the search
/// against the share in the update is what a speed change is read against, and it is a clock and not a model number, so
/// it is printed only when it is asked for.
static NS: [AtomicU64; 12] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn profiling() -> bool {
    // **Asked once.** The flag was read out of the environment on every mark, and a mark sits inside the search's
    // expansion: the question cost more than the clock it was guarding.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PROFILE").map(|value| value == "1").unwrap_or(false))
}

fn mark(slot: usize, last: &mut std::time::Instant) {
    if !profiling() {
        return;
    }
    let now = std::time::Instant::now();
    NS[slot].fetch_add(now.duration_since(*last).as_nanos() as u64, Ordering::Relaxed);
    *last = now;
}

/// **Whether the per-problem lines are printed.** `QUIET=1` keeps the set's own lines - the set, the budget, the search,
/// the curves, the totals - and drops the line for each problem, which is what a run that is being timed pays for:
/// 9,246 lines at `SET=3000` were 23.8% of the run, and a run whose work is being measured should not be paying to say
/// what it did. The lines are not removed: unset the key and every one of them is printed as it was.
fn quiet() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUIET").map(|value| value == "1").unwrap_or(false))
}

/// A line for one problem, printed unless the run asked for quiet.
macro_rules! say {
    ($($rest:tt)*) => {
        if !quiet() {
            println!($($rest)*);
        }
    };
}

fn profile_line(search_ops: usize, nodes: usize, problems: usize) {
    if !profiling() {
        return;
    }
    let forwards = labeed::net::forwards();
    let ns: Vec<u64> = NS.iter().map(|slot| slot.load(Ordering::Relaxed)).collect();
    // The lap is the whole of every problem's work and the other three are inside it, so the rest is what is left of it.
    let total = ns[4].max(1);
    let rest = ns[4].saturating_sub(ns[0] + ns[1] + ns[2] + ns[5] + ns[6] + ns[7]);
    // The floor and the prune were taken out of the rest already, so the rest is the loop's own work and the printing in it.
    let printing = rest;
    let share = |value: u64| 100.0 * value as f64 / total as f64;
    println!(
        "PROFILE|planner {:.3} s {:.1}%|fresh pricing {:.3} s {:.1}%|alone {:.3} s {:.1}%|credit and update {:.3} s {:.1}%|printing and the loop {:.3} s {:.1}%|floor {:.3} s {:.1}%|prune {:.3} s {:.1}%|ranked_of {:.3} s {:.1}% of the planner|priors {:.3} s {:.1}% of the planner|selection {:.3} s {:.1}% of the planner|children {:.3} s {:.1}% of the planner|search {:.1}% of the run|the comparison arm {:.1}% of the run|update {:.1}% of the run|search ops {search_ops}|nodes {nodes}|ops per node {:.1}|ops per problem {:.1}|forwards {forwards}|forwards per problem {:.1}|forwards per node {:.1}|problems {problems}|measured",
        ns[0] as f64 / 1e9,
        share(ns[0]),
        ns[5] as f64 / 1e9,
        share(ns[5]),
        ns[1] as f64 / 1e9,
        share(ns[1]),
        ns[2] as f64 / 1e9,
        share(ns[2]),
        printing as f64 / 1e9,
        share(printing),
        ns[6] as f64 / 1e9,
        share(ns[6]),
        ns[7] as f64 / 1e9,
        share(ns[7]),
        ns[8] as f64 / 1e9,
        100.0 * ns[8] as f64 / ns[0].max(1) as f64,
        ns[9] as f64 / 1e9,
        100.0 * ns[9] as f64 / ns[0].max(1) as f64,
        ns[11] as f64 / 1e9,
        100.0 * ns[11] as f64 / ns[0].max(1) as f64,
        ns[10] as f64 / 1e9,
        100.0 * ns[10] as f64 / ns[0].max(1) as f64,
        share(ns[0] + ns[1]),
        share(ns[5]),
        share(ns[2]),
        if nodes > 0 { search_ops as f64 / nodes as f64 } else { 0.0 },
        if problems > 0 { search_ops as f64 / problems as f64 } else { 0.0 },
        if problems > 0 { forwards as f64 / problems as f64 } else { 0.0 },
        if nodes > 0 { forwards as f64 / nodes as f64 } else { 0.0 }
    );
}

/// How far a state is from the output: the sum of the distances, which is the signal every move is judged by.
fn distance(state: &[i64; VARS], output: &[i64; VARS]) -> i64 {
    let mut total = 0i64;
    for index in 0..VARS {
        total = total.saturating_add((state[index] - output[index]).abs());
    }
    total
}

/// **The search, and the weights moving while it runs.** Each attempt asks the model for its likeliest action at each
/// step and builds one chain from those answers. **Every move is judged as it is taken**: the distance to the output
/// before it and after it, and the weights of the action that was taken move up when the distance fell and down when it
/// rose. The problem does not have to be solved for the model to learn from it, and nothing is stored anywhere but in the
/// weights.
fn solve(
    net: &mut Net,
    input: &[i64; VARS],
    output: &[i64; VARS],
    tries: usize,
    seed: u64,
    rate: f64,
    depth: usize,
) -> (Option<Vec<Action>>, usize, f64, usize) {
    let mut best: Option<Vec<Action>> = None;
    let mut work = 0usize;
    let mut moved = 0.0;
    let mut raised = 0usize;
    for attempt in 0..tries {
        let mut model = net.clone();
        if attempt > 0 {
            model.perturb(0.5 / ((attempt + 1) as f64).sqrt(), seed.wrapping_add(attempt as u64));
        }
        // **Every one-move chain is tried before the model's opinion is followed**: a single action either lands on the
        // output or it does not, and asking the model first throws away the answer when the model is wrong about it. The
        // actions are counted like every other action the search spends.
        let mut reached: Option<Vec<Action>> = None;
        for var in 0..VARS {
            for up in [true, false] {
                for times in 1..=REPEATS as i64 {
                    let action = Action::new(var, up, times);
                    work += 1;
                    if run(&[action], input) == *output {
                        let chain = vec![action];
                        let cheaper = best.as_ref().map(|held| cost(&chain) < cost(held)).unwrap_or(true);
                        if cheaper {
                            best = Some(chain.clone());
                        }
                        if reached.is_none() {
                            reached = Some(chain);
                        }
                    }
                }
            }
        }
        // **A few chains at a time and not one**: the model's top actions at each step are followed in parallel, so the
        // search is the model's opinion widened and not a single guess.
        let mut open: Vec<(Vec<Action>, [i64; VARS])> = vec![(Vec::new(), *input)];
        for step in 0..depth {
            let mut next_open: Vec<(Vec<Action>, [i64; VARS])> = Vec::new();
            for (chain, state) in &open {
                // **The width is per variable**: the model's best action for each of the four, so a problem that needs a
                // second variable is not starved by a model that is sure about the first.
                // **Ranking is work**: the model orders twenty-four actions before any of them is taken, and a search that
                // does not count the ordering is a search that quotes a smaller bill than it ran up.
                // **Ranking is work, and so is the sort**: every action is scored and then ordered, and a search that
                // counts only the actions it took is quoting a bill smaller than the one it ran up.
                let ranked_count = VARS * 2 * REPEATS;
                work += ranked_count + ranked_count * (ranked_count as f64).log2().ceil() as usize;
                let ranked = model.ranked(state, output, step);
                let mut chosen: Vec<Action> = Vec::new();
                for var in 0..VARS {
                    // **Two per variable and not one**: the model's best and its second best, so a chain that needs a
                    // second move on the same variable is not starved by a model that is sure about its first.
                    for action in ranked.iter().filter(|action| action.var == var).take(2) {
                        chosen.push(*action);
                    }
                }
                for action in chosen.iter().take(BEAM) {
                    work += 1;
                    let next = run(&[*action], state);
                    let mut grown = chain.clone();
                    grown.push(*action);
                    if next == *output {
                        let cheaper = best.as_ref().map(|held| cost(&grown) < cost(held)).unwrap_or(true);
                        if cheaper {
                            best = Some(grown.clone());
                        }
                        if reached.is_none() {
                            reached = Some(grown.clone());
                        }
                    }
                    next_open.push((grown, next));
                }
            }
            // The beam keeps the chains closest to the output, and a chain that reached is kept as the answer above.
            next_open.sort_by_key(|(_, state)| distance(state, output));
            next_open.truncate(BEAM);
            open = next_open;
            if best.is_some() {
                break;
            }

        }
        // **The credit is on the chain and not on the distance.** The attempt is over, the chain is whole, and only then
        // does the model hear about it: a chain that reached has every one of its moves raised once by a fixed amount, and
        // a chain that did not reach leaves the weights exactly as they were. Nothing reads the output while a move is
        // being chosen - the answer is looked at once, at the end, to say whether the chain arrived.
        if let Some(chain) = &reached {
            let mut walk = *input;
            for (step, action) in chain.iter().enumerate() {
                moved += model.learn(&walk, output, step, action, rate);
                raised += 1;
                walk = run(&[*action], &walk);
            }
            // **Only a chain that reached is carried forward.** An attempt that did not reach leaves the model exactly as
            // it found it: the noise it tried is thrown away with the chain it built.
            *net = model;
        }
        // An attempt that reached ends the search for this problem: the answer is in hand and the actions that would find
        // it again are actions nobody needs to spend.
        if best.is_some() {
            break;
        }
    }
    (best, work, moved, raised)
}


/// **Every move there is, as one number**: the index a move has among the twenty-four, so a credit can be counted.
fn move_id(action: &Action) -> usize {
    action.var * 2 * REPEATS + usize::from(!action.up) * REPEATS + (action.times - 1) as usize
}

/// **The block store the model writes and reads**: an address taken from the model's own hidden vector, cut to four bits
/// a number, and five bits of value per address. The rule is one line and it is the whole handover: a block for this
/// address speaks, and when there is none the model does. The store is written only from states whose move is known - the
/// chain the floor found - so a block is a fact that was checked, not a guess that was repeated.
struct Blocks {
    values: Vec<Option<usize>>,
}

impl Blocks {
    fn new(addresses: usize) -> Blocks {
        Blocks { values: vec![None; addresses] }
    }

    fn address(&self, key: &[f64]) -> usize {
        let mut hash = 0u64;
        for value in key.iter() {
            let step = ((value.clamp(-1.0, 1.0) + 1.0) * 8.0) as u64 & 0xF;
            hash = splitmix64(hash ^ 0x9e37_79b9_7f4a_7c15, step);
        }
        (hash % self.values.len().max(1) as u64) as usize
    }

    fn bytes(&self) -> usize {
        (self.values.len() * 5).div_ceil(8)
    }
}

/// **The model's own opinion, widened to a beam and nothing else**: no planner and no table. What it reads is the state,
/// its distance to the target and the step (`Net::features`), so the distance is an input here and not a thing this
/// function works out; at each step it takes the model's three best moves and stops when a chain lands on the output.
fn alone(
    net: &Net,
    input: &[i64; VARS],
    output: &[i64; VARS],
    depth: usize,
    blocks: Option<(&Blocks, &Scorer)>,
) -> (Option<Vec<Action>>, usize) {
    let sure: f64 = std::env::var("SURE").ok().and_then(|value| value.parse().ok()).unwrap_or(1e9);
    let mut open: Vec<(Vec<Action>, [i64; VARS])> = vec![(Vec::new(), *input)];
    let mut work = 0usize;
    for step in 0..depth {
        let mut next: Vec<(Vec<Action>, [i64; VARS], f64)> = Vec::new();
        for (chain, state) in &open {
            let out = net.forward(state, output, step);
            let mut ranked: Vec<(f64, Action)> = Net::ranked_of(&out).to_vec();
            work += VARS * 2 * REPEATS;
            // **The store speaks first when it has this address.** A block is a move that was checked on a state that
            // landed here, so it goes to the front of the list the model would have walked; with no block the list is the
            // model's own and nothing changes.
            // **The store speaks only when the model is not sure.** The margin between its first and second move is the
            // model's own confidence, and `SURE` is how wide it has to be before the block is ignored: a block that
            // overrides a model that already knows is a block that costs answers.
            let margin = ranked.first().map(|one| one.0).unwrap_or(0.0) - ranked.get(1).map(|one| one.0).unwrap_or(0.0);
            if let Some((blocks, model)) = blocks.filter(|_| margin < sure) {
                let key = model.hidden(state, output, step);
                let held = blocks.values[blocks.address(&key)];
                let moves = labeed::scorer::moves();
                if let Some(action) = held.and_then(|held| moves.get(held)) {
                    ranked.retain(|(_, one)| one != action);
                    ranked.insert(0, (f64::INFINITY, *action));
                }
            }
            // **Three of its own best moves at each step**, and the chain is kept or dropped by the score the model gave
            // the move - so the run is the model's opinion widened, and the output enters it twice: in the features the
            // model reads, and in the landing check that ends the loop.
            for (_, action) in ranked.iter().take(3) {
                let score = Net::score_of(&out, action);
                let grown_state = run(&[*action], state);
                let mut grown = chain.clone();
                grown.push(*action);
                if grown_state == *output {
                    return (Some(grown), work);
                }
                next.push((grown, grown_state, score));
            }
        }
        next.sort_by(|left, right| right.2.partial_cmp(&left.2).unwrap_or(std::cmp::Ordering::Equal));
        next.truncate(BEAM);
        open = next.into_iter().map(|(chain, state, _)| (chain, state)).collect();
    }
    (None, work)
}

/// **The search, with the model's own opinion as the prior.** Each node holds how often it was tried and what it was
/// worth, and the next node is the one with the best `Q + c·P·√N/(1+n)` - the value it has shown, plus the model's prior
/// for it, plus a term that falls as the node is tried. The prior is the model's distribution over the twenty-four moves,
/// so a model whose weights have learned opens the branches it believes in first, and a fresh model opens them evenly.
fn mcts(
    // **Who ranks this search**: the table, or the scorer with no table in it. The same search either way: only the order
    // and the priors it opens a node with come from the ranking, so two runs are compared by their rankings and not by
    // their searches.
    (net, rank, value): (&Net, Option<&Scorer>, Option<&Value>),
    input: &[i64; VARS],
    output: &[i64; VARS],
    budget: usize,
    depth: usize,
    c: f64,
    // **The states the search reads**, captured as it opens them: the ceiling has to hold on the states the run actually
    // visits, and a neighbourhood built for the purpose is a sample standing in for that distribution.
    seen: &mut Vec<([i64; VARS], [i64; VARS])>,
) -> (Option<Vec<Action>>, usize, usize) {
    struct Node {
        state: [i64; VARS],
        step: usize,
        action: Option<Action>,
        parent: Option<usize>,
        first_child: usize,
        child_count: usize,
        n: u32,
        w: f64,
        prior: f64,
        terminal: bool,
    }
    // **What the search spends, counted as the walk counts it**: the ranking of twenty-four moves and the sort that orders
    // them at every node it opens, and one action for every child it takes. An operation count and not a clock, so two
    // runs on two machines are the same number.
    let ranked_count = VARS * 2 * REPEATS;
    let per_node = ranked_count + ranked_count * (ranked_count as f64).log2().ceil() as usize;
    let mut ops = 0usize;
    // **The tree has a size before the search starts.** Every expansion opens at most the twenty-four moves, so the
    // tree cannot grow past one node and twenty-four for each of the search's iterations - and a `Vec` that is told
    // that once does not grow by doubling and copy itself six times while the search runs.
    let mut nodes: Vec<Node> = Vec::with_capacity(budget * ranked_count + 1);
    nodes.push(Node {
        state: *input,
        step: 0,
        action: None,
        parent: None,
        first_child: 0,
        child_count: 0,
        n: 0,
        w: 0.0,
        prior: 1.0,
        terminal: *input == *output,
    });
    for _ in 0..budget {
        // **Selection**: down the tree by `Q + c·P·√N/(1+n)` until a node that has not been opened, or one that is as
        // deep as the search may go.
        let mut sel_clock = std::time::Instant::now();
        let mut at = 0usize;
        loop {
            if nodes[at].terminal || nodes[at].step >= depth || nodes[at].child_count == 0 {
                break;
            }
            let total = (nodes[at].n as f64).max(1.0);
            let mut best = nodes[at].first_child;
            let mut best_score = f64::NEG_INFINITY;
            // **The children are read where they are.** The walk cloned the list of a node's children on every step down
            // the tree - a `Vec` and a copy for a list nothing writes - and the list is read here and not touched: the two
            // borrows are reads of the same vector, which the compiler allows.
            // **A node's children are the ones that were pushed right after it**, so a node holds where they start and
            // how many there are and not a `Vec` for each of them: the tree is a `Vec` of nodes and the children of a
            // node are a range of it.
            let first = nodes[at].first_child;
            let count = nodes[at].child_count;
            for (offset, child) in nodes[first..first + count].iter().enumerate() {
                let q = match value {
                    // **The value says what a child is worth and the visits only order it**: `Q` comes from the head, not
                    // from the rollout's average, so the search is choosing by the position and not by how often it looked.
                    // The cost is measured negative and smaller is better, so it is squashed onto nothing to one here and
                    // the arithmetic of the choice is left alone.
                    Some(head) => {
                        let worth = head.eval(&nodes[first + offset].state, output, nodes[first + offset].step);
                        1.0 / (1.0 + (-worth).max(0.0))
                    }
                    None => {
                        if child.n > 0 {
                            child.w / child.n as f64
                        } else {
                            0.0
                        }
                    }
                };
                let u = c * child.prior * total.sqrt() / (1.0 + child.n as f64);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best = first + offset;
                }
            }
            at = best;
        }
        mark(11, &mut sel_clock);
        // **Expansion**: every move from here, each with the model's prior for it.
        if nodes[at].child_count == 0 && !nodes[at].terminal && nodes[at].step < depth {
            let state = nodes[at].state;
            let step = nodes[at].step;
            ops += per_node;
            // **One forward, twenty-four readings.** The network's answer in a state is one row of numbers and every
            // action's score is a sum of two of them, so the row is asked for once and read for the ranking and for the
            // priors both. Asking it once per action was twenty-four forwards of the same state.
            let out = net.forward(&state, output, step);
            let scored = rank.map(|model| {
                let mut all: Vec<(f64, Action)> = labeed::scorer::moves()
                    .into_iter()
                    .map(|one| (model.score(&state, output, step, &one), one))
                    .collect();
                all.sort_by(|one, two| two.0.partial_cmp(&one.0).unwrap_or(std::cmp::Ordering::Equal));
                all
            });
            let mut lap = std::time::Instant::now();
            // **The search runs on a uniform prior unless it is told otherwise.** The model is taught by the search and
            // read by it, and on the set it was measured on its order cost forty percent more nodes than no order at all
            // (27540 against 18468 on the same seed and budget). So the model stays in the tree and out of the search:
            // `ORDER=net` puts the table back and `ORDER=score` the scorer, and the default is no ranking at all.
            let uniform = UNIFORM_ARM.load(Ordering::Relaxed)
                || std::env::var("ORDER").map(|value| value == "uniform").unwrap_or(false)
                || std::env::var("SHUFFLE").map(|value| value != "0").unwrap_or(false);
            let ranked = if uniform {
                // **No model at all**: every move gets the same number, so the prior is uniform and the order carries
                // nothing the model knew. The arm applies to whichever model is ranking, because it is the arm that says
                // what the ranking is worth.
                let mut shuffled = scored.unwrap_or_else(|| Net::ranked_of(&out).to_vec());
                for (score, _) in shuffled.iter_mut() {
                    *score = 0.0;
                }
                shuffled.sort_by_key(|(_, action)| (move_id(action) * 2_654_435_761) % 97);
                shuffled
            } else {
                match scored {
                    Some(scored) => scored,
                    None => Net::ranked_of(&out).to_vec(),
                }
            };
            mark(8, &mut lap);
            // **The scores the ranking was made of, read from it.** The ranking hands back each move with the number it
            // was ordered by, and the priors are that number under a softmax: the twenty-four scores were being computed
            // a second time, into two `Vec`s, for numbers the sort already had in hand. The exponentials are added in the
            // order they were added in before.
            let largest = ranked.iter().map(|(score, _)| *score).fold(f64::NEG_INFINITY, f64::max);
            let mut weight = [0.0f64; VARS * 2 * REPEATS];
            let mut total = 0.0f64;
            for (at_move, (score, _)) in ranked.iter().enumerate() {
                weight[at_move] = (score - largest).exp();
                total += weight[at_move];
            }
            mark(9, &mut lap);
            let first_child = nodes.len();
            let mut child_clock = std::time::Instant::now();
            for (at_move, (_, action)) in ranked.iter().enumerate() {
                ops += 1;
                let next = run(&[*action], &state);
                seen.push((next, *output));
                nodes.push(Node {
                    state: next,
                    step: step + 1,
                    action: Some(*action),
                    parent: Some(at),
                    first_child: 0,
                    child_count: 0,
                    n: 0,
                    w: 0.0,
                    prior: if total > 0.0 { weight[at_move] / total } else { 1.0 / ranked.len() as f64 },
                    terminal: next == *output,
                });
            }
            mark(10, &mut child_clock);
            nodes[at].first_child = first_child;
            nodes[at].child_count = ranked.len();
            // **The answer is taken the moment it exists.** A child whose state is the output is the answer, and it is
            // in the tree the moment it is created. Waiting for selection to walk back to it spends the rest of the
            // budget on a tree that already holds it, which is how a problem two moves from its answer came back as
            // `NOTFOUND` after the whole budget was spent. This opens nothing that was not opened anyway.
            let reached = (first_child..first_child + ranked.len()).find(|index| nodes[*index].terminal);
            if let Some(index) = reached {
                let mut chain = Vec::new();
                let mut cursor = Some(index);
                while let Some(node) = cursor {
                    if let Some(action) = nodes[node].action {
                        chain.push(action);
                    }
                    cursor = nodes[node].parent;
                }
                chain.reverse();
                return (Some(chain), nodes.len(), ops);
            }
        }
        // **The value of a node**: how close its state is to the output. The distance is the problem's own definition and
        // not a hint about the answer, and it is what lets the search know whether it is near or far.
        let value = 1.0 / (1.0 + nodes[at].step as f64 + distance(&nodes[at].state, output) as f64);
        let mut cursor = Some(at);
        while let Some(index) = cursor {
            nodes[index].n += 1;
            nodes[index].w += value;
            cursor = nodes[index].parent;
        }
        if nodes[at].terminal {
            let mut chain = Vec::new();
            let mut cursor = Some(at);
            while let Some(index) = cursor {
                if let Some(action) = nodes[index].action {
                    chain.push(action);
                }
                cursor = nodes[index].parent;
            }
            chain.reverse();
            return (Some(chain), nodes.len(), ops);
        }
    }
    (None, nodes.len(), ops)
}

/// **The floor**: the fewest actions that reach the output, found by walking every state one action reaches and never
/// walking one twice. This is the cheapest any arm could be on this problem with these actions and this length, and a
/// planner that reaches it has nothing left for a model to teach it.
fn floor(input: &[i64; VARS], output: &[i64; VARS], depth: usize) -> Option<usize> {
    let mut seen: HashSet<[i64; VARS]> = HashSet::new();
    seen.insert(*input);
    let mut frontier = vec![*input];
    for reach in 1..=depth {
        let mut next: Vec<[i64; VARS]> = Vec::new();
        for state in &frontier {
            for var in 0..VARS {
                for up in [true, false] {
                    for times in 1..=REPEATS as i64 {
                        let step = run(&[Action::new(var, up, times)], state);
                        if step == *output {
                            return Some(reach);
                        }
                        if seen.insert(step) {
                            next.push(step);
                        }
                    }
                }
            }
        }
        frontier = next;
    }
    None
}

/// **The surfaces the same rule can be written on.** `Same` is the problem as it is. `Swap` is the first two numbers in
/// each other's slots, which is its own inverse, so one call takes a problem to that surface and the next brings it back.
/// `Shift` moves every number by the same amount, which leaves every difference between a number and the target exactly
/// where it was. A rule read from the differences is untouched by the shift and a rule read from the surface is not, so the
/// shift is the one that separates the two.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Surface {
    Same,
    Swap,
    Shift,
}

/// **How far the shift moves the numbers**, in the units the problem is written in. Two steps of the feature scale.
const SHIFT: i64 = 16;

fn encode(state: &[i64; VARS], surface: Surface) -> [i64; VARS] {
    match surface {
        Surface::Same => *state,
        Surface::Swap => [state[1], state[0], state[2], state[3]],
        Surface::Shift => [
            state[0] + SHIFT,
            state[1] + SHIFT,
            state[2] + SHIFT,
            state[3] + SHIFT,
        ],
    }
}

/// **The problem as it is**, whatever surface it was written on: the shift undone, the exchange undone, which is the same
/// call for an exchange and a subtraction for a shift. A transform that only went one way would read a problem on the
/// surface it is already on and call it the other one.
fn plain(state: &[i64; VARS], surface: Surface) -> [i64; VARS] {
    match surface {
        Surface::Same => *state,
        Surface::Swap => encode(state, Surface::Swap),
        Surface::Shift => [
            state[0] - SHIFT,
            state[1] - SHIFT,
            state[2] - SHIFT,
            state[3] - SHIFT,
        ],
    }
}

/// **The same problem on another surface**, from whichever one it is written on.
fn move_to(state: &[i64; VARS], from: Surface, to: Surface) -> [i64; VARS] {
    encode(&plain(state, from), to)
}

fn surface_name(surface: Surface) -> &'static str {
    match surface {
        Surface::Same => "same",
        Surface::Swap => "swap",
        Surface::Shift => "shift",
    }
}

fn parse_surface(value: &str) -> Option<Surface> {
    match value {
        "same" => Some(Surface::Same),
        "swap" => Some(Surface::Swap),
        "shift" => Some(Surface::Shift),
        _ => None,
    }
}

/// **The moves that reach, and not only how many there are**: `floor` gives the price, and this walks the chain itself,
/// one state at a time, by taking an action that leaves one fewer move to go. `None` when the problem is out of reach.
fn floor_chain(input: &[i64; VARS], output: &[i64; VARS], depth: usize) -> Option<Vec<Action>> {
    let mut left = floor(input, output, depth)?;
    let mut state = *input;
    let mut chain = Vec::new();
    while left > 0 {
        let mut chosen: Option<([i64; VARS], Action)> = None;
        for var in 0..VARS {
            for up in [true, false] {
                for times in 1..=REPEATS as i64 {
                    let action = Action::new(var, up, times);
                    let after = run(&[action], &state);
                    // **A state that is the output is nothing left to go**, and `floor` never answers zero: it counts the
                    // moves from somewhere else, so the last move of a chain is the one that lands and is read here.
                    let rest = if after == *output { Some(0) } else { floor(&after, output, depth) };
                    if rest.map(|rest| rest + 1 == left).unwrap_or(false) {
                        chosen = Some((after, action));
                    }
                }
            }
        }
        let (after, action) = chosen?;
        chain.push(action);
        state = after;
        left -= 1;
    }
    Some(chain)
}

/// **One softmax over the twenty-four moves, with the move as an output and not as an input**: nine numbers in, a hidden
/// layer, twenty-four logits out. This is the shape the two heads are being compared against, and the batch lesson is the
/// one the MLP was taught with.
struct TwentyFour {
    w1: Vec<[f64; 9]>,
    b1: Vec<f64>,
    w2: Vec<[f64; 24]>,
    b2: [f64; 24],
}

impl TwentyFour {
    fn new(seed: u64, hidden: usize) -> TwentyFour {
        let mut w1 = Vec::with_capacity(hidden);
        for unit in 0..hidden {
            let mut row = [0.0; 9];
            for (index, value) in row.iter_mut().enumerate() {
                *value = labeed::net::draw(seed, labeed::net::V_W1_AT + (unit * 9 + index) as u64) * 0.5;
            }
            w1.push(row);
        }
        let b1 = (0..hidden).map(|unit| labeed::net::draw(seed, labeed::net::V_B1_AT + unit as u64) * 0.1).collect();
        let mut w2 = Vec::with_capacity(24);
        for out in 0..24 {
            let row: [f64; 24] = std::array::from_fn(|unit| {
                labeed::net::draw(seed, labeed::net::V_W2_AT + (out * 1_000_003 + unit) as u64) * 0.5
            });
            w2.push(row);
        }
        let b2: [f64; 24] = std::array::from_fn(|out| labeed::net::draw(seed, labeed::net::V_B2_AT + out as u64) * 0.1);
        TwentyFour { w1, b1, w2, b2 }
    }

    fn params(&self) -> usize {
        self.w1.len() * 9 + self.b1.len() + self.w2.len() * self.w1.len() + 24
    }

    fn train(&mut self, pairs: &[([f64; 9], usize)], check: &[([f64; 9], usize)], steps: usize, lr: f64) -> usize {
        let n = pairs.len().max(1) as f64;
        let hidden = self.w1.len();
        for _ in 0..steps {
            let mut gw1 = vec![[0.0f64; 9]; hidden];
            let mut gb1 = vec![0.0f64; hidden];
            let mut gw2 = vec![[0.0f64; 24]; 24];
            let mut gb2 = [0.0f64; 24];
            for (features, wanted) in pairs {
                let h: Vec<f64> = (0..hidden)
                    .map(|unit| {
                        let mut sum = self.b1[unit];
                        for index in 0..9 {
                            sum += self.w1[unit][index] * features[index];
                        }
                        sum.tanh()
                    })
                    .collect();
                let logits: [f64; 24] = std::array::from_fn(|out| {
                    let mut sum = self.b2[out];
                    for (unit, value) in h.iter().enumerate() {
                        sum += self.w2[out][unit] * value;
                    }
                    sum
                });
                let largest = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let weights: [f64; 24] = std::array::from_fn(|out| (logits[out] - largest).exp());
                let total: f64 = weights.iter().sum();
                let mut push = [0.0f64; 24];
                for out in 0..24 {
                    push[out] = (if total > 0.0 { weights[out] / total } else { 1.0 / 24.0 }
                        - if out == *wanted { 1.0 } else { 0.0 })
                        / n;
                    gb2[out] += push[out];
                    for (unit, value) in h.iter().enumerate() {
                        gw2[out][unit] += push[out] * value;
                    }
                }
                for unit in 0..hidden {
                    let slope = 1.0 - h[unit] * h[unit];
                    let mut down = 0.0;
                    for out in 0..24 {
                        down += push[out] * self.w2[out][unit];
                    }
                    gb1[unit] += down * slope;
                    for index in 0..9 {
                        gw1[unit][index] += down * slope * features[index];
                    }
                }
            }
            for out in 0..24 {
                self.b2[out] -= lr * gb2[out];
                for unit in 0..hidden {
                    self.w2[out][unit] -= lr * gw2[out][unit];
                }
            }
            for unit in 0..hidden {
                self.b1[unit] -= lr * gb1[unit];
                for index in 0..9 {
                    self.w1[unit][index] -= lr * gw1[unit][index];
                }
            }
        }
        let mut right = 0usize;
        for (features, wanted) in check {
            let h: Vec<f64> = (0..hidden)
                .map(|unit| {
                    let mut sum = self.b1[unit];
                    for index in 0..9 {
                        sum += self.w1[unit][index] * features[index];
                    }
                    sum.tanh()
                })
                .collect();
            let mut best = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for out in 0..24 {
                let mut sum = self.b2[out];
                for (unit, value) in h.iter().enumerate() {
                    sum += self.w2[out][unit] * value;
                }
                if sum > best_score {
                    best_score = sum;
                    best = out;
                }
            }
            if best == *wanted {
                right += 1;
            }
        }
        right
    }
}

/// **Whether the moves that reach are moves the model would have taken**: at every state along the chain, is the move the
/// chain uses one of the eight the search follows? A model that does not put the winning move in its first eight cannot be
/// taught by a search that only follows eight, whatever the weights do afterwards.
fn reach_of(
    net: &Net,
    chain: &[Action],
    input: &[i64; VARS],
    output: &[i64; VARS],
    tops: &mut Vec<Vec<usize>>,
) -> (usize, usize) {
    let mut state = *input;
    let mut inside = 0usize;
    for (step, action) in chain.iter().enumerate() {
        // **The eight it would follow here**, kept as a signature: a policy that answers the same eight in every state is
        // a policy that is not reading the state, and a reach that is high for it is a fixed order that happens to fit and
        // not a lesson. The count of different eights is what tells the two apart.
        let top: Vec<usize> = net.ranked(&state, output, step).iter().take(BEAM).map(move_id).collect();
        if top.contains(&move_id(action)) {
            inside += 1;
        }
        tops.push(top);
        state = run(&[*action], &state);
    }
    (inside, chain.len())
}

/// **How many different first eights a set of states got**, out of how many states. One means the policy is the same
/// everywhere; one per state means it is reading something.
/// **The rows a state's lesson lands on, and whether another state pushes them the other way.** `Net::learn` moves the
/// move that was taken up and the move the model would have taken instead down, so every state names two rows to raise and
/// two to lower. A row that the set raises from one state and lowers from another is a row serving two states that want
/// opposite things, and a state whose lesson lands on a contested row has part of its lesson undone by the next state
/// that shares it. The pushes are read before the set runs, in the same walk and against the same model as the gaps, so
/// this is a fact about the states and not about the order they are met in.
fn pushes_of(net: &Net, train: &[Problem], depth: usize) -> Vec<(Vec<i64>, [usize; 2], [usize; 2])> {
    let mut out: Vec<(Vec<i64>, [usize; 2], [usize; 2])> = Vec::new();
    for problem in train {
        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
            continue;
        };
        let mut state = problem.input;
        for (step, action) in chain.iter().enumerate() {
            let mut other: Option<Action> = None;
            let mut best = f64::NEG_INFINITY;
            for one in net.ranked(&state, &problem.output, step) {
                if one == *action {
                    continue;
                }
                let score = net.score(&state, &problem.output, step, &one);
                if score > best {
                    best = score;
                    other = Some(one);
                }
            }
            let Some(other) = other else {
                continue;
            };
            let up = [
                action.var * 2 + usize::from(!action.up),
                DIRS + (action.times.clamp(1, REPEATS as i64) - 1) as usize,
            ];
            let down = [
                other.var * 2 + usize::from(!other.up),
                DIRS + (other.times.clamp(1, REPEATS as i64) - 1) as usize,
            ];
            out.push((key_of(&state, &problem.output, step), up, down));
            state = run(&[*action], &state);
        }
    }
    out
}

/// **How contested each state's rows are**: the number of the four rows it moves that the set also moves the other way.
/// Four is a state whose lesson nobody else argues with, and zero is a state whose lesson is being undone as it is given.
fn contested(pushes: &[(Vec<i64>, [usize; 2], [usize; 2])]) -> Vec<(Vec<i64>, usize)> {
    let mut up = [0usize; OUT];
    let mut down = [0usize; OUT];
    for (_, raised, lowered) in pushes {
        for row in raised {
            up[*row] += 1;
        }
        for row in lowered {
            down[*row] += 1;
        }
    }
    pushes
        .iter()
        .map(|(key, raised, lowered)| {
            let mut count = 0usize;
            for row in raised {
                if down[*row] > 0 {
                    count += 1;
                }
            }
            for row in lowered {
                if up[*row] > 0 {
                    count += 1;
                }
            }
            (key.clone(), count)
        })
        .collect()
}

/// **The gap a lesson is given in one state**: the score of the move that was taken less the best score among the moves
/// that were not. Read before a lesson and after it, it says whether that lesson helped the state or hurt it.
/// **How well a model orders the twenty-four moves on the states the lesson is given.** Three readings of the same
/// order: the move that came first, the mean place the floor's own move sits in, and the distance between the model's
/// whole order and the order the moves leave the state in - the pairs the model put the wrong way round, over all `276`
/// pairs of twenty-four moves. A count of the top is one number a state and its ceiling is `24`; the distance is every
/// pair, so an order that improves in the middle and not at the top still shows.
fn order_report(model: &Scorer, pairs: &[([i64; VARS], [i64; VARS], usize, Action)]) -> (usize, f64, f64) {
    let all = labeed::scorer::moves();
    let mut top = 0usize;
    let mut rank_sum = 0.0f64;
    let mut tau_sum = 0.0f64;
    for (state, output, step, action) in pairs {
        let ranked = model.ranked(state, output, *step);
        if ranked.first() == Some(action) {
            top += 1;
        }
        if let Some(at) = ranked.iter().position(|one| one == action) {
            rank_sum += (at + 1) as f64;
        }
        // **The order the moves themselves leave the state in**: how far each one takes it from the output, and the
        // move's own place as the tie-break so the two orders are compared on the same twenty-four.
        let mut truth: Vec<(i64, usize)> = all
            .iter()
            .enumerate()
            .map(|(index, one)| (distance(&run(&[*one], state), output), index))
            .collect();
        truth.sort();
        let truth_order: Vec<usize> = truth.iter().map(|(_, index)| *index).collect();
        let model_order: Vec<usize> = ranked.iter().map(labeed::scorer::move_index).collect();
        let mut discordant = 0usize;
        for left in 0..model_order.len() {
            for right in (left + 1)..model_order.len() {
                let a = truth_order.iter().position(|one| *one == model_order[left]).unwrap_or(0);
                let b = truth_order.iter().position(|one| *one == model_order[right]).unwrap_or(0);
                if a > b {
                    discordant += 1;
                }
            }
        }
        let pairs_of_moves = (model_order.len() * model_order.len().saturating_sub(1) / 2).max(1);
        tau_sum += discordant as f64 / pairs_of_moves as f64;
    }
    let count = pairs.len().max(1) as f64;
    (top, rank_sum / count, tau_sum / count)
}

fn gap_here(net: &Net, state: &[i64; VARS], output: &[i64; VARS], step: usize, action: &Action) -> f64 {
    let taken = net.score(state, output, step, action);
    let mut best = f64::NEG_INFINITY;
    for one in net.ranked(state, output, step) {
        if one != *action {
            best = best.max(net.score(state, output, step, &one));
        }
    }
    taken - best
}

/// **What the set asks the model to separate, in pairs.** Every state the set walks through offers twenty-four moves, so
/// the model is asked for twenty-four scores there and the chain it has to prefer is one of them. This counts the states,
/// the pairs that follow from them, the pairs the winning chain actually needs, how many different moves those pairs are,
/// and how many different first eights the walked states get: a table of eleven rows can give at most eleven different
/// answers, and the last number is how many it gives.
fn pairs(net: &Net, train: &[Problem], depth: usize) -> (usize, usize, usize, usize, usize) {
    let mut states = 0usize;
    let mut moves: Vec<usize> = Vec::new();
    let mut tops: Vec<Vec<usize>> = Vec::new();
    for problem in train {
        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
            continue;
        };
        let mut state = problem.input;
        for (step, action) in chain.iter().enumerate() {
            states += 1;
            let id = move_id(action);
            if !moves.contains(&id) {
                moves.push(id);
            }
            tops.push(net.ranked(&state, &problem.output, step).iter().take(BEAM).map(move_id).collect());
            state = run(&[*action], &state);
        }
    }
    let asked = states * VARS * 2 * REPEATS;
    (states, asked, states, moves.len(), distinct_tops(&tops).0)
}

/// **Which way the eleven rows point.** The score of a move is its row evaluated at the hidden vector, so the ordering of
/// the twenty-four moves is decided by eleven linear functions and can only differ between states if those rows point in
/// different directions. This returns, over every pair of rows, the smallest and largest cosine between them and the mean,
/// how many pairs sit above 0.99, the two singular values of the eleven by `units` matrix and how many of them are real,
/// and the widest angle between any two rows in degrees. Two units put every row in one plane, so the rank is two at most
/// and the question is how much of that plane the rows use.
fn angles(net: &Net) -> (f64, f64, f64, usize, f64, f64, usize, f64) {
    let units = net.units();
    let rows: Vec<&Vec<f64>> = net.w2.iter().collect();
    let norm = |row: &Vec<f64>| row.iter().map(|value| value * value).sum::<f64>().sqrt();
    let (mut smallest, mut largest, mut sum, mut close, mut pairs) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize, 0usize);
    for one in 0..rows.len() {
        for two in one + 1..rows.len() {
            let (a, b) = (norm(rows[one]), norm(rows[two]));
            if a == 0.0 || b == 0.0 {
                continue;
            }
            let dot: f64 = rows[one].iter().zip(rows[two].iter()).map(|(x, y)| x * y).sum();
            let cos = (dot / (a * b)).clamp(-1.0, 1.0);
            smallest = smallest.min(cos);
            largest = largest.max(cos);
            sum += cos;
            if cos.abs() > 0.99 {
                close += 1;
            }
            pairs += 1;
        }
    }
    // **The singular values of the matrix the rows form**: the square roots of the eigenvalues of its two by two Gram
    // matrix, which is all a matrix with two columns can have.
    let mut gram = vec![vec![0.0f64; units]; units];
    for row in &rows {
        for i in 0..units {
            for j in 0..units {
                gram[i][j] += row[i] * row[j];
            }
        }
    }
    let (trace, det) = if units == 2 {
        (gram[0][0] + gram[1][1], gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0])
    } else {
        (gram[0][0], 0.0)
    };
    let disc = (trace * trace / 4.0 - det).max(0.0).sqrt();
    let big = (trace / 2.0 + disc).max(0.0).sqrt();
    let small = (trace / 2.0 - disc).max(0.0).sqrt();
    let rank = usize::from(big > 0.0) + usize::from(small > big * 1e-6 && small > 0.0);
    let spread = if pairs == 0 { 0.0 } else { smallest.clamp(-1.0, 1.0).acos().to_degrees() };
    (
        if pairs == 0 { 0.0 } else { smallest },
        if pairs == 0 { 0.0 } else { largest },
        if pairs == 0 { 0.0 } else { sum / pairs as f64 },
        close,
        big,
        small,
        rank,
        spread,
    )
}

/// **One state, named by what the model reads there**: the state itself, the difference to the target it is worked
/// toward, and the step. Two problems that arrive at the same reading are one state to the model, and a map keyed by
/// anything else counts them twice.
fn key_of(state: &[i64; VARS], output: &[i64; VARS], step: usize) -> Vec<i64> {
    let mut key = state.to_vec();
    for index in 0..VARS {
        key.push(output[index] - state[index]);
    }
    key.push(step as i64);
    key
}

/// **The gap at every state the set walks through**: the score of the move that was taken less the best score among the
/// moves that were not, read at the state and the step it was taken in. A positive gap is a state the model already
/// prefers the taken move in; a negative one is a state where it would take something else. The walk is the floor's own
/// chain for each problem, so the same states are read before and after the set and the two readings are comparable.
fn margins_map(net: &Net, train: &[Problem], depth: usize) -> Vec<(Vec<i64>, f64)> {
    let mut out: Vec<(Vec<i64>, f64)> = Vec::new();
    for problem in train {
        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
            continue;
        };
        let mut state = problem.input;
        for (step, action) in chain.iter().enumerate() {
            let taken = net.score(&state, &problem.output, step, action);
            let mut best = f64::NEG_INFINITY;
            for one in net.ranked(&state, &problem.output, step) {
                if one == *action {
                    continue;
                }
                best = best.max(net.score(&state, &problem.output, step, &one));
            }
            out.push((key_of(&state, &problem.output, step), taken - best));
            state = run(&[*action], &state);
        }
    }
    out
}

fn distinct_tops(tops: &[Vec<usize>]) -> (usize, usize) {
    let mut seen: Vec<&Vec<usize>> = Vec::new();
    for top in tops {
        if !seen.contains(&top) {
            seen.push(top);
        }
    }
    (seen.len(), tops.len())
}

/// **What a state-to-action map could get right at all**: the states the set walks through, and how many of them need two
/// different moves in two different problems. The model reads the numbers and the step and never the output, so this is the
/// ceiling on anything it can learn from the surface: a state that needs two moves has one answer and cannot be right on
/// both.
fn ambiguity(train: &[Problem], depth: usize, read_target: bool) -> (usize, usize, usize, usize) {
    let mut seen: Vec<(Vec<i64>, Vec<usize>, usize)> = Vec::new();
    let mut moves = 0usize;
    // **What the model reads of a state**: the numbers alone, or the numbers and the difference to the target. The two are
    // the two ceilings, and they are printed apart because the model read the first for every run before this one.
    let key = |state: &[i64; VARS], output: &[i64; VARS]| -> Vec<i64> {
        let mut key = state.to_vec();
        if read_target {
            for index in 0..VARS {
                key.push(output[index] - state[index]);
            }
        }
        key
    };
    for problem in train {
        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
            continue;
        };
        let mut state = problem.input;
        for action in &chain {
            moves += 1;
            let id = move_id(action);
            match seen.iter_mut().find(|(other, _, _)| *other == key(&state, &problem.output)) {
                Some((_, ids, count)) => {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                    *count += 1;
                }
                None => seen.push((key(&state, &problem.output), vec![id], 1)),
            }
            state = run(&[*action], &state);
        }
    }
    let states = seen.len();
    let two_or_more = seen.iter().filter(|(_, ids, _)| ids.len() > 1).count();
    let answerable: usize = seen.iter().filter(|(_, ids, _)| ids.len() == 1).map(|(_, _, count)| *count).sum();
    (states, two_or_more, moves, answerable)
}

fn describe(chain: &[Action]) -> String {
    chain
        .iter()
        .map(|action| format!("x[{}] {}{}", action.var, if action.up { "+=" } else { "-=" }, action.times))
        .collect::<Vec<_>>()
        .join(" ; ")
}

/// One problem of the set: a name, what goes in and what must come out.
#[derive(Clone)]
struct Problem {
    name: &'static str,
    input: [i64; VARS],
    output: [i64; VARS],
}

/// **A harder set**: the same shape of problem with chains of three to five moves across three variables and starting
/// states further out, so the planner has somewhere to lose. A problem whose chain is longer than the planner's habit is
/// the only kind that can say whether a model is worth carrying.
fn hard_set(count: usize, chain_len: usize) -> (Vec<Problem>, Vec<Problem>) {
    let mut train = Vec::new();
    let mut next = 0usize;
    while train.len() < count {
        let input = [2 + (next % 5) as i64, 3 + ((next * 3) % 5) as i64, 1 + (next % 3) as i64, 0];
        let length = chain_len;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (next + move_at) % 3;
            let up = (next + move_at) % 2 == 0;
            let times = 1 + ((next + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        train.push(Problem { name: Box::leak(format!("q{next}").into_boxed_str()), input, output });
        next += 1;
    }
    let mut held = Vec::new();
    let mut extra = 100usize;
    while held.len() < 22 {
        let input = [4 + (extra % 5) as i64, 5 + ((extra * 3) % 5) as i64, 2 + (extra % 3) as i64, 0];
        let length = chain_len;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (extra + move_at) % 3;
            let up = (extra + move_at) % 2 == 0;
            let times = 1 + ((extra + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        held.push(Problem { name: Box::leak(format!("g{}", held.len() + 1).into_boxed_str()), input, output });
        extra += 1;
    }
    (train, held)
}

/// **The set, in the order it is worked through**: the named naturals first and the integers after them, then a long
/// stretch of problems of the same size, so the curve has somewhere to show itself. The last few are held out: they are
/// solved at the end by the weights the set left, and by a model that has not learned anything, on the same budget.
fn set(count: usize) -> (Vec<Problem>, Vec<Problem>) {
    let mut train = vec![
        Problem { name: "n1-add-three", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
        Problem { name: "n2-add-five", input: [2, 5, 0, 0], output: [7, 5, 0, 0] },
        Problem { name: "n3-add-four", input: [3, 4, 0, 0], output: [7, 4, 0, 0] },
        Problem { name: "n4-both-up", input: [2, 3, 0, 0], output: [5, 4, 0, 0] },
        Problem { name: "n5-take-three", input: [4, 2, 0, 0], output: [1, 2, 0, 0] },
        Problem { name: "z1-take-three", input: [2, 3, 0, 0], output: [-1, 3, 0, 0] },
        Problem { name: "z2-take-four", input: [5, 2, 0, 0], output: [1, 2, 0, 0] },
    ];
    // **The rest are made, not written by hand**: a chain of one to three moves is drawn, run on a starting state, and
    // what it lands on is the output. So every problem has a chain, and the model is never asked for something that is
    // not there.
    let mut made = 7usize;
    let mut next = 0usize;
    while train.len() < count.max(7) {
        let input = [2 + (next % 4) as i64, 3 + ((next * 3) % 5) as i64, 0, 0];
        let length = 1 + next % 2;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (next + move_at) % 2;
            let up = (next + move_at) % 2 == 0;
            let times = 1 + ((next + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        train.push(Problem { name: Box::leak(format!("p{made}").into_boxed_str()), input, output });
        made += 1;
        next += 1;
    }
    let mut held = vec![
        Problem { name: "h1-add-six", input: [2, 6, 0, 0], output: [8, 6, 0, 0] },
        Problem { name: "h2-take-five", input: [7, 2, 0, 0], output: [2, 2, 0, 0] },
    ];
    // Held out the same way, and out of the set's reach: their starting states are past the ones the set uses.
    let mut extra = 0usize;
    while held.len() < 22 {
        // Their starting states are past the ones the set uses, so a held-out problem is not a set problem again.
        let input = [6 + (extra % 4) as i64, 9 + ((extra * 3) % 5) as i64, 0, 0];
        let length = 1 + extra % 2;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (extra + move_at) % 2;
            let up = (extra + move_at) % 2 == 0;
            let times = 1 + ((extra + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        held.push(Problem { name: Box::leak(format!("h{}", held.len() + 1).into_boxed_str()), input, output });
        extra += 1;
    }
    (train, held)
}

/// **The prior over the set's starting states, as the numbers a collapse would move.** The search opens a node with the
/// model's softmax over the twenty-four moves, so the model's choice is only as wide as that softmax is: one line here
/// before the set and one after it says whether the lesson sharpened the choice or took it away.
fn prior_over(net: &Net, problems: &[Problem]) -> (f64, f64, usize, f64, f64) {
    let (mut largest_mean, mut largest_max, mut collapsed, mut moves, mut effective) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64);
    for problem in problems {
        let prior = net.prior(&problem.input, &problem.output, 0);
        largest_mean += prior.largest;
        largest_max = largest_max.max(prior.largest);
        if prior.largest > 0.5 {
            collapsed += 1;
        }
        moves += prior.moves as f64;
        effective += prior.effective;
    }
    let count = problems.len().max(1) as f64;
    (largest_mean / count, largest_max, collapsed, moves / count, effective / count)
}

/// **One `PRIOR` line**, so the before, the after and every point of the sweep are the same sentence with a different
/// `where` and a different model behind it.
fn print_prior(net: &Net, problems: &[Problem], where_: &str, set_name: &str, cap: f64, sha: &str) {
    let (largest_mean, largest_max, collapsed, moves, effective) = prior_over(net, problems);
    println!(
        "PRIOR|set {set_name}|where {where_}|problems {}|largest mean {largest_mean:.4}|largest max {largest_max:.4}|one move over half {collapsed}|moves at or above {MOVE_FLOOR} {moves:.2}|effective {effective:.2}|norm {:.6}|learned norm {:.6}|cap {cap:.6}|sha {sha}|measured",
        problems.len(),
        net.norm(),
        net.learned_norm()
    );
}

/// **The counts in one fixed order.** A `HashMap` hands its entries back in an order it draws per process, so a sort on
/// the count alone leaves every tie to that draw: two runs of the same binary can print two different eights and two
/// different top moves, and a number that moves with a hash seed is a number the run before it cannot be compared with.
/// The id breaks the tie, so the order is a function of the counts and nothing else.
fn ranked_by_count(right: &std::collections::HashMap<usize, usize>) -> Vec<(usize, usize)> {
    let mut by_count: Vec<(usize, usize)> = right.iter().map(|(id, count)| (*id, *count)).collect();
    by_count.sort_by_key(|(id, count)| (std::cmp::Reverse(*count), *id));
    by_count
}

/// **Every variable this binary reads, and what a run that does not set it gets.** A run that ignores a store it was
/// given and a run that never had one print the same numbers, and the only thing that tells them apart is the variable
/// that was unset: `CONFIG` names every one of these and prints the default the run fell back to. A default that is not
/// one value is `(per path)`: `RATE` has three of them, `1.0`, `0.02` and `0.00125`, across five read sites, and
/// `DEPTH` is `STEPS` at one site and `1` at another.
pub const READS: [(&str, &str); 66] = [
    ("ADDRESS", "false"),
    ("AGE", "0"),
    ("BATCH24", "false"),
    ("BEAM_BITS", "2"),
    ("BITSEARCH", "(unset)"),
    ("BLOCKS", "64"),
    ("CAP", "(per path)"),
    ("CHAIN", "3"),
    ("CHANGING", "false"),
    ("CONF", "0.5"),
    ("DEPTH", "(per path)"),
    ("ENCODE", "(unset)"),
    ("EPOCHS", "(per path)"),
    ("EVAL_ONLY", "false"),
    ("GATE", "(unset)"),
    ("H", "2"),
    ("HARD", "false"),
    ("IMAGES", "(per path)"),
    ("LABEL", "(computed)"),
    ("LESSON", "(unset)"),
    ("LINE", "SIDE"),
    ("LR", "0.05"),
    ("MASK", "(per path)"),
    ("MEMORY", "false"),
    ("MIX", "0.5"),
    ("MODE", "(unset)"),
    ("NEAR", "0.05"),
    ("NHOLD", "10"),
    ("NODES", "200"),
    ("ONESHOT", "false"),
    ("ORDER", "(per path)"),
    ("OTHER", "(unset)"),
    ("PAINT", "(computed)"),
    ("PARTIAL", "false"),
    ("PASSES", "1"),
    ("PET", "(computed)"),
    ("PLACES", "1"),
    ("PROBE", "(computed)"),
    ("PROFILE", "false"),
    ("PYR", "(unset)"),
    ("QUIET", "false"),
    ("RATE", "(per path)"),
    ("REPLAY", "4096"),
    ("SAY", "(unset)"),
    ("SCORE", "false"),
    ("SEED", "0x5eed"),
    ("SEEN", "1024"),
    ("SET", "300"),
    ("SET_SOURCE", "\"\""),
    ("SHARE", "(unset)"),
    ("SHUFFLE", "false"),
    ("SIDE", "SIDE"),
    ("SLOTS", "(per path)"),
    ("STEPS", "4000"),
    ("STORE", "false"),
    ("STRIDE", "6"),
    ("SURE", "1e9"),
    ("SWEEP", "false"),
    ("TELL", "30"),
    ("TEXT", "(computed)"),
    ("TREE", "(computed)"),
    ("TRIES", "200"),
    ("UNITS", "(per path)"),
    ("VALUE", "true"),
    ("WEIGHTS", "(computed)"),
    ("WINDOWS", "(per path)"),
];
/// **One pass of the floor's lesson over a set**, one sample at a time, in the order the chains run. The label at every
/// state is the move the cheapest chain takes there, and the lesson is the same `learn` the loop uses - given to the model
/// the answers are measured on, so a stage that is measured has been taught.
fn floor_lesson(net: &mut Net, problems: &[Problem], depth: usize, rate: f64) -> (usize, f64) {
    let mut states = 0usize;
    let mut moved = 0.0f64;
    for problem in problems {
        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
            continue;
        };
        let mut state = problem.input;
        for (step, action) in chain.iter().enumerate() {
            moved += net.learn(&state, &problem.output, step, action, rate);
            states += 1;
            state = run(&[*action], &state);
        }
    }
    (states, moved)
}

/// **The lesson from what the search did**, one pass, online. The search is run on the problem and the chain it reached is
/// the trace: every move on that chain is a move the search tried and found its way to the answer with. The model is taught
/// that path in the order it was walked, so a weight moves because the search reached something - not because a chain
/// written before the run said what the answer was.
type Trace = ([i64; VARS], [i64; VARS], usize, Action);

/// **What the search reached, as the samples a lesson is made of**: the state, the answer being taught, the step and the
/// move, taken off the chain the search found its way to the answer with. Collecting the trace is one pass and teaching it
/// is another, because what a stage teaches is not only its own trace - it is that trace mixed with what earlier stages
/// left in the buffer.
fn search_trace(net: &Net, problems: &[Problem], depth: usize, nodes: usize) -> (Vec<Trace>, usize) {
    let mut trace: Vec<Trace> = Vec::new();
    let mut missed = 0usize;
    let mut seen: Vec<([i64; VARS], [i64; VARS])> = Vec::new();
    for problem in problems {
        let (chain, _, _) = mcts((net, None, None), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut seen);
        let Some(chain) = chain else {
            missed += 1;
            continue;
        };
        let mut state = problem.input;
        for (step, action) in chain.iter().enumerate() {
            trace.push((state, problem.output, step, *action));
            state = run(&[*action], &state);
        }
    }
    (trace, missed)
}

/// **The mix a stage learns from**: `share` of the samples come from the buffer and the rest from the stage's own trace,
/// **interleaved** rather than appended - a stage that learns the old and then the new has only moved the overwriting one
/// step later, and the last thing taught would still be the newest thing only. The buffer's share is drawn evenly across
/// its whole length, so the mix is a window over every stage before this one and not the tail of the last one.
fn mix(buffer: &[Trace], own: &[Trace], share: f64) -> Vec<Trace> {
    if buffer.is_empty() || share <= 0.0 || share >= 1.0 || own.is_empty() {
        return own.to_vec();
    }
    let want = ((own.len() as f64) * share / (1.0 - share)).round() as usize;
    let want = want.min(buffer.len());
    let mut out: Vec<Trace> = Vec::with_capacity(own.len() + want);
    let mut taken = 0usize;
    let every = own.len() as f64 / want.max(1) as f64;
    for (at, sample) in own.iter().enumerate() {
        while taken < want && (taken as f64) * every <= at as f64 {
            out.push(buffer[(taken * buffer.len()) / want.max(1)]);
            taken += 1;
        }
        out.push(*sample);
    }
    while taken < want {
        out.push(buffer[(taken * buffer.len()) / want.max(1)]);
        taken += 1;
    }
    out
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    // **Which thing the binary was asked about.** The arithmetic set is what this binary has always been, so the mode is
    // read and only a run that names another one takes it: a line printed under the wrong task is the one way a number
    // gets read as a number about something else.
    if std::env::var("MODE").is_ok_and(|mode| mode == "cats") {
        if std::env::var("PYR").is_ok_and(|value| value == "1") {
            return pyramid_run(sha);
        }
        return cats(sha);
    }
    if std::env::var("MODE").is_ok_and(|mode| mode == "tree") {
        return tree(sha);
    }
    if std::env::var("MODE").is_ok_and(|mode| mode == "line") {
        return line(sha);
    }
    let tries: usize = std::env::var("TRIES").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let count: usize = std::env::var("SET").ok().and_then(|value| value.parse().ok()).unwrap_or(300);
    let hard = std::env::var("HARD").map(|value| value == "1").unwrap_or(false);
    // **Every line says which set it came from.** Two sets and two answers to the same question is how a number gets
    // read as a different number, so the set is on the line and not in the reader's memory.
    let set_name = if hard { "hard" } else { "easy" };
    // **What the model can choose between**, from the constants and not from a sentence.
    let space = VARS * 2 * REPEATS;
    let chain: usize = std::env::var("CHAIN").ok().and_then(|value| value.parse().ok()).unwrap_or(3);
    let depth: usize = std::env::var("DEPTH").ok().and_then(|value| value.parse().ok()).unwrap_or(STEPS);
    let nodes: usize = std::env::var("NODES").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    // **The ceiling the run is held under**, and whether the sweep is printed: a run with `CAP=0` is the unbounded run
    // and says so on every line it prints about the prior.
    let sweep = std::env::var("SWEEP").map(|value| value == "1").unwrap_or(false);
    // **The ceiling as a property of the prior and not as a norm, by default.** `SHARE` holds the largest share one move
    // may take; `CAP` names a learned norm instead, and naming one is a request for the fixed form, so it wins when it is
    // set and `SHARE` is what runs when it is not. A norm in the default position would be a number whose meaning changes
    // with the model, which is the thing this line exists to stop.
    let (cap, share) = match (
        std::env::var("CAP").ok().and_then(|value| value.parse::<f64>().ok()),
        std::env::var("SHARE").ok().and_then(|value| value.parse::<f64>().ok()),
    ) {
        (Some(cap), _) => (cap, 0.0),
        (None, Some(share)) => (0.0, share),
        (None, None) => (0.0, SHARE_CEILING),
    };
    // **Which set the run is on.** `SET_SOURCE` names a stage of the curriculum - the naturals or the integers - and the
    // set it builds is the whole of that stage; unset, the set is the one the flags have always built. The stage is a set
    // and not a second loop: the loop below is the same one either way.
    let source = std::env::var("SET_SOURCE").unwrap_or_default();
    let hold: usize = std::env::var("NHOLD").ok().and_then(|value| value.parse().ok()).unwrap_or(10);
    // **Where the second stage starts**, and the problems the first stage learned, when the source is the curriculum.
    let mut boundary: Option<(usize, Vec<Problem>)> = None;
    let (mut train, mut held) = match source.as_str() {
        "naturals" => {
            let all = natural_set(count);
            let cut = all.len().saturating_sub(hold);
            let (first, last) = all.split_at(cut);
            (first.to_vec(), last.to_vec())
        }
        "integers" => {
            let all = integer_set(count);
            let cut = all.len().saturating_sub(hold);
            let (first, last) = all.split_at(cut);
            (first.to_vec(), last.to_vec())
        }
        // **The curriculum**: the naturals and then the integers, and the boundary is where the first stage ends. The
        // stages are kept apart here and each one is given its own lesson below; the loop is not used at all, because the
        // loop does not teach.
        "curriculum" => {
            let naturals = natural_set(count);
            let cut = naturals.len().saturating_sub(hold);
            let (n_train, n_held) = naturals.split_at(cut);
            let integers = integer_set(count);
            let icut = integers.len().saturating_sub(hold);
            let (i_train, _) = integers.split_at(icut);
            let mut all = n_train.to_vec();
            all.extend_from_slice(i_train);
            boundary = Some((n_train.len(), n_train.to_vec()));
            (all, n_held.to_vec())
        }
        _ => if hard { hard_set(count, chain) } else { set(count) },
    };
    // **The surface the set is given on, and the one it is tested on.** `ENCODE` is where the set is written; `OTHER` is
    // the surface the same weights are asked about afterwards, and it defaults to the other of the two the set is not on.
    let here = std::env::var("ENCODE")
        .ok()
        .and_then(|value| parse_surface(&value))
        .unwrap_or(Surface::Same);
    let there = std::env::var("OTHER")
        .ok()
        .and_then(|value| parse_surface(&value))
        .unwrap_or(match here {
            Surface::Same => Surface::Swap,
            _ => Surface::Same,
        });
    for problem in train.iter_mut().chain(held.iter_mut()) {
        problem.input = encode(&problem.input, here);
        problem.output = encode(&problem.output, here);
    }
    let surface = surface_name(here);

    // **What a stage leaves behind, in one line.** `EVAL_ONLY=1` loads the weights and answers the three questions a
    // stage is judged by - what the model solves alone, what the search finishes, and what the model costs - so the
    // curriculum is a sequence of runs and the weights file is what carries the model from one stage to the next. Nothing
    // else is printed in this mode, so four runs read as four lines.
    if std::env::var("EVAL_ONLY").map(|value| value == "1").unwrap_or(false) {
        let path = std::path::PathBuf::from(std::env::var("WEIGHTS").unwrap_or_else(|_| String::from("memory.bin")));
        let Some(loaded) = Net::load(&path) else {
            println!("EVAL|set {}|no weights at {path:?}|sha {sha}|measured", if source.is_empty() { set_name } else { source.as_str() });
            return ExitCode::FAILURE;
        };
        let (mut solved, mut finished) = (0usize, 0usize);
        // **The states the search reads**, kept for the bound the same way the set's own loop keeps them. `EVAL` is a
        // measurement of a model and not a lesson, so the window is thrown away with the run.
        let mut seen: Vec<([i64; VARS], [i64; VARS])> = Vec::new();
        for problem in train.iter().chain(held.iter()) {
            if alone(&loaded, &problem.input, &problem.output, depth, None).0.is_some() {
                solved += 1;
            }
            if mcts((&loaded, None, None), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut seen).0.is_some() {
                finished += 1;
            }
        }
        println!(
            "EVAL|set {}|problems {}|model alone solved {solved}|search finished {finished}|V {} bytes|norm {:.6}|sha {sha}|measured",
            if source.is_empty() { set_name } else { source.as_str() },
            train.len() + held.len(),
            loaded.bytes(),
            loaded.norm()
        );
        return ExitCode::SUCCESS;
    }

    println!(
        "SPACE|set {set_name}|actions per state {space}|vars {VARS}|directions {DIRS}|counts {REPEATS}|scores {OUT}|sha {sha}|set"
    );
    println!("SET|set {set_name}|{} problems to work through|{} held out|hard {hard}|chain {chain}|depth {depth}|sha {sha}|set", train.len(), held.len());
    println!("BUDGET|set {set_name}|tries {tries}|rate {rate}|seed {seed}|beam {BEAM}|sha {sha}|set");
    println!(
        "SURFACE|set {set_name}|{surface}|{}|tested on {}|sha {sha}|set",
        match here {
            Surface::Same => "the numbers where they are",
            Surface::Swap => "slots 0 and 1 exchanged, the rule unchanged",
            Surface::Shift => "every number moved by the same amount, every difference unchanged",
        },
        surface_name(there)
    );
    // **What the model reads, and what it costs to read it.** The surface is kept beside the difference and not replaced
    // by it, so the feature count is the two together: a run that reads the target pays for four more numbers a unit.
    println!(
        "FEATURES|set {set_name}|features {IN}|the numbers {VARS}|the difference to the target {VARS}|the step 1|sha {sha}|set"
    );
    // **The ceiling on a model that reads the state and not the output**: the states the set walks through, and how many
    // of them need two different moves in two different problems. A state that needs two moves has one answer, so this is
    // the most a map from the surface to a move can ever get right, and it is printed before anything is trained.
    for (read, what) in [
        (false, "the numbers alone"),
        (true, "the numbers and the difference to the target"),
    ] {
        let (states, two_or_more, moves, answerable) = ambiguity(&train, depth, read);
        println!(
            "AMBIGUOUS|set {set_name}|read {what}|states {states}|states needing two or more different moves {two_or_more}|moves {moves}|on a state with one answer {answerable}|ceiling {:.4}|sha {sha}|measured",
            if moves == 0 { 0.0 } else { answerable as f64 / moves as f64 }
        );
    }
    println!("CAP|set {set_name}|ceiling {cap:.6}|off {}|share {share:.6}|share off {}|sha {sha}|set", cap <= 0.0, share <= 0.0);
    // **What is expected, written before the run.** The steps are expected to start high and fall as the weights move, and
    // the work is expected to fall with them; if the curve comes out flat, that is the result and it is printed as it is.
    // **What the search knows and the model does not**: the beam is ordered by the distance to the output, so the planner
    // has the answer's measure in hand and the model's job is to spend fewer actions of that planner.
    // **The name is checked and not asserted**: the search is MCTS, its prior comes from the weights, and what it spends is
    // the nodes it opened.
    println!("SEARCH|set {set_name}|mcts|nodes opened up to {nodes}|prior from the model|selection Q + c*P*sqrt(N)/(1+n)|sha {sha}|set");
    println!("EXPECT|set {set_name}|the last fifty problems cheaper than the first fifty|the curve of steps not flat|held out cheaper after the set than before it|sha {sha}|set");

    // **The weights are loaded if they are there and saved when the run ends.** One file, and it is the whole memory: a
    // run that does not write it has learned nothing that lasts.
    let path = std::path::PathBuf::from(std::env::var("WEIGHTS").unwrap_or_else(|_| String::from("memory.bin")));
    let mut net = match Net::load(&path) {
        Some(loaded) => {
            let on_disk = std::fs::metadata(&path).map(|meta| meta.len() as usize).unwrap_or_else(|_| loaded.bytes());
            println!(
                "WEIGHTS|set {set_name}|loaded|{on_disk} bytes|{} bits the file|{} bits the model|{path:?}|sha {sha}|measured",
                on_disk * 8,
                loaded.bits()
            );
            loaded
        }
        None => {
            println!("WEIGHTS|set {set_name}|fresh|nothing to load at {path:?}|sha {sha}|measured");
            Net::new(seed)
        }
    };
    // **The curriculum, one floor lesson per stage.** The model's only lesson in a run is the floor's, given once before
    // the loop, so a curriculum built on the loop has nothing to carry from one stage to the next: the second stage reads
    // a model taught once, before the first stage's problems. Here the lesson is given once per stage, on that stage's own
    // states, to the same model the answers are measured on - in memory, with no file between the stages.
    if source == "curriculum"
        && let Some((at, naturals)) = &boundary
    {
        let integers: Vec<Problem> = train[*at..].to_vec();
        let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
        // **Where the lesson comes from**: the search's own trace by default, and `LESSON=floor` puts the chain written
        // before the run back, so the two arms are one flag apart and the comparison is a run and not a memory.
        let from_floor = std::env::var("LESSON").map(|value| value == "floor").unwrap_or(false);
        // **The sample the old stages keep**: `REPLAY` samples held first-in first-out, and `MIX` the share of every
        // lesson that comes from them. A buffer of zero is the run this line measured before there was one.
        let cap: usize = std::env::var("REPLAY").ok().and_then(|value| value.parse().ok()).unwrap_or(4096);
        let share: f64 = std::env::var("MIX").ok().and_then(|value| value.parse().ok()).unwrap_or(0.5);
        let mut buffer: Vec<Trace> = Vec::new();
        let mut lesson = |net: &mut Net, problems: &[Problem], stage: &str| {
            if from_floor {
                let (states, moved) = floor_lesson(net, problems, depth, rate);
                println!(
                    "LESSON|set {set_name}|stage {stage}|from the floor|problems {}|moves {states}|rate {rate}|weights moved {moved:.6}|units {}|norm {:.6}|V {} bytes|sha {sha}|measured",
                    problems.len(),
                    net.units(),
                    net.norm(),
                    net.bytes()
                );
                return;
            }
            // **From the search and not from the floor**: the trace is the chain the search reached. The stage learns
            // that trace mixed with what the buffer kept of the stages before it, and then adds its own trace to the
            // buffer, so the next stage finds it there.
            // **One problem at a time**: the search is run, the trace it reached is mixed with the buffer, the model is
            // taught the mix, and the trace goes into the buffer for the stages after this one. The next problem's search
            // therefore reads the model this one left, which is what "online" means here and what the earlier version of
            // this line did before the buffer was added.
            let (mut own_total, mut taught, mut from_buffer, mut missed) = (0usize, 0usize, 0usize, 0usize);
            let mut moved = 0.0f64;
            for problem in problems {
                let (own, miss) = search_trace(net, std::slice::from_ref(problem), depth, nodes);
                missed += miss;
                own_total += own.len();
                let mixed = mix(&buffer, &own, share);
                from_buffer += mixed.len() - own.len();
                taught += mixed.len();
                for (state, output, step, action) in &mixed {
                    moved += net.learn(state, output, *step, action, rate);
                }
                // **The oldest goes first when the buffer is full.** The stages are ordered in time and what a later stage
                // has to keep is the earliest one, so the buffer is a window over the last `REPLAY` samples: evicting at
                // random would make the share a draw and the proportion a number two runs could not be compared on.
                buffer.extend(own.iter().copied());
                while buffer.len() > cap {
                    buffer.remove(0);
                }
            }
            println!(
                "LESSON|set {set_name}|stage {stage}|from the search|problems {}|missed {missed}|own {own_total} samples|taught {taught} samples ({from_buffer} from the buffer)|mix {share:.2}|buffer {}/{cap}|rate {rate}|weights moved {moved:.6}|units {}|norm {:.6}|V {} bytes|sha {sha}|measured",
                problems.len(),
                buffer.len(),
                net.units(),
                net.norm(),
                net.bytes()
            );
        };
        let measure = |net: &Net, problems: &[Problem], stage: &str, when: &str| -> (usize, usize) {
            let solved = problems.iter().filter(|one| alone(net, &one.input, &one.output, depth, None).0.is_some()).count();
            println!(
                "STAGE|stage {stage}|{when}|problems {}|model alone solved {solved}|units {}|norm {:.6}|V {} bytes|sha {sha}|measured",
                problems.len(),
                net.units(),
                net.norm(),
                net.bytes()
            );
            (solved, net.units())
        };
        lesson(&mut net, naturals, "N");
        let (before, units_before) = measure(&net, naturals, "N", "after the naturals");
        lesson(&mut net, &integers, "Z");
        let (after, units_after) = measure(&net, naturals, "N", "after the integers");
        println!(
            "RETENTION|set naturals|problems {}|after the naturals solved {before}|after the integers solved {after}|lost {}|held {}|units before {units_before}|units after {units_after}|sha {sha}|measured",
            naturals.len(),
            before as i64 - after as i64,
            after >= before
        );
        let _ = measure(&net, &integers, "Z", "after the integers");
        match net.save(&path) {
            Ok(bytes) => println!("WEIGHTS|set {set_name}|saved|{bytes} bytes|{} bits|{path:?}|sha {sha}|measured", net.bits()),
            Err(reason) => println!("WEIGHTS|set {set_name}|not saved|{reason}|sha {sha}|measured"),
        }
        return ExitCode::SUCCESS;
    }
    // **The states the ceiling is held against**: a fixed sample of the set's own starting states, so the bound is a
    // property of the model on the set and not of the one problem that happened to be in hand. A bound taken at one
    // state leaves the others where they were, which is the whole reason a per-state bound reads open and ends closed.
    // **The states the bound is held against**, and which of them is a question with a cost on both sides. `set` is the
    // problems it learns on; `reach` - the default - adds the states one move away from a sample of them, which is what
    // the search reads first; `all` adds the held-out starting states as well, and a bound that needs the states it is
    // judged on is a bound fitted to the judge. The held-out states are judged in every mode and are in the probe only in
    // `all`, and on the easy set the property does not hold on them without that: `set` leaves 20 of 22 over half at
    // `0.7741`, `reach` leaves 13 at `0.6250`, `all` leaves none at `0.5000`.
    let probe_mode = std::env::var("PROBE").unwrap_or_else(|_| String::from("search"));
    // **The states the search has read, most recent first kept**, and the ceiling is held against them when the mode is
    // `search`: the true distribution and not a stand-in for it, at a copy a state and no forward of its own.
    let seen_cap: usize = std::env::var("SEEN").ok().and_then(|value| value.parse().ok()).unwrap_or(1024);
    let mut seen: Vec<([i64; VARS], [i64; VARS])> = Vec::with_capacity(seen_cap + nodes * 24 + 1);
    let mut fresh_seen: Vec<([i64; VARS], [i64; VARS])> = Vec::new();
    let mut probes: Vec<([i64; VARS], [i64; VARS])> = train.iter().map(|problem| (problem.input, problem.output)).collect();
    if probe_mode == "reach" || probe_mode == "all" {
        let step = (train.len() / 30).max(1);
        for problem in train.iter().step_by(step) {
            for var in 0..VARS {
                for up in [true, false] {
                    for times in 1..=REPEATS as i64 {
                        let one = run(&[Action::new(var, up, times)], &problem.input);
                        probes.push((one, problem.output));
                    }
                }
            }
        }
    }
    if probe_mode == "all" {
        probes.extend(held.iter().map(|problem| (problem.input, problem.output)));
    }
    println!(
        "PROBE|set {set_name}|mode {probe_mode}|states {}|the set {}|the held out {}|window {seen_cap}|sha {sha}|set",
        if probe_mode == "search" { seen_cap } else { probes.len() },
        train.len(),
        held.len()
    );
    let mut fresh = Net::new(seed);
    // **The prior before the set learns anything**, on the same states the set will start from, so the line after the set
    // is the same measurement on the same states.
    print_prior(&net, &train, "start", set_name, cap, sha);
    // **The scorer as the ranker**: `ORDER=score` gives the search the model with no table in it, and the lesson teaches
    // that model. Nothing else changes: the same search, the same budget, the same lesson.
    // **Which file the lesson started from**, printed on every line the lesson measures: a number taken from a run
    // that opened a file the last run wrote is not the same number as one taken from a run that started empty, and the
    // difference is not visible anywhere else on the line.
    let mut scorer_state = "none";
    let mut scorer: Option<Scorer> = if std::env::var("ORDER").map(|value| value != "net").unwrap_or(true) {
        // **The model that learns the order is in the same file as the model that answers**, so a run that learned it
        // starts from it instead of from the seed. A file without a section is a fresh scorer and not an error: the
        // first run of a pair writes it, the second reads it.
        match Scorer::load_from(&path) {
            Some(loaded) => {
                scorer_state = "loaded";
                println!(
                    "SCORER|set {set_name}|loaded|{} weights|{} bits|norm {:.6}|{path:?}|sha {sha}|measured",
                    loaded.params(),
                    loaded.bits(),
                    loaded.norm()
                );
                Some(loaded)
            }
            None => {
                scorer_state = "fresh";
                let fresh = Scorer::new(seed);
                println!(
                    "SCORER|set {set_name}|fresh|{} weights|{} bits|norm {:.6}|{path:?}|sha {sha}|measured",
                    fresh.params(),
                    fresh.bits(),
                    fresh.norm()
                );
                Some(fresh)
            }
        }
    } else {
        None
    };
    // **What the file costs beside the model's own numbers**, charged the same way and not beside it: one file, one
    // price. A run with no scorer is charged for the model alone.
    // **What the file costs**: one file for the whole memory, so the section the scorer writes is part of the store and
    // not a second one. Read here, after the lesson, because the lesson is what changes the table's size.
    // **The store the model writes and reads**, off unless `STORE` asks for it: the same run, with and without, is the
    // only way to say whether a block is worth its five bits.
    let mut blocks: Option<Blocks> = if std::env::var("STORE").map(|value| value != "0").unwrap_or(false) {
        let slots: usize = std::env::var("SLOTS").ok().and_then(|value| value.parse().ok()).unwrap_or(256);
        Some(Blocks::new(slots))
    } else {
        None
    };
    // **The lesson comes from the floor, and it is given once, in one batch.** The cheapest move at every state of every
    // chain is the label; the model is taught all of them before the search starts, and the search then reads it and
    // teaches it nothing. A label taken from the search's own chain is not the cheapest move at that state - it cost
    // fifty-five to sixty-five points of top one against the floor's label on the same four hundred and fifty questions -
    // and a model taught that way is taught a confident wrong answer.
    if let Some(model) = scorer.as_mut() {
        let mut pairs: Vec<([i64; VARS], [i64; VARS], usize, Action)> = Vec::new();
        for problem in &train {
            let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                continue;
            };
            let mut state = problem.input;
            for (step, action) in chain.iter().enumerate() {
                pairs.push((state, problem.output, step, *action));
                state = run(&[*action], &state);
            }
        }
        let steps: usize = std::env::var("STEPS").ok().and_then(|value| value.parse().ok()).unwrap_or(4000);
        let lr: f64 = std::env::var("LR").ok().and_then(|value| value.parse().ok()).unwrap_or(0.05);
        // **What the lesson does to the order, before and after**, because a size that moved is not an order that
        // improved: the top one is one number a state, and the whole order is every pair of moves the model put the
        // wrong way round.
        let (before_top, before_rank, before_tau) = order_report(model, &pairs);
        let lesson_right = model.learn_batch(&pairs, steps, lr);
        let (after_top, after_rank, after_tau) = order_report(model, &pairs);
        let lesson_total = pairs.len();
        println!(
            "LESSON|set {set_name}|scorer {scorer_state}|states {lesson_total}|steps {steps}|lr {lr}|from the floor|top one {lesson_right} ({:.4})|params {}|bytes {}|sha {sha}|measured",
            lesson_right as f64 / lesson_total.max(1) as f64,
            model.params(),
            model.bytes()
        );
        for (when, top, rank, tau) in [
            ("before the lesson", before_top, before_rank, before_tau),
            ("after the lesson", after_top, after_rank, after_tau),
        ] {
            println!(
                "LESSON-ORDER|set {set_name}|scorer {scorer_state}|{when}|states {lesson_total}|hit@1 {top} ({:.4})|mean rank of the floor's move {rank:.4}|whole order distance {tau:.4}|sha {sha}|measured",
                top as f64 / lesson_total.max(1) as f64
            );
        }
    }

    let tail = scorer.as_ref().map(|model| (model.shape(), model.weights()));
    let store_bytes = |net: &Net| net.stored_bytes(tail.as_ref().map(|(shape, weights)| (shape, weights.as_slice())));
    // **What the store learns from**: the states on the chain the floor found, and the move that was right there. A block
    // is written only where the answer was checked, so nothing the search guessed its way to ends up stored as a fact.
    if let (Some(store), Some(model)) = (blocks.as_mut(), scorer.as_ref()) {
        for problem in &train {
            let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                continue;
            };
            let mut state = problem.input;
            for (step, action) in chain.iter().enumerate() {
                let key = model.hidden(&state, &problem.output, step);
                let at = store.address(&key);
                store.values[at] = Some(labeed::scorer::move_index(action));
                state = run(&[*action], &state);
            }
        }
        println!(
            "STORE|set {set_name}|addresses {}|filled {}|bytes {}|written from the floor chains|sha {sha}|measured",
            store.values.len(),
            store.values.iter().filter(|value| value.is_some()).count(),
            store.bytes()
        );
    }
    // **The rule changes between epochs, and the same states come back.** Epoch one asks for the cheapest move, epoch two
    // asks for the move that undoes it - the same state, the opposite answer - and epoch three asks for the cheapest again.
    // Each epoch streams its states twice, so a state that came back has an answer the memory can have written and the
    // model, taught on epoch one only, cannot know. This is the set the store is worth measuring on: the model is far from
    // the ceiling, the states repeat exactly, and the answer changes with time.
    if std::env::var("CHANGING").map(|value| value != "0").unwrap_or(false)
        && let Some(model) = scorer.as_ref() {
            let mut epoch_states: Vec<Vec<EpochState>> = Vec::new();
            for epoch in 0..3 {
                let mut states = Vec::new();
                for problem in &train {
                    let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                        continue;
                    };
                    let mut state = problem.input;
                    for (step, action) in chain.iter().enumerate() {
                        // The answer this epoch wants: the cheapest move, or the move that undoes it.
                        let wanted = if epoch == 1 {
                            Action::new(action.var, !action.up, action.times)
                        } else {
                            *action
                        };
                        states.push((state, problem.output, step, *action, wanted));
                        state = run(&[*action], &state);
                    }
                }
                epoch_states.push(states);
            }
            // **The key is the address and is not stored.** Each of the hidden layer's four numbers is cut to four bits and
            // the four of them are folded into one address; the block holds five bits of value and nothing else. Two states
            // that land on the same address read the same value, and that is declared, not hidden: the model already puts
            // four hundred and fifty states on sixty-nine keys, so a collision is the price of a cheaper store and not a
            // bug in it.
            if std::env::var("ADDRESS").map(|value| value != "0").unwrap_or(false)
        && let Some(model) = scorer.as_ref() {
                    let addresses: usize = std::env::var("SLOTS").ok().and_then(|value| value.parse().ok()).unwrap_or(128);
                    let mut values: Vec<Option<usize>> = vec![None; addresses];
                    // **The clock**: the epoch a block was written in. A block from an older epoch is a block written
                    // under a rule that may not hold any more, so the model speaks instead.
                    let mut written_in: Vec<Option<usize>> = vec![None; addresses];
                    let mut used = vec![0usize; addresses];
                    let address_of = |key: &[f64]| -> usize {
                        let mut hash = 0u64;
                        for value in key.iter() {
                            let step = ((value.clamp(-1.0, 1.0) + 1.0) * 8.0) as u64 & 0xF;
                            hash = labeed::net::splitmix64(hash ^ 0x9e37_79b9_7f4a_7c15, step);
                        }
                        (hash % addresses as u64) as usize
                    };
                    // **Told once, then asked**: one pass writes every state's answer and says nothing else, and the next
                    // pass asks the same states without telling them. A model that learns from one example answers; a
                    // model that does not leaves the answer in the store. Both are counted, and so is the two together.
                    let oneshot = std::env::var("ONESHOT").map(|value| value != "0").unwrap_or(false);
                    let mut first = (0usize, 0usize, 0usize, 0usize);
                    let mut second = (0usize, 0usize, 0usize, 0usize);
                    let mut together = 0usize;
                    let mut filled = 0usize;
                    let mut spoken_model = 0usize;
                    let mut spoken_store = 0usize;
                    let mut stale_left = 0usize;
                    let conf: f64 = std::env::var("CONF").ok().and_then(|value| value.parse().ok()).unwrap_or(0.5);
                    for (epoch, states) in epoch_states.iter().enumerate() {
                        let write_round = if oneshot { 0 } else { 1 };
                        for round in 0..(if oneshot { 2 } else { 3 }) {
                            for (state, output, step, _action, wanted) in states.iter() {
                                let key = model.hidden(state, output, *step);
                                let at = address_of(&key);
                                let wanted_id = labeed::scorer::move_index(wanted);
                                if round == write_round {
                                    if values[at].is_none() {
                                        filled += 1;
                                    }
                                    values[at] = Some(wanted_id);
                                    written_in[at] = Some(epoch);
                                    used[at] += 1;
                                    continue;
                                }
                                let slot = if round == 0 { &mut first } else { &mut second };
                                slot.0 += 1;
                                // **Who speaks**: the model when it is sure enough of its first move, the store when it is
                                // not. The confidence is the model's own - the largest share of the twenty-four it puts on
                                // its top move - and the threshold is the one number that decides the handover.
                                let ranked = model.ranked(state, output, *step);
                                let model_right = ranked.first() == Some(wanted);
                                if model_right {
                                    slot.1 += 1;
                                }
                                let mut store_right = false;
                                if let Some(held) = values[at] {
                                    slot.2 += 1;
                                    if held == wanted_id {
                                        slot.3 += 1;
                                        store_right = true;
                                    }
                                }
                                // **The handover by the clock**: the store speaks only when its block was written in the
                                // epoch the question is being asked in; anything older is left to the model.
                                let fresh = written_in[at] == Some(epoch);
                                let speak = if fresh { store_right } else { model_right };
                                if fresh {
                                    spoken_store += 1;
                                } else {
                                    spoken_model += 1;
                                    if values[at].is_some() {
                                        stale_left += 1;
                                    }
                                }
                                if speak {
                                    together += 1;
                                }
                            }
                        }
                        let collisions: usize = used.iter().filter(|count| **count > 1).count();
                        let busiest = used.iter().cloned().max().unwrap_or(0);
                        println!(
                            "ADDRESS|set {set_name}|epoch {}|oneshot {oneshot}|slots {addresses}|filled {filled}|addresses holding more than one state {collisions}|busiest address {busiest}|first visit: model {} of {} memory {} of {} ({:.4})|query pass: model {} of {}|memory {} of {}|handover {together} ({} spoken by the model, {} by the store)|stale blocks left behind {stale_left}|conf {conf}|bits {}|sha {sha}|measured",
                            epoch + 1,
                            first.1,
                            first.0,
                            first.3,
                            first.2,
                            first.3 as f64 / first.2.max(1) as f64,
                            second.1,
                            second.0,
                            second.3,
                            second.2,
                            spoken_model,
                            spoken_store,
                            addresses * 5
                        );
                        first = (0, 0, 0, 0);
                        second = (0, 0, 0, 0);
                        together = 0;
                        spoken_model = 0;
                        spoken_store = 0;
                        stale_left = 0;
                    }

            }
            // **A part of the set is corrected and the rest is asked.** Every state carries its answer for one epoch and
            // then stops being told, so a block that is still in the store is carrying the cost of the epochs it stayed
            // through. The question is whether the states nobody told are answered better by the store than by the model.
            if std::env::var("PARTIAL").map(|value| value != "0").unwrap_or(false)
                && let Some(model) = scorer.as_ref() {
                    let addresses: usize = std::env::var("SLOTS").ok().and_then(|value| value.parse().ok()).unwrap_or(128);
                    let tell: usize = std::env::var("TELL").ok().and_then(|value| value.parse().ok()).unwrap_or(30);
                    let mut values: Vec<Option<usize>> = vec![None; addresses];
                    let mut written_in: Vec<Option<usize>> = vec![None; addresses];
                    let address_of = |key: &[f64]| -> usize {
                        let mut hash = 0u64;
                        for value in key.iter() {
                            let step = ((value.clamp(-1.0, 1.0) + 1.0) * 8.0) as u64 & 0xF;
                            hash = labeed::net::splitmix64(hash ^ 0x9e37_79b9_7f4a_7c15, step);
                        }
                        (hash % addresses as u64) as usize
                    };
                    let mut carried = 0usize;
                    for (epoch, states) in epoch_states.iter().enumerate() {
                        let (mut told_right, mut told_n, mut asked_right, mut asked_n, mut asked_model) =
                            (0usize, 0usize, 0usize, 0usize, 0usize);
                        for (index, (state, output, step, _action, wanted)) in states.iter().enumerate() {
                            let key = model.hidden(state, output, *step);
                            let at = address_of(&key);
                            let wanted_id = labeed::scorer::move_index(wanted);
                            let is_told = index % 100 < tell;
                            let model_right = model.ranked(state, output, *step).first() == Some(wanted);
                            if is_told {
                                values[at] = Some(wanted_id);
                                written_in[at] = Some(epoch);
                                told_n += 1;
                                if model_right {
                                    told_right += 1;
                                }
                            } else {
                                asked_n += 1;
                                if model_right {
                                    asked_model += 1;
                                }
                                if values[at] == Some(wanted_id) {
                                    asked_right += 1;
                                }
                            }
                        }
                        carried += values.iter().filter(|value| value.is_some()).count();
                        let held = values.iter().filter(|value| value.is_some()).count();
                        println!(
                            "PARTIAL|set {set_name}|epoch {}|told {tell}%|told states {told_n} model right {told_right}|asked states {asked_n} model right {asked_model} ({:.4}) store right {asked_right} ({:.4})|held {held}|carried {carried} block-epochs = {} bits|sha {sha}|measured",
                            epoch + 1,
                            asked_model as f64 / asked_n.max(1) as f64,
                            asked_right as f64 / asked_n.max(1) as f64,
                            carried * 5
                        );
                    }

            }
            let near: f64 = std::env::var("NEAR").ok().and_then(|value| value.parse().ok()).unwrap_or(0.05);
            let age: usize = std::env::var("AGE").ok().and_then(|value| value.parse().ok()).unwrap_or(0);
            // **The store outlives the epoch**: a block written under the old rule is still there when the rule changes,
            // and that is the only way forgetting has anything to forget.
            let mut keys: Vec<Vec<f64>> = Vec::new();
            let mut values: Vec<usize> = Vec::new();
            let mut born: Vec<usize> = Vec::new();
            let mut tick = 0usize;
            for (epoch, states) in epoch_states.iter().enumerate() {
                // **Two visits, counted apart**: the first visit is a prediction (the store has only what the last
                // epoch left), the second is a read of what this epoch just wrote. A count that adds them answers the
                // wrong question: a store that only remembers the correction is a store that predicts nothing.
                let mut first = (0usize, 0usize, 0usize, 0usize); // states, model right, memory asked, memory right
                let mut second = (0usize, 0usize, 0usize, 0usize);
                let (mut written, mut refreshed) = (0usize, 0usize);
                for round in 0..3 {
                    for (state, output, step, _action, wanted) in states.iter() {
                        let key = model.hidden(state, output, *step);
                        let mut best: Option<usize> = None;
                        let mut best_d = f64::INFINITY;
                        for (at, other) in keys.iter().enumerate() {
                            let distance: f64 =
                                other.iter().zip(key.iter()).map(|(one, two)| (one - two) * (one - two)).sum();
                            if distance < best_d {
                                best_d = distance;
                                best = Some(at);
                            }
                        }
                        let known = best.filter(|_| best_d.sqrt() < near);
                        // **Nothing is written while the first visit is being measured**: a read that follows a write in
                        // the same pass is reading the answer, not predicting it.
                        if round == 1 {
                            match known {
                                Some(at) => {
                                    if values[at] != labeed::scorer::move_index(wanted) {
                                        refreshed += 1;
                                    }
                                    values[at] = labeed::scorer::move_index(wanted);
                                    born[at] = tick;
                                }
                                None => {
                                    written += 1;
                                    keys.push(key);
                                    values.push(labeed::scorer::move_index(wanted));
                                    born.push(tick);
                                }
                            }
                            tick += 1;
                            continue;
                        }
                        let slot = if round == 0 { &mut first } else { &mut second };
                        slot.0 += 1;
                        if model.ranked(state, output, *step).first() == Some(wanted) {
                            slot.1 += 1;
                        }
                        if let Some(at) = known {
                            slot.2 += 1;
                            if values[at] == labeed::scorer::move_index(wanted) {
                                slot.3 += 1;
                            }
                        }
                        match known {
                            Some(at) => {
                                if values[at] != labeed::scorer::move_index(wanted) {
                                    refreshed += 1;
                                }
                                values[at] = labeed::scorer::move_index(wanted);
                                born[at] = tick;
                            }
                            None => {
                                written += 1;
                                keys.push(key);
                                values.push(labeed::scorer::move_index(wanted));
                                born.push(tick);
                            }
                        }
                        tick += 1;
                    }
                    // **Forgetting by age**, after the epoch's first round: a block older than `age` reads as absent.
                    if age > 0 {
                        let mut at = 0;
                        while at < born.len() {
                            if tick - born[at] > age {
                                keys.remove(at);
                                values.remove(at);
                                born.remove(at);
                            } else {
                                at += 1;
                            }
                        }
                    }
                }
                println!(
                    "CHANGING|set {set_name}|epoch {}|first visit: states {} model right {} ({:.4}) memory right {} of {} ({:.4})|second visit: states {} model right {} ({:.4}) memory right {} of {} ({:.4})|blocks {} written {} refreshed {}|bits {}|age {age}|sha {sha}|measured",
                    epoch + 1,
                    first.0,
                    first.1,
                    first.1 as f64 / first.0.max(1) as f64,
                    first.3,
                    first.2,
                    first.3 as f64 / first.2.max(1) as f64,
                    second.0,
                    second.1,
                    second.1 as f64 / second.0.max(1) as f64,
                    second.3,
                    second.2,
                    second.3 as f64 / second.2.max(1) as f64,
                    keys.len(),
                    written,
                    refreshed,
                    // **What the store costs**: four numbers of eight bits for the key and five bits for the value, which is
                    // the whole of what a block holds.
                    keys.len() * (labeed::scorer::HIDDEN * 8 + 5)
                );
            }

    }
    // **The memory: fixed-size blocks, a key and a value.** The key is the vector the model computes from the state, the
    // value is the move that was right there, a read is the nearest block by distance, a write happens when a state comes
    // back and its move is known, and a full store forgets its oldest block. Nothing here is trained: it is a store the
    // model reads and writes, and the question is only whether a state it has seen before is answered better than the
    // model answers it alone.
    if std::env::var("MEMORY").map(|value| value != "0").unwrap_or(false)
        && let Some(model) = scorer.as_ref() {
            let capacity: usize = std::env::var("BLOCKS").ok().and_then(|value| value.parse().ok()).unwrap_or(64);
            let near: f64 = std::env::var("NEAR").ok().and_then(|value| value.parse().ok()).unwrap_or(0.05);
            let mut stream: Vec<([i64; VARS], [i64; VARS], usize, Action)> = Vec::new();
            for problem in &train {
                let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                    continue;
                };
                let mut state = problem.input;
                for (step, action) in chain.iter().enumerate() {
                    stream.push((state, problem.output, step, *action));
                    state = run(&[*action], &state);
                }
            }
            let mut keys: Vec<Vec<f64>> = Vec::new();
            let mut values: Vec<usize> = Vec::new();
            let mut born: Vec<usize> = Vec::new();
            let (mut repeats, mut hits, mut alone) = (0usize, 0usize, 0usize);
            for (tick, (state, output, step, action)) in stream.iter().enumerate() {
                let key = model.hidden(state, output, *step);
                let mut best: Option<usize> = None;
                let mut best_d = f64::INFINITY;
                for (at, other) in keys.iter().enumerate() {
                    let distance: f64 = other.iter().zip(key.iter()).map(|(one, two)| (one - two) * (one - two)).sum();
                    if distance < best_d {
                        best_d = distance;
                        best = Some(at);
                    }
                }
                let known = best.filter(|_| best_d.sqrt() < near);
                if let Some(at) = known {
                    repeats += 1;
                    if values[at] == labeed::scorer::move_index(action) {
                        hits += 1;
                    }
                }
                if model.ranked(state, output, *step).first() == Some(action) {
                    alone += 1;
                }
                match known {
                    Some(at) => {
                        values[at] = labeed::scorer::move_index(action);
                        born[at] = tick;
                    }
                    None => {
                        if keys.len() >= capacity {
                            let oldest = born.iter().enumerate().min_by_key(|(_, age)| **age).map(|(at, _)| at).unwrap_or(0);
                            keys[oldest] = key;
                            values[oldest] = labeed::scorer::move_index(action);
                            born[oldest] = tick;
                        } else {
                            keys.push(key);
                            values.push(labeed::scorer::move_index(action));
                            born.push(tick);
                        }
                    }
                }
            }
            // **What stays distinct**: the blocks the store holds at the end, out of the states it was shown. `log2(N/R)`
            // is the information the store lost on the way, and it is the number the forgetting law is written in.
            let mut distinct: Vec<&Vec<f64>> = Vec::new();
            for key in keys.iter() {
                if !distinct.iter().any(|other| {
                    other.iter().zip(key.iter()).map(|(one, two)| (one - two) * (one - two)).sum::<f64>().sqrt() < near
                }) {
                    distinct.push(key);
                }
            }
            let lost = if distinct.is_empty() { 0.0 } else { (stream.len() as f64 / distinct.len() as f64).log2() };
            println!(
                "MEMORY|set {set_name}|states {}|blocks {capacity}|near {near}|repeats {repeats}|found right {hits} ({:.4})|model alone {alone} ({:.4})|R {}|lost {lost:.4} bits|sha {sha}|measured",
                stream.len(),
                if repeats > 0 { hits as f64 / repeats as f64 } else { 0.0 },
                alone as f64 / stream.len().max(1) as f64,
                distinct.len()
            );

    }
    // **The weights a comparison stands on, and the settings it was run with.** A hash of every number the models hold
    // after they were drawn, and every variable the run was given. Two numbers from two different hashes are not two
    // numbers from the same model, and from here nothing is compared across a hash change.
    {
        let mut hash = seed;
        for value in net.each() {
            hash = splitmix64(hash, value.to_bits());
        }
        if let Some(model) = scorer.as_ref() {
            for value in model.each() {
                hash = splitmix64(hash, value.to_bits());
            }
        }
        let mut given: Vec<String> = std::env::vars()
            .filter(|(name, _)| !name.starts_with("WEIGHTS"))
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        given.sort();
        // **The ones that were not given, with what they fell back to.** A run that ignores a store it was given and a
        // run that never had one are two different runs, and this is the field that says which one printed the numbers.
        let unset: Vec<String> = READS
            .iter()
            .filter(|(name, _)| std::env::var(name).is_err())
            .map(|(name, default)| format!("{name}={default}"))
            .collect();
        println!(
            "CONFIG|set {set_name}|seed {seed}|weights {hash:016x}|sha {sha}|given {}|unset {}|measured",
            given.join(" "),
            unset.join(" ")
        );
    }
    let mut first_steps = 0usize;
    let mut last_steps = 0usize;
    // **The model is paid for once.** Every problem carries its own `J-PROBLEM`, with the whole model on it, and the set
    // carries one `J-CUMULATIVE` in which the weights are counted once - that is the number that says whether the model
    // is worth its size.
    let mut sum_price = 0.0f64;
    let mut sum_selection = 0.0f64;
    // **`taught`** is the problems where the run found a chain and a lesson was given. **`model_solved`** is the problems
    // the model reached on its own. They are different numbers and neither is "solved".
    let mut taught = 0usize;
    let mut model_solved = 0usize;
    let mut per_problem: Vec<f64> = Vec::new();
    let start_params = net.params();
    let start_bytes = net.bytes();
    let (mut max_params, mut min_params) = (start_params, start_params);
    // **What the model did to its own size, and what that cost where it happened.** A size that changes during the set is
    // paid for once by `8V once` and once per problem by `8V charged`, and the two numbers are different by exactly the
    // problems that were answered at another size.
    let (mut prune_events, mut params_dropped, mut charged) = (0usize, 0usize, 0.0f64);
    let mut gaps: Vec<i64> = Vec::new();
    let mut bounded = 0usize;
    let mut credited_all: Vec<usize> = Vec::new();
    // **What the model can choose between**, printed from the constants: every state offers the same set of actions, and
    // a count of the moves one chain credited is a different number and is printed apart from it.
    let mut prior_shares: Vec<f64> = Vec::new();
    let mut prior_above: Vec<f64> = Vec::new();
    // **Can the model's own choices walk the winning path**: for every move of a winning chain, is it in the model's top
    // one, top three, top eight at the state it was taken in. A path the prior cannot even put in its top eight is a path
    // the model alone can never walk, however good the search is.
    let (mut in_one, mut in_three, mut in_eight, mut path_moves) = (0usize, 0usize, 0usize, 0usize);
    // **Whether the lesson is applied at all**: the updates that fired, and the model's size either side of them.
    let (mut updates, mut norm_start, mut norm_end) = (0usize, 0.0f64, 0.0f64);
    // **What the lesson actually moved**, summed: `updates` counts the times `learn` was called and says nothing about
    // whether it moved a number. A stage where every call returns zero has taught nothing, and the norm can still drift
    // by a rounding error while the file that is carried comes out byte for byte the one that went in.
    let mut weight_moved = 0.0f64;
    // **Whether the ceiling ever bound, and how hard**: a run whose ceiling never binds is the unbounded run whatever the
    // flag said, and the count is the number that says so.
    let (mut bound_hits, mut smallest_scale, mut largest_scale) = (0usize, 1.0f64, 1.0f64);
    let (mut smallest_ceiling, mut largest_ceiling) = (f64::INFINITY, 0.0f64);
    let mut prices: Vec<f64> = Vec::new();
    let mut selections: Vec<f64> = Vec::new();
    let mut sizes: Vec<f64> = Vec::new();
    let (mut search_ops, mut search_nodes) = (0usize, 0usize);
    // **What the search spent and what it reached, kept apart.** The problems the search finished and the problems the
    // model answers on its own are two different counts, and the nodes are a third: a line that prints one under the
    // other's name is a line that lies.
    let mut plan_nodes: Vec<usize> = Vec::new();
    // **The two arms on the same problem**: the learned planner and the fresh comparison arm, one process, one budget.
    // The difference is what a paired comparison reads, and its standard error is what says how small an effect this
    // run can see at all.
    let mut arm_learned: Vec<f64> = Vec::new();
    let mut arm_fresh: Vec<f64> = Vec::new();
    let mut arm_uniform: Vec<f64> = Vec::new();
    let mut uniform_seen: Vec<([i64; VARS], [i64; VARS])> = Vec::new();
    // **The model's own count is two counts and not one.** `model_solved` is the problems the model alone reaches at the
    // state the problem is worked in, before its lesson; `model_after` is the same question asked again once the lesson
    // has been applied. Adding them gives a number that is not a number of problems - it was 305 on a set of 300 - so
    // they are kept apart and printed apart, and neither can pass the set's length.
    let mut model_after = 0usize;
    // **What every state's gap was before the set, and how many lessons landed on it**, so the states the lesson improved
    // can be told from the states it broke. The rule is not changed by this: the same set, the same lessons, the same
    // numbers, and one line that splits them.
    // **How much movement each row of the output layer receives over the whole run**, and how many lessons land on it.
    // A row that many states share is dragged by whichever of them is taught hardest, and the total is the number that
    // says whether the collapse is one row being pulled or every row being pulled a little.
    let mut row_total = [0.0f64; OUT];
    let mut row_lessons = [0usize; OUT];
    // **The cap on a row, and what it costs**: `CAP` is the most movement one row may take over the whole run, spent down
    // as the run goes. A lesson that would spend past it is scaled down as a whole, so the moves it makes stay in
    // proportion and only their size changes.
    let cap: f64 = std::env::var("CAP").ok().and_then(|value| value.parse().ok()).unwrap_or(f64::INFINITY);
    let mut spent = [0.0f64; OUT];
    let (mut binds, mut lessons, mut withheld, mut offered) = (0usize, 0usize, 0.0f64, 0.0f64);
    // **The shape of a lesson that helps and the shape of one that hurts**, kept apart: the gap it was given, the gap it
    // left, how much it moved, how much of that landed on one row, how many rows it moved at all, and which row took the
    // most. Two populations that look different here are two the rule is treating as one.
    let mut shape = [(0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, [0usize; OUT]); 2];
    // **The value head**: the same state with no move, taught the cost that was measured on the chain the search won with
    // - the price left plus the log2 of the work - and the model's own bits left out, because they are carried either way.
    // It is taught only when the search is ranked by a model, because then it is the search that reads it.
    // **`VALUE=0` runs the same search with the rollout's `Q` back**, so the value can be judged against its own absence.
    let use_value = std::env::var("VALUE").map(|value| value != "0").unwrap_or(true);
    let mut value = Value::new(seed);
    let mut value_residuals: Vec<f64> = Vec::new();
    // **The target's own scale**: the largest `|ΔJ|` the lessons have actually shown, so the head is taught a ratio and
    // the number it is divided by is measured and printed rather than chosen.
    let mut value_scale = 1.0f64;

    let gap_start = margins_map(&net, &train, depth);
    let contested_states = contested(&pushes_of(&net, &train, depth));
    let mut taught_states: Vec<(Vec<i64>, usize)> = Vec::new();
    // **How many times the set is gone through.** One pass is the old run; more passes give the lesson more chances at
    // the same states, which is the question the counts answer: whether the order is short of lessons or of something else.
    let passes: usize = std::env::var("PASSES").ok().and_then(|value| value.parse().ok()).unwrap_or(1);
    for _pass in 0..passes {
    for (index, problem) in train.iter().enumerate() {
        let mut lap = std::time::Instant::now();
        // **The planner first**: it searches for a chain that reaches, opening its nodes by the model's prior and reading
        // the features the model always reads, and that chain is what the model is taught. Then the model runs without the
        // planner, before and after the lesson.
        let mut clock = std::time::Instant::now();
        let (teacher, plan_work, plan_ops) = mcts((&net, scorer.as_ref(), if use_value { Some(&value) } else { None }), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut seen);
        // **The window the ceiling is held over**: the most recent states the search read, so the bound follows the run
        // rather than a set fixed before it started.
        if seen.len() > seen_cap {
            seen.drain(..seen.len() - seen_cap);
        }
        mark(0, &mut clock);
        search_ops += plan_ops;
        search_nodes += plan_work;
        let (before, before_work) = alone(&net, &problem.input, &problem.output, depth, blocks.as_ref().zip(scorer.as_ref()));
        mark(1, &mut clock);
        let bytes = net.bytes();
        let read = |found: &Option<Vec<Action>>, work: usize| -> (f64, f64, f64, f64) {
            match found {
                Some(chain) => {
                    let (steps, vars) = cost(chain);
                    judge(steps, vars, bytes * 8, work)
                }
                None => judge(depth + 1, VARS, bytes * 8, work),
            }
        };
        // **Every problem carries a price, solved or not.** A total that adds up only the problems an arm happened to solve
        // is a total over a different set in every arm, and two arms that solve different counts cannot be compared with
        // it. The unsolved are priced at the tree's own not-found cost: `depth + 1` steps and every variable.
        {
            let (price, _, selection, _) = match &teacher {
                Some(chain) => {
                    let (steps, vars) = cost(chain);
                    judge(steps, vars, store_bytes(&net) * 8, plan_work)
                }
                None => judge(depth + 1, VARS, store_bytes(&net) * 8, plan_work),
            };
            prices.push(price);
            selections.push(selection);
            sizes.push((store_bytes(&net) * 8) as f64);
            sum_price += price;
            sum_selection += selection;
        }
        match &teacher {
            Some(chain) => {
                let (plan_steps, plan_vars) = cost(chain);
                let (price, weights, selection, j) = judge(plan_steps, plan_vars, store_bytes(&net) * 8, plan_work);
                say!(
                    "PLANNER|set {set_name}|{}|{plan_steps} steps|{plan_vars} vars|{}|actions {plan_work}|price {price:.4}|8V {weights:.4}|log2M {selection:.4}|J {j:.4}|sha {sha}|measured",
                    problem.name,
                    describe(chain)
                );
                // **How far the search is from the cheapest chain there is**, so the gap is a number for the set and not
                // only for one problem.
                let mut floor_clock = std::time::Instant::now();
                let cheapest = floor(&problem.input, &problem.output, depth);
                mark(6, &mut floor_clock);
                if let Some(cheapest) = cheapest {
                    gaps.push((plan_steps as i64 - cheapest as i64).max(0));
                }
                // **The credit comes from the run's outcome.** The search is part of the run: if the run with the learned
                // weights was the cheaper one on `J` against the same run with the fresh weights, the moves on the winning
                // path are reinforced in the share the model's own prior gave them; if it lost, nothing is reinforced.
                // Nothing the search chose is copied - the outcome is the signal and the prior is the weight.
                // The model's own solve rate is a diagnostic now, not the gate on learning.
                let (mine, _mine_work) = alone(&net, &problem.input, &problem.output, depth, blocks.as_ref().zip(scorer.as_ref()));
                if mine.is_some() {
                    model_solved += 1;
                }
                let (_theirs, _theirs_work) = alone(&fresh, &problem.input, &problem.output, depth, None);
                let j_of = |found: &Option<Vec<Action>>, work: usize, bytes: usize| {
                    judge(
                        found.as_ref().map(|chain| cost(chain).0).unwrap_or(depth + 1),
                        found.as_ref().map(|chain| cost(chain).1).unwrap_or(VARS),
                        bytes * 8,
                        work,
                    )
                    .3
                };
                let run_j = j_of(&teacher, plan_work, net.bytes());
                // **The comparison arm, on its own line.** The planner opens a second MCTS on a fresh model for every
                // problem, and that run is what `learned` against `fresh` is measured by: it is the cost of the comparison
                // and not the cost of the model, so it is timed apart from the planner and printed apart from it.
                let mut fresh_clock = std::time::Instant::now();
                let fresh_run = mcts((&fresh, None, None), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut fresh_seen);
                mark(5, &mut fresh_clock);
                let (fresh_chain, fresh_nodes, _fresh_ops) = fresh_run;
                let fresh_run = (fresh_chain, fresh_nodes);
                let fresh_j = j_of(&fresh_run.0, fresh_run.1, fresh.bytes());
                arm_learned.push(plan_work as f64);
                // **The same net under the other prior**: the model's ranking against no ranking at all, on this
                // problem, in this process, at this budget. This is the comparison the measurement is about, and the
                // pairing is what takes the problem's own scatter out of it.
                UNIFORM_ARM.store(true, Ordering::Relaxed);
                let (_, uniform_work, _) = mcts((&net, scorer.as_ref(), if use_value { Some(&value) } else { None }), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut uniform_seen);
                UNIFORM_ARM.store(false, Ordering::Relaxed);
                arm_uniform.push(uniform_work as f64);
                arm_fresh.push(fresh_run.1 as f64);
                let won = run_j < fresh_j;
                let mut h_before = f64::NAN;
                let mut h_after = f64::NAN;
                let mut prior_mean = 0.0f64;
                let mut prior_max = 0.0f64;
                let mut above_mean = 0.0f64;
                let before_norm = net.norm();
                let mut credited: Vec<usize> = Vec::new();

                if let Some(chain) = teacher.as_ref().filter(|_| won) {
                        let mut walk = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            let ranked = net.ranked(&walk, &problem.output, step);
                            // **The moves that are as cheap as the one this chain walks, and not that one move alone.**
                            // A hundred and fifty of the four hundred and fifty states have two or three moves at the same
                            // price, and a count that credits only the one the chain happens to use marks the model wrong
                            // for finding another one that is just as cheap. The price is read the way the floor reads it,
                            // on the state the move lands in.
                            // **The price of a move is the price of the state it lands in**, read the way the floor reads
                            // it. The move the chain took is the cheapest one by definition, so its price is the bar: a
                            // move is as cheap as it when it lands the same distance from the output. Nothing here needs
                            // the chain to be the shortest, and nothing needs a depth the chain fits inside.
                            let price_of = |one: &Action| -> usize {
                                let after = run(&[*one], &walk);
                                if after == problem.output {
                                    0
                                } else {
                                    floor(&after, &problem.output, depth).map(|rest| rest + 1).unwrap_or(usize::MAX)
                                }
                            };
                            let bar = price_of(action);
                            if ranked.first().map(|one| price_of(one) == bar).unwrap_or(false) {
                                in_one += 1;
                            }
                            if ranked.iter().take(3).any(|one| price_of(one) == bar) {
                                in_three += 1;
                            }
                            if ranked.iter().take(8).any(|one| price_of(one) == bar) {
                                in_eight += 1;
                            }
                            path_moves += 1;
                            walk = run(&[*action], &walk);
                        }
                }

                let mut update_clock = std::time::Instant::now();
                let (raised, moved) = if won {
                    if let Some(chain) = &teacher {
                        let mut walk = problem.input;
                        let mut total = 0.0f64;
                        let mut weights = Vec::new();
                        let mut above_now: Vec<usize> = Vec::new();
                        for (step, action) in chain.iter().enumerate() {
                            // **One forward, read for every action.** The share this step's action held is the softmax of
                            // the twenty-four scores in the state the step was taken in, and the scores are one row of the
                            // network's answer: it was asked twenty-four times for one row, three loops over.
                            let out = net.forward(&walk, &problem.output, step);
                            let all = Net::ranked_of(&out);
                            let largest = all.iter().map(|(score, _)| *score).fold(f64::NEG_INFINITY, f64::max);
                            let share: f64 = all.iter().map(|(score, _)| (score - largest).exp()).sum::<f64>().max(1e-12);
                            let mine_share = (Net::score_of(&out, action) - largest).exp() / share;
                            weights.push(mine_share);
                            total += mine_share;
                            // **How many moves the prior still holds open here**: the ones it gives at least one percent
                            // of the mass. A prior flattened onto one action answers one.
                            above_now.push(
                                all.iter()
                                    // **The score the ranking already carries.** This asked the network again for each of the
                                    // twenty-four, in the state it had just read the row from: the number is the one in the
                                    // pair.
                                    .filter(|(score, _)| (score - largest).exp() / share >= 0.01)
                                    .count(),
                            );
                            walk = run(&[*action], &walk);
                        }
                        prior_mean = if weights.is_empty() { 0.0 } else { weights.iter().sum::<f64>() / weights.len() as f64 };
                        prior_max = weights.iter().cloned().fold(0.0f64, f64::max);
                        above_mean = if above_now.is_empty() {
                            0.0
                        } else {
                            above_now.iter().sum::<usize>() as f64 / above_now.len() as f64
                        };
                        prior_shares.extend(weights.iter().cloned());
                        prior_above.push(above_mean);
                        let mut walk = problem.input;
                        let mut applied = 0usize;
                        let mut sum = 0.0;
                        for (step, action) in chain.iter().enumerate() {
                            let share = if total > 0.0 { weights[step] / total } else { 1.0 / chain.len() as f64 };
                            // **What the lesson would move before the cap is asked**, so the cap scales the lesson and
                            // not one row of it: the smallest room any row has left decides how much of the lesson goes.
                            let mut asked = [0.0f64; OUT];
                            let mut scale = 1.0f64;
                            if cap.is_finite() {
                                let mut probe = net.clone();
                                probe.learn(&walk, &problem.output, step, action, rate * share);
                                for (at, row) in probe.w2.iter().enumerate() {
                                    for (value, was) in row.iter().zip(net.w2[at].iter()) {
                                        asked[at] += (value - was).abs();
                                    }
                                    if asked[at] > 0.0 {
                                        scale = scale.min((cap - spent[at]).max(0.0) / asked[at]);
                                    }
                                }
                                if scale < 1.0 {
                                    binds += 1;
                                }
                                offered += asked.iter().sum::<f64>();
                            }
                            // **The model's own `H` on this problem before and after its lesson**, in nats: the entropy
                            // of the twenty-four shares the prior puts on the moves at the state the problem starts in.
                            h_before = net.prior(&problem.input, &problem.output, 0).effective.ln();
                            let gap_before = gap_here(&net, &walk, &problem.output, step, action);
                            let before_row = net.w2.clone();
                            // **The lesson reaches the weights whether or not a scorer is ranked above them.** The
                            // model the file carries is the one this line teaches: while the lesson was skipped when a
                            // scorer was present, `weights moved` was zero on every problem of a run and the file held
                            // a model that nothing had taught.
                            sum += net.learn(&walk, &problem.output, step, action, rate * share * scale);
                            lessons += 1;
                            // **The value's lesson is the cost left in this state**: the price of the moves still to be
                            // made, the variables still wrong, and the log2 of the work the search spent - the model's own
                            // bits are left out. Negative because a smaller cost is a better state, and the residual it
                            // started from is kept so the run can print how wrong the head was and not only that it ran.
                            if scorer.is_some() {
                                let steps_left = (chain.len() - step) as f64;
                                let vars_left =
                                    walk.iter().zip(problem.output.iter()).filter(|(one, two)| one != two).count() as f64;
                                let work_left = (plan_work.max(1) as f64).log2();
                                let target = -(steps_left + vars_left + work_left);
                                value_scale = value_scale.max(target.abs());
                                value_residuals.push(value.learn(&walk, &problem.output, step, target / value_scale, rate).abs());
                            }
                            h_after = net.prior(&problem.input, &problem.output, 0).effective.ln();
                            let gap_after = gap_here(&net, &walk, &problem.output, step, action);
                            for (at, row) in net.w2.iter().enumerate() {
                                let mut moved = 0.0;
                                for (value, was) in row.iter().zip(before_row[at].iter()) {
                                    moved += (value - was).abs();
                                }
                                if moved > 0.0 {
                                    row_total[at] += moved;
                                    row_lessons[at] += 1;
                                }
                                spent[at] += moved;
                                withheld += asked[at] - moved;
                            }
                            // **Which shape this lesson had**, kept on the side it landed on.
                            {
                                let which = usize::from(gap_after < gap_before);
                                let mut whole = 0.0f64;
                                let mut largest = 0.0f64;
                                let mut biggest = 0usize;
                                let mut moved_rows = 0usize;
                                for (at, row) in net.w2.iter().enumerate() {
                                    let mut moved = 0.0;
                                    for (value, was) in row.iter().zip(before_row[at].iter()) {
                                        moved += (value - was).abs();
                                    }
                                    whole += moved;
                                    if moved > 1.0 / 8.0 {
                                        moved_rows += 1;
                                    }
                                    if moved > largest {
                                        largest = moved;
                                        biggest = at;
                                    }
                                }
                                let held = &mut shape[which];
                                held.0 += 1;
                                held.1 += gap_before;
                                held.2 += gap_after;
                                held.3 += whole;
                                held.4 += if whole > 0.0 { largest / whole } else { 0.0 };
                                held.5 += moved_rows as f64;
                                held.6[biggest] += 1;
                            }
                            let key = key_of(&walk, &problem.output, step);
                            match taught_states.iter_mut().find(|(other, _)| *other == key) {
                                Some((_, count)) => *count += 1,
                                None => taught_states.push((key, 1)),
                            }
                            credited.push(move_id(action));
                            applied += 1;
                            walk = run(&[*action], &walk);
                        }
                        (applied, sum)
                    } else {
                        (0usize, 0.0)
                    }
                } else {
                    (0usize, 0.0)
                };
                mark(2, &mut update_clock);
                // **How spread the credit is**: how many distinct moves were reinforced, and the largest share one of
                // them took. A near-uniform prior spreads the lesson thin and this is the number that shows it.
                credited_all.extend(credited.iter().cloned());
                let distinct = {
                    let mut seen: Vec<usize> = Vec::new();
                    for id in &credited {
                        if !seen.contains(id) {
                            seen.push(*id);
                        }
                    }
                    seen.len()
                };
                let largest_share = {
                    let mut counts: Vec<(usize, usize)> = Vec::new();
                    for id in &credited {
                        match counts.iter_mut().find(|(other, _)| other == id) {
                            Some((_, count)) => *count += 1,
                            None => counts.push((*id, 1)),
                        }
                    }
                    counts.iter().map(|(_, count)| *count as f64 / credited.len().max(1) as f64).fold(0.0, f64::max)
                };

                say!(
                    "OUTCOME|set {set_name}|{}|run J {run_j:.4}|fresh run J {fresh_j:.4}|won {won}|credited {raised} moves|distinct {distinct} of {raised}|largest share {largest_share:.4}|prior share mean {prior_mean:.4}|prior share max {prior_max:.4}|moves above 1% {above_mean:.1} of {space}|sha {sha}|measured",
                    problem.name
                );
                // **The bound on the part the lesson moves**: a model that grows without one flattens its own prior, and a
                // prior with one move in it has nothing left to choose between. The bound is on the numbers `learn`
                // moves and not on the whole vector, because scaling the first layer too takes the hidden layer down with
                // nothing to raise it back.
                let before_bound = net.norm();
                let probe: &[([i64; VARS], [i64; VARS])] = if probe_mode == "search" && !seen.is_empty() { &seen } else { &probes };
                let (scale, ceiling_at) = if share > 0.0 {
                    net.bound_share(probe, share)
                } else {
                    (net.bound(cap), net.learned_norm())
                };
                smallest_ceiling = smallest_ceiling.min(ceiling_at);
                largest_ceiling = largest_ceiling.max(ceiling_at);
                if scale < 1.0 {
                    bound_hits += 1;
                    bounded += 1;
                    smallest_scale = smallest_scale.min(scale);
                    largest_scale = largest_scale.max(scale);
                    println!(
                        "BOUND|set {set_name}|{}|ceiling {cap:.6}|share {share:.6}|norm before bound {before_bound:.6}|scale {scale:.6}|learned norm after bound {ceiling_at:.6}|sha {sha}|measured",
                        problem.name
                    );
                }
                let after_norm = net.norm();
                updates += raised;
                weight_moved += moved;
                if norm_start == 0.0 {
                    norm_start = before_norm;
                }
                norm_end = after_norm;
                say!(
                    "UPDATE|set {set_name}|{}|updates applied {raised}|norm before {before_norm:.6}|norm after {after_norm:.6}|delta {:.6}|weights moved {moved:.6}|sha {sha}|measured",
                    problem.name,
                    after_norm - before_norm
                );
                let (after, after_work) = alone(&net, &problem.input, &problem.output, depth, blocks.as_ref().zip(scorer.as_ref()));
                if after.is_some() {
                    model_after += 1;
                }
                let (at_limit, low, high) = net.spread();
                let (before_price, _, before_sel, before_j) = read(&before, before_work);
                let (after_price, _, after_sel, after_j) = read(&after, after_work);
                say!(
                    "MODEL|set {set_name}|{}|before {} steps|price before {before_price:.4}|log2M before {before_sel:.4}|J before {before_j:.4}|after {} steps|price after {after_price:.4}|log2M after {after_sel:.4}|J after {after_j:.4}|taught {raised} moves|weights moved {moved:.4}|at limit {at_limit}|lowest {low:.4}|highest {high:.4}|H before {h_before:.4}|H after {h_after:.4}|sha {sha}|measured",
                    problem.name,
                    before.as_ref().map(|chain| cost(chain).0).map(|steps| steps.to_string()).unwrap_or_else(|| String::from("NOTFOUND")),
                    after.as_ref().map(|chain| cost(chain).0).map(|steps| steps.to_string()).unwrap_or_else(|| String::from("NOTFOUND")),
                );
                per_problem.push(after_j);
                taught += 1;
                if index == 0 {
                    first_steps = after.as_ref().map(|chain| cost(chain).0).unwrap_or(depth + 1);
                }
                last_steps = after.as_ref().map(|chain| cost(chain).0).unwrap_or(depth + 1);
            }
            None => {
                say!("PLANNER|set {set_name}|{}|NOTFOUND|actions {plan_work}|sha {sha}|measured", problem.name);
                // **The model is asked the question the search could not answer**, so the after count is over the whole
                // set and not over the part of it the search happened to reach. Nothing was taught here, so this is the
                // same model the `before` count asked.
                if alone(&net, &problem.input, &problem.output, depth, blocks.as_ref().zip(scorer.as_ref())).0.is_some() {
                    model_after += 1;
                }
            }
        }
        plan_nodes.push(plan_work);
        // **The model is pruned after every problem**: a number that is nothing is not carried.
        {
            let before_params = net.params();
            let before_bytes = net.bytes();
            let mut prune_clock = std::time::Instant::now();
            let dropped = net.prune();
            mark(7, &mut prune_clock);
            // **The ceiling again after the prune**, because a prune zeroes numbers and a zeroed number moves the prior:
            // a bound taken before it is a bound on a model that is not the one being carried. This second call is the
            // one that makes the printed property true of the model the run ends with.
            if dropped > 0 && share > 0.0 {
                let probe: &[([i64; VARS], [i64; VARS])] = if probe_mode == "search" && !seen.is_empty() { &seen } else { &probes };
                let (after_prune, _) = net.bound_share(probe, share);
                if after_prune < 1.0 {
                    bound_hits += 1;
                    smallest_scale = smallest_scale.min(after_prune);
                }
            }
            max_params = max_params.max(net.params());
            min_params = min_params.min(net.params());
            if dropped > 0 {
                prune_events += 1;
                params_dropped += before_params.saturating_sub(net.params());
                println!(
                    "PRUNE|set {set_name}|{}|params {before_params} -> {}|V {before_bytes} bytes -> {} bytes|dropped {dropped}|8V {} -> {}|sha {sha}|measured",
                    problem.name,
                    net.params(),
                    net.bytes(),
                    before_bytes * 8,
                    store_bytes(&net) * 8
                );
            }
            // **The size this problem was answered at**, charged where it happened and not once at the end.
            charged += net.bytes() as f64 * 8.0;
        }
        mark(4, &mut lap);
    }
    }
    // **How small an effect this run can see.** The two arms ran on the same problem, at the same budget, in the same
    // process, so the number to compare is the per-problem difference and not two totals: the pairing takes out the part
    // of the scatter the problem and the seed carry, and what is left is the spread of the difference. `2.8` is a
    // two-sided `0.05` at `80%` power, so `readable` is the smallest difference this run could have shown.
    if arm_learned.len() > 1 {
        let n = arm_learned.len() as f64;
        let mean = |values: &[f64]| values.iter().sum::<f64>() / n;
        let spread = |values: &[f64]| {
            let m = mean(values);
            (values.iter().map(|value| (value - m) * (value - m)).sum::<f64>() / (n - 1.0)).sqrt()
        };
        let differences: Vec<f64> = arm_learned.iter().zip(arm_fresh.iter()).map(|(learned, fresh)| learned - fresh).collect();
        let against_uniform: Vec<f64> = arm_learned.iter().zip(arm_uniform.iter()).map(|(learned, uniform)| learned - uniform).collect();
        let learned_mean = mean(&arm_learned);
        let paired_se = spread(&differences) / n.sqrt();
        let alone_se = (spread(&arm_learned).powi(2) + spread(&arm_fresh).powi(2)).sqrt() / n.sqrt();
        let readable = if learned_mean > 0.0 { 2.8 * paired_se / learned_mean * 100.0 } else { f64::NAN };
        let taken_out = if paired_se > 0.0 { alone_se / paired_se } else { f64::NAN };
        let uniform_se = spread(&against_uniform) / n.sqrt();
        let uniform_readable = if learned_mean > 0.0 { 2.8 * uniform_se / learned_mean * 100.0 } else { f64::NAN };
        let uniform_taken = if uniform_se > 0.0 { alone_se / uniform_se } else { f64::NAN };
        println!(
            "PAIRED-UNIFORM|set {set_name}|problems {}|learned mean {learned_mean:.1}|uniform mean {:.1}|mean difference {:.1}|sd of the difference {:.1}|se paired {uniform_se:.2}|se unpaired {alone_se:.2}|pairing takes out {uniform_taken:.2}x|readable at 2.8 se {uniform_readable:.2}%|sha {sha}|measured",
            arm_learned.len(),
            mean(&arm_uniform),
            mean(&against_uniform),
            spread(&against_uniform),
        );
        println!(
            "PAIRED|set {set_name}|problems {}|learned mean {learned_mean:.1}|fresh mean {:.1}|mean difference {:.1}|sd of the difference {:.1}|se paired {paired_se:.2}|se unpaired {alone_se:.2}|pairing takes out {taken_out:.2}x|readable at 2.8 se {readable:.2}%|sha {sha}|measured",
            arm_learned.len(),
            mean(&arm_fresh),
            mean(&differences),
            spread(&differences),
        );
    }
    profile_line(search_ops, search_nodes, train.len());
    println!("CURVE-END|set {set_name}|first {first_steps} steps|last {last_steps} steps|lower {}|sha {sha}|measured", last_steps < first_steps);
    // **Does the model get smaller as the set goes on.** If it does not, there is no pruning and that is printed.
    // **What the policy can choose from and how sharp it is**: the moves in the space, how many ever took credit, and at
    // the end of the set the largest probability and how many moves are still worth considering.
    {
        let mut largest = 0.0f64;
        let mut alive = 0usize;
        let mut states = 0usize;
        for problem in train.iter().take(50) {
            let scores: Vec<f64> = net
                .ranked(&problem.input, &problem.output, 0)
                .iter()
                .map(|action| net.score(&problem.input, &problem.output, 0, action))
                .collect();
            let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weight: Vec<f64> = scores.iter().map(|score| (score - top).exp()).collect();
            let total: f64 = weight.iter().sum();
            if total > 0.0 {
                let best = weight.iter().cloned().fold(0.0, f64::max) / total;
                largest = largest.max(best);
                alive += weight.iter().filter(|one| **one / total > 0.01).count();
                states += 1;
            }
        }
        let mut distinct: Vec<usize> = Vec::new();
        for id in &credited_all {
            if !distinct.contains(id) {
                distinct.push(*id);
            }
        }
        println!(
            "POLICY|set {set_name}|moves in the space {}|moves ever credited {}|largest probability at the end {largest:.4}|moves above one percent per state {:.2}|states sampled {states}|ceiling {cap:.6}|times bounded {bounded}|sha {sha}|measured",
            VARS * 2 * REPEATS,
            distinct.len(),
            if states > 0 { alive as f64 / states as f64 } else { 0.0 }
        );
    }
    // **Whether the model could have walked the winning paths at all**: the share of the winning moves its own ranking
    // holds in its top one, top three and top eight.
    if path_moves > 0 {
        println!(
            "REACH|set {set_name}|winning moves {path_moves}|in top one {in_one} ({:.4})|in top three {in_three} ({:.4})|in top eight {in_eight} ({:.4})|sha {sha}|measured",
            in_one as f64 / path_moves as f64,
            in_three as f64 / path_moves as f64,
            in_eight as f64 / path_moves as f64
        );
    } else {
        println!("REACH|set {set_name}|no winning path to walk|sha {sha}|measured");
    }
    // **The credit across the set and not one problem at a time**: how many of the space's moves ever took credit, which
    // single move took the largest part of it, and how much of the choice the prior still spread over where it learned.
    {
        let credited_union = {
            let mut seen: Vec<usize> = Vec::new();
            for id in &credited_all {
                if !seen.contains(id) {
                    seen.push(*id);
                }
            }
            seen.len()
        };
        let largest_move_share = if credited_all.is_empty() {
            0.0
        } else {
            credited_all
                .iter()
                .map(|id| credited_all.iter().filter(|other| *other == id).count())
                .max()
                .unwrap_or(0) as f64
                / credited_all.len() as f64
        };
        let prior_share_mean = if prior_shares.is_empty() {
            0.0
        } else {
            prior_shares.iter().sum::<f64>() / prior_shares.len() as f64
        };
        let prior_share_min = prior_shares.iter().cloned().fold(f64::INFINITY, f64::min);
        let prior_share_max = prior_shares.iter().cloned().fold(0.0f64, f64::max);
        let above_mean = if prior_above.is_empty() {
            0.0
        } else {
            prior_above.iter().sum::<f64>() / prior_above.len() as f64
        };
        println!(
            "CREDIT-END|set {set_name}|credited {} moves|distinct credited {credited_union} of {space}|largest move share {largest_move_share:.4}|prior share mean {prior_share_mean:.4}|prior share min {prior_share_min:.4}|prior share max {prior_share_max:.4}|moves above 1% {above_mean:.1} of {space}|sha {sha}|measured",
            credited_all.len()
        );
    }
    // **Which states the lesson improved and which it broke, and what tells them apart.** A rule that is right on some
    // states and catastrophic on others is not a rule that is uniformly wrong, and a mean over the set cannot say which
    // it is. The split says whether the broken states were already ahead, whether their gap changed sign, and whether
    // they were taught more often than the ones that improved.
    {
        let gap_end = margins_map(&net, &train, depth);
        let (mut improved, mut collapsed, mut flat) = (0usize, 0usize, 0usize);
        let (mut ahead_i, mut ahead_c) = (0usize, 0usize);
        let (mut flipped_i, mut flipped_c) = (0usize, 0usize);
        let (mut taught_i, mut taught_c) = (0usize, 0usize);
        let (mut before_i, mut after_i, mut before_c, mut after_c) = (0.0, 0.0, 0.0, 0.0);
        for (key, start) in gap_start.iter() {
            let Some((_, end)) = gap_end.iter().find(|(other, _)| other == key) else {
                continue;
            };
            let times = taught_states.iter().find(|(other, _)| other == key).map(|(_, count)| *count).unwrap_or(0);
            let ahead_before = *start > 0.0;
            let ahead_after = *end > 0.0;
            if *end > *start {
                improved += 1;
                before_i += *start;
                after_i += *end;
                if ahead_before {
                    ahead_i += 1;
                }
                if ahead_before != ahead_after {
                    flipped_i += 1;
                }
                taught_i += times;
            } else if *end < *start {
                collapsed += 1;
                before_c += *start;
                after_c += *end;
                if ahead_before {
                    ahead_c += 1;
                }
                if ahead_before != ahead_after {
                    flipped_c += 1;
                }
                taught_c += times;
            } else {
                flat += 1;
            }
        }
        let mean = |total: usize, sum: f64| if total == 0 { 0.0 } else { sum / total as f64 };
        let per = |total: usize, sum: usize| if total == 0 { 0.0 } else { sum as f64 / total as f64 };
        let mut contested_rows = 0usize;
        let mut per_row = String::new();
        // **Whether the states that broke are the ones whose rows are argued with**: the mean number of contested rows per
        // state in each group, the states whose four rows nobody argues with, and how many of the eleven rows are contested
        // at all. A group that sits on contested rows while the other sits on quiet ones is a fact about the model's size
        // and not about the rule.
        {
            let mut up = [0usize; OUT];
            let mut down = [0usize; OUT];
            for (_, raised, lowered) in pushes_of(&net, &train, depth) {
                for row in raised {
                    up[row] += 1;
                }
                for row in lowered {
                    down[row] += 1;
                }
            }
            for row in 0..OUT {
                if up[row] > 0 && down[row] > 0 {
                    contested_rows += 1;
                }
                per_row.push_str(&format!("{row} {}/{} ", up[row], down[row]));
            }
        }
        // **How many of its four rows each state has argued with**, and what the set did to the states at each count. If
        // the collapse lives at one count and not another, that is the corner the rule has to answer.
        let mut at_count = [(0usize, 0usize, 0usize, 0usize); 5];
        for (key, count) in contested_states.iter() {
            let Some((_, start)) = gap_start.iter().find(|(other, _)| other == key) else {
                continue;
            };
            let Some((_, end)) = gap_end.iter().find(|(other, _)| other == key) else {
                continue;
            };
            let times = taught_states.iter().find(|(other, _)| other == key).map(|(_, times)| *times).unwrap_or(0);
            let bucket = &mut at_count[(*count).min(4)];
            bucket.0 += 1;
            bucket.1 += times;
            bucket.2 += usize::from(*end > *start);
            bucket.3 += usize::from(*end < *start);
        }
        let counts = at_count
            .iter()
            .enumerate()
            .map(|(at, (states, times, rose, fell))| {
                format!("{at} rows: {states} states taught {:.2} improved {rose} collapsed {fell}", mean(*states, *times as f64))
            })
            .collect::<Vec<String>>()
            .join("|");
        // **The push each row takes over the run**, and the share of the whole run's movement that lands on the heaviest
        // one. A row that carries most of it is a row being dragged by the states that share it; a run that spreads the
        // movement evenly has no such row and the cap has nothing to bind.
        let whole: f64 = row_total.iter().sum();
        let mut heaviest = 0usize;
        for row in 0..OUT {
            if row_total[row] > row_total[heaviest] {
                heaviest = row;
            }
        }
        let per_row = (0..OUT)
            .map(|row| {
                format!(
                    "{row} {:.2}/{:.2} {}",
                    row_total[row],
                    if whole > 0.0 { row_total[row] / whole } else { 0.0 },
                    row_lessons[row]
                )
            })
            .collect::<Vec<String>>()
            .join("|");
        let above_even = (0..OUT).filter(|row| row_total[*row] > whole / OUT as f64).count();
        println!(
            "GAP-PUSH|set {set_name}|rows {OUT}|moved/share/lessons {per_row}|heaviest row {heaviest} share {:.4}|rows above an even share {above_even}|sha {sha}|measured",
            if whole > 0.0 { row_total[heaviest] / whole } else { 0.0 }
        );
        {
            let line = |at: usize| {
                let (n, before, after, whole, share, rows, biggest) = shape[at];
                let most = (0..OUT).max_by_key(|row| biggest[*row]).unwrap_or(0);
                format!(
                    "{} {n} lessons gap {:.4} -> {:.4} moved {:.2} largest share {:.2} rows moved {:.2} biggest row {most} on {} of {n}",
                    if at == 0 { "helped" } else { "hurt" },
                    if n > 0 { before / n as f64 } else { 0.0 },
                    if n > 0 { after / n as f64 } else { 0.0 },
                    if n > 0 { whole / n as f64 } else { 0.0 },
                    if n > 0 { share / n as f64 } else { 0.0 },
                    if n > 0 { rows / n as f64 } else { 0.0 },
                    biggest[most]
                )
            };
            println!("GAP-SHAPE|set {set_name}|{}|{}|sha {sha}|measured", line(0), line(1));
            // **Which way the rows point, trained and untrained**, so training that pulls them together is a number and
            // not a guess. The untrained model is the same seed before a lesson.
            let units = net.units();
            let (lo, hi, mean_cos, close, big, small, rank, spread) = angles(&net);
            println!(
                "GAP-ANGLES|set {set_name}|trained|rows {OUT}|units {units}|cosine smallest {lo:.4} largest {hi:.4} mean {mean_cos:.4}|pairs above 0.99 {close} of {}|singular {big:.4} and {small:.4} ratio {:.4}|rank {rank}|widest angle {spread:.2} degrees|sha {sha}|measured",
                OUT * (OUT - 1) / 2,
                if big > 0.0 { small / big } else { 0.0 }
            );
            // **The same set on the model with no table in it.** The move's bits go in beside the state's and one number
            // comes out, so the four numbers that decide it are read here: the states' first eights, the split, whether
            // two moves and two states are told apart, and the bytes.
            if std::env::var("SCORE").map(|value| value != "0").unwrap_or(false) {
                let gate: Option<u32> = std::env::var("GATE").ok().and_then(|value| value.parse().ok());
                let mut model = match gate {
                    Some(threshold) => Scorer::gated(seed, threshold),
                    None => Scorer::new(seed),
                };
                let gaps = |model: &Scorer| -> Vec<(Vec<i64>, f64)> {
                    let mut out: Vec<(Vec<i64>, f64)> = Vec::new();
                    for problem in &train {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            let taken = model.score(&state, &problem.output, step, action);
                            let mut best = f64::NEG_INFINITY;
                            for one in model.ranked(&state, &problem.output, step) {
                                if one != *action {
                                    best = best.max(model.score(&state, &problem.output, step, &one));
                                }
                            }
                            out.push((key_of(&state, &problem.output, step), taken - best));
                            state = run(&[*action], &state);
                        }
                    }
                    out
                };
                let before = gaps(&model);
                let mut visits: Vec<(Vec<i64>, usize)> = Vec::new();
                for problem in &train {
                    let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                        continue;
                    };
                    let mut walk = problem.input;
                    for (step, action) in chain.iter().enumerate() {
                        model.learn(&walk, &problem.output, step, action, rate);
                        let key = key_of(&walk, &problem.output, step);
                        match visits.iter_mut().find(|(other, _)| *other == key) {
                            Some((_, count)) => *count += 1,
                            None => visits.push((key, 1)),
                        }
                        walk = run(&[*action], &walk);
                    }
                }
                let after = gaps(&model);
                let (mut improved, mut collapsed, mut taught_i, mut taught_c) = (0usize, 0usize, 0usize, 0usize);
                let (mut after_i, mut after_c) = (0.0, 0.0);
                for (key, start) in before.iter() {
                    let Some((_, end)) = after.iter().find(|(other, _)| other == key) else {
                        continue;
                    };
                    let times = visits.iter().find(|(other, _)| other == key).map(|(_, count)| *count).unwrap_or(0);
                    if *end > *start {
                        improved += 1;
                        after_i += *end;
                        taught_i += times;
                    } else if *end < *start {
                        collapsed += 1;
                        after_c += *end;
                        taught_c += times;
                    }
                }
                let eights = |model: &Scorer, set: &[Problem]| -> (usize, usize) {
                    let mut tops: Vec<Vec<usize>> = Vec::new();
                    for problem in set {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            tops.push(model.ranked(&state, &problem.output, step).iter().take(BEAM).map(move_id).collect());
                            state = run(&[*action], &state);
                        }
                    }
                    distinct_tops(&tops)
                };
                let bare = match gate {
                    Some(threshold) => Scorer::gated(seed, threshold),
                    None => Scorer::new(seed),
                };
                let (eights_train, states_train) = eights(&model, &train);
                let (eights_bare, _) = eights(&bare, &train);
                let (eights_held, states_held) = eights(&model, &held);
                let (eights_held_bare, _) = eights(&bare, &held);
                // **Two moves in one state, and one move in two states**: how many pairs keep a difference of more than a
                // grain once the set has been taught, which is what the table stopped doing.
                let (mut apart_moves, mut apart_states, mut pairs) = (0usize, 0usize, 0usize);
                let probe = Action::new(0, true, 3);
                for problem in &train {
                    let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                        continue;
                    };
                    let mut state = problem.input;
                    for (step, action) in chain.iter().enumerate() {
                        let one = model.score(&state, &problem.output, step, action);
                        let two = model.score(&state, &problem.output, step, &probe);
                        let other = model.score(&problem.input, &problem.output, 0, action);
                        pairs += 1;
                        if (one - two).abs() > 1.0 / 8.0 {
                            apart_moves += 1;
                        }
                        if (one - other).abs() > 1.0 / 8.0 {
                            apart_states += 1;
                        }
                        state = run(&[*action], &state);
                    }
                }
                // **How many cells the gate opens**, which is the saving the gate claims: a gate that opens every cell
                // costs its own bits and saves nothing.
                let (mut opened, mut walked) = (0usize, 0usize);
                let (mut shut, mut ever_closed) = (0usize, 0usize);
                for problem in &train {
                    let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                        continue;
                    };
                    let mut state = problem.input;
                    for action in chain.iter() {
                        let cells = model.open(&state);
                        let on = cells.iter().filter(|open| **open).count();
                        opened += on;
                        if on == 0 {
                            shut += 1;
                            ever_closed += 1;
                        }
                        walked += 1;
                        state = run(&[*action], &state);
                    }
                }
                println!(
                    "GAP-GATE|set {set_name}|threshold {gate:?}|cells open {:.2} of {}|states with every cell shut {shut}|ever closed {ever_closed}|sha {sha}|measured",
                    if walked > 0 { opened as f64 / walked as f64 } else { 0.0 },
                    model.open(&train[0].input).len()
                );
                if !value_residuals.is_empty() {
                    let mut sorted = value_residuals.clone();
                    sorted.sort_by(|one, two| one.partial_cmp(two).unwrap_or(std::cmp::Ordering::Equal));
                    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
                    println!(
                        "VALUE|set {set_name}|lessons {}|largest |dJ| {:.4}|residual smallest {:.4} median {:.4} largest {:.4} mean {:.4}|sha {sha}|measured",
                        sorted.len(),
                        value_scale,
                        sorted[0],
                        sorted[sorted.len() / 2],
                        sorted[sorted.len() - 1],
                        mean
                    );
                }
                {
                    let (mut first_train, mut walked_train, mut first_held, mut walked_held) = (0usize, 0usize, 0usize, 0usize);
                    for problem in &train {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            if model.ranked(&state, &problem.output, step).first() == Some(action) {
                                first_train += 1;
                            }
                            walked_train += 1;
                            state = run(&[*action], &state);
                        }
                    }
                    for problem in &held {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            if model.ranked(&state, &problem.output, step).first() == Some(action) {
                                first_held += 1;
                            }
                            walked_held += 1;
                            state = run(&[*action], &state);
                        }
                    }
                    println!(
                        "GAP-FIRST|set {set_name}|top one on a winning chain {first_train} of {walked_train}|held out {first_held} of {walked_held}|chance one in {}|sha {sha}|measured",
                        VARS * 2 * REPEATS
                    );
                }
                // **What the prior is worth on its own, with no search and no budget**: where the move that was taken stands
                // in the model's order, how many different orders it gives these states, which move it puts first most
                // often, and how far its first choice stands above its second - the ratio that decides how many visits the
                // first child takes before the second is tried.
                // **One softmax over the twenty-four moves**, the move as an output, taught as one batch.
                if std::env::var("BATCH24").map(|value| value != "0").unwrap_or(false) {
                    let mut pairs: Vec<([f64; 9], usize)> = Vec::new();
                    for problem in &train {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            let mut f = [0.0f64; 9];
                            for index in 0..VARS {
                                f[index] = state[index] as f64 / 8.0;
                                f[VARS + index] = (problem.output[index] - state[index]) as f64 / 8.0;
                            }
                            f[2 * VARS] = step as f64 / 8.0;
                            let out = action.var * 6 + if action.up { 0 } else { 3 } + (action.times.clamp(1, REPEATS as i64) - 1) as usize;
                            pairs.push((f, out));
                            state = run(&[*action], &state);
                        }
                    }
                    let hidden: usize = std::env::var("H").ok().and_then(|value| value.parse().ok()).unwrap_or(2);
                    let steps: usize = std::env::var("STEPS").ok().and_then(|value| value.parse().ok()).unwrap_or(4000);
                    let lr: f64 = std::env::var("LR").ok().and_then(|value| value.parse().ok()).unwrap_or(0.05);
                    // **The other label**: the chain the search walks, in place of the floor's chain, on the same problems.
                    // The two are taught the same shape and then asked the same four hundred and fifty questions, so the
                    // difference between them is the price of a lesson that comes from the search.
                    let label = std::env::var("LABEL").unwrap_or_else(|_| String::from("floor"));
                    let mut searched: Vec<([f64; 9], usize)> = Vec::new();
                    if label == "search" {
                        for problem in &train {
                            let mut seen: Vec<([i64; VARS], [i64; VARS])> = Vec::new();
                            let found = mcts((&net, None, None), &problem.input, &problem.output, nodes, depth, EXPLORE, &mut seen).0;
                            let Some(chain) = found else {
                                continue;
                            };
                            let mut state = problem.input;
                            for (step, action) in chain.iter().enumerate() {
                                let mut f = [0.0f64; 9];
                                for index in 0..VARS {
                                    f[index] = state[index] as f64 / 8.0;
                                    f[VARS + index] = (problem.output[index] - state[index]) as f64 / 8.0;
                                }
                                f[2 * VARS] = step as f64 / 8.0;
                                let out = action.var * 6 + if action.up { 0 } else { 3 } + (action.times.clamp(1, REPEATS as i64) - 1) as usize;
                                searched.push((f, out));
                                state = run(&[*action], &state);
                            }
                        }
                    }
                    let teaching = if label == "search" { &searched } else { &pairs };
                    let mut model = TwentyFour::new(seed, hidden);
                    let right = model.train(teaching, &pairs, steps, lr);
                    let (right, _) = (right, teaching.len());
                    println!(
                        "BATCH24|set {set_name}|states {}|steps {steps}|lr {lr}|hidden {hidden}|label {label}|taught {}|top one {right} ({:.4})|params {}|sha {sha}|measured",
                        pairs.len(),
                        teaching.len(),
                        right as f64 / pairs.len().max(1) as f64,
                        model.params()
                    );
                }
                // **The same shape, taught as one batch**: every state of the set in every step, a fixed rate, and no
                // search in the lesson. `STEPS` and `LR` are the MLP's own numbers when they are not given.
                {
                    let (mut at_one, mut at_two, mut at_three, mut at_four, mut at_eight, mut at_twelve) =
                        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
                    let mut states = 0usize;
                    let mut orders: Vec<Vec<usize>> = Vec::new();
                    let mut tops: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
                    let mut ratios: Vec<f64> = Vec::new();
                    for problem in &train {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            let ranked = model.ranked(&state, &problem.output, step);
                            let order: Vec<usize> = ranked.iter().map(move_id).collect();
                            let where_it_is = order.iter().position(|id| *id == move_id(action)).unwrap_or(order.len());
                            if where_it_is < 1 {
                                at_one += 1;
                            }
                            if where_it_is < 2 {
                                at_two += 1;
                            }
                            if where_it_is < 3 {
                                at_three += 1;
                            }
                            if where_it_is < 4 {
                                at_four += 1;
                            }
                            if where_it_is < 8 {
                                at_eight += 1;
                            }
                            if where_it_is < 12 {
                                at_twelve += 1;
                            }
                            states += 1;
                            *tops.entry(order[0]).or_insert(0) += 1;
                            let first = model.score(&state, &problem.output, step, &ranked[0]);
                            let second = model.score(&state, &problem.output, step, &ranked[1]);
                            ratios.push((first - second).exp());
                            if !orders.contains(&order) {
                                orders.push(order);
                            }
                            state = run(&[*action], &state);
                        }
                    }
                    ratios.sort_by(|one, two| one.partial_cmp(two).unwrap_or(std::cmp::Ordering::Equal));
                    // **The ceiling a fixed order can reach**: the eight moves that are right most often across these
                    // states, with no model at all. Any ranking that gives the same eight everywhere is capped here, so a
                    // model under this number is a model that has learned nothing about the state.
                    let mut right: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
                    let mut pairs: Vec<(usize, usize)> = Vec::new();
                    for problem in &train {
                        let Some(chain) = floor_chain(&problem.input, &problem.output, depth) else {
                            continue;
                        };
                        let mut state = problem.input;
                        for (step, action) in chain.iter().enumerate() {
                            let first = model.ranked(&state, &problem.output, step).first().map(move_id).unwrap_or(0);
                            *right.entry(move_id(action)).or_insert(0) += 1;
                            pairs.push((first, move_id(action)));
                            state = run(&[*action], &state);
                        }
                    }
                    let by_count = ranked_by_count(&right);
                    let best: Vec<usize> = by_count.iter().take(8).map(|(id, _)| *id).collect();
                    let covered = pairs.iter().filter(|(_, correct)| best.contains(correct)).count();
                    let first_right = pairs.iter().filter(|(first, correct)| first == correct).count();
                    let top_move_value = by_count.first().map(|(id, _)| *id).unwrap_or(0);
                    let firsts: usize = pairs.iter().filter(|(first, _)| *first == top_move_value).count();
                    let firsts_right = pairs.iter().filter(|(first, correct)| *first == top_move_value && first == correct).count();
                    println!(
                        "FIXED|set {set_name}|states {}|best eight fixed {covered} ({:.4})|most often right {top_move_value} {} times|model first right {first_right} ({:.4})|model first is {top_move_value} in {firsts} and right there {firsts_right}|sha {sha}|measured",
                        pairs.len(),
                        covered as f64 / pairs.len().max(1) as f64,
                        by_count.first().map(|(_, count)| *count).unwrap_or(0),
                        first_right as f64 / pairs.len().max(1) as f64
                    );
                    let (top_move, top_count) = ranked_by_count(&tops).first().copied().unwrap_or((0, 0));
                    let share = |count: usize| if states > 0 { count as f64 / states as f64 } else { 0.0 };
                    println!(
                        "PRIOR|set {set_name}|states {states}|p1 {:.4} p2 {:.4} p3 {:.4} p4 {:.4} p8 {:.4} p12 {:.4}|chance p1 {:.4} p8 {:.4}|orders {}|top move {top_move} {top_count} times|first over second median {:.4} smallest {:.4} largest {:.4}|sha {sha}|measured",
                        share(at_one),
                        share(at_two),
                        share(at_three),
                        share(at_four),
                        share(at_eight),
                        share(at_twelve),
                        1.0 / 24.0,
                        8.0 / 24.0,
                        orders.len(),
                        ratios[ratios.len() / 2],
                        ratios[0],
                        ratios[ratios.len() - 1]
                    );
                }
                println!(
                    "GAP-SCORE|set {set_name}|states {states_train}|improved {improved} after {:.4} taught {:.2}|collapsed {collapsed} after {:.4} taught {:.2}|first eights {eights_train} of {states_train} trained, {eights_bare} untrained|held out {eights_held} of {states_held} trained, {eights_held_bare} untrained|two moves apart {apart_moves} of {pairs}|one move in two states apart {apart_states} of {pairs}|params {}|bytes {}|sha {sha}|measured",
                    if improved > 0 { after_i / improved as f64 } else { 0.0 },
                    if improved > 0 { taught_i as f64 / improved as f64 } else { 0.0 },
                    if collapsed > 0 { after_c / collapsed as f64 } else { 0.0 },
                    if collapsed > 0 { taught_c as f64 / collapsed as f64 } else { 0.0 },
                    model.params(),
                    model.bytes()
                );
            }
            // **What the set asks for, and what the untrained model makes of it**: the states, the pairs, the pairs the
            // winning chain needs, the moves they are made of, and how many different first eights the states get.
            {
                let (states, asked, winning, moves, eights) = pairs(&net, &train, depth);
                let bare = Net::new(seed);
                let (_, _, _, _, eights_bare) = pairs(&bare, &train, depth);
                println!(
                    "GAP-PAIRS|set {set_name}|states {states}|pairs asked {asked}|winning pairs {winning}|distinct moves on the winning chains {moves}|distinct first eights {eights} of {states} trained|{eights_bare} untrained|rows in the table {OUT}|sha {sha}|measured"
                );
            }
            let bare = Net::new(seed);
            let (lo, hi, mean_cos, close, big, small, rank, spread) = angles(&bare);
            println!(
                "GAP-ANGLES|set {set_name}|untrained|rows {OUT}|units {units}|cosine smallest {lo:.4} largest {hi:.4} mean {mean_cos:.4}|pairs above 0.99 {close} of {}|singular {big:.4} and {small:.4} ratio {:.4}|rank {rank}|widest angle {spread:.2} degrees|sha {sha}|measured",
                OUT * (OUT - 1) / 2,
                if big > 0.0 { small / big } else { 0.0 }
            );
        }
        if cap.is_finite() {
            let at_cap = (0..OUT).filter(|row| spent[*row] >= cap - 1e-9).count();
            println!(
                "GAP-CAP|set {set_name}|cap {cap:.2} per row|binds {binds} of {lessons} lessons|rows at the cap {at_cap} of {OUT}|withheld {withheld:.2} of {offered:.2} asked ({:.4})|spent {:.2}|sha {sha}|measured",
                if offered > 0.0 { withheld / offered } else { 0.0 },
                spent.iter().sum::<f64>()
            );
        }
        println!("GAP-CONTEST|set {set_name}|{counts}|sha {sha}|measured");
        println!("GAP-ROW|set {set_name}|{OUT} rows|up/down {per_row}|contested {contested_rows}|sha {sha}|measured");
        println!(
            "GAP-SPLIT|set {set_name}|states {}|improved {improved} before {:.4} after {:.4} ahead before {ahead_i} sign flipped {flipped_i} taught {:.2}|collapsed {collapsed} before {:.4} after {:.4} ahead before {ahead_c} sign flipped {flipped_c} taught {:.2}|unchanged {flat}|sha {sha}|measured",
            gap_start.len(),
            mean(improved, before_i),
            mean(improved, after_i),
            per(improved, taught_i),
            mean(collapsed, before_c),
            mean(collapsed, after_c),
            per(collapsed, taught_c)
        );
    }
    // **The training loop's own numbers, on their own line**: a counter that crosses from the set into a line about the
    // held-out problems is a counter that gets read as the other set's.
    println!(
        "TRAIN-END|set {set_name}|problems {train_len}|processed {prices_len}|taught {taught}|model solved {model_solved}|sha {sha}|measured",
        train_len = train.len(),
        prices_len = prices.len()
    );
    // **Whether the lesson fires at all**: the updates that were applied and the model's size either side of them.
    println!(
        "UPDATE-END|set {set_name}|taught {taught}|model solved {model_solved}|updates applied {updates}|weights moved {weight_moved:.6}|norm start {norm_start:.6}|norm end {norm_end:.6}|changed {}|sha {sha}|measured",
        updates > 0 && weight_moved > 0.0
    );
    // **Whether the ceiling did anything**, printed even when it did nothing: a run under a ceiling that never bound is a
    // run that says so, and the two arms of a comparison are told apart by this line and not by their names.
    println!(
        "BOUND-END|set {set_name}|ceiling {cap:.6}|share {share:.6}|bound {bound_hits}|of {taught} problems taught|smallest scale {smallest_scale:.6}|largest scale {largest_scale:.6}|learned norm at bind {:.6} to {:.6}|sha {sha}|measured",
        smallest_ceiling.min(largest_ceiling),
        largest_ceiling
    );
    // **The prior the set left**, and - when asked - the same prior at other norms, which is the curve that says whether
    // the size of the weights is what closed the choice.
    print_prior(&net, &train, "end", set_name, cap, sha);
    // **The same property on the problems the set never saw**, which is the other place it is judged: a bound held only
    // on the set it was taken on is a bound that has been fitted, and the held-out line is what says whether it travels.
    print_prior(&net, &held, "end held", set_name, cap, sha);
    if sweep {
        let learned = net.learned_norm();
        if learned > 0.0 {
            for target in [0.5f64, 1.0, 1.35, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0] {
                let same = net.scaled(target / learned);
                print_prior(&same, &train, &format!("scaled to {target:.2}"), set_name, cap, sha);
            }
        }
    }
    println!(
        "SIZE-END|set {set_name}|max params {max_params}|min params {min_params}|final {}|V {start_bytes} bytes -> {} bytes|units {}|prune events {prune_events}|params dropped {params_dropped}|grow events 0|sha {sha}|measured",
        net.params(),
        net.bytes(),
        net.units()
    );
    println!(
        "PRUNE-END|set {set_name}|params {start_params} -> {}|V {start_bytes} bytes -> {} bytes|{}|smaller {}|sha {sha}|measured",
        net.params(),
        net.bytes(),
        // **Two numbers moving opposite ways say why**: fewer numbers and more bytes means the mask and the unit count
        // grew, and a line that prints both without the reason is a line that hides one of them.
        if net.params() < start_params && net.bytes() > start_bytes {
            "the mask and the unit count grew while the numbers fell"
        } else if net.params() > start_params && net.bytes() < start_bytes {
            "the mask and the unit count fell while the numbers grew"
        } else {
            "the numbers and the bytes moved together"
        },
        net.bytes() < start_bytes
    );
    // **The set's own J**, with the weights counted once for all of it, beside what it would be if every problem carried
    // the model.
    let (_, weights, _, _) = judge(0, 0, store_bytes(&net) * 8, 1);
    let total = cumulative(&prices, &selections, store_bytes(&net) * 8);
    let charged_mean = charged / train.len().max(1) as f64;
    let total_charged = cumulative(&prices, &selections, 0) + charged_mean;
    println!(
        "J-CUMULATIVE|set {set_name}|problems {}|taught {taught}|model solved {model_solved}|price sum {sum_price:.4}|8V once {weights:.4}|8V mean over the set {charged_mean:.4}|log2M sum {sum_selection:.4}|J-CUMULATIVE {total_charged:.4}|J-CUMULATIVE at the final size throughout {total:.4}|8V/price {ratio:.1}x|sha {sha}|measured",
        train.len(),
        ratio = weights / sum_price.max(1.0)
    );
    // **How much of the set the search finished, how much the model answers, and what the search spent.** `finished` is
    // the problems the search found a chain for; `model alone before` and `model alone after` are the problems the model
    // reaches with no planner at all, asked either side of the problem's lesson; the nodes are what the search opened to
    // get there. The per-problem count is already on every `PLANNER` line; this is the set's sum of it, because a total
    // that leaves the cost out reads as free. Every count here is at most the set's length - a field called solved that
    // can pass it is counting something else.
    {
        debug_assert!(
            model_solved <= train.len() && model_after <= train.len() && prices.len() <= train.len(),
            "a count of problems cannot be longer than the set"
        );
        let mut ordered = plan_nodes.clone();
        ordered.sort_unstable();
        let spent: usize = ordered.iter().sum();
        println!(
            "COVERAGE|set {set_name}|problems {}|finished {}|model alone before {model_solved}|model alone after {model_after}|nodes used {spent}|mean {:.1}|median {}|max {}|budget {nodes}|sha {sha}|measured",
            train.len(),
            prices.len(),
            spent as f64 / ordered.len().max(1) as f64,
            ordered.get(ordered.len() / 2).copied().unwrap_or(0),
            ordered.last().copied().unwrap_or(0)
        );
    }
    // **The window the curve is read in**: the first fifty problems against the last fifty, so a flat line is a line and
    // not a claim.
    // **The three curves, apart.** A fall in `J-PROBLEM` can be the model getting smaller and not the model getting
    // better, so the answer's price, the model's size and the search's bill are printed as three curves and the verdict is
    // read on the price: that is the one the model's answers move.
    let window = 50usize;
    let price_ends = ends(&prices, window);
    let size_ends = ends(&sizes, window);
    let work_ends = ends(&selections, window);
    if let (Some(price_ends), Some(size_ends), Some(work_ends)) = (price_ends, size_ends, work_ends) {
        println!(
            "CURVE-PRICE|set {set_name}|problems {}|processed {}|taught {taught}|model solved {model_solved}|first {window} mean price {:.4}|last {window} mean price {:.4}|lower {}|sha {sha}|measured",
            train.len(),
            prices.len(),
            price_ends.0,
            price_ends.1,
            price_ends.1 < price_ends.0
        );
        println!(
            "CURVE-SIZE|set {set_name}|problems {}|processed {}|taught {taught}|model solved {model_solved}|first {window} mean 8V {:.4}|last {window} mean 8V {:.4}|lower {}|sha {sha}|measured",
            train.len(),
            sizes.len(),
            size_ends.0,
            size_ends.1,
            size_ends.1 < size_ends.0
        );
        println!(
            "CURVE-WORK|set {set_name}|problems {}|processed {}|taught {taught}|model solved {model_solved}|first {window} mean log2M {:.4}|last {window} mean log2M {:.4}|lower {}|sha {sha}|measured",
            train.len(),
            selections.len(),
            work_ends.0,
            work_ends.1,
            work_ends.1 < work_ends.0
        );
        // **The verdict is on the price and on nothing else**: a model that got smaller while its answers cost the same
        // has not learned, and that sentence is printed instead of a curve that looks like it fell.
        let learning = price_ends.1 < price_ends.0;
        println!(
            "LEARN|set {set_name}|price lower {learning}|size lower {}|work lower {}|the drop is learning {learning}|sha {sha}|measured",
            size_ends.1 < size_ends.0,
            work_ends.1 < work_ends.0
        );
    }
    if per_problem.len() >= 100 {
        let first: f64 = per_problem[..50].iter().sum::<f64>() / 50.0;
        let last: f64 = per_problem[per_problem.len() - 50..].iter().sum::<f64>() / 50.0;
        println!(
            "WINDOW|set {set_name}|problems {}|processed {}|taught {taught}|model solved {model_solved}|first 50 mean J-PROBLEM {first:.4}|last 50 mean J-PROBLEM {last:.4}|lower {}|sha {sha}|measured",
            train.len(),
            per_problem.len(),
            last < first
        );
    }

    // **The held-out problems**, by the weights the set left and by a model that has learned nothing. A problem the arm
    // cannot solve is a loss and not an exclusion: the arm that fails is worse, and a count that drops it is a count that
    // flatters whichever arm failed.
    // **The two arms carry the same bytes.** The arm that has learned nothing is given the learned model's shape and its
    // mask, so what is compared is the weights and not the size.
    fresh = fresh.same_shape_as(&net);
    let mut learned_j: Vec<f64> = Vec::new();
    let mut plain_j: Vec<f64> = Vec::new();
    let (mut wins, mut ties, mut losses) = (0usize, 0usize, 0usize);
    // **Which term a win was won on**: a win on size alone, with the steps and the work tied, is not a win on the answer
    // and the count says so instead of pooling it with the rest.
    let (mut wins_price, mut wins_work, mut wins_size, mut wins_unreached) = (0usize, 0usize, 0usize, 0usize);
    let (mut learned_failed, mut plain_failed) = (0usize, 0usize);
    // **Whether the winning moves were in the search's first eight on this surface**, so the other surface has a number to
    // be compared against and not only a count of wins.
    let mut reach_in: Vec<(usize, usize)> = Vec::new();
    let mut tops_in: Vec<Vec<usize>> = Vec::new();
    for problem in &held {
        let (learned, learned_work, _, _) = solve(&mut net.clone(), &problem.input, &problem.output, tries, seed, 0.0, depth);
        let (plain, plain_work, _, _) = solve(&mut fresh, &problem.input, &problem.output, tries, seed, 0.0, depth);
        let one = match &learned {
            Some(chain) => {
                let (steps, vars) = cost(chain);
                judge(steps, vars, store_bytes(&net) * 8, learned_work).3
            }
            None => {
                learned_failed += 1;
                // **A failure is priced, not dropped.** `depth + 1` steps and every variable is the `NOTFOUND` cost the
                // set already uses, so the two arms' means are over the same problems and a model that fails pays for it.
                judge(depth + 1, VARS, store_bytes(&net) * 8, learned_work).3
            }
        };
        let two = match &plain {
            Some(chain) => {
                let (steps, vars) = cost(chain);
                judge(steps, vars, store_bytes(&fresh) * 8, plain_work).3
            }
            None => {
                plain_failed += 1;
                judge(depth + 1, VARS, store_bytes(&fresh) * 8, plain_work).3
            }
        };
        // **The comparison is the two arms on the same problem**: cheaper, the same, or dearer. A problem neither arm
        // solves is a tie; a problem one arm solves and the other does not is that arm's loss.
        // **What the win is a win on**: a model that answers in more steps but with less search has not won on the price,
        // and a line that says only `win` lets the reader take it for the thing they care about.
        let on = |mine: &Option<Vec<Action>>, my_work: usize, theirs: &Option<Vec<Action>>, their_work: usize| -> &'static str {
            let my_steps = mine.as_ref().map(|chain| cost(chain).0).unwrap_or(usize::MAX);
            let their_steps = theirs.as_ref().map(|chain| cost(chain).0).unwrap_or(usize::MAX);
            if my_steps != their_steps {
                "win on price"
            } else if my_work != their_work {
                "win on work"
            } else {
                "win on size"
            }
        };
        // **A priced failure is not a cheaper answer**: the price orders the two arms, and whether either arm reached at
        // all is a different question that the price alone would answer wrong when both of them failed.
        let verdict = match (learned.is_some(), plain.is_some()) {
            (true, false) => {
                wins += 1;
                wins_unreached += 1;
                "win on the answer, the other arm did not reach"
            }
            (false, true) => {
                losses += 1;
                "loss on the answer, this arm did not reach"
            }
            (false, false) => {
                ties += 1;
                "tie, neither arm reached"
            }
            (true, true) => {
                if one < two {
                    wins += 1;
                    let term = on(&learned, learned_work, &plain, plain_work);
                    match term {
                        "win on price" => wins_price += 1,
                        "win on work" => wins_work += 1,
                        _ => wins_size += 1,
                    }
                    term
                } else if one > two {
                    losses += 1;
                    "loss on the same terms"
                } else {
                    ties += 1;
                    "tie"
                }
            }
        };
        learned_j.push(one);
        plain_j.push(two);
        println!(
            "HELD|set {set_name}|{}|learned {}|plain {}|{verdict}|V learned {} bytes|V plain {} bytes|same V {}|actions learned {learned_work}|actions plain {plain_work}|sha {sha}|measured",
            problem.name,
            match &learned {
                Some(chain) => format!("{} steps, {} vars, J-PROBLEM {one:.4}", cost(chain).0, cost(chain).1),
                None => format!("NOTFOUND, J-PROBLEM {one:.4}"),
            },
            match &plain {
                Some(chain) => format!("{} steps, {} vars, J-PROBLEM {two:.4}", cost(chain).0, cost(chain).1),
                None => format!("NOTFOUND, J-PROBLEM {two:.4}"),
            },
            net.bytes(),
            fresh.bytes(),
            net.bytes() == fresh.bytes()
        );
        // **The reach of the moves that reach, on the surface this run is on**: the chain the floor walks, and how many of
        // its moves the model puts in the first eight at the state they are used in.
        if let Some(chain) = floor_chain(&problem.input, &problem.output, depth) {
            let (inside, moves) = reach_of(&net, &chain, &problem.input, &problem.output, &mut tops_in);
            reach_in.push((inside, moves));
            println!(
                "REACH|set {set_name}|surface {surface}|{}|moves {moves}|in top eight {inside}|sha {sha}|measured",
                problem.name
            );
        }
    }
    let sort = |values: &mut Vec<f64>| {
        values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        values.clone()
    };
    let learned_sorted = sort(&mut learned_j.clone());
    let plain_sorted = sort(&mut plain_j.clone());
    let median = |values: &Vec<f64>| {
        if values.is_empty() {
            f64::INFINITY
        } else if values.len() % 2 == 1 {
            values[values.len() / 2]
        } else {
            (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2.0
        }
    };
    let mean = |values: &Vec<f64>| values.iter().filter(|value| value.is_finite()).sum::<f64>() / values.iter().filter(|value| value.is_finite()).count().max(1) as f64;
    // **`lower` is only true when it is true on the count and on the middle**: more wins than losses, and a better median.
    // A mean is moved by one problem and a count of wins is not, so both are printed and the count decides.
    // A comparison whose two arms carry different bytes is rejected: the size is not the thing being measured.
    let same = net.bytes() == fresh.bytes();
    let count_ok = wins > losses;
    let median_ok = median(&learned_sorted) < median(&plain_sorted);
    let lower = same && count_ok && median_ok;
    // **Which of the two decided it**: a `lower true` beside a mean that went the other way is the line lying about what
    // it read, so the verdict names its reasons instead of standing alone.
    let why = if !same {
        "the two arms do not carry the same bytes"
    } else if count_ok && median_ok {
        "the count and the median both"
    } else if count_ok {
        "the count alone, the median did not"
    } else if median_ok {
        "the median alone, the count did not"
    } else {
        "neither the count nor the median"
    };
    println!(
        "HELD-END|set {set_name}|held out {} problems|processed {}|learned solved {}|learned failed {learned_failed}|plain solved {}|plain failed {plain_failed}|V learned {} bytes|V plain {} bytes|same V {same}|wins {wins}|wins on price {wins_price}|wins on work {wins_work}|wins on size {wins_size}|wins on the answer alone {wins_unreached}|ties {ties}|losses {losses}|mean learned {:.4} of {}|mean plain {:.4} of {}|median learned {:.4}|median plain {:.4}|lower {lower} because {why}|sha {sha}|measured",
        held.len(),
        learned_j.len(),
        held.len() - learned_failed,
        held.len() - plain_failed,
        net.bytes(),
        fresh.bytes(),
        mean(&learned_j),
        learned_j.len(),
        mean(&plain_j),
        plain_j.len(),
        median(&learned_sorted),
        median(&plain_sorted)
    );
    // **The other surface, the same weights.** The same held-out problems with their numbers in the other slots, and the
    // moves the rule needs there are the moves it needs here under the other names. A model that learned the rule answers
    // on both; a model that learned the surface answers only where the surface is the one it saw. The two arms carry the
    // same shape and the same bytes, so what is compared is the weights and not the size.
    let other = surface_name(there);
    let (mut cross_wins, mut cross_ties, mut cross_losses) = (0usize, 0usize, 0usize);
    let (mut cross_learned_failed, mut cross_plain_failed) = (0usize, 0usize);
    let mut cross_learned: Vec<f64> = Vec::new();
    let mut cross_plain: Vec<f64> = Vec::new();
    let mut reach_cross: Vec<(usize, usize)> = Vec::new();
    let mut tops_cross: Vec<Vec<usize>> = Vec::new();
    for problem in &held {
        // **The other surface, always by the same call**: each of these is its own inverse or a move, so one application
        // takes a problem from the surface it is on to the one it is tested on.
        let input = move_to(&problem.input, here, there);
        let output = move_to(&problem.output, here, there);
        let (learned, learned_work, _, _) = solve(&mut net.clone(), &input, &output, tries, seed, 0.0, depth);
        let (plain, plain_work, _, _) = solve(&mut fresh, &input, &output, tries, seed, 0.0, depth);
        let one = match &learned {
            Some(chain) => {
                let (steps, vars) = cost(chain);
                judge(steps, vars, store_bytes(&net) * 8, learned_work).3
            }
            None => {
                cross_learned_failed += 1;
                f64::INFINITY
            }
        };
        let two = match &plain {
            Some(chain) => {
                let (steps, vars) = cost(chain);
                judge(steps, vars, store_bytes(&fresh) * 8, plain_work).3
            }
            None => {
                cross_plain_failed += 1;
                f64::INFINITY
            }
        };
        let verdict = if one < two {
            cross_wins += 1;
            "win on the other surface"
        } else if one > two {
            cross_losses += 1;
            "loss on the other surface"
        } else {
            cross_ties += 1;
            "tie"
        };
        cross_learned.push(one);
        cross_plain.push(two);
        let (inside, moves) = match floor_chain(&input, &output, depth) {
            Some(chain) => reach_of(&net, &chain, &input, &output, &mut tops_cross),
            None => (0, 0),
        };
        if moves > 0 {
            reach_cross.push((inside, moves));
        }
        println!(
            "TRANSFER|set {set_name}|trained on {surface}|tested on {other}|{}|learned {}|plain {}|{verdict}|moves {moves}|in top eight {inside}|V learned {} bytes|V plain {} bytes|same V {}|sha {sha}|measured",
            problem.name,
            match &learned {
                Some(chain) => format!("{} steps, {} vars, J-PROBLEM {one:.4}", cost(chain).0, cost(chain).1),
                None => String::from("NOTFOUND"),
            },
            match &plain {
                Some(chain) => format!("{} steps, {} vars, J-PROBLEM {two:.4}", cost(chain).0, cost(chain).1),
                None => String::from("NOTFOUND"),
            },
            net.bytes(),
            fresh.bytes(),
            net.bytes() == fresh.bytes()
        );
    }
    let cross_learned_sorted = sort(&mut cross_learned.clone());
    let cross_plain_sorted = sort(&mut cross_plain.clone());
    println!(
        "TRANSFER-END|set {set_name}|trained on {surface}|tested on {other}|problems {}|learned solved {}|learned failed {cross_learned_failed}|plain solved {}|plain failed {cross_plain_failed}|V learned {} bytes|V plain {} bytes|same V {}|wins {cross_wins}|ties {cross_ties}|losses {cross_losses}|mean learned {:.4}|mean plain {:.4}|median learned {:.4}|median plain {:.4}|sha {sha}|measured",
        held.len(),
        held.len() - cross_learned_failed,
        held.len() - cross_plain_failed,
        net.bytes(),
        fresh.bytes(),
        net.bytes() == fresh.bytes(),
        mean(&cross_learned),
        mean(&cross_plain),
        median(&cross_learned_sorted),
        median(&cross_plain_sorted)
    );
    // **The reach on both surfaces**: the same weights, the same chains, the numbers in other slots. How many of the moves
    // that reach are still in the model's first eight when the surface changes, and how many problems keep every move.
    let reach_share = |values: &Vec<(usize, usize)>| -> f64 {
        let moves: usize = values.iter().map(|(_, moves)| moves).sum();
        let inside: usize = values.iter().map(|(inside, _)| inside).sum();
        if moves == 0 { 0.0 } else { inside as f64 / moves as f64 }
    };
    println!(
        "REACH-END|set {set_name}|on {surface}|problems {}|moves {}|in top eight {}|share {:.4}|all in {}|distinct top eights {} of {} states|sha {sha}|measured",
        reach_in.len(),
        reach_in.iter().map(|(_, moves)| moves).sum::<usize>(),
        reach_in.iter().map(|(inside, _)| inside).sum::<usize>(),
        reach_share(&reach_in),
        reach_in.iter().filter(|(inside, moves)| inside == moves).count(),
        distinct_tops(&tops_in).0,
        distinct_tops(&tops_in).1
    );
    println!(
        "REACH-END|set {set_name}|on {other}|problems {}|moves {}|in top eight {}|share {:.4}|all in {}|distinct top eights {} of {} states|sha {sha}|measured",
        reach_cross.len(),
        reach_cross.iter().map(|(_, moves)| moves).sum::<usize>(),
        reach_cross.iter().map(|(inside, _)| inside).sum::<usize>(),
        reach_share(&reach_cross),
        reach_cross.iter().filter(|(inside, moves)| inside == moves).count(),
        distinct_tops(&tops_cross).0,
        distinct_tops(&tops_cross).1
    );
    // **The gap**: the wins on the surface the model was trained on against the wins on the other one, over the same
    // problems. That difference is the number the question is about; the two arms and the two reaches say which way it
    // moved and how far the moves themselves fell.
    println!(
        "GAP|set {set_name}|trained on {surface}|in-encoding wins {wins} of {}|cross-encoding wins {cross_wins} of {}|gap {:.4}|in-encoding reach {:.4}|cross-encoding reach {:.4}|sha {sha}|measured",
        held.len(),
        held.len(),
        (wins as f64 - cross_wins as f64) / held.len().max(1) as f64,
        reach_share(&reach_in),
        reach_share(&reach_cross)
    );

    // **One line for the size this run worked at**, so a ladder of runs is a ladder of lines: how far the planner is from
    // the floor, what the answers cost at the start and at the end, and which arm was cheaper on the held-out set.
    if let (Some(gap_mean), Some(price_ends)) = (
        if gaps.is_empty() { None } else { Some(gaps.iter().sum::<i64>() as f64 / gaps.len() as f64) },
        ends(&prices, window),
    ) {
        println!(
            "LADDER|set {set_name}|chain {chain}|depth {depth}|problems {}|processed {}|taught {taught}|model solved {model_solved}|mean gap {gap_mean:.4}|price first {:.4}|price last {:.4}|price change {:.4}|wins {wins}|ties {ties}|losses {losses}|V learned {} bytes|V plain {} bytes|same V {}|sha {sha}|measured",
            train.len(),
            prices.len(),
            price_ends.0,
            price_ends.1,
            price_ends.0 - price_ends.1,
            net.bytes(),
            fresh.bytes(),
            net.bytes() == fresh.bytes()
        );
    }
    // **What the pass learned about the order, printed before it is written**, so the file that comes back can be held
    // against the model the pass ended with and not against the seed.
    if let Some(model) = scorer.as_ref() {
        println!("SCORER-END|set {set_name}|norm {:.6}|{} weights|{} bits|sha {sha}|measured", model.norm(), model.params(), model.bits());
    }
    // **One file is the whole memory, and it is written whole or not at all**: the model's own numbers and the scorer's
    // section go to one temporary file, which replaces the old one only once both are on the disk.
    match net.save_with(&path, tail.as_ref().map(|(shape, weights)| (shape, weights.as_slice()))) {
        Ok(bytes) => {
            // **Two numbers, two scopes, and both said on the line**: the file is the model and the section beside it, and
            // the bits are each of them, so a reader multiplying the bytes by eight is not left with a difference it
            // cannot account for.
            let section = scorer.as_ref().map(|model| model.bits()).unwrap_or(0);
            println!(
                "WEIGHTS|set {set_name}|saved|{bytes} bytes|{} bits the file|{} bits the model|{section} bits the section|{path:?}|sha {sha}|measured",
                bytes * 8,
                net.bits()
            );
        }
        Err(reason) => println!("WEIGHTS|set {set_name}|not saved|{reason}|sha {sha}|measured"),
    }
    ExitCode::SUCCESS
}

/// **Whether a chain keeps every number at or above zero.** The naturals are the stage where the answer never goes
/// below zero, and a chain that would take one there is not a natural problem however it was generated.
fn stays_natural(input: &[i64; VARS], chain: &[Action]) -> bool {
    let mut state = *input;
    for action in chain {
        state = run(&[*action], &state);
        if state.iter().any(|value| *value < 0) {
            return false;
        }
    }
    true
}

/// **The first stage**: five named problems and then as many more as were asked for, every one of them reachable by a
/// chain of one or two moves and every answer at or above zero. Two problems with one input and one output are one
/// problem here: a set that counted the same answer twice would price it twice.
fn natural_set(count: usize) -> Vec<Problem> {
    let mut problems = vec![
        Problem { name: "n1-add-three", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
        Problem { name: "n2-add-five", input: [2, 5, 0, 0], output: [7, 5, 0, 0] },
        Problem { name: "n3-add-four", input: [3, 4, 0, 0], output: [7, 4, 0, 0] },
        Problem { name: "n4-both-up", input: [2, 3, 0, 0], output: [5, 4, 0, 0] },
        Problem { name: "n5-take-three", input: [4, 2, 0, 0], output: [1, 2, 0, 0] },
    ];
    let mut seen: Vec<([i64; VARS], [i64; VARS])> = problems.iter().map(|one| (one.input, one.output)).collect();
    let mut next = 0usize;
    let mut made = 5usize;
    while problems.len() < count.max(5) && next < 100_000 {
        let input = [(next % 7) as i64, ((next / 7) % 7) as i64, 0, 0];
        let length = 1 + (next / 49) % 2;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (next / 98 + move_at) % 2;
            let up = var == 0;
            let times = 1 + (next / 2 + move_at) % 3;
            chain.push(Action::new(var, up, times as i64));
        }
        if stays_natural(&input, &chain) {
            let output = run(&chain, &input);
            if !seen.contains(&(input, output)) {
                seen.push((input, output));
                problems.push(Problem { name: Box::leak(format!("n{made}").into_boxed_str()), input, output });
                made += 1;
            }
        }
        next += 1;
    }
    problems
}

/// **The second stage**: the same shape of problem, the same actions, one thing different - every answer is below zero,
/// so the chain has to cross zero. Two problems with one input and one output are one problem here too.
fn integer_set(count: usize) -> Vec<Problem> {
    let mut problems = vec![
        Problem { name: "z1-take-three", input: [2, 3, 0, 0], output: [-1, 3, 0, 0] },
        Problem { name: "z2-take-five", input: [3, 2, 0, 0], output: [-2, 2, 0, 0] },
    ];
    let mut seen: Vec<([i64; VARS], [i64; VARS])> = problems.iter().map(|one| (one.input, one.output)).collect();
    let mut next = 0usize;
    let mut made = 3usize;
    while problems.len() < count.max(2) && next < 100_000 {
        let input = [(next % 5) as i64, 2 + ((next / 5) % 9) as i64, 0, 0];
        // **Down on the first number until it is below zero, and then further**: the count an action may carry is three,
        // so a number bigger than that takes more than one move, and the chain is as long as crossing zero needs.
        let below = (1 + (next / 45) % 3) as i64;
        let mut need = input[0] + below;
        let mut chain = Vec::new();
        while need > 0 {
            let step = need.min(REPEATS as i64);
            chain.push(Action::new(0, false, step));
            need -= step;
        }
        if next % 2 == 1 {
            chain.push(Action::new(1, true, 1));
        }
        let output = run(&chain, &input);
        if output[0] < 0 && !seen.contains(&(input, output)) {
            seen.push((input, output));
            problems.push(Problem { name: Box::leak(format!("z{made}").into_boxed_str()), input, output });
            made += 1;
        }
        next += 1;
    }
    problems
}
// ===== the pyramid: the same filter at four sizes of the same view =====

/// **The levels**: the window is the same sixty-four pixels across at every level, and each level samples the image at
/// twice the step of the one above it, so level one sees 64 pixels of the world, level two 128 and level three 256 - and
/// the coarsest level is the one that can say where the cat is while the finest says what it is. **Three and not four**:
/// a fourth level at step eight reaches 512 pixels, and these images are 400 pixels on their short side, so no centre
/// survives it - it was tried and gave zero windows. The filter is one object shared by every level, so `V` grows with
/// the number of levels and not with the reach.
pub const PYRAMID: [(usize, usize); 3] = [(64, 1), (64, 2), (64, 4)];

/// **The window at one level**: the same middle pixel, sampled every `step` pixels, `side` of them across.
fn window_scaled(image: &Pixels, row: usize, col: usize, side: usize, step: usize) -> Option<Window> {
    let half = side / 2;
    let (top, left) = (row as isize - (half * step) as isize, col as isize - (half * step) as isize);
    // **Held inside the image rather than dropped.** A coarse level needs a margin as wide as its reach, and dropping
    // every centre that has not got one leaves the middle of the picture - a draw of the middle band and not of the
    // image, where most pixels are cat. So the block slides to the edge and the centre keeps its window: the same
    // centres, the same windows and the same draw as the single-window path, which is what makes the two comparable.
    let last = (side - 1) * step;
    if image.height <= last || image.width <= last {
        return None;
    }
    let top = top.clamp(0, image.height as isize - last as isize - 1) as usize;
    let left = left.clamp(0, image.width as isize - last as isize - 1) as usize;
    let mut window = Window::new(side);
    for down in 0..side {
        for across in 0..side {
            for channel in 0..CHANNELS {
                let value = image.at(top + down * step, left + across * step, channel);
                for (level, at) in LEVELS_AT.iter().enumerate() {
                    if value >= *at {
                        window.set((down * side + across) * PIXEL + channel * LEVELS + level);
                    }
                }
            }
        }
    }
    Some(window)
}

/// **The four windows one centre gives**, or `None` when the coarsest level runs off the image.
fn pyramid_at(image: &Pixels, row: usize, col: usize) -> Option<Vec<Window>> {
    let mut windows = Vec::with_capacity(PYRAMID.len());
    for (side, step) in PYRAMID {
        windows.push(window_scaled(image, row, col, side, step)?);
    }
    Some(windows)
}

/// **The pyramid on the cat task**: the same images, the same centres, the same draw and the same arms as the single
/// window, with four windows a sample instead of one. `MODE=cats PYR=1` runs this.
/// **What one side of the pyramid set is**: the windows with their answers, the sample the mask arms are scored on, and
/// how many of each answer the images had.
type PyramidDraws = (Vec<(Vec<Window>, u8)>, Vec<(Vec<Window>, u8, u8)>, usize, usize);

fn pyramid_run(sha: &str) -> ExitCode {
    let root = std::path::PathBuf::from(std::env::var("PET").unwrap_or_else(|_| String::from("pet")));
    let per: usize = std::env::var("WINDOWS").ok().and_then(|value| value.parse().ok()).unwrap_or(4);
    let stride: usize = std::env::var("STRIDE").ok().and_then(|value| value.parse().ok()).unwrap_or(6);
    let epochs: usize = std::env::var("EPOCHS").ok().and_then(|value| value.parse().ok()).unwrap_or(4);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(0.02);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let limit: usize = std::env::var("IMAGES").ok().and_then(|value| value.parse().ok()).unwrap_or(150);
    let mask_per: usize = std::env::var("MASK").ok().and_then(|value| value.parse().ok()).unwrap_or(10);
    let units: usize = std::env::var("UNITS").ok().and_then(|value| value.parse().ok()).unwrap_or(8);
    let levels = PYRAMID.len();

    let names_of = |path: &std::path::Path| -> Option<Vec<String>> {
        let text = std::fs::read_to_string(path).ok()?;
        Some(text.lines().filter(|line| !line.starts_with('#')).filter_map(|line| line.split_whitespace().next()).map(str::to_string).collect())
    };
    let annotations = root.join("annotations");
    let Some(list) = std::fs::read_to_string(annotations.join("list.txt")).ok() else {
        println!("PYR|nothing to read|sha {sha}|measured");
        return ExitCode::FAILURE;
    };
    let cats: HashSet<String> = list
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let field: Vec<&str> = line.split_whitespace().collect();
            if field.len() >= 3 && field[2] == "1" { Some(field[0].to_string()) } else { None }
        })
        .collect();
    let (Some(mut train_names), Some(mut held_names)) = (
        names_of(&annotations.join("trainval.txt")),
        names_of(&annotations.join("test.txt")),
    ) else {
        println!("PYR|the split is not there|sha {sha}|measured");
        return ExitCode::FAILURE;
    };
    train_names.retain(|name| cats.contains(name));
    held_names.retain(|name| cats.contains(name));
    let (train_total, held_total) = (train_names.len(), held_names.len());
    if limit > 0 {
        train_names.truncate(limit);
        held_names.truncate(limit);
    }
    let gather = |names: &[String], balanced: bool, sample_per: usize, seed: u64| -> PyramidDraws {
        let (mut drawn, mut sample, mut cat_seen, mut other_seen) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for (at, name) in names.iter().enumerate() {
            let (Some(image), Some(mask)) = (
                pnm(&root.join("rgb").join(format!("{name}.ppm"))),
                pnm(&root.join("masks").join(format!("{name}.pgm"))),
            ) else {
                continue;
            };
            if image.width != mask.width || image.height != mask.height {
                continue;
            }
            let mut cat = Vec::new();
            let mut rest = Vec::new();
            let mut row = PYRAMID[levels - 1].0 / 2 * PYRAMID[levels - 1].1;
            while row < image.height {
                let mut col = PYRAMID[levels - 1].0 / 2 * PYRAMID[levels - 1].1;
                while col < image.width {
                    let answer = match mask.at(row, col, 0) {
                        1 => Some(1u8),
                        2 => Some(0u8),
                        _ => None,
                    };
                    if let Some(answer) = answer
                        && let Some(windows) = pyramid_at(&image, row, col)
                    {
                        if answer == 1 { cat.push((windows, answer, row, col)) } else { rest.push((windows, answer, row, col)) }
                    }
                    col += stride;
                }
                row += stride;
            }
            cat_seen += cat.len();
            other_seen += rest.len();
            let mut all: Vec<(Vec<Window>, u8, usize, usize)> = cat;
            all.extend(rest);
            shuffle(&mut all, seed ^ at as u64);
            if balanced {
                let mut cats_only: Vec<_> = all.iter().filter(|(_, answer, _, _)| *answer == 1).cloned().collect();
                let mut others: Vec<_> = all.iter().filter(|(_, answer, _, _)| *answer == 0).cloned().collect();
                shuffle(&mut cats_only, seed ^ at as u64 ^ 0x9e37);
                shuffle(&mut others, seed ^ at as u64 ^ 0x51ed);
                cats_only.truncate(per);
                others.truncate(per);
                for (windows, answer, _, _) in cats_only.into_iter().chain(others) {
                    drawn.push((windows, answer));
                }
            } else {
                all.truncate(sample_per.max(per));
                // **A budget an image and not a run**: the sample is what the mask arms are scored on, and a cap on the
                // whole run would score every arm on the first image's windows.
                // **The middle arm is the square whose area is the cat's own, centred**, and not the top-left quadrant
                // a shortcut left there: a square that knows how big a cat is and nothing else is the opponent that wins
                // if the model only knows where the middle is, and a quadrant is not that opponent.
                let mut cat_pixels = 0usize;
                for row in 0..mask.height {
                    for col in 0..mask.width {
                        if mask.at(row, col, 0) == 1 {
                            cat_pixels += 1;
                        }
                    }
                }
                let side_of_square = (cat_pixels as f64).sqrt();
                let (middle_row, middle_col) = (image.height as f64 / 2.0, image.width as f64 / 2.0);
                let mut mine = 0usize;
                for (windows, answer, row, col) in &all {
                    if mine < sample_per {
                        mine += 1;
                        let inside = (*row as f64 - middle_row).abs() <= side_of_square / 2.0
                            && (*col as f64 - middle_col).abs() <= side_of_square / 2.0;
                        sample.push((windows.clone(), *answer, u8::from(inside)));
                    }
                }
                for (windows, answer, _, _) in &all {
                    drawn.push((windows.clone(), *answer));
                }
            }
        }
        (drawn, sample, cat_seen, other_seen)
    };
    let (train, _, _, _) = gather(&train_names, false, per, seed);
    let (natural, sample, cat_seen, other_seen) = gather(&held_names, false, mask_per, seed ^ 0x51ed);
    let (balanced, _, _, _) = gather(&held_names, true, per, seed ^ 0x51ed);
    if train.is_empty() || natural.is_empty() {
        println!("PYR|no windows|train {}|held out {}|sha {sha}|measured", train.len(), natural.len());
        return ExitCode::FAILURE;
    }
    let cat_share = cat_seen as f64 / (cat_seen + other_seen).max(1) as f64;
    let blind = blind_price(cat_share);
    let started = std::time::Instant::now();
    let mut net = PyramidNet::new(units, levels, seed);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut work = 0usize;
    for epoch in 0..epochs {
        shuffle(&mut order, seed ^ ((epoch as u64) << 32));
        for &at in &order {
            let (windows, answer) = &train[at];
            net.learn(windows, *answer as usize, rate);
            work += 1;
        }
    }
    let mut carried = net.clone();
    carried.quantise();
    let accuracy = |windows: &[(Vec<Window>, u8)]| -> f64 {
        let right = windows.iter().filter(|(w, answer)| carried.guess(w) == *answer as usize).count();
        right as f64 / windows.len().max(1) as f64
    };
    let price = |windows: &[(Vec<Window>, u8)]| -> f64 {
        windows.iter().map(|(w, answer)| price_of(carried.share_of(w)[*answer as usize])).sum::<f64>() / windows.len().max(1) as f64
    };
    let iou = |paint: &dyn Fn(&Vec<Window>, u8) -> bool| -> f64 {
        let (mut hit, mut said, mut real) = (0usize, 0usize, 0usize);
        for (windows, answer, inside) in &sample {
            let guess = paint(windows, *inside);
            if guess { said += 1; }
            if *answer == 1 { real += 1; }
            if guess && *answer == 1 { hit += 1; }
        }
        let union = said + real - hit;
        if union == 0 { 0.0 } else { hit as f64 / union as f64 }
    };
    let taken = started.elapsed().as_secs_f64();
    println!(
        "PYR-SET|set oxford-iiit-pet cats|levels {levels}|window {} pixels a level|steps {}|extent {} pixels at the coarsest|trained on {} of {} images|held out {} of {}|train windows {}|held out windows {}|sha {sha}|set",
        PYRAMID[0].0,
        PYRAMID.iter().map(|(_, step)| step.to_string()).collect::<Vec<String>>().join(","),
        PYRAMID[levels - 1].0 * PYRAMID[levels - 1].1,
        train_names.len(),
        train_total,
        held_names.len(),
        held_total,
        train.len(),
        natural.len()
    );
    println!(
        "PYR|set oxford-iiit-pet cats|units {units}|levels {levels}|natural accuracy {:.4}|natural blind {:.4}|natural price {:.4}|blind price {blind:.4}|balanced accuracy {:.4}|mask IoU {:.4}|middle square IoU {:.4}|all pixels IoU {:.4}|beats the middle square by {:.4}|V {} bytes|8V {}|work {work}|seconds {taken:.1}|sha {sha}|measured",
        accuracy(&natural),
        1.0 - cat_share,
        price(&natural),
        accuracy(&balanced),
        iou(&|w, _| carried.guess(w) == 1),
        iou(&|_, inside| inside == 1),
        iou(&|_, _| true),
        iou(&|w, _| carried.guess(w) == 1) - iou(&|_, inside| inside == 1),
        carried.bytes(),
        carried.bytes() * 8
    );
    ExitCode::SUCCESS
}

// ===== the tree: a window of an image in, the next pixel's bits out =====
//
// **The other direction.** The cats ask what a window is; the tree asks what comes next, and an answer that comes next can
// be painted and painted again. The model reads the fifteen-by-fifteen block up and to the left of a pixel and answers
// that pixel's six bits; walking the image left to right and top to bottom paints it. Nothing is trained here yet: what
// this prints is the task, the arm that answers from the marginals alone, and what a model would have to beat.

/// **The tree task, with a region held out.** The top of the picture is what the model is taught on and the bottom is
/// never seen: the price is read on the held-out rows with the picture's own context, the picture is painted from the
/// trained rows down, and the two numbers together are what says whether the model copies or memorises - close is a
/// copy, a held-out number far above the trained one is a model that only knows the rows it was shown.
/// **The line task: a byte string read on one axis.** `MODE=line` runs this. The file is read as cells, a cell is one
/// byte's top six bits - the six bits a pixel carries - and the model is taught on the first two thirds and measured on the
/// last third. The weight between the model and the taught rates is chosen on the first half of that third and read once on
/// the second, so the number the test cells give is the one the weight was not chosen on. Nothing here is special-cased for
/// two axes: the window is `[LINE]`, a place is one number, and the filter is `PATCH^1 * PIXEL` = eighteen numbers.
fn line(sha: &str) -> ExitCode {
    let path = std::path::PathBuf::from(std::env::var("TEXT").unwrap_or_else(|_| String::from("corpus.txt")));
    // **The seed and the rate are read before anything else**, so every line this task prints can be run again: a
    // price from here is a price from a seeded start at a rate, and a line without them is a number nobody can reproduce.
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let Some(bytes) = std::fs::read(&path).ok() else {
        println!("LINE|nothing to read|{}|seed {seed}|sha {sha}|measured", path.display());
        return ExitCode::FAILURE;
    };
    let side: usize = std::env::var("LINE").ok().and_then(|value| value.parse().ok()).unwrap_or(SIDE);
    let units: usize = std::env::var("UNITS").ok().and_then(|value| value.parse().ok()).unwrap_or(8);
    let epochs: usize = std::env::var("EPOCHS").ok().and_then(|value| value.parse().ok()).unwrap_or(6);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(0.00125);
    if bytes.len() < side * 2 + PATCH {
        println!("LINE|the file is too short for a window and a held-out part|{} bytes|seed {seed}|sha {sha}|measured", bytes.len());
        return ExitCode::FAILURE;
    }
    // **A cell is a byte's top six bits**, which is the six bits a pixel has. The bottom two bits are not modelled, and
    // the price is per cell and not per byte for exactly that reason.
    #[cfg(not(feature = "bits"))]
    let cells: Vec<u8> = bytes.iter().map(|byte| byte >> 2).collect();
    // **Under `bits` the stream is every bit of every byte**, most significant first, and a cell is one of them.
    #[cfg(feature = "bits")]
    let cells: Vec<u8> = bytes.iter().flat_map(|byte| (0..8).rev().map(move |bit| (byte >> bit) & 1)).collect();
    let bits_of = |at: usize| -> [u8; PIXEL] {
        let mut out = [0u8; PIXEL];
        for (bit, value) in out.iter_mut().enumerate() {
            *value = u8::from((cells[at] >> (PIXEL - 1 - bit)) & 1 == 1);
        }
        out
    };
    let split = cells.len() * 2 / 3;
    let window_of = |row: usize| -> Window {
        let mut window = Window::of(&[side]);
        for down in 0..side {
            for channel in 0..CHANNELS {
                for level in 0..LEVELS {
                    let bit = channel * LEVELS + level;
                    if (cells[row - side + down] >> (PIXEL - 1 - bit)) & 1 == 1 {
                        window.set(window.cell(&[down], channel, level));
                    }
                }
            }
        }
        window
    };
    let in_window = WindowNet::places(&[side], 1);
    let build = |rows: std::ops::Range<usize>, pairs: &mut Vec<(Window, Vec<[u8; PIXEL]>)>, where_: &mut Vec<Place>| {
        for row in rows {
            let mut targets = Vec::with_capacity(in_window);
            for place in 0..in_window {
                let coord = WindowNet::at(&[side], 1, place);
                // **The cell past the patch and not one inside it**: the place reads `PATCH` cells from its own corner, so
                // the cell it answers is the one after them.
                let answer = row - side + coord[0] + PATCH;
                if answer < cells.len() {
                    targets.push(bits_of(answer));
                } else {
                    targets.push([0u8; PIXEL]);
                }
            }
            pairs.push((window_of(row), targets));
            where_.push(Place { shape: [cells.len(), 1, 1], axes: 1, here: [row, 0, 0] });
        }
    };
    let mut taught: Vec<(Window, Vec<[u8; PIXEL]>)> = Vec::new();
    let mut taught_at: Vec<Place> = Vec::new();
    build(side..split, &mut taught, &mut taught_at);
    let mut held: Vec<(Window, Vec<[u8; PIXEL]>)> = Vec::new();
    let mut held_at: Vec<Place> = Vec::new();
    build(split..cells.len(), &mut held, &mut held_at);
    if taught.is_empty() || held.is_empty() {
        println!("LINE|nothing to teach or nothing to hold out|taught {}|held {}|seed {seed}|sha {sha}|measured", taught.len(), held.len());
        return ExitCode::FAILURE;
    }
    // **The blind arm**: the rates of the taught cells, priced on the held ones. Never the held cells' own rates, which no
    // model can know and which would make the opponent unbeatable.
    let rates = |rows: std::ops::Range<usize>| -> ([f64; PIXEL], usize) {
        let mut ones = [0usize; PIXEL];
        for at in rows.clone() {
            for (bit, value) in bits_of(at).iter().enumerate() {
                ones[bit] += *value as usize;
            }
        }
        let count = rows.len().max(1) as f64;
        let mut out = [0.0f64; PIXEL];
        for (bit, one) in ones.iter().enumerate() {
            out[bit] = *one as f64 / count;
        }
        (out, rows.len())
    };
    let (taught_rates, taught_cells) = rates(side..split);
    let (held_rates, held_cells) = rates(split..cells.len());
    let cost = |rate: f64, want: u8| -> f64 {
        let p = rate.clamp(1e-6, 1.0 - 1e-6);
        if want == 1 { -p.log2() } else { -(1.0 - p).log2() }
    };
    let price_with = |rates: &[f64; PIXEL], rows: std::ops::Range<usize>| -> (f64, f64) {
        let (mut price, mut hit, mut total, mut count) = (0.0, 0usize, 0usize, 0usize);
        for at in rows {
            for (bit, want) in bits_of(at).iter().enumerate() {
                price += cost(rates[bit], *want);
                if u8::from(rates[bit] > 0.5) == *want {
                    hit += 1;
                }
                total += 1;
            }
            count += 1;
        }
        (price / count.max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    let (blind, blind_right) = price_with(&taught_rates, split..cells.len());
    let (oracle, _) = price_with(&held_rates, split..cells.len());
    // **A first-order Markov over the same cells**, which is the baseline a text task has to be compared against: the
    // counts of what follows what on the taught part, priced on the held part, smoothed so a pair never seen is expensive
    // and not free.
    let symbols = 1usize << PIXEL;
    let mut bigram = vec![vec![0usize; symbols]; symbols];
    for at in (side + 1)..split {
        bigram[cells[at - 1] as usize][cells[at] as usize] += 1;
    }
    let (mut gram_price, mut gram_count) = (0.0, 0usize);
    for at in split..cells.len() {
        let row = &bigram[cells[at - 1] as usize];
        let total: usize = row.iter().sum();
        let p = (row[cells[at] as usize] + 1) as f64 / (total + symbols) as f64;
        gram_price += -p.log2();
        gram_count += 1;
    }
    let gram = gram_price / gram_count.max(1) as f64;
    let mut net = Painter::new(units, seed, 1);
    let mut order: Vec<usize> = (0..taught.len()).collect();
    let mut work = 0usize;
    let started = std::time::Instant::now();
    for epoch in 0..epochs {
        shuffle(&mut order, seed ^ ((epoch as u64) << 32));
        for &at in &order {
            let (window, targets) = &taught[at];
            net.learn_map(window, targets, &taught_at[at], rate);
            work += 1;
        }
    }
    let mut carried = net.clone();
    carried.quantise();
    let read = |net: &Painter, set: &[(Window, Vec<[u8; PIXEL]>)], where_: &[Place]| -> (f64, f64) {
        let (mut price, mut hit, mut total) = (0.0, 0usize, 0usize);
        for (at, (window, targets)) in set.iter().enumerate() {
            let here = &where_[at];
            let map = net.maps(window);
            let scores = net.scores_at(&map[map.len() - 1], here);
            let p = Painter::chances(&scores);
            let target = &targets[targets.len() - 1];
            for (bit, want) in target.iter().enumerate() {
                let share = if *want == 1 { p[bit] } else { 1.0 - p[bit] };
                price += price_of(share);
                if u8::from(scores[bit] > 0.0) == *want {
                    hit += 1;
                }
                total += 1;
            }
        }
        (price / set.len().max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    let (taught_price, taught_right) = read(&carried, &taught, &taught_at);
    let (held_price, held_right) = read(&carried, &held, &held_at);
    // **What the model says when it is asked to keep going**: the same window the training used, its six bits read one at
    // a time, each one the side of `0.5` it falls on, and the cell it names appended to the context. Nothing is repaired
    // and nothing is sampled, so the same seed and the same text give the same cells.
    // **The bits are the tree.** A move is one bit of the next cell: a node is the prefix of bits decided so far, the two
    // children are the bit set and the bit clear, the prior is the model's own chance for that bit at that prefix, and the
    // value of a leaf is the cost of the bits it took - minus the log2 of the chance it gave each one. The search keeps
    // the cheapest prefixes level by level, so it can spend a bit it is unsure of when the bits after it pay for it.
    if let Some(count) = std::env::var("BITSEARCH").ok().and_then(|value| value.parse::<usize>().ok()) {
        let width: usize = std::env::var("BEAM_BITS").ok().and_then(|value| value.parse().ok()).unwrap_or(2);
        let mut line: Vec<u8> = cells[split - side..split].to_vec();
        let mut made: Vec<u8> = Vec::with_capacity(count);
        let total = split + count;
        let mut cost_total = 0.0f64;
        let mut bits_right = 0usize;
        let mut bits_high = 0usize;
        let mut bits_seen = 0usize;
        let mut cells_right = 0usize;
        for step in 0..count {
            let here = Place { shape: [total, 1, 1], axes: 1, here: [split + step, 0, 0] };
            let mut beam: Vec<(u8, f64)> = vec![(0u8, 0.0)];
            for bit in 0..PIXEL {
                let mut next: Vec<(u8, f64)> = Vec::new();
                for (cell, cost) in beam.iter() {
                    for pick in 0..2u8 {
                        let mut made_cell = *cell;
                        if pick == 1 {
                            made_cell |= 1u8 << (PIXEL - 1 - bit);
                        }
                        // **The window is the cells before the one being made**, which is the convention `SAY` reads
                        // with: the cell under construction is the answer and is not part of the question.
                        let row = line.len();
                        let mut window = Window::of(&[side]);
                        for down in 0..side {
                            for channel in 0..CHANNELS {
                                for level in 0..LEVELS {
                                    let at = channel * LEVELS + level;
                                    if (line[row - side + down] >> (PIXEL - 1 - at)) & 1 == 1 {
                                        window.set(window.cell(&[down], channel, level));
                                    }
                                }
                            }
                        }
                        let map = carried.maps(&window);
                        let scores = carried.scores_at(&map[map.len() - 1], &here);
                        let chances = Painter::chances(&scores);
                        let here = chances.get(bit).copied().unwrap_or(0.5);
                        let chance = if pick == 1 { here } else { 1.0 - here };
                        next.push((made_cell, cost - chance.clamp(1e-9, 1.0).log2()));
                    }
                }
                next.sort_by(|one, two| one.1.partial_cmp(&two.1).unwrap_or(std::cmp::Ordering::Equal));
                next.truncate(width);
                beam = next;
            }
            let (best, cost) = beam.remove(0);
            cost_total += cost;
            let mut walked = 0u8;
            let mut bit = 0usize;
            while bit < PIXEL {
                let mut seen = line.clone();
                seen.push(walked);
                let row = seen.len();
                let mut window = Window::of(&[side]);
                for down in 0..side {
                    for channel in 0..CHANNELS {
                        for level in 0..LEVELS {
                            let at = channel * LEVELS + level;
                            if (seen[row - side + down] >> (PIXEL - 1 - at)) & 1 == 1 {
                                window.set(window.cell(&[down], channel, level));
                            }
                        }
                    }
                }
                let map = carried.maps(&window);
                let scores = carried.scores_at(&map[map.len() - 1], &here);
                let chances = Painter::chances(&scores);
                let set = (best >> (PIXEL - 1 - bit)) & 1 == 1;
                let chance = if set { chances[bit] } else { 1.0 - chances[bit] };
                bits_seen += 1;
                if chance > 0.99 {
                    bits_high += 1;
                }
                if set {
                    walked |= 1u8 << (PIXEL - 1 - bit);
                }
                bit += 1;
            }
            let truth = cells[split + step];
            let wrong = best ^ truth;
            bits_right += (0..PIXEL).filter(|bit| (wrong >> (PIXEL - 1 - bit)) & 1 == 0).count();
            if wrong == 0 {
                cells_right += 1;
            }
            line.push(best);
            made.push(best);
        }
        // **The held price of what it made.** The cells it made are the context and the cells that really come after them
        // are the answer, so the number says whether the text the tree chose leaves the model better or worse at the text
        // that was never taught. A price on its own path says only how sure it is of itself.
        let mut seen = line.clone();
        seen.extend_from_slice(&cells[(split + count).min(cells.len())..]);
        let mut held_cost = 0.0f64;
        let mut held_right = 0usize;
        let mut held_bits = 0usize;
        let mut held_cells = 0usize;
        let mut at = split + count;
        while at < cells.len() && held_cells < count {
            let here = Place { shape: [cells.len(), 1, 1], axes: 1, here: [at, 0, 0] };
            let mut window = Window::of(&[side]);
            for down in 0..side {
                for channel in 0..CHANNELS {
                    for level in 0..LEVELS {
                        let bit = channel * LEVELS + level;
                        if (seen[at + down - split] >> (PIXEL - 1 - bit)) & 1 == 1 {
                            window.set(window.cell(&[down], channel, level));
                        }
                    }
                }
            }
            let map = carried.maps(&window);
            let scores = carried.scores_at(&map[map.len() - 1], &here);
            let chances = Painter::chances(&scores);
            let truth = cells[at];
            for (bit, here) in chances.iter().enumerate() {
                let set = (truth >> (PIXEL - 1 - bit)) & 1 == 1;
                let chance = if set { *here } else { 1.0 - *here };
                held_cost -= chance.clamp(1e-9, 1.0).log2();
                held_bits += 1;
                if set == (*here > 0.5) {
                    held_right += 1;
                }
            }
            held_cells += 1;
            at += 1;
        }
        // **The units that still say something.** A unit whose activation is the same on every held window carries no
        // difference between one cell and the next, and the count of units that move is the count that can tell them
        // apart. The number is read on the held windows, never on the ones the model was taught.
        let mut sum = vec![0.0f64; units];
        let mut sumsq = vec![0.0f64; units];
        let mut states = 0usize;
        for (window, _) in held.iter() {
            let map = carried.maps(window);
            for (unit, value) in map[map.len() - 1].iter().enumerate() {
                sum[unit] += value;
                sumsq[unit] += value * value;
            }
            states += 1;
        }
        let mut alive = 0usize;
        for unit in 0..units {
            let n = states.max(1) as f64;
            let mean = sum[unit] / n;
            if (sumsq[unit] / n - mean * mean).max(0.0).sqrt() >= 0.02 {
                alive += 1;
            }
        }
        let text: Vec<u8> = made.iter().map(|cell| (cell << 2) | 1).collect();
        let ones: usize = made.iter().map(|cell| cell.count_ones() as usize).sum();
        let all = (count.max(1) * PIXEL) as f64;
        let share = ones as f64 / all;
        let entropy = if share <= 0.0 || share >= 1.0 {
            0.0
        } else {
            -share * share.log2() - (1.0 - share) * (1.0 - share).log2()
        };
        println!(
            "LINE-BITS|set {}|seed {seed}|cells asked {count}|beam {width} bits wide|cost {cost_total:.4} bits|per cell {:.4}|bits right {:.4}|whole cells right {cells_right} of {count}|bits it gave above 0.99 {bits_high} of {bits_seen}|H of the bits it made {entropy:.4} bits, {} of {} set|held price {:.4} bits a cell over {held_cells} cells|held bits right {:.4}|units alive {alive} of {units}|chosen by the cheapest prefix of the six bits|the window is the {side} cells before the one being made, the convention SAY reads|sha {sha}|measured",
            path.display(),
            cost_total / count.max(1) as f64,
            bits_right as f64 / (count.max(1) * PIXEL) as f64,
            ones,
            all,
            held_cost / held_cells.max(1) as f64,
            held_right as f64 / held_bits.max(1) as f64
        );
        print!("{}", String::from_utf8_lossy(&text));
        println!();
    }
    if let Some(count) = std::env::var("SAY").ok().and_then(|value| value.parse::<usize>().ok()) {
        let mut line: Vec<u8> = cells[split - side..split].to_vec();
        let mut made: Vec<u8> = Vec::with_capacity(count);
        let total = split + count;
        for step in 0..count {
            let row = line.len();
            let mut window = Window::of(&[side]);
            for down in 0..side {
                for channel in 0..CHANNELS {
                    for level in 0..LEVELS {
                        let bit = channel * LEVELS + level;
                        if (line[row - side + down] >> (PIXEL - 1 - bit)) & 1 == 1 {
                            window.set(window.cell(&[down], channel, level));
                        }
                    }
                }
            }
            let map = carried.maps(&window);
            let here = Place { shape: [total, 1, 1], axes: 1, here: [split + step, 0, 0] };
            let scores = carried.scores_at(&map[map.len() - 1], &here);
            let chances = Painter::chances(&scores);
            let mut cell = 0u8;
            for (bit, chance) in chances.iter().enumerate() {
                if *chance > 0.5 {
                    cell |= 1u8 << (PIXEL - 1 - bit);
                }
            }
            line.push(cell);
            made.push(cell);
        }
        println!(
            "LINE-SAY|set {}|seed {seed}|rate {rate}|window {side} cells on one axis|context the {side} cells before the first one asked|the cells after the taught {split}|cells asked {count}|chosen the higher side of 0.5 for each of the six bits, no sampling|a cell printed as the second of the four bytes it stands for|sha {sha}|measured",
            path.display()
        );
        let text: Vec<u8> = made.iter().map(|cell| (cell << 2) | 1).collect();
        print!("{}", String::from_utf8_lossy(&text));
        println!();
    }
    // **The mix**: one weight between the model and the taught rates, tuned on the first half of the held cells and read
    // once on the second half.
    let mixed = |net: &Painter, set: &[(Window, Vec<[u8; PIXEL]>)], where_: &[Place], weight: f64| -> (f64, f64) {
        let (mut price, mut hit, mut total) = (0.0, 0usize, 0usize);
        for (at, (window, targets)) in set.iter().enumerate() {
            let here = &where_[at];
            let map = net.maps(window);
            let scores = net.scores_at(&map[map.len() - 1], here);
            let p = Painter::chances(&scores);
            let target = &targets[targets.len() - 1];
            for (bit, want) in target.iter().enumerate() {
                let said = (1.0 - weight) * taught_rates[bit] + weight * p[bit];
                let share = if *want == 1 { said } else { 1.0 - said };
                price += price_of(share);
                if u8::from(said > 0.5) == *want {
                    hit += 1;
                }
                total += 1;
            }
        }
        (price / set.len().max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    let half = held.len() / 2;
    let (tune, tune_at) = (&held[..half], &held_at[..half]);
    let (test, test_at) = (&held[half..], &held_at[half..]);
    let test_start = split + (cells.len() - split) / 2;
    let weights = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
    let mut best = (f64::INFINITY, 0.0f64, 0.0f64);
    for weight in weights {
        let (price, right) = mixed(&carried, tune, tune_at, weight);
        println!("LINE-TUNE|set {}|weight {weight:.1}|price {price:.4} bits a cell|bits right {right:.4}|rate {rate}|seed {seed}|sha {sha}|measured", path.display());
        if price < best.0 {
            best = (price, weight, right);
        }
    }
    let (blind_test, _) = price_with(&taught_rates, test_start..cells.len());
    let (test_price, test_right) = mixed(&carried, test, test_at, best.1);
    let taken = started.elapsed().as_secs_f64();
    let bytes_of_model = carried.bytes();
    println!(
        "LINE-SET|set {}|cells {}|a window is {side} cells on one axis|taught cells {side}..{split} ({} windows)|held cells {split}..{} ({} windows)|a cell is {PIXEL} bits, a byte's top six|rate {rate}|seed {seed}|sha {sha}|set",
        path.display(),
        cells.len(),
        taught.len(),
        cells.len(),
        held.len()
    );
    println!("LINE-BLIND|set {}|the rates of the taught cells ({taught_cells} of them), priced on the held {held_cells}|price {blind:.4} bits a cell|bits right {blind_right:.4}|seed {seed}|sha {sha}|measured", path.display());
    println!("LINE-ORACLE|set {}|the held cells' own rates, which no model can know|price {oracle:.4} bits a cell|seed {seed}|sha {sha}|measured", path.display());
    println!("LINE-BIGRAM|set {}|a first-order Markov over the same cells, counted on the taught and priced on the held|price {gram:.4} bits a cell|seed {seed}|sha {sha}|measured", path.display());
    println!(
        "LINE|set {}|seed {seed}|units {units}|window {side} cells on one axis|rate {rate}|taught price {taught_price:.4} bits a cell (in-sample, not a result)|taught bits right {taught_right:.4} (in-sample)|held price {held_price:.4} bits a cell|held bits right {held_right:.4}|blind {blind:.4}|bigram {gram:.4}|better than blind on the held {:.4}|better than the bigram {:.4}|V {bytes_of_model} bytes|work {work}|seconds {taken:.1}|sha {sha}|measured",
        path.display(),
        blind - held_price,
        gram - held_price
    );
    // **The mix on the whole held-out, so there is one number to compare against the Markov every time**: the weight is
    // the one the tuning half chose and it is not moved here.
    let (all_price, all_right) = mixed(&carried, &held, &held_at, best.1);
    println!(
        "LINE-MIX-ALL|set {}|weight {:.1} chosen on the tuning half|price {all_price:.4} bits a cell on the whole held-out|bits right {all_right:.4}|blind {blind:.4}|Markov {gram:.4}|better than the blind {:.4}|better than the Markov {:.4}|rate {rate}|seed {seed}|sha {sha}|measured",
        path.display(),
        best.1,
        blind - all_price,
        gram - all_price
    );
    #[cfg(feature = "bits")]
    println!(
        "LINE-BYTE|set {}|the same three arms a byte at a time, eight bits to it|model {:.4}|blind {:.4}|Markov {:.4}|held bits {held_cells}|held bytes {:.0}|rate {rate}|seed {seed}|sha {sha}|measured",
        path.display(),
        held_price * 8.0,
        blind * 8.0,
        gram * 8.0,
        held_cells as f64 / 8.0
    );
    println!(
        "LINE-TEST|set {}|the weight the tuning half chose {:.1}|its price on the tuning half {:.4} bits a cell|test cells {test_start}..{}|price {test_price:.4} bits a cell|bits right {test_right:.4}|blind on the test cells {blind_test:.4}|better than the blind arm on the test cells {:.4}|read once, the weight not moved after|rate {rate}|seed {seed}|sha {sha}|measured",
        path.display(),
        best.1,
        best.0,
        cells.len(),
        blind_test - test_price
    );
    ExitCode::SUCCESS
}

fn tree(sha: &str) -> ExitCode {
    let path = std::path::PathBuf::from(std::env::var("TREE").unwrap_or_else(|_| String::from("tree/oak.ppm")));
    let Some(image) = pnm(&path) else {
        println!("TREE|nothing to read|{}|sha {sha}|measured", path.display());
        return ExitCode::FAILURE;
    };
    let side = SIDE;
    let units: usize = std::env::var("UNITS").ok().and_then(|value| value.parse().ok()).unwrap_or(8);
    let epochs: usize = std::env::var("EPOCHS").ok().and_then(|value| value.parse().ok()).unwrap_or(6);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(0.00125);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let out = std::path::PathBuf::from(std::env::var("PAINT").unwrap_or_else(|_| String::from("tree/made.ppm")));
    // **Where the taught rows stop**: two thirds down, so the held-out rows have the taught ones above them as context.
    let split = image.height * 2 / 3;
    if split <= side || image.width <= side {
        println!("TREE|the image is too small for a block and a held-out region|{}x{}|sha {sha}|measured", image.width, image.height);
        return ExitCode::FAILURE;
    }
    let bits_of = |row: usize, col: usize| -> [u8; PIXEL] {
        let mut target = [0u8; PIXEL];
        for channel in 0..CHANNELS {
            let value = image.at(row, col, channel);
            for (level, at) in LEVELS_AT.iter().enumerate() {
                target[channel * LEVELS + level] = u8::from(value >= *at);
            }
        }
        target
    };
    let window_of = |row: usize, col: usize| -> Window {
        let mut window = Window::new(side);
        for down in 0..side {
            for across in 0..side {
                for channel in 0..CHANNELS {
                    let value = image.at(row - side + down, col - side + across, channel);
                    for (level, at) in LEVELS_AT.iter().enumerate() {
                        if value >= *at {
                            window.set((down * side + across) * PIXEL + channel * LEVELS + level);
                        }
                    }
                }
            }
        }
        window
    };
    // **The windows and what every place answers**: a window from the taught rows, and a target a place - the pixel after
    // that place - so one window is as many answers as it has places.
    let places_in_map = WindowNet::places(&[side, side], 1);
    let mut pairs: Vec<(Window, Vec<[u8; PIXEL]>)> = Vec::new();
    let mut places: Vec<Place> = Vec::new();
    let build = |rows: std::ops::Range<usize>, pairs: &mut Vec<(Window, Vec<[u8; PIXEL]>)>, places: &mut Vec<Place>| {
        for row in rows {
            for col in side..image.width {
                let mut targets = Vec::with_capacity(places_in_map);
                for place in 0..places_in_map {
                    let coord = WindowNet::at(&[side, side], 1, place);
                    // **The pixel just past this place's patch and not one inside it**: a place at (i, j) reads rows i..i+2
                    // of the window, so the pixel it answers is the one after the patch, `PATCH` past its corner. Answering
                    // the pixel at `+1` would be answering a pixel the filter has just read - a leak that scores 1.0000.
                    let (target_row, target_col) = (row - side + coord[0] + PATCH, col - side + coord[1] + PATCH);
                    if target_row < image.height && target_col < image.width {
                        targets.push(bits_of(target_row, target_col));
                    } else {
                        targets.push([0u8; PIXEL]);
                    }
                }
                pairs.push((window_of(row, col), targets));
                places.push(Place { shape: [image.height, image.width, 1], axes: 2, here: [row, col, 0] });
            }
        }
    };
    build(side..split, &mut pairs, &mut places);
    let mut held: Vec<(Window, Vec<[u8; PIXEL]>)> = Vec::new();
    let mut held_places: Vec<Place> = Vec::new();
    build(split..image.height, &mut held, &mut held_places);
    if pairs.is_empty() || held.is_empty() {
        println!("TREE|nothing to train or nothing to hold out|taught {}|held out {}|sha {sha}|measured", pairs.len(), held.len());
        return ExitCode::FAILURE;
    }
    // **What the blind arm answers from**: the rates of the *taught* pixels, because a model only ever knows what it was
    // shown. Reading the rates off the held-out pixels is an oracle - the answer key priced against itself - and it makes
    // the opponent unbeatable, which is unfair to the model in the other direction.
    let rates = |rows: std::ops::Range<usize>| -> ([f64; PIXEL], usize) {
        let mut ones = [0usize; PIXEL];
        let mut pixels = 0usize;
        for row in rows {
            for col in side..image.width {
                let bits = bits_of(row, col);
                for (bit, value) in bits.iter().enumerate() {
                    ones[bit] += *value as usize;
                }
                pixels += 1;
            }
        }
        let count = pixels.max(1) as f64;
        let mut out = [0.0f64; PIXEL];
        for (bit, one) in ones.iter().enumerate() {
            out[bit] = *one as f64 / count;
        }
        (out, pixels)
    };
    let (taught_rates, taught_pixels) = rates(side..split);
    let (held_rates, held_pixels) = rates(split..image.height);
    // **The blind arm priced on the held-out pixels**: `-log p` where the pixel is one and `-log(1 - p)` where it is zero,
    // clamped, so a bit the taught rows never set is expensive and never free.
    let cost = |rate: f64, want: u8| -> f64 {
        let p = rate.clamp(1e-6, 1.0 - 1e-6);
        if want == 1 { -p.log2() } else { -(1.0 - p).log2() }
    };
    let price_with = |rates: &[f64; PIXEL], rows: std::ops::Range<usize>| -> (f64, f64) {
        let (mut price, mut hit, mut total, mut pixels) = (0.0, 0usize, 0usize, 0usize);
        for row in rows {
            for col in side..image.width {
                for (bit, want) in bits_of(row, col).iter().enumerate() {
                    price += cost(rates[bit], *want);
                    if u8::from(rates[bit] > 0.5) == *want {
                        hit += 1;
                    }
                    total += 1;
                }
                pixels += 1;
            }
        }
        (price / pixels.max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    let (blind, blind_right) = price_with(&taught_rates, split..image.height);
    // **The oracle**: the same arm read on the held-out rates, which no model can know. Its distance from the blind arm is
    // the part of the gap that is the picture moving rather than the model failing.
    let (oracle, oracle_right) = price_with(&held_rates, split..image.height);
    let shift = blind - oracle;
    let mut apart = 0.0;
    for bit in 0..PIXEL {
        apart += (taught_rates[bit] - held_rates[bit]).abs();
    }
    let apart = apart / PIXEL as f64;
    let mut net = Painter::new(units, seed, 2);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let mut work = 0usize;
    let started = std::time::Instant::now();
    for epoch in 0..epochs {
        shuffle(&mut order, seed ^ ((epoch as u64) << 32));
        for &at in &order {
            let (window, targets) = &pairs[at];
            net.learn_map(window, targets, &places[at], rate);
            work += 1;
        }
    }
    let mut carried = net.clone();
    carried.quantise();
    let read = |net: &Painter, set: &[(Window, Vec<[u8; PIXEL]>)], where_: &[Place]| -> (f64, f64) {
        let (mut price, mut hit, mut total) = (0.0, 0usize, 0usize);
        for (at, (window, targets)) in set.iter().enumerate() {
            let here = &where_[at];
            let map = net.maps(window);
            let scores = net.scores_at(&map[map.len() - 1], here);
            let p = Painter::chances(&scores);
            let target = &targets[targets.len() - 1];
            for (bit, want) in target.iter().enumerate() {
                let share = if *want == 1 { p[bit] } else { 1.0 - p[bit] };
                price += price_of(share);
                if u8::from(scores[bit] > 0.0) == *want {
                    hit += 1;
                }
                total += 1;
            }
        }
        (price / set.len().max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    let (taught_price, taught_right) = read(&carried, &pairs, &places);
    let (held_price, held_right) = read(&carried, &held, &held_places);
    let taken = started.elapsed().as_secs_f64();
    // **The mix**: one weight between what the model says and the rates of the taught rows - `0` is the blind arm exactly
    // and `1` is the model exactly, so the whole range is open and every point of it is measured. A model that picks the
    // winning side about as well as the blind arm and still costs more is a model that is wrong about how sure it is, and
    // the mix is the honest way to let it say "not sure" instead of guessing with confidence.
    let mixed = |net: &Painter, set: &[(Window, Vec<[u8; PIXEL]>)], where_: &[Place], weight: f64| -> (f64, f64) {
        let (mut price, mut hit, mut total) = (0.0, 0usize, 0usize);
        for (at, (window, targets)) in set.iter().enumerate() {
            let here = &where_[at];
            let map = net.maps(window);
            let scores = net.scores_at(&map[map.len() - 1], here);
            let p = Painter::chances(&scores);
            let target = &targets[targets.len() - 1];
            for (bit, want) in target.iter().enumerate() {
                let said = (1.0 - weight) * taught_rates[bit] + weight * p[bit];
                let share = if *want == 1 { said } else { 1.0 - said };
                price += price_of(share);
                if u8::from(said > 0.5) == *want {
                    hit += 1;
                }
                total += 1;
            }
        }
        (price / set.len().max(1) as f64, hit as f64 / total.max(1) as f64)
    };
    // **The held-out rows split in two, in order and with nothing shared**: the weight is tuned on the first half and read
    // once on the second. A weight chosen on the rows it is then measured on is an optimistic number, which is what the
    // full sweep above the split is: the sweep is kept as the picture of the curve, and the number that decides is the one
    // the test half gives for the weight the tuning half chose.
    let half = held.len() / 2;
    let (tune, tune_places) = (&held[..half], &held_places[..half]);
    let (test, test_places) = (&held[half..], &held_places[half..]);
    let test_start = split + (image.height - split) / 2;
    let weights = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
    let mut best = (f64::INFINITY, 0.0f64, 0.0f64);
    for weight in weights {
        let (price, right) = mixed(&carried, tune, tune_places, weight);
        println!(
            "TREE-TUNE|set oak|weight {weight:.1}|tuning rows {split}..{test_start}|price {price:.4} bits a pixel|bits right {right:.4}|the blind arm is 0 and the model is 1|rate {rate}|seed {seed}|sha {sha}|measured"
        );
        if price < best.0 {
            best = (price, weight, right);
        }
    }
    let (blind_test, blind_test_right) = price_with(&taught_rates, test_start..image.height);
    let (test_price, test_right) = mixed(&carried, test, test_places, best.1);
    println!(
        "TREE-TEST|set oak|the weight the tuning half chose {:.1}|its price on the tuning half {:.4} bits a pixel|test rows {test_start}..{}|price {test_price:.4} bits a pixel|bits right {test_right:.4}|blind on the test rows {blind_test:.4}|bits right {blind_test_right:.4}|better than the blind arm on the test rows {:.4}|read once, the weight not moved after|rate {rate}|seed {seed}|sha {sha}|measured",
        best.1,
        best.0,
        image.height,
        blind_test - test_price
    );
    let bytes = carried.bytes();
    println!(
        "TREE-SET|set oak|image {}x{} pixels|the block is {side}x{side} up and to the left|taught rows {side}..{split} ({} windows)|held-out rows {split}..{} ({} windows)|a pixel is {PIXEL} bits|rate {rate}|seed {seed}|sha {sha}|set",
        image.width,
        image.height,
        pairs.len(),
        image.height,
        held.len()
    );
    println!(
        "TREE-BLIND|set oak|the rates of the taught pixels ({taught_pixels} of them), priced on the held-out {held_pixels}|price {blind:.4} bits a pixel|bits right {blind_right:.4}|no model|no work|sha {sha}|measured"
    );
    println!(
        "TREE-ORACLE|set oak|the rates of the held-out pixels, which no model can know|price {oracle:.4} bits a pixel|bits right {oracle_right:.4}|the distance between the two halves {shift:.4} bits a pixel|the two rates sit {apart:.4} apart|no model|no work|sha {sha}|measured"
    );
    println!(
        "TREE|set oak|seed {seed}|units {units}|window {side}x{side}|rate {rate}|taught price {taught_price:.4} bits a pixel (in-sample, not a result)|taught bits right {taught_right:.4} (in-sample)|held-out price {held_price:.4} bits a pixel|held-out bits right {held_right:.4}|blind {blind:.4}|better than blind on the held-out rows {:.4}|the gap between taught and held out {:.4}|V {bytes} bytes|8V {} bits|{:.4} bits a pixel of model|work {work}|seconds {taken:.1}|sha {sha}|measured",
        blind - held_price,
        held_price - taught_price,
        bytes * 8,
        (bytes * 8) as f64 / held_pixels.max(1) as f64
    );
    // **The painting**: the taught rows are the picture itself, and everything below them is painted from what is above,
    // so the part that is shown is the part the model never saw.
    let mut made: Vec<u8> = image.pixels.clone();
    for row in split..image.height {
        for col in side..image.width {
            let mut window = Window::new(side);
            for down in 0..side {
                for across in 0..side {
                    for channel in 0..CHANNELS {
                        let value = made[((row - side + down) * image.width + col - side + across) * image.channels + channel];
                        for (level, at) in LEVELS_AT.iter().enumerate() {
                            if value >= *at {
                                window.set((down * side + across) * PIXEL + channel * LEVELS + level);
                            }
                        }
                    }
                }
            }
            let here = Place { shape: [image.height, image.width, 1], axes: 2, here: [row, col, 0] };
            let map = carried.maps(&window);
            let scores = carried.scores_at(&map[map.len() - 1], &here);
            for channel in 0..CHANNELS {
                let mut value = 0u8;
                for (level, at) in LEVELS_AT.iter().enumerate() {
                    if scores[channel * LEVELS + level] > 0.0 {
                        value = *at;
                    }
                }
                made[(row * image.width + col) * image.channels + channel] = value;
            }
        }
    }
    let mut bytes_out = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
    bytes_out.extend_from_slice(&made);
    match std::fs::write(&out, &bytes_out) {
        Ok(()) => println!("TREE-PAINT|set oak|written|{}|{}x{}|the rows below {split} are the model's|sha {sha}|measured", out.display(), image.width, image.height),
        Err(reason) => println!("TREE-PAINT|set oak|not written|{reason}|sha {sha}|measured"),
    }
    ExitCode::SUCCESS
}

// ===== the cats: a window of an image, and whether it is the cat =====
//
// **The dataset is read as it is on disk and not as a prepared file.** A window is pixels, and a task whose windows were
// cut somewhere else is a task nobody can check: the stride, the threshold and the label rule all live here, on the lines
// that print them, and the images are read as PNM - `P5` for the masks and `P6` for the images - because a JPEG or a PNG
// needs a decoder and this tree has none. The conversion is the one external tool the media lane already uses:
//
//   convert <name>.jpg -depth 8 ppm:rgb/<name>.ppm
//   convert trimaps/<name>.png -depth 8 pgm:masks/<name>.pgm
//
// and the directory `PET` points at holds `rgb/`, `masks/` and the dataset's own `annotations/` (its `list.txt` for which
// names are cats, its `trainval.txt` and `test.txt` for the split).

/// **An image, as the file holds it**: the width, the height, how many channels a pixel has, and one byte a channel.
struct Pixels {
    width: usize,
    height: usize,
    channels: usize,
    pixels: Vec<u8>,
}

impl Pixels {
    /// The value of one channel at a place, which the caller has already checked is inside.
    fn at(&self, row: usize, col: usize, channel: usize) -> u8 {
        self.pixels[(row * self.width + col) * self.channels + channel]
    }
}

/// **One number off a PNM header**: whitespace and `#` comments skipped, then the digits.
fn header_word(bytes: &[u8], at: &mut usize) -> Option<usize> {
    loop {
        while *at < bytes.len() && bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        if *at < bytes.len() && bytes[*at] == b'#' {
            while *at < bytes.len() && bytes[*at] != b'\n' {
                *at += 1;
            }
        } else {
            break;
        }
    }
    let start = *at;
    while *at < bytes.len() && bytes[*at].is_ascii_digit() {
        *at += 1;
    }
    if *at == start {
        return None;
    }
    std::str::from_utf8(&bytes[start..*at]).ok()?.parse().ok()
}

/// **A PNM read as the bytes it is**: `P5` (one channel) or `P6` (three), one byte a channel, and `None` for anything
/// else. A file that is not one is not read as one, the way a file that is not a weights file is not loaded as weights.
fn pnm(path: &std::path::Path) -> Option<Pixels> {
    let bytes = std::fs::read(path).ok()?;
    let channels = match (bytes.first(), bytes.get(1)) {
        (Some(b'P'), Some(b'5')) => 1,
        (Some(b'P'), Some(b'6')) => 3,
        _ => return None,
    };
    let mut at = 2usize;
    let width = header_word(&bytes, &mut at)?;
    let height = header_word(&bytes, &mut at)?;
    let maxval = header_word(&bytes, &mut at)?;
    if maxval == 0 || maxval > 255 || width == 0 || height == 0 {
        return None;
    }
    // One whitespace byte after the last header word, and then the pixels.
    at += 1;
    let pixels = bytes.get(at..at + width * height * channels)?.to_vec();
    Some(Pixels { width, height, channels, pixels })
}

/// **The window whose middle is a pixel**: a level a channel a pixel, set when that channel is at or above the level. The
/// bit order is the order the window is read in, a level a channel a pixel across the side and then down it.
fn window_at(image: &Pixels, row: usize, col: usize, side: usize) -> Window {
    let half = side / 2;
    let mut window = Window::new(side);
    for down in 0..side {
        for across in 0..side {
            for channel in 0..CHANNELS {
                let value = image.at(row - half + down, col - half + across, channel);
                for (level, at) in LEVELS_AT.iter().enumerate() {
                    if value >= *at {
                        window.set((down * side + across) * PIXEL + channel * LEVELS + level);
                    }
                }
            }
        }
    }
    window
}

/// **What one side of the set is**: the windows drawn as the pixels are, the same images drawn half and half, and how
/// many of each answer the images had.
type Draws = (Vec<(Window, u8)>, Vec<(Window, u8)>, usize, usize, Vec<Sample>);

/// **One window of the mask sample**: the bits, the answer the trimap gives its middle pixel, and whether that middle
/// sits inside the square the middle-painting arm fills.
type Sample = (Window, u8, u8);

/// **The mask sample one image gives**: `per` centres drawn from the grid, with where they sat kept, so the two arms
/// that paint a fixed region can be scored on exactly the windows the model was scored on. The square is the largest one
/// centred in the image whose area is the cat's own area, which is the middle arm at its strongest: it knows how big a
/// cat is and nothing else.
fn sample(image: &Pixels, mask: &Pixels, per: usize, stride: usize, side: usize, seed: u64) -> Vec<Sample> {
    let half = side / 2;
    let mut cat = 0usize;
    for row in 0..mask.height {
        for col in 0..mask.width {
            if mask.at(row, col, 0) == 1 {
                cat += 1;
            }
        }
    }
    let square = (cat as f64).sqrt();
    let mut drawn: Vec<(usize, usize, Window, u8)> = Vec::new();
    let mut row = half;
    while row + half < image.height {
        let mut col = half;
        while col + half < image.width {
            match mask.at(row, col, 0) {
                1 => drawn.push((row, col, window_at(image, row, col, side), 1)),
                2 => drawn.push((row, col, window_at(image, row, col, side), 0)),
                _ => {}
            }
            col += stride;
        }
        row += stride;
    }
    shuffle(&mut drawn, seed);
    drawn.truncate(per);
    let (rows, cols) = (image.height as f64 / 2.0, image.width as f64 / 2.0);
    drawn
        .into_iter()
        .map(|(row, col, window, answer)| {
            let inside = (row as f64 - rows).abs() <= square / 2.0 && (col as f64 - cols).abs() <= square / 2.0;
            (window, answer, u8::from(inside))
        })
        .collect()
}

/// **A deterministic shuffle**, so a draw is a draw and not a different draw every run: the same seed lands on the same
/// windows on two machines.
fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for at in (1..items.len()).rev() {
        let other = (next() % (at as u64 + 1)) as usize;
        items.swap(at, other);
    }
}

/// **The windows one image gives, and how many of each answer it had.** Centres sit on a grid of `stride`; a centre on the
/// border (`3` in the dataset's trimap) is not a window, because the dataset does not say whether the edge of a cat is
/// the cat. `balanced` takes the same number of each answer, which is what makes a blind answer worth half and not worth
/// the background's share.
fn draw(image: &Pixels, mask: &Pixels, per: usize, balanced: bool, stride: usize, side: usize, seed: u64) -> (Vec<(Window, u8)>, usize, usize) {
    let half = side / 2;
    let mut cat: Vec<(Window, u8)> = Vec::new();
    let mut rest: Vec<(Window, u8)> = Vec::new();
    let mut row = half;
    while row + half < image.height {
        let mut col = half;
        while col + half < image.width {
            match mask.at(row, col, 0) {
                1 => cat.push((window_at(image, row, col, side), 1)),
                2 => rest.push((window_at(image, row, col, side), 0)),
                _ => {}
            }
            col += stride;
        }
        row += stride;
    }
    let (cats, others) = (cat.len(), rest.len());
    if balanced {
        shuffle(&mut cat, seed);
        shuffle(&mut rest, seed ^ 0x9e37_79b9_7f4a_7c15);
        cat.truncate(per);
        rest.truncate(per);
        cat.extend(rest);
        (cat, cats, others)
    } else {
        let mut all = cat;
        all.extend(rest);
        shuffle(&mut all, seed);
        all.truncate(per);
        (all, cats, others)
    }
}

/// **The price of an answer**: `-log2` of the share the model gave the answer that was right. A model that said `1.0` for
/// the right answer costs nothing on that window, and a model that said `0.0` costs everything - the sum is the code
/// length of the held-out answers under the model, which is the first term of `J`.
fn price_of(share: f64) -> f64 {
    -share.max(1e-12).log2()
}

/// **The blind arm's price for one window**: the entropy of the answer's own rate, which is what a model that reads
/// nothing can say and the least it costs to say it.
fn blind_price(rate: f64) -> f64 {
    let rate = rate.clamp(1e-12, 1.0 - 1e-12);
    -rate.log2() * rate - (1.0 - rate).log2() * (1.0 - rate)
}

/// **The mask, scored as a mask**: the cat the model painted, against the cat the trimap says is there. The blind arm
/// paints no cat at all, so its number is zero by construction and the model's is the whole difference and not a
/// fraction of a point - which is what makes this the number that can be read on a task where the answer is a region.
fn intersection(windows: &[Sample], paint: impl Fn(&Window, u8) -> bool) -> f64 {
    let (mut hit, mut said, mut real) = (0usize, 0usize, 0usize);
    for (window, answer, inside) in windows {
        let guess = paint(window, *inside);
        if guess {
            said += 1;
        }
        if *answer == 1 {
            real += 1;
        }
        if guess && *answer == 1 {
            hit += 1;
        }
    }
    let union = said + real - hit;
    if union == 0 { 0.0 } else { hit as f64 / union as f64 }
}

/// **What one arm does on one draw**: the accuracy, the price of its answers, and the two numbers a cat answer is read by.
struct Arm {
    accuracy: f64,
    price: f64,
    recall: f64,
    precision: f64,
}

/// **One arm on one draw**: the same windows for every arm, so two arms differ in the weights and in nothing else.
fn arm(net: &WindowNet, windows: &[(Window, u8)], step: usize) -> Arm {
    let (mut right, mut cats, mut said_cat, mut hit, mut price) = (0usize, 0usize, 0usize, 0usize, 0.0f64);
    for (window, answer) in windows {
        let share = net.share_on(window, step);
        let guess = net.guess_on(window, step);
        price += price_of(share[*answer as usize]);
        if guess == *answer as usize {
            right += 1;
        }
        if *answer == 1 {
            cats += 1;
            if guess == 1 {
                hit += 1;
            }
        }
        if guess == 1 {
            said_cat += 1;
        }
    }
    let count = windows.len().max(1) as f64;
    Arm {
        accuracy: right as f64 / count,
        price: price / count,
        recall: if cats == 0 { 0.0 } else { hit as f64 / cats as f64 },
        precision: if said_cat == 0 { 0.0 } else { hit as f64 / said_cat as f64 },
    }
}

/// **The cat task, from the images on disk to the number.** `MODE=cats` runs this instead of the arithmetic set.
fn cats(sha: &str) -> ExitCode {
    let root = std::path::PathBuf::from(std::env::var("PET").unwrap_or_else(|_| String::from("pet")));
    let per: usize = std::env::var("WINDOWS").ok().and_then(|value| value.parse().ok()).unwrap_or(10);
    let stride: usize = std::env::var("STRIDE").ok().and_then(|value| value.parse().ok()).unwrap_or(6);
    // **The side of the window the run reads.** The model does not grow with it - that is what the shared filter bought -
    // so the side is a knob and the price is the same on every setting of it.
    let side: usize = std::env::var("SIDE").ok().and_then(|value| value.parse().ok()).unwrap_or(SIDE);
    let epochs: usize = std::env::var("EPOCHS").ok().and_then(|value| value.parse().ok()).unwrap_or(6);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(0.02);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    // **How many images of each side to read**, for a run that is a smoke test and not the measurement: `IMAGES=0` is
    // every one of them, and a capped run says the cap on its set line.
    let limit: usize = std::env::var("IMAGES").ok().and_then(|value| value.parse().ok()).unwrap_or(0);
    // **How deep the stack is.** The window's side is free after the sharing; the depth is what the model pays for.
    let depth: usize = std::env::var("DEPTH").ok().and_then(|value| value.parse().ok()).unwrap_or(1);
    // **How many of a filter's positions the run reads**: one is every place, and a three-hundred-wide window is the one
    // side where reading every place costs more than the run has.
    let step: usize = std::env::var("PLACES").ok().and_then(|value| value.parse().ok()).unwrap_or(1);
    let widths: Vec<usize> = std::env::var("UNITS")
        .unwrap_or_else(|_| String::from("2,8,32"))
        .split(',')
        .filter_map(|value| value.trim().parse().ok())
        .collect();

    // **Which names are cats, and which of them are the set and which are held out.** The dataset's own two files are the
    // split: a window from an image the model was trained on is not a window the model has not seen.
    let cats_of = |path: &std::path::Path| -> Option<Vec<String>> {
        let text = std::fs::read_to_string(path).ok()?;
        let mut names = Vec::new();
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let field: Vec<&str> = line.split_whitespace().collect();
            if field.len() >= 3 && field[2] == "1" {
                names.push(field[0].to_string());
            }
        }
        Some(names)
    };
    let split_of = |path: &std::path::Path, cats: &HashSet<String>| -> Option<Vec<String>> {
        let text = std::fs::read_to_string(path).ok()?;
        Some(
            text.lines()
                .filter(|line| !line.starts_with('#'))
                .filter_map(|line| line.split_whitespace().next())
                .filter(|name| cats.contains(*name))
                .map(str::to_string)
                .collect(),
        )
    };
    let annotations = root.join("annotations");
    let Some(cats_named) = cats_of(&annotations.join("list.txt")) else {
        println!("CATS|nothing to read|{}|sha {sha}|measured", annotations.join("list.txt").display());
        return ExitCode::FAILURE;
    };
    let names: HashSet<String> = cats_named.into_iter().collect();
    let (Some(mut train_names), Some(mut held_names)) = (
        split_of(&annotations.join("trainval.txt"), &names),
        split_of(&annotations.join("test.txt"), &names),
    ) else {
        println!("CATS|nothing to read|the split is not at {}|sha {sha}|measured", annotations.display());
        return ExitCode::FAILURE;
    };
    // **The split's own size, before the cap**, so a capped run can still print what the number would be uncapped.
    let (train_total, held_total) = (train_names.len(), held_names.len());
    if limit > 0 {
        train_names.truncate(limit);
        held_names.truncate(limit);
    }

    // **The windows are cut once and kept**: a width of the model is a second model on the same windows, and a set that
    // was drawn again for every width would be a different set in every line.
    // **Every image is read once.** The held-out side is asked for both draws, and reading the same image twice for two
    // draws of it is the run paying twice for the disk and for nothing else.
    let gather = |names: &[String], seed: u64, both: bool, mask_per: usize| -> Draws {
        let (mut natural, mut balanced, mut cats_seen, mut other_seen) = (Vec::new(), Vec::new(), 0usize, 0usize);
        let mut for_mask: Vec<Sample> = Vec::new();
        for (at, name) in names.iter().enumerate() {
            let (Some(image), Some(mask)) = (
                pnm(&root.join("rgb").join(format!("{name}.ppm"))),
                pnm(&root.join("masks").join(format!("{name}.pgm"))),
            ) else {
                continue;
            };
            if image.width != mask.width || image.height != mask.height {
                continue;
            }
            let (drawn, cats, others) = draw(&image, &mask, per, false, stride, side, seed ^ at as u64);
            natural.extend(drawn);
            cats_seen += cats;
            other_seen += others;
            if both {
                let (half, _, _) = draw(&image, &mask, per, true, stride, side, seed ^ at as u64);
                balanced.extend(half);
                if mask_per > 0 {
                    for_mask.extend(sample(&image, &mask, mask_per, stride, side, seed ^ (at as u64).wrapping_mul(0x2545_f491)));
                }
            }
        }
        (natural, balanced, cats_seen, other_seen, for_mask)
    };
    // **The set is drawn the way the pixels are and the held-out windows are drawn both ways.** A model trained on a
    // half-and-half draw learns the draw, and its number on a half-and-half draw is that draw and not the cat: the set
    // is the natural one, and the balanced draw is kept only as an arm that a coin can be read against.
    // **How many windows of the held-out images are painted into a mask**, which is the other way to score the same
    // model: not "was this window right" but "did the cat end up where the cat is".
    let mask_per: usize = std::env::var("MASK").ok().and_then(|value| value.parse().ok()).unwrap_or(100);
    let (train, _, train_cats, train_others, _) = gather(&train_names, seed, false, 0);
    let (natural, balanced, natural_cats, natural_others, for_mask) = gather(&held_names, seed ^ 0x51ed, true, mask_per);
    if train.is_empty() || natural.is_empty() || balanced.is_empty() {
        println!(
            "CATS|no windows|train {}|held out {}|balanced {}|sha {sha}|measured",
            train.len(),
            natural.len(),
            balanced.len()
        );
        return ExitCode::FAILURE;
    }
    let cat_share = natural_cats as f64 / (natural_cats + natural_others).max(1) as f64;
    let blind = blind_price(cat_share);

    // **The task, written before it is run**: the set, the window, the bit and the label. Every one of these is a choice
    // and every one of them is on the line, because a number whose task is not printed beside it is a number about a
    // different task in the next reader's head.
    println!(
        "CATS-SET|set oxford-iiit-pet cats|images {}|trained on {} of {} images|held out {} of {} images|the dataset's own split|cap {limit}|train windows {}|held out windows {}|balanced {}|sha {sha}|set",
        names.len(),
        train_names.len(),
        train_total,
        held_names.len(),
        held_total,
        train.len(),
        natural.len(),
        balanced.len()
    );
    println!(
        "CATS-TASK|set oxford-iiit-pet cats|window {side}x{side} pixels|bits {}|a {PATCH}x{PATCH} filter read at {} places|label the middle pixel|cat 1|background 2|border 3 dropped|stride {stride}|up to {per} windows an image an answer|the set drawn as the pixels are|the held-out windows drawn both ways|cat share of the labelled pixels {cat_share:.4}|sha {sha}|set",
        labeed::net::bits(&[side, side]),
        WindowNet::places(&[side, side], 1)
    );
    println!(
        "CATS-CODE|set oxford-iiit-pet cats|two levels a channel, at 85 and 170 of 255, so six bits a pixel|the first layer reads +1 and -1|no table|answers {ANSWERS}|sha {sha}|set"
    );
    println!(
        "CATS-BLIND|set oxford-iiit-pet cats|answers the background on every window|natural accuracy {:.4}|natural price {blind:.4} bits|balanced accuracy 0.5000|balanced price 1.0000 bits|no model|no work|sha {sha}|measured",
        1.0 - cat_share
    );

    let mut best: Option<(usize, f64, f64, bool)> = None;
    let mut best_price = 0.0f64;
    for width in &widths {
        let mut net = WindowNet::new(*width, depth, seed);
        let mut order: Vec<usize> = (0..train.len()).collect();
        let mut work = 0usize;
        for epoch in 0..epochs {
            shuffle(&mut order, seed ^ ((epoch as u64) << 32));
            for &at in &order {
                let (window, answer) = &train[at];
                net.learn_on(window, *answer as usize, rate, step);
                work += 1;
            }
        }
        // **Two arms on the same windows**: the weights as they were learned, and the weights the file would hold. The
        // difference between them is what eight bits a number costs this task, and it is printed rather than assumed.
        let raw = arm(&net, &natural, step);
        let mut carried = net.clone();
        let quantised = carried.quantise();
        work += natural.len() + balanced.len();
        let nat = arm(&carried, &natural, step);
        let bal = arm(&carried, &balanced, step);
        let bytes = carried.bytes();
        let weights = (bytes * 8) as f64;
        let selection = (work.max(1) as f64).log2();
        // **`J` on the draw it is about.** The natural draw is the one the pixels are in, so its `J` is the number; the
        // balanced draw carries its own `J` beside it, and a model that wins one and loses the other has won a draw.
        let j_nat = nat.price * natural.len() as f64 + weights + selection;
        let blind_j_nat = blind * natural.len() as f64;
        // **Where the bytes are paid for**: the number of held-out windows at which the price this model actually reaches
        // saves as many bits as its own weights cost. Below it the model loses to a rule that carries nothing however
        // well it answers, and above it the answer is what is left. Printed rather than left to the reader's arithmetic.
        let save = blind - nat.price;
        let pays_at = if save > 0.0 { weights / save } else { f64::INFINITY };
        let j_bal = bal.price * balanced.len() as f64 + weights + selection;
        let blind_j_bal = balanced.len() as f64;
        println!(
            "CATS|set oxford-iiit-pet cats|units {width}|depth {depth}|reach {} pixels|places read 1 in {step}|natural accuracy {:.4}|natural blind {:.4}|natural price {:.4} bits a window|natural blind price {blind:.4}|natural J {j_nat:.4}|natural blind J {blind_j_nat:.4}|better natural {}|balanced accuracy {:.4}|balanced blind 0.5000|balanced price {:.4}|balanced J {j_bal:.4}|balanced blind J {blind_j_bal:.0}|better balanced {}|cat recall {:.4}|cat precision {:.4}|mask IoU {:.4}|all-pixels IoU {:.4}|middle-square IoU {:.4}|blind IoU 0.0000|beats all pixels by {:.4}|V {bytes} bytes|8V {weights:.0}|raw natural accuracy {:.4}|raw natural price {:.4}|the bytes are paid at {pays_at:.0} windows|numbers moved by the byte {quantised}|norm {:.4}|work {work}|sha {sha}|measured",
            WindowNet::reach(depth),
            nat.accuracy,
            1.0 - cat_share,
            nat.price,
            j_nat < blind_j_nat,
            bal.accuracy,
            bal.price,
            j_bal < blind_j_bal,
            nat.recall,
            nat.precision,
            intersection(&for_mask, |window, _| carried.guess_on(window, step) == 1),
            intersection(&for_mask, |_, _| true),
            intersection(&for_mask, |_, inside| inside == 1),
            intersection(&for_mask, |window, _| carried.guess_on(window, step) == 1) - intersection(&for_mask, |_, _| true),
            raw.accuracy,
            raw.price,
            carried.norm()
        );
        if best.is_none_or(|(_, _, best_j, _)| j_nat < best_j) {
            best = Some((*width, j_nat, nat.accuracy, j_nat < blind_j_nat));
            best_price = nat.price;
        }
    }
    // **What a bigger window would cost, and what it would have to answer for.** Nothing here is trained: the question is
    // the price side of the trade, so the number on the line is the price a window of that shape would have to reach to
    // be worth carrying at all - the blind arm's own price, less what the weights cost divided over the held-out windows.
    // A price at or below zero is a shape that cannot pay whatever it answers, and it is printed as it comes out.
    let bytes_of = |units: usize| -> usize { 4 + 1 + units * FILTER + units + units * ANSWERS + ANSWERS };
    let held_count = natural.len().max(1) as f64;
    // **The same price over the whole split**, which is what the number would be if the cap were lifted: the draw is
    // `per` windows an image, so the full split is every held-out image times that, and nothing else changes.
    let full_count = (held_total * per).max(1) as f64;
    let mut cheapest: Option<(usize, usize, f64)> = None;
    for units in [2usize, 8] {
        let bytes = bytes_of(units);
        let weights = (bytes * 8) as f64;
        let to_beat = blind - weights / held_count;
        println!(
            "CATS-COST|set oxford-iiit-pet cats|units {units}|filter {PATCH}x{PATCH} shared over the window|V {bytes} bytes|8V {weights:.0}|the same V at every side|held out {held_count:.0} windows|blind price {blind:.4}|price to beat {to_beat:.4}|possible {}|at the full split {full_count:.0} windows|price to beat there {:.4}|current accuracy {:.4}|current price {:.4}|sha {sha}|measured",
            to_beat > 0.0,
            blind - weights / full_count,
            best.map(|(_, _, accuracy, _)| accuracy).unwrap_or(0.0),
            best_price,
        );
        if to_beat > 0.0 && cheapest.is_none_or(|(_, _, best_to_beat)| to_beat > best_to_beat) {
            cheapest = Some((units, bytes, to_beat));
        }
    }
    for at_side in [7usize, 9, 11, 15, 21] {
        println!(
            "CATS-WORK|set oxford-iiit-pet cats|window {at_side}x{at_side}|bits {}|a {PATCH}x{PATCH} filter read at {} places|the work of one window at 2 units {} multiply-adds|at 8 units {}|sha {sha}|measured",
            labeed::net::bits(&[at_side, at_side]),
            WindowNet::places(&[at_side, at_side], 1),
            WindowNet::places(&[at_side, at_side], 1) * FILTER * 2,
            WindowNet::places(&[at_side, at_side], 1) * FILTER * 8,
        );
    }
    match cheapest {
        Some((units, bytes, to_beat)) => println!(
            "CATS-COST-END|set oxford-iiit-pet cats|the widest price that can still pay {to_beat:.4} bits a window|units {units}|V {bytes} bytes|blind price {blind:.4}|current price {best_price:.4}|current accuracy {:.4}|sha {sha}|measured",
            best.map(|(_, _, accuracy, _)| accuracy).unwrap_or(0.0),
        ),
        None => println!(
            "CATS-COST-END|set oxford-iiit-pet cats|nothing can pay on {:.0} held-out windows|the cheapest 8V is {} bits over that many windows|blind price {blind:.4}|current price {best_price:.4}|current accuracy {:.4}|sha {sha}|measured",
            held_count,
            (bytes_of(2) * 8) as f64 / held_count,
            best.map(|(_, _, accuracy, _)| accuracy).unwrap_or(0.0),
        ),
    }
    // **The cat share of the image, as the opponent that paints everything scores it.** Printed once, because it is the
    // number every mask is read against and a mask that does not beat it has not found anything.
    println!(
        "CATS-OPPONENTS|set oxford-iiit-pet cats|paint every pixel scores the cat's share of the image|paint the middle scores the square whose area is the cat's own|both on the same {:.0} sampled windows as the model|cat share of the sampled windows {:.4}|sha {sha}|measured",
        for_mask.len() as f64,
        for_mask.iter().filter(|(_, answer, _)| *answer == 1).count() as f64 / for_mask.len().max(1) as f64,
    );

    // **What the set says, in one line**: the width that is cheapest on the natural draw and whether it beat a rule that
    // answers the background and carries nothing. A model that only wins the balanced draw has learned the draw.
    if let Some((width, j, accuracy, better)) = best {
        println!(
            "CATS-END|set oxford-iiit-pet cats|cheapest on the natural draw units {width}|natural J {j:.4}|natural blind J {:.4}|natural accuracy {accuracy:.4}|natural blind {:.4}|beats the blind arm on the natural draw {better}|train cat share {:.4}|held-out cat share {cat_share:.4}|sha {sha}|measured",
            blind * natural.len() as f64,
            1.0 - cat_share,
            train_cats as f64 / (train_cats + train_others).max(1) as f64,
        );
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    /// **`CONFIG` may not quietly stop naming a variable.** The table is the list `CONFIG` prints; this keeps it equal
    /// to the list the binary actually reads. Add an `env::var("X")` and forget the table and this falls; delete a read
    /// and leave the table and this falls; print a default the source does not have and this falls.
    #[test]
    fn config_names_every_variable_the_binary_reads_and_no_others() {
        // The scanner reads this file, so it stops before the tests: they name the variables too.
        let source = include_str!("net.rs");
        let body = source.split("#[cfg(test)]").next().unwrap_or(source);
        let mut read: Vec<&str> = Vec::new();
        for (at, _) in body.match_indices("env::var(\"") {
            let rest = &body[at + "env::var(\"".len()..];
            let end = rest.find('"').expect("a name ends");
            let name = &rest[..end];
            if !read.contains(&name) {
                read.push(name);
            }
        }
        read.sort();
        let mut named: Vec<&str> = READS.iter().map(|(name, _)| *name).collect();
        named.sort();
        assert_eq!(read, named, "READS and the env::var calls disagree");

        // A literal default has to be the one the code falls back to: the same statement, the same text.
        for (name, default) in READS.iter() {
            if matches!(*default, "(unset)" | "(computed)" | "(per path)") {
                continue;
            }
            let at = body.find(&format!("env::var(\"{name}\")")).expect("listed above");
            let statement = &body[at..(at + 240).min(body.len())];
            if *default == "\"\"" {
                assert!(
                    statement.contains("unwrap_or_default()"),
                    "{name} prints an empty default the code does not fall back to"
                );
            } else {
                assert!(
                    statement.contains(default),
                    "{name} prints the default {default} but the code beside it does not"
                );
            }
        }
    }

    use super::*;
    use labeed::net::reaches;

    #[test]
    fn a_problem_that_does_not_reach_does_not_raise_a_weight() {
        let mut net = Net::new(0x5eed);
        let before = net.w2.clone();
        // Nothing can reach this: the output is a hundred away and the longest chain is six moves of three.
        let (found, _, moved, raised) = solve(&mut net, &[2, 3, 0, 0], &[102, 3, 0, 0], 20, 0x5eed, 1.0, STEPS);
        assert!(found.is_none(), "no chain reaches it");
        assert_eq!(raised, 0, "and no move was raised for it");
        assert_eq!(moved, 0.0, "so the weights did not move");
        assert_eq!(net.w2, before, "a problem that did not reach leaves the weights as they were");
        // The distortion: a problem that does reach raises every move of the chain that reached.
        let (found, _, moved, raised) = solve(&mut net, &[2, 3, 0, 0], &[5, 3, 0, 0], 20, 0x5eed, 1.0, STEPS);
        assert!(found.is_some(), "this one is one move away");
        assert!(raised > 0, "a chain that reached raises its moves");
        assert!(moved > 0.0, "and the weights moved");
        assert_ne!(net.w2, before, "which is what learning is here");
    }

    #[test]
    fn the_other_surface_is_the_same_problem_with_two_numbers_exchanged() {
        let problem = Problem { name: "t", input: [2, 3, 0, 0], output: [5, 3, 0, 0] };
        assert_eq!(encode(&problem.input, Surface::Swap), [3, 2, 0, 0], "the first two numbers trade places");
        assert_eq!(encode(&encode(&problem.input, Surface::Swap), Surface::Swap), problem.input, "and the same call brings it back");
        assert_eq!(encode(&problem.input, Surface::Same), problem.input, "the first surface is the problem as it is");
        // **The shift moves the numbers and leaves every difference where it was**, which is what makes it the surface that
        // separates a rule read from the difference from a rule read from the numbers.
        let shifted = encode(&problem.input, Surface::Shift);
        for index in 0..VARS {
            assert_eq!(shifted[index] - problem.input[index], SHIFT);
            assert_eq!(
                (encode(&problem.output, Surface::Shift)[index] - shifted[index]),
                (problem.output[index] - problem.input[index]),
                "the difference to the target is the same on both surfaces"
            );
        }
        // **The rule does not change**: the chain that reaches here reaches there, under the other names. A surface that
        // changed the rule as well would be a different problem and not the same one written twice.
        let rename = |var: usize| match var {
            0 => 1,
            1 => 0,
            other => other,
        };
        let chain = floor_chain(&problem.input, &problem.output, STEPS).expect("one move reaches this");
        let moved: Vec<Action> = chain.iter().map(|one| Action::new(rename(one.var), one.up, one.times)).collect();
        assert!(reaches(
            &moved,
            &encode(&problem.input, Surface::Swap),
            &encode(&problem.output, Surface::Swap)
        ));
        assert!(!reaches(
            &chain,
            &encode(&problem.input, Surface::Swap),
            &encode(&problem.output, Surface::Swap)
        ), "the chain of the first surface does not reach on the second one, so the test is a test");
    }

    #[test]
    fn the_chain_the_floor_walks_is_as_long_as_the_floor_says_and_it_reaches() {
        let (train, _) = set(30);
        for problem in train.iter().take(10) {
            let price = floor(&problem.input, &problem.output, STEPS).expect("every problem has a chain");
            let chain = floor_chain(&problem.input, &problem.output, STEPS).expect("and the chain is walked");
            assert_eq!(chain.len(), price, "{}: the chain is the length the floor charged for", problem.name);
            assert!(reaches(&chain, &problem.input, &problem.output), "{}: and it lands", problem.name);
        }
        // The distortion: a chain that is one move longer than the floor is a chain the walk did not find.
        let problem = Problem { name: "t", input: [2, 3, 0, 0], output: [5, 3, 0, 0] };
        assert_eq!(floor_chain(&problem.input, &problem.output, STEPS).map(|chain| chain.len()), Some(1));
    }

    #[test]
    fn a_state_that_needs_two_moves_is_counted_as_two_answers() {
        let train = vec![
            Problem { name: "a", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
            Problem { name: "b", input: [2, 3, 0, 0], output: [-1, 3, 0, 0] },
            Problem { name: "c", input: [7, 3, 0, 0], output: [8, 3, 0, 0] },
        ];
        let (states, two_or_more, moves, answerable) = ambiguity(&train, STEPS, false);
        // **And the ceiling when the target is read as well**: every problem is then its own state, so nothing is
        // ambiguous - which is the whole reason the target went into the input.
        let (with_states, with_two, with_moves, with_answerable) = ambiguity(&train, STEPS, true);
        assert_eq!(with_moves, moves);
        assert_eq!(with_states, 3, "three problems read with their target are three states");
        assert_eq!(with_two, 0, "and none of them needs two different moves");
        assert_eq!(with_answerable, with_moves, "so every move sits on a state with one answer");
        assert_eq!(moves, 3, "three problems and one move each");
        assert_eq!(states, 2, "two starting states between them");
        assert_eq!(two_or_more, 1, "one of them needs two different moves");
        assert_eq!(answerable, 1, "so only one problem sits on a state with a single answer");
        // The distortion: a counter that read the moves instead of the states would call this three states.
        assert_ne!(states, moves);
    }

    #[test]
    fn the_held_out_problems_are_not_in_the_set() {
        let (train, held) = set(30);
        assert!(train.len() >= 5, "a set and not a problem");
        assert!(held.len() >= 2);
        for problem in &held {
            for worked in &train {
                assert_ne!(
                    (problem.input, problem.output),
                    (worked.input, worked.output),
                    "{} is in the set as well as held out, so it measures nothing",
                    problem.name
                );
            }
        }
        // The distortion: the set is ordered, the named naturals first and the made ones after them.
        assert!(train[0].name.starts_with('n'));
        assert!(train[5].name.starts_with('z'));
        assert_eq!(train.len(), 30, "the set is as long as it was asked for");
    }

    #[test]
    fn the_curriculum_is_naturals_first_and_integers_after() {
        let naturals = natural_set(12);
        let integers = integer_set(12);
        assert_eq!(naturals.len(), 12, "the first stage is as long as it was asked for");
        assert_eq!(integers.len(), 12, "and so is the second");
        // The distortion: every natural answer is a number the naturals already had, and every integer answer is not.
        for problem in &naturals {
            assert!(
                problem.input.iter().all(|value| *value >= 0) && problem.output.iter().all(|value| *value >= 0),
                "{} goes below zero, so it is an integer problem wearing the natural set's name",
                problem.name
            );
        }
        for problem in &integers {
            assert!(
                problem.output.iter().any(|value| *value < 0),
                "{} does not cross zero, so the second stage is not the integers",
                problem.name
            );
        }
        // And no problem is in both stages, so the second stage is not the first one again.
        for one in &naturals {
            for two in &integers {
                assert_ne!((one.input, one.output), (two.input, two.output), "{} is in both stages", one.name);
            }
        }
        // **A set does not count the same answer twice**: two problems with one input and one output are one problem.
        for (index, one) in naturals.iter().enumerate() {
            for other in &naturals[index + 1..] {
                assert_ne!((one.input, one.output), (other.input, other.output), "{} and {} are one problem", one.name, other.name);
            }
        }
        for (index, one) in integers.iter().enumerate() {
            for other in &integers[index + 1..] {
                assert_ne!((one.input, one.output), (other.input, other.output), "{} and {} are one problem", one.name, other.name);
            }
        }
    }

    #[test]
    fn the_second_stage_starts_from_where_the_first_one_ended() {
        // **The weights file is the carrier**: the second stage starts from what the first one saved, so a file that does
        // not load back as the same model is a second stage that starts somewhere else.
        let path = std::env::temp_dir().join(format!("labeed-curriculum-{}.bin", std::process::id()));
        let mut net = Net::new(0x5eed);
        let before = net.learned_norm();
        net.learn(&[2, 3, 0, 0], &[5, 3, 0, 0], 0, &Action::new(0, true, 3), 1.0);
        let ended = net.learned_norm();
        assert!(ended > before, "the lesson moved the second layer: {before} -> {ended}");
        net.save(&path).expect("save");
        let loaded = Net::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        // The distortion: a second stage that started anywhere else would be a second run and not the same model. The
        // file carries the model to within its own quantisation - the numbers are stored in the bytes it costs, so the
        // loaded norm is the ended one and not the one it was before the lesson.
        // **How far the file is from the model it saved**, number by number: the weights are stored in the bytes the
        // model costs, so the loaded model is the saved one to within this error and no closer. The tolerance in the two
        // assertions below is that error and not a phrase, and it is printed.
        let mine = net.each();
        let theirs = loaded.each();
        let worst = mine.iter().zip(theirs.iter()).map(|(one, two)| (one - two).abs()).fold(0.0f64, f64::max);
        let reach = worst * (mine.len() as f64).sqrt();
        println!("the file returns {} numbers to within {worst:.6} each, {reach:.6} on the norm", mine.len());
        assert!(
            (loaded.learned_norm() - ended).abs() <= reach,
            "the second stage starts at {} and the first ended at {ended} (it was {before} before the lesson)",
            loaded.learned_norm()
        );
        assert!(
            (loaded.norm() - net.norm()).abs() <= reach,
            "the whole model is the one that was saved: {} against {}",
            loaded.norm(),
            net.norm()
        );
        assert_eq!(loaded.bytes(), net.bytes(), "and it costs what it cost");
    }

    #[test]
    fn the_distance_is_what_a_move_is_judged_by() {
        let output = [5, 3, 0, 0];
        assert_eq!(distance(&[2, 3, 0, 0], &output), 3, "three to go on the first variable");
        assert_eq!(distance(&output, &output), 0, "nothing left to go");
        // The distortion: a move towards the output lowers the distance and a move away raises it, which is the whole
        // signal the weights move by.
        let closer = run(&[Action::new(0, true, 1)], &[2, 3, 0, 0]);
        let further = run(&[Action::new(0, false, 1)], &[2, 3, 0, 0]);
        assert!(distance(&closer, &output) < distance(&[2, 3, 0, 0], &output));
        assert!(distance(&further, &output) > distance(&[2, 3, 0, 0], &output));
    }

    #[test]
    fn a_window_reads_a_level_a_channel_a_pixel_in_the_order_it_is_read() {
        // A black image with one white pixel in the middle: that pixel's six bits are the only ones set.
        let side = 7usize;
        let middle = side / 2;
        let mut pixels = vec![0u8; side * side * CHANNELS];
        for channel in 0..CHANNELS {
            pixels[(middle * side + middle) * CHANNELS + channel] = 255;
        }
        let image = Pixels { width: side, height: side, channels: CHANNELS, pixels };
        let window = window_at(&image, middle, middle, side);
        let bit = (middle * side + middle) * PIXEL;
        for at in 0..labeed::net::bits(&[side, side]) {
            let set = (window.words[at / 64] >> (at % 64)) & 1 == 1;
            assert_eq!(set, (bit..bit + PIXEL).contains(&at), "bit {at} is the pixel it says it is");
        }
        // **Two readings of one channel and not a code**: a pixel between the levels sets the lower bit of every channel
        // and not the upper one, so the pair a channel enters as is `01` and never `10`.
        let grey = vec![100u8; side * side * CHANNELS];
        let image = Pixels { width: side, height: side, channels: CHANNELS, pixels: grey };
        let window = window_at(&image, middle, middle, side);
        let mut set: Vec<usize> = (0..labeed::net::bits(&[side, side]))
            .filter(|at| (window.words[at / 64] >> (at % 64)) & 1 == 1)
            .collect();
        set.sort_unstable();
        let expected: Vec<usize> = (0..side * side)
            .flat_map(|pixel| (0..CHANNELS).map(move |channel| pixel * PIXEL + channel * LEVELS))
            .collect();
        assert_eq!(set, expected, "every channel sets its lower level and none its upper one");
    }

    #[test]
    fn the_same_filter_costs_the_same_on_a_wider_window() {
        // **The sharing, as a number**: the model's price is the filter's and not the window's.
        let small = WindowNet::new(2, 1, 0x5eed);
        let wide = WindowNet::new(2, 1, 0x5eed);
        assert_eq!(small.bytes(), wide.bytes(), "two units are two units whatever they read");
        assert_eq!(small.params(), 2 * FILTER + 2 + 2 * ANSWERS + ANSWERS, "the filter, the biases and the head");
        assert!(WindowNet::places(&[15, 15], 1) > WindowNet::places(&[7, 7], 1), "a wider window is more readings of the same filter");
        assert_eq!(WindowNet::places(&[7, 7], 1), (7 - PATCH + 1) * (7 - PATCH + 1));
        // The distortion: a model that read the window whole would cost its area, which is the thing this replaces.
        let whole = 2 * labeed::net::bits(&[15, 15]) + 2 + 2 * ANSWERS + ANSWERS;
        assert!(whole > 10 * small.params(), "the window read whole is more than ten times the filter's price");
    }

    #[test]
    fn a_pnm_with_a_comment_in_its_header_is_read() {
        let path = std::env::temp_dir().join("labeed-header-test.ppm");
        let mut bytes = b"P6\n#CREATOR: a comment\n2 1\n255\n".to_vec();
        bytes.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        std::fs::write(&path, &bytes).expect("a file to write");
        let read = pnm(&path).expect("a PNM");
        assert_eq!((read.width, read.height, read.channels), (2, 1, 3));
        assert_eq!(read.at(0, 1, 2), 6, "the last channel of the last pixel");
        assert!(pnm(&path.with_extension("nope")).is_none(), "a file that is not there is not a PNM");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_window_net_learns_an_answer_that_is_in_its_window() {
        // The answer is a patch of the window, so there is something to learn and the test says whether the step works.
        let side = 7usize;
        let mut window = Window::new(side);
        for bit in 0..PIXEL * 3 {
            window.set((side + 1) * PIXEL + bit);
        }
        let answer = 1;
        let mut net = WindowNet::new(2, 1, 0x5eed);
        let before = net.share_of(&window)[answer];
        for _ in 0..200 {
            net.learn(&window, answer, 0.5);
        }
        let after = net.share_of(&window)[answer];
        assert!(after > before, "the right answer's share rises: {before} -> {after}");
        assert!(after > 0.9, "and it rises to a confident answer, not to a coin: {after}");
        // The distortion: the byte is the model that is carried, so the answer has to survive being written down.
        net.quantise();
        assert_eq!(net.guess(&window), answer, "and the byte-quantised model still says it");
    }
}

#[cfg(test)]
mod order {
    use super::ranked_by_count;
    use std::collections::HashMap;

    /// **A tie is not a draw.** The same counts, built a hundred times over, have to come back in the same order: the
    /// map's order is drawn per process, and a top move that follows that draw is a number two runs cannot be compared
    /// on. The id breaks the tie, so the line is a function of the counts and of nothing else.
    #[test]
    fn a_tie_is_broken_by_the_id_and_not_by_the_hash_draw() {
        let mut seen = Vec::new();
        for _ in 0..100 {
            let mut right: HashMap<usize, usize> = HashMap::new();
            right.insert(9, 3);
            right.insert(5, 3);
            right.insert(2, 1);
            seen.push(ranked_by_count(&right));
        }
        assert!(
            seen.windows(2).all(|pair| pair[0] == pair[1]),
            "the order moved with the hash draw: {seen:?}"
        );
        assert_eq!(seen[0], vec![(5, 3), (9, 3), (2, 1)], "the tie is broken by the id and not by the draw");
    }
}
