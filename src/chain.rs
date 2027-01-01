//! **A weight on every rule, and a chain of them that turns one value into another.**
//!
//! The model has no training stage. A rule is a small step - add one variable to another, subtract one from another, add
//! a constant, multiply by a constant, set a variable, swap two - and a **chain** is a sequence of them. The search flips
//! bits of the chain, runs it on the input, and keeps a chain only if running it reaches the output. **The measure is the
//! number of steps and the number of variables**, not bits: a chain that reaches the output in fewer steps with fewer
//! variables is the better chain, and a chain that does not reach it is not a chain at all.
//!
//! **The only state that outlives a problem is a weight on a rule.** There is no table, no file and no second structure:
//! a chain that reaches raises the weight of the rules it used, the weights decide how long a chain the next problem
//! looks for, and that is the whole of what learning means here. It happens while the search runs and not in a stage.

/// The variables a chain works on. Four is enough to say a shape and small enough to search.
pub const VARS: usize = 4;

/// The steps a chain may have. A chain that needs more than this is a chain this search cannot state.
pub const SLOTS: usize = 6;

/// Bits a slot: three for the operation, two for the first variable, two for the second.
pub const SLOT_BITS: usize = 7;

/// The state is the chain: `SLOTS` slots of `SLOT_BITS` bits.
pub type State = u64;

/// **The operations a rule may be.** Every one of them is a step a person would write down, and none of them is a table:
/// the rule names variables and a constant and does arithmetic on them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    /// `x[a] += x[b]`
    Add,
    /// `x[a] -= x[b]`
    Sub,
    /// `x[a] += c`
    Inc,
    /// `x[a] *= c`
    Mul,
    /// `x[a] = c`
    Set,
    /// `x[a], x[b] = x[b], x[a]`
    Swap,
    /// Nothing: the slot is empty.
    Nop,
}

/// The operations in the order their three bits name them. **Nothing comes first**: a slot whose bits are all zero is an
/// empty slot, so the state of all zeros is the empty chain and not six rules that happen to add zero.
pub const OPS: [Op; 7] = [Op::Nop, Op::Add, Op::Sub, Op::Inc, Op::Mul, Op::Set, Op::Swap];

/// One slot of a chain.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Step {
    pub op: Op,
    pub a: usize,
    pub b: usize,
    /// The constant `Inc`, `Mul` and `Set` use, as `b` read as a small number: `0..=3`. `Sub` does not use it.
    pub c: i64,
}

/// The step slot `index` carries.
pub fn step(state: State, index: usize) -> Step {
    let field = (state >> (index * SLOT_BITS)) & ((1 << SLOT_BITS) - 1);
    // Three bits name seven operations; the eighth value is the empty slot too, so neither end of the range can panic.
    let bits = (field & 0b111) as usize;
    let op = if bits < OPS.len() { OPS[bits] } else { Op::Nop };
    let a = ((field >> 3) & 0b11) as usize;
    let b = ((field >> 5) & 0b11) as usize;
    Step { op, a, b, c: b as i64 }
}

/// The state with slot `index` replaced.
pub fn with_step(state: State, index: usize, step: Step) -> State {
    let field = (OPS.iter().position(|op| *op == step.op).unwrap_or(0) as u64)
        | ((step.a as u64) << 3)
        | ((step.b as u64) << 5);
    (state & !(((1 << SLOT_BITS) - 1) << (index * SLOT_BITS))) | (field << (index * SLOT_BITS))
}

/// **What a chain costs**: the steps that are not `Nop`, and the variables those steps name. A `Nop` is an empty slot and
/// costs nothing, so a shorter chain is cheaper and the search has a reason to end one.
pub fn cost(state: State) -> (usize, usize) {
    let mut steps = 0usize;
    let mut vars = 0usize;
    for index in 0..SLOTS {
        let step = step(state, index);
        if step.op == Op::Nop {
            continue;
        }
        steps += 1;
        let mut named = [step.a, step.b];
        named.sort_unstable();
        vars += if named[0] == named[1] { 1 } else { 2 };
    }
    (steps, vars)
}

/// **Running the chain.** The input is copied into the variables, the steps run in order, and what comes out is the
/// result: a chain is a chain because this returns the output, and not because a line says so.
pub fn run(state: State, input: &[i64; VARS]) -> [i64; VARS] {
    let mut x = *input;
    for index in 0..SLOTS {
        let step = step(state, index);
        match step.op {
            Op::Add => x[step.a] = x[step.a].wrapping_add(x[step.b]),
            Op::Sub => x[step.a] = x[step.a].wrapping_sub(x[step.b]),
            Op::Inc => x[step.a] = x[step.a].wrapping_add(step.c),
            Op::Mul => x[step.a] = x[step.a].wrapping_mul(step.c),
            Op::Set => x[step.a] = step.c,
            Op::Swap => x.swap(step.a, step.b),
            Op::Nop => {}
        }
    }
    x
}

/// **Whether the chain reaches the output**, by running it and comparing every variable.
pub fn reaches(state: State, input: &[i64; VARS], output: &[i64; VARS]) -> bool {
    run(state, input) == *output
}

/// **How many rules there are**: an operation that names two variables, over four variables. `Nop` is not a rule.
pub const RULES: usize = 6 * VARS * VARS;

/// **The seven bits a rule is written as**, in the same layout a slot uses: three for the operation, two for the first
/// variable, two for the second.
pub fn rule_field(at: usize) -> u64 {
    // The rule's operation is `OPS`'s position for it, and `Nop` holds position zero, so the six real operations start at
    // one: a field of zero is an empty slot and never a rule.
    let op = at / (VARS * VARS) + 1;
    let a = (at / VARS) % VARS;
    let b = at % VARS;
    (op as u64) | ((a as u64) << 3) | ((b as u64) << 5)
}

/// **The rule a step is, as an index into the weights**, or `None` when the slot is empty. Two slots holding the same
/// operation over the same variables are the same rule, which is why the weights are indexed by the rule and not by the
/// slot: what is learned about `x[0] *= x[3]` is learned wherever it appears in a chain.
pub fn rule_index(step: &Step) -> Option<usize> {
    let op = match step.op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Inc => 2,
        Op::Mul => 3,
        Op::Set => 4,
        Op::Swap => 5,
        Op::Nop => return None,
    };
    Some((op * VARS + step.a) * VARS + step.b)
}

/// **The only thing this tree keeps between problems: a weight on a rule.** There is no table of counts, no file and no
/// second structure - the weights are the memory. The search reads them to choose a rule and writes them when a chain
/// reaches, and that is the whole of what learning means here.
#[derive(Clone, PartialEq, Debug)]
pub struct Weights {
    pub w: [f64; RULES],
}

impl Weights {
    /// Nothing learned yet: every rule weighs the same, so the search has no preference to follow.
    pub fn new() -> Weights {
        Weights { w: [0.0; RULES] }
    }

    /// The weight a step's rule carries. An empty slot has no rule and weighs nothing.
    pub fn get(&self, step: &Step) -> f64 {
        rule_index(step).map(|at| self.w[at]).unwrap_or(0.0)
    }

    /// **What learning is here**: every rule a reaching chain used gains one. It happens while the search runs and not
    /// in a stage of its own, and it is the only write the search makes to anything that outlives a problem.
    pub fn strengthen(&mut self, chain: State) -> usize {
        let mut raised = 0;
        for index in 0..SLOTS {
            let step = step(chain, index);
            if let Some(at) = rule_index(&step) {
                self.w[at] += 1.0;
                raised += 1;
            }
        }
        raised
    }

    /// What the weights hold together, so a run can say whether anything was learned at all.
    pub fn total(&self) -> f64 {
        self.w.iter().sum()
    }
}

impl Default for Weights {
    fn default() -> Weights {
        Weights::new()
    }
}

/// **The flips to try first, and this is where a weight enters the search.** A bit is scored by the heaviest rule whose
/// field contains it, so the bits of the heaviest rule come first and a slot fills toward the rule the tree has learned.
/// A weight nobody raised scores nothing, and then the order is the plain order of the bits.
pub fn preferred(free: &[u8], weights: &Weights) -> Vec<u8> {
    let mut ordered: Vec<(f64, u8)> = free
        .iter()
        .map(|bit| {
            let position = (*bit as usize) % SLOT_BITS;
            let mut score = 0.0f64;
            for (at, weight) in weights.w.iter().enumerate() {
                if *weight > score && (rule_field(at) >> position) & 1 == 1 {
                    score = *weight;
                }
            }
            (score, *bit)
        })
        .collect();
    ordered.sort_by(|left, right| {
        right
            .0
            .partial_cmp(&left.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.1.cmp(&right.1))
    });
    ordered.into_iter().map(|(_, bit)| bit).collect()
}

/// **How long a chain the tree looks for**, and this is where a weight enters the search: the search builds chains as
/// long as the longest chain the weights describe, so a tree that has learned a chain of three rules searches chains of
/// three rules and not of six. A fresh tree has no weights and searches every slot it has.
pub fn slots(weights: &Weights) -> usize {
    let learned = weights.w.iter().filter(|weight| **weight > 0.0).count();
    if learned == 0 { SLOTS } else { learned.min(SLOTS) }
}
