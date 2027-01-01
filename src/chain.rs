//! **A library of rules, and a chain of them that turns one value into another.**
//!
//! The model has no training stage. A rule is a small step - add one variable to another, multiply a variable by a
//! constant, set a variable, swap two - and a **chain** is a sequence of them. The search flips bits of the chain, runs
//! it on the input, and keeps a chain only if running it reaches the output. **The measure is the number of steps and the
//! number of variables**, not bits: a chain that reaches the output in fewer steps with fewer variables is the better
//! chain, and a chain that does not reach it is not a chain at all.
//!
//! What is kept is the chain itself: the library of chains grows, so the next problem can start from a chain that already
//! reaches something instead of from an empty one. That growth is the only thing in the tree that deserves the word
//! training.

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
