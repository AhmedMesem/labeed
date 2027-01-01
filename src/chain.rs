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
///
/// **A constant is not a variable.** `x[0] *= 3` names one variable and the number three, so it costs one and not two;
/// `Inc`, `Mul` and `Set` read their constant from the field `b` and never name a second variable. `Add`, `Sub` and `Swap`
/// name two, or one when they name the same variable twice.
pub fn cost(state: State) -> (usize, usize) {
    let mut steps = 0usize;
    let mut names: Vec<usize> = Vec::new();
    for index in 0..SLOTS {
        let step = step(state, index);
        if step.op == Op::Nop {
            continue;
        }
        steps += 1;
        collect(&mut names, &step);
    }
    (steps, names.len())
}

/// **The variables a step names**: one for the steps that read a constant, two for the steps that name two variables, and
/// one when a step names the same variable twice.
pub fn names(step: &Step) -> Vec<usize> {
    match step.op {
        Op::Nop => Vec::new(),
        Op::Inc | Op::Mul | Op::Set => vec![step.a],
        Op::Add | Op::Sub | Op::Swap => {
            if step.a == step.b {
                vec![step.a]
            } else {
                vec![step.a, step.b]
            }
        }
    }
}

/// **Adding a step's variables to the set the chain touches.** A variable two steps both name is one variable and not
/// two: the measure is how many variables the chain touches, and touching one twice is touching one.
fn collect(names: &mut Vec<usize>, step: &Step) {
    for name in self::names(step) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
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
/// variable, two for the second. A field of zero is an empty slot and never a rule, so the six real operations start at
/// one - the position they hold in `OPS`.
pub fn rule_field(at: usize) -> u64 {
    let op = at / (VARS * VARS) + 1;
    let a = (at / VARS) % VARS;
    let b = at % VARS;
    (op as u64) | ((a as u64) << 3) | ((b as u64) << 5)
}

/// The rule a field names, or `None` when the field is an empty slot.
pub fn field_rule(field: u64) -> Option<usize> {
    let bits = (field & 0b111) as usize;
    if bits == 0 || bits > 6 {
        return None;
    }
    let a = ((field >> 3) & 0b11) as usize;
    let b = ((field >> 5) & 0b11) as usize;
    Some(((bits - 1) * VARS + a) * VARS + b)
}

/// **The rule a step is, as an index**, or `None` when the slot is empty. Two slots holding the same operation over the
/// same variables are the same rule, which is why a policy says which rule and not which slot.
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

/// The step a rule is, as a slot holds it. `c` is `b`, which is what `Inc`, `Mul` and `Set` read their constant from.
pub fn rule_step(at: usize) -> Step {
    let field = rule_field(at);
    let bits = (field & 0b111) as usize;
    let a = ((field >> 3) & 0b11) as usize;
    let b = ((field >> 5) & 0b11) as usize;
    Step { op: OPS[bits], a, b, c: b as i64 }
}

/// **What a chain costs when some of its steps have become one rule.** A composed rule is two steps the transformer has
/// learned to see as one: a slot holding the first and the slot after it holding the second are counted as one step, and
/// the variables are the ones the two name together. Every other step counts as it did.
pub fn cost_with(state: State, composed: &[(usize, usize)]) -> (usize, usize) {
    // **The chain as the rules it runs**, in order and with the empty slots left out: an empty slot is nothing, and the
    // two rules of a composed step are next to each other in the chain and not necessarily in neighbouring slots.
    let mut chain: Vec<Step> = Vec::new();
    for index in 0..SLOTS {
        let held = step(state, index);
        if held.op != Op::Nop {
            chain.push(held);
        }
    }
    let mut steps = 0usize;
    let mut names: Vec<usize> = Vec::new();
    let mut index = 0usize;
    while index < chain.len() {
        let held = chain[index];
        let first = rule_index(&held);
        if index + 1 < chain.len() {
            let next = chain[index + 1];
            let second = rule_index(&next);
            let joined = first.zip(second).filter(|(first, second)| composed.contains(&(*first, *second)));
            if joined.is_some() {
                // **Two steps, one rule.** The pair counts once and the variables are the ones the two name together.
                steps += 1;
                collect(&mut names, &held);
                collect(&mut names, &next);
                index += 2;
                continue;
            }
        }
        steps += 1;
        collect(&mut names, &held);
        index += 1;
    }
    (steps, names.len())
}

/// The variables a step names: one for the steps that read a constant, two for the steps that name two variables, and one
/// when a step names the same variable twice.
pub fn named(step: &Step) -> usize {
    names(step).len()
}
