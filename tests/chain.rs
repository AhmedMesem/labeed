//! **The chain and the search held by tests that fail when the thing they test is distorted.**
//!
//! Every function that enters the judgement - naming a step, running a chain, costing it, deciding whether it reaches -
//! has a test here, and each test is written so that changing the thing it holds turns it red.

use labeed::chain::{Op, SLOT_BITS, State, VARS, cost, reaches, run, step, with_step};

/// The chain `x[0] *= 3; x[1] *= 3` on `[2, 3, 0, 0]`, built by naming its two steps.
fn times_three() -> State {
    let mut state: State = 0;
    state = with_step(state, 0, labeed::chain::Step { op: Op::Mul, a: 0, b: 3, c: 3 });
    with_step(state, 1, labeed::chain::Step { op: Op::Mul, a: 1, b: 3, c: 3 })
}

#[test]
fn a_chain_reaches_only_when_running_it_lands_on_the_output() {
    let input: [i64; VARS] = [2, 3, 0, 0];
    let output: [i64; VARS] = [6, 9, 0, 0];
    assert_eq!(run(times_three(), &input), output, "the chain multiplies both numbers by three");
    assert!(reaches(times_three(), &input, &output));
    // The distortion: an output one off is not reached, so `reaches` cannot be a yes that never says no.
    let near: [i64; VARS] = [6, 8, 0, 0];
    assert!(!reaches(times_three(), &input, &near), "a chain one off does not reach");
}

#[test]
fn a_step_survives_the_bits_and_slots_do_not_bleed() {
    let mut state: State = 0;
    state = with_step(state, 2, labeed::chain::Step { op: Op::Sub, a: 3, b: 1, c: 1 });
    state = with_step(state, 4, labeed::chain::Step { op: Op::Swap, a: 2, b: 0, c: 0 });
    let second = step(state, 2);
    assert_eq!((second.op, second.a, second.b, second.c), (Op::Sub, 3, 1, 1), "slot two holds what was written to it");
    let fourth = step(state, 4);
    assert_eq!((fourth.op, fourth.a, fourth.b), (Op::Swap, 2, 0), "slot four holds what was written to it");
    assert_eq!(step(state, 0).op, Op::Nop, "a slot never written is empty");
    assert_eq!(step(state, 1).op, Op::Nop, "writing one slot does not fill its neighbour");
}

#[test]
fn the_eighth_operation_value_is_an_empty_slot_and_not_a_panic() {
    // Three bits name eight values and there are seven operations: the last one must be a `Nop`.
    let state: State = 7u64 << (5 * SLOT_BITS);
    assert_eq!(step(state, 5).op, Op::Nop);
    assert_eq!(cost(state), (0, 0), "an empty slot costs nothing");
}

#[test]
fn cost_counts_steps_and_the_variables_they_name() {
    // **A constant is not a variable**: `x[0] *= 3` names the variable it multiplies and the number three, and the number
    // is not counted.
    assert_eq!(cost(times_three()), (2, 2), "two steps, one variable each");
    let input: [i64; VARS] = [2, 3, 0, 0];
    let mut doubled: State = 0;
    doubled = with_step(doubled, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 0, c: 0 });
    assert_eq!(run(doubled, &input)[0], 4);
    assert_eq!(cost(doubled), (1, 1), "a step that adds a variable to itself names one variable");
    // The distortion: two steps are not one, and a chain that names two variables does not cost one.
    assert_ne!(cost(times_three()), (1, 1));
    assert_ne!(cost(doubled), (1, 2));
    // And the step that names two variables costs two, so the count is not one for everything.
    let mut pair: State = 0;
    pair = with_step(pair, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 1, c: 1 });
    assert_eq!(cost(pair), (1, 2), "a step that adds one variable to another names two");
}

#[test]
fn a_longer_chain_that_reaches_is_not_better_than_a_shorter_one() {
    let input: [i64; VARS] = [2, 3, 0, 0];
    let output: [i64; VARS] = [6, 9, 0, 0];
    let mut long: State = 0;
    long = with_step(long, 0, labeed::chain::Step { op: Op::Inc, a: 0, b: 1, c: 1 });
    long = with_step(long, 1, labeed::chain::Step { op: Op::Add, a: 0, b: 0, c: 0 });
    long = with_step(long, 2, labeed::chain::Step { op: Op::Add, a: 1, b: 0, c: 0 });
    assert!(reaches(long, &input, &output), "three steps also reach the output");
    assert!(cost(times_three()) < cost(long), "two steps beat three, so the measure is not the number of bits");
}

#[test]
fn a_constant_costs_nothing_and_the_step_that_reads_one_names_one_variable() {
    let mut state: State = 0;
    let input: [i64; VARS] = [2, 3, 0, 0];
    // `x[0] *= 3`: one variable, one constant, one step.
    state = with_step(state, 0, labeed::chain::Step { op: Op::Mul, a: 0, b: 3, c: 3 });
    assert_eq!(run(state, &input)[0], 6);
    assert_eq!(cost(state), (1, 1), "multiplying a variable by a constant names one variable");
    // `x[2] = 0`: setting a variable to a constant is the same shape.
    let mut set: State = 0;
    set = with_step(set, 0, labeed::chain::Step { op: Op::Set, a: 2, b: 0, c: 0 });
    assert_eq!(cost(set), (1, 1));
    // `x[0] += 1` and `x[0] += x[1]` differ by one variable, and that is the whole difference.
    let mut inc: State = 0;
    inc = with_step(inc, 0, labeed::chain::Step { op: Op::Inc, a: 0, b: 1, c: 1 });
    let mut add: State = 0;
    add = with_step(add, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 1, c: 1 });
    assert_eq!(cost(inc), (1, 1));
    assert_eq!(cost(add), (1, 2));
    assert_ne!(cost(inc), cost(add), "the two are not the same price");
}

#[test]
fn a_composed_pair_is_one_step_and_the_same_pair_reversed_is_not() {
    let mut state: State = 0;
    // `x[0] -= x[1]` then `x[1] <-> x[0]`, in the first two slots.
    state = with_step(state, 0, labeed::chain::Step { op: Op::Sub, a: 0, b: 1, c: 1 });
    state = with_step(state, 1, labeed::chain::Step { op: Op::Swap, a: 1, b: 0, c: 0 });
    let sub = labeed::chain::rule_index(&labeed::chain::step(state, 0)).expect("a rule");
    let swap = labeed::chain::rule_index(&labeed::chain::step(state, 1)).expect("a rule");
    assert_eq!(labeed::chain::cost_with(state, &[]), (2, 2), "two rules, two variables, before any composition");
    assert_eq!(labeed::chain::cost_with(state, &[(sub, swap)]), (1, 2), "the pair is one rule and the same variables");
    // The distortions: the pair the other way round is a different rule, and a pair that is not this one changes nothing.
    assert_eq!(labeed::chain::cost_with(state, &[(swap, sub)]), (2, 2), "the same two rules reversed are not this rule");
    assert_eq!(labeed::chain::cost_with(state, &[(sub, sub)]), (2, 2), "a pair the chain does not hold composes nothing");
    // And the two rules do not have to sit in neighbouring slots: an empty slot is nothing.
    let mut spread: State = 0;
    spread = with_step(spread, 0, labeed::chain::Step { op: Op::Sub, a: 0, b: 1, c: 1 });
    spread = with_step(spread, 3, labeed::chain::Step { op: Op::Swap, a: 1, b: 0, c: 0 });
    assert_eq!(labeed::chain::cost_with(spread, &[(sub, swap)]), (1, 2), "the rules are in order, the empty slots are nothing");
    // **The variables are a set and not a sum**: a variable two steps both name is one variable.
    let mut pair: State = 0;
    pair = with_step(pair, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 1, c: 1 });
    pair = with_step(pair, 1, labeed::chain::Step { op: Op::Add, a: 1, b: 2, c: 1 });
    assert_eq!(cost(pair), (2, 3), "the chain touches x0, x1 and x2, which is three variables and not four");
    assert_ne!(cost(pair), (2, 4));
}

#[test]
fn a_constant_names_one_variable_and_a_step_that_names_two_costs_two() {
    let mut state: State = 0;
    state = with_step(state, 0, labeed::chain::Step { op: Op::Mul, a: 0, b: 3, c: 3 });
    assert_eq!(labeed::chain::named(&labeed::chain::step(state, 0)), 1);
    let mut add: State = 0;
    add = with_step(add, 0, labeed::chain::Step { op: Op::Add, a: 0, b: 1, c: 1 });
    assert_eq!(labeed::chain::named(&labeed::chain::step(add, 0)), 2);
    let mut same: State = 0;
    same = with_step(same, 0, labeed::chain::Step { op: Op::Add, a: 1, b: 1, c: 1 });
    assert_eq!(labeed::chain::named(&labeed::chain::step(same, 0)), 1, "a step that adds a variable to itself names one");
    assert_eq!(labeed::chain::named(&labeed::chain::step(0, 0)), 0, "an empty slot names none");
}
