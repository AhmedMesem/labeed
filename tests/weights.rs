//! **The weights held by tests that fail when the thing they hold is distorted.**
//!
//! A weight is the only state this tree keeps between problems, so every function that reads or writes one is tested
//! here: naming a rule, weighting a chain, deciding how long a chain the search looks for, and the order a weight puts
//! the bits in.

use labeed::chain::{
    Op, RULES, SLOTS, State, VARS, Weights, preferred, rule_field, rule_index, slots, step, with_step,
};

/// The chain `x[0] *= 3; x[1] += x[0]`, the chain the search settles on.
fn answer() -> State {
    let mut state: State = 0;
    state = with_step(state, 0, labeed::chain::Step { op: Op::Mul, a: 0, b: 3, c: 3 });
    with_step(state, 1, labeed::chain::Step { op: Op::Add, a: 1, b: 0, c: 0 })
}

/// The chain `x[0] += 1; x[0] += x[0]`, which shares one rule with `answer` and shares nothing else.
fn other() -> State {
    let mut state: State = 0;
    state = with_step(state, 0, labeed::chain::Step { op: Op::Inc, a: 0, b: 1, c: 1 });
    with_step(state, 1, labeed::chain::Step { op: Op::Add, a: 0, b: 0, c: 0 })
}

#[test]
fn every_rule_has_one_index_and_its_field_reads_back_as_it() {
    let mut seen = Vec::new();
    for at in 0..RULES {
        let field = rule_field(at);
        let op = match field & 0b111 {
            1 => Op::Add,
            2 => Op::Sub,
            3 => Op::Inc,
            4 => Op::Mul,
            5 => Op::Set,
            6 => Op::Swap,
            other => panic!("a rule's field named operation {other}, which is not a rule"),
        };
        let held = labeed::chain::Step {
            op,
            a: ((field >> 3) & 0b11) as usize,
            b: ((field >> 5) & 0b11) as usize,
            c: ((field >> 5) & 0b11) as i64,
        };
        assert_eq!(rule_index(&held), Some(at), "the field of rule {at} reads back as rule {at}");
        seen.push(at);
    }
    assert_eq!(seen.len(), RULES);
    assert_eq!(RULES, 6 * VARS * VARS, "six operations over four variables twice");
    // The distortion: a field of zero is an empty slot and not rule zero, so the two cannot be the same value.
    assert_ne!(rule_field(0), 0, "the first rule's field is not the empty slot's field");
}

#[test]
fn an_empty_slot_is_not_a_rule_and_weighs_nothing() {
    let state: State = 0;
    assert_eq!(step(state, 0).op, Op::Nop);
    assert_eq!(rule_index(&step(state, 0)), None);
    let weights = Weights::new();
    assert_eq!(weights.get(&step(state, 0)), 0.0);
    assert_eq!(weights.total(), 0.0);
}

#[test]
fn strengthening_raises_the_rules_the_chain_used_and_leaves_the_rest_alone() {
    let mut weights = Weights::new();
    let raised = weights.strengthen(answer());
    assert_eq!(raised, 2, "the chain has two rules");
    assert_eq!(weights.total(), 2.0);
    assert_eq!(weights.get(&step(answer(), 0)), 1.0);
    assert_eq!(weights.get(&step(answer(), 1)), 1.0);
    // The distortion: a rule the chain never used must not have been raised by it.
    assert_eq!(weights.get(&step(other(), 0)), 0.0, "a rule outside the chain stays where it was");
    // And strengthening the other chain raises its rules and not the first chain's.
    weights.strengthen(other());
    assert_eq!(weights.get(&step(other(), 0)), 1.0);
    assert_eq!(weights.get(&step(answer(), 0)), 1.0, "the first chain's rules were not raised twice");
}

#[test]
fn the_weights_decide_how_long_a_chain_the_search_looks_for() {
    let fresh = Weights::new();
    assert_eq!(slots(&fresh), SLOTS, "a tree that learned nothing searches every slot it has");
    let mut taught = Weights::new();
    taught.strengthen(answer());
    assert_eq!(slots(&taught), 2, "a tree that learned a chain of two rules looks for chains of two");
    let mut more = Weights::new();
    more.strengthen(answer());
    more.strengthen(other());
    assert_eq!(slots(&more), 4, "four rules have a weight on them");
    assert!(slots(&more) < SLOTS, "and that is shorter than the six a fresh tree searches");
}

#[test]
fn a_heavier_rule_puts_its_bits_first() {
    let mut weights = Weights::new();
    let mul = rule_index(&step(answer(), 0)).expect("a rule");
    weights.w[mul] = 5.0;
    let free: Vec<u8> = (0..(SLOTS * 7) as u8).collect();
    let ordered = preferred(&free, &weights);
    assert_eq!(ordered.len(), free.len(), "every free bit is still tried, the order is what changed");
    let field = rule_field(mul);
    let lowest = (0..7).find(|position| (field >> position) & 1 == 1).expect("a rule sets a bit");
    let first = ordered[0] as usize;
    assert_eq!(first, lowest, "the heaviest rule's lowest bit comes first");
    assert_ne!((field >> (first % 7)) & 1, 0, "and that bit belongs to the heaviest rule");
    // The distortion: move the weight to another rule and the order moves with it.
    let mut moved = Weights::new();
    let add = rule_index(&step(other(), 0)).expect("a rule");
    moved.w[add] = 5.0;
    let other_order = preferred(&free, &moved);
    assert_ne!(other_order, ordered, "a weight on another rule puts other bits first");
}
