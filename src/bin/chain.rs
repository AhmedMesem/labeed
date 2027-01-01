//! **The search: a transformer says which rule, the chain is built from those rules, and the transformer learns.**
//!
//! The measure is steps and variables and not bits: a chain is better when it reaches the output in fewer steps with
//! fewer variables, and a chain that does not reach is not a chain. The search builds a chain a rule at a time - the state
//! it has produced so far and the output it is aiming at go into the transformer, a distribution over the rules comes
//! out, and a rule is drawn from it and written into the next slot. Every draw sets seven bits of the chain, and the
//! chain is run after each one: a chain is a chain because running it lands on the output, not because a line says so.
//!
//! **The transformer's weights are the only memory.** A chain that reaches comes back and raises the weight of every rule
//! it used, in the state it was used in; there is no table of rules, no store of chains and no file. And because learning
//! from an expensive chain teaches the wrong rule, a chain that reaches is first **brought down to the cheapest chain
//! near it** - every rule and every pair of rules around it is run and compared - and only that cheaper chain is learned.
//!
//! A run teaches on one problem and then solves a second problem of the same kind twice: once with a fresh transformer
//! and once with the one the first problem left. Both step counts are printed, because a weight that does not make the
//! next problem cheaper is a printed result and not a hope.

use labeed::chain::{
    Op, RULES, SLOTS, SLOT_BITS, State, VARS, cost, cost_with, reaches, rule_index, rule_step, run, step, with_step,
};
use labeed::policy::Policy;
use std::process::ExitCode;

/// A deterministic stream of numbers, so a run that says `rollouts 2000` can be run again and land on the same chains.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A rule drawn from the distribution: the first rule whose share the draw falls inside.
    fn draw(&mut self, distribution: &[f64; RULES]) -> usize {
        let target = (self.next() % 1_000_000) as f64 / 1_000_000.0;
        let mut held = 0.0;
        for (at, share) in distribution.iter().enumerate() {
            held += share;
            if target < held {
                return at;
            }
        }
        RULES - 1
    }
}

/// The state with a slot's seven bits replaced.
fn set_field(state: State, slot: usize, value: u64) -> State {
    let mask = ((1 << SLOT_BITS) - 1) << (slot * SLOT_BITS);
    (state & !mask) | ((value & ((1 << SLOT_BITS) - 1)) << (slot * SLOT_BITS))
}

/// **One attempt**: the transformer picks the rules and the chain is run after each one. The first prefix that lands on
/// the output is the chain this attempt found, and an attempt that runs out of slots found nothing.
fn rollout(
    input: &[i64; VARS],
    output: &[i64; VARS],
    policy: &Policy,
    rng: &mut Rng,
) -> Option<(usize, usize, State)> {
    let mut chain: State = 0;
    for slot in 0..SLOTS {
        let here = run(chain, input);
        let distribution = policy.distribution(&here, output, slot);
        let rule = rng.draw(&distribution);
        chain = set_field(chain, slot, rule_step_field(rule));
        if reaches(chain, input, output) {
            let (steps, vars) = cost(chain);
            return Some((steps, vars, chain));
        }
    }
    None
}

/// The seven bits a rule is written as.
fn rule_step_field(rule: usize) -> u64 {
    let held = rule_step(rule);
    let field = labeed::chain::rule_field(rule);
    debug_assert_eq!(labeed::chain::field_rule(field), Some(rule));
    debug_assert_eq!(held.a, ((field >> 3) & 0b11) as usize);
    field
}

/// **Bringing a chain down.** The rest of the chain is held still and one rule, then every pair of rules, is replaced and
/// run: a replacement is kept when it still lands on the output and costs fewer steps or fewer variables. It repeats
/// until a pass finds nothing cheaper, and what comes back is the cheapest chain near the one the search found.
fn descend(chain: State, input: &[i64; VARS], output: &[i64; VARS]) -> (usize, usize, State) {
    let mut held = chain;
    let (mut steps, mut vars) = cost(held);
    for _ in 0..4 {
        let mut better = false;
        for first in 0..SLOTS {
            for second in first..SLOTS {
                for one in 0..(1u64 << SLOT_BITS) {
                    for two in 0..(1u64 << SLOT_BITS) {
                        let mut trial = set_field(held, first, one);
                        if second != first {
                            trial = set_field(trial, second, two);
                        }
                        if !reaches(trial, input, output) {
                            continue;
                        }
                        let (trial_steps, trial_vars) = cost(trial);
                        if (trial_steps, trial_vars) < (steps, vars) {
                            held = trial;
                            steps = trial_steps;
                            vars = trial_vars;
                            better = true;
                        }
                    }
                }
            }
        }
        if !better {
            break;
        }
    }
    (steps, vars, held)
}

/// One rule, written the way a chain writes a step.
fn describe_rule(rule: usize) -> String {
    let held = rule_step(rule);
    match held.op {
        Op::Inc | Op::Mul | Op::Set => format!("{:?}(a={},c={})", held.op, held.a, held.c),
        Op::Add | Op::Sub | Op::Swap => format!("{:?}(a={},b={})", held.op, held.a, held.b),
        Op::Nop => String::from("Nop"),
    }
}

/// The rules a chain holds, in the order it runs them: what composition reads, because a pair is a pair only in order.
fn rules(state: State) -> Vec<usize> {
    let mut out = Vec::new();
    for index in 0..SLOTS {
        if let Some(rule) = rule_index(&step(state, index)) {
            out.push(rule);
        }
    }
    out
}

fn describe(state: State) -> String {
    let mut out = Vec::new();
    for index in 0..SLOTS {
        let held = step(state, index);
        if held.op == Op::Nop {
            continue;
        }
        // **Only the step that reads a constant prints one.** `Add` and `Sub` name two variables and `Swap` names two;
        // printing a `c` beside them would say the chain uses a number it never reads.
        out.push(match held.op {
            Op::Inc | Op::Mul | Op::Set => format!("{:?}(a={},c={})", held.op, held.a, held.c),
            Op::Add | Op::Sub | Op::Swap => format!("{:?}(a={},b={})", held.op, held.a, held.b),
            Op::Nop => continue,
        });
    }
    out.join(" -> ")
}

/// **One problem, solved and brought down.** The rollouts build chains and the first chain that lands is brought down to
/// the cheapest chain near it; the answer is that cheaper chain, and the number of rollouts it took to find something is
/// printed beside it.
fn solve(
    label: &str,
    input: &[i64; VARS],
    output: &[i64; VARS],
    policy: &Policy,
    rollouts: usize,
    seed: u64,
    sha: &str,
) -> (Option<(usize, usize, State)>, usize) {
    let mut rng = Rng::new(seed);
    let mut found: Option<(usize, usize, State)> = None;
    let mut used = 0;
    for attempt in 1..=rollouts {
        if let Some(candidate) = rollout(input, output, policy, &mut rng) {
            found = Some(candidate);
            used = attempt;
            break;
        }
    }
    match found {
        Some((steps, vars, chain)) => {
            let (down_steps, down_vars, down) = descend(chain, input, output);
            println!(
                "{label}|FOUND|{steps} steps|{vars} vars|{}|after the descent {down_steps} steps|{down_vars} vars|{}|result {:?}|the output {:?}|rollouts {used}|sha {sha}|measured",
                describe(chain),
                describe(down),
                run(down, input),
                output
            );
            (Some((down_steps, down_vars, down)), used)
        }
        None => {
            println!("{label}|NOTFOUND|no chain reaches the output in {rollouts} rollouts|sha {sha}|measured");
            (None, rollouts)
        }
    }
}

/// **What learning is here**: every rule the chain used is raised in the state it was used in, walked from the first slot
/// to the last with the chain run up to that point.
fn teach(policy: &mut Policy, chain: State, input: &[i64; VARS], output: &[i64; VARS], rate: f64) -> (usize, f64) {
    let mut prefix: State = 0;
    let mut rules = 0;
    let mut moved = 0.0;
    for slot in 0..SLOTS {
        let held = step(chain, slot);
        if held.op == Op::Nop {
            continue;
        }
        let here = run(prefix, input);
        if let Some(rule) = rule_index(&held) {
            moved += policy.learn(&here, output, slot, rule, rate);
            rules += 1;
        }
        prefix = with_step(prefix, slot, held);
    }
    (rules, moved)
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let rollouts: usize = std::env::var("ROLLOUTS").ok().and_then(|value| value.parse().ok()).unwrap_or(2000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);

    // **The first problem**: two numbers in and two numbers out, and nothing else in the vector.
    let first_in: [i64; VARS] = numbers("IN1").unwrap_or([2, 3, 0, 0]);
    let first_out: [i64; VARS] = numbers("OUT1").unwrap_or([6, 9, 0, 0]);
    // **The second problem, of the same kind**: the question is whether the weights the first problem left make it
    // cheaper.
    let second_in: [i64; VARS] = numbers("IN2").unwrap_or([4, 5, 0, 0]);
    let second_out: [i64; VARS] = numbers("OUT2").unwrap_or([12, 15, 0, 0]);
    println!("PROBLEM|first|input {first_in:?}|output {first_out:?}|sha {sha}|set");
    println!("PROBLEM|second|input {second_in:?}|output {second_out:?}|sha {sha}|set");
    println!("BUDGET|rollouts {rollouts}|rate {rate}|sha {sha}|set");

    // **Before**: a transformer that has learned nothing, so its distribution is flat and the search is a random draw.
    let fresh = Policy::new();
    let (before, before_rollouts) = solve("BEFORE", &second_in, &second_out, &fresh, rollouts, 0x5eed, sha);

    // **Then the first problem is solved**, brought down to its cheapest chain, and that chain is what is learned.
    let mut taught = Policy::new();
    let (first, first_rollouts) = solve("TEACH", &first_in, &first_out, &taught, rollouts, 0x5eed, sha);
    let mut rules_learned = 0;
    let mut moved = 0.0;
    if let Some((_steps, _vars, chain)) = first {
        let (rules, weight) = teach(&mut taught, chain, &first_in, &first_out, rate);
        rules_learned = rules;
        moved = weight;
    }
    println!("WEIGHTS|rules raised {rules_learned}|moved {moved:.4}|size {:.4}|sha {sha}|measured", taught.size());

    // **And the second problem again**, same budget, same seed, same everything but the weights.
    let (after, after_rollouts) = solve("AFTER", &second_in, &second_out, &taught, rollouts, 0x5eed, sha);

    // **Composition**: the rules the two problems needed, in the order they ran. A pair that came back from the second
    // problem is one rule now, and the decisive number is the second problem's chain priced with that rule and without it.
    // **A pair has to come back from a different problem.** The first problem's chain is observed as problem one and the
    // second problem's chain as problem two, so a pair that only repeats inside one problem composes nothing.
    let mut pairs = Vec::new();
    if let Some((_, _, chain)) = first {
        pairs.extend(taught.observe(1, &rules(chain)));
    }
    for chain in [before.map(|(_, _, chain)| chain), after.map(|(_, _, chain)| chain)].into_iter().flatten() {
        pairs.extend(taught.observe(2, &rules(chain)));
    }
    for pair in &pairs {
        println!(
            "COMPOSED|{} -> {}|came back from two problems|sha {sha}|measured",
            describe_rule(pair.0),
            describe_rule(pair.1)
        );
    }
    if let Some((_, _, chain)) = after {
        let (plain_steps, plain_vars) = cost(chain);
        let (composed_steps, composed_vars) = cost_with(chain, &taught.composed);
        println!(
            "COMPOSEDCOST|the second problem|before {plain_steps} steps|{plain_vars} vars|after {composed_steps} steps|{composed_vars} vars|lower {}|composed {}|sha {sha}|measured",
            composed_steps < plain_steps,
            taught.composed.len()
        );
    }

    let steps_before = before.map(|(steps, _, _)| steps);
    let steps_after = after.map(|(steps, _, _)| steps);
    match (steps_before, steps_after) {
        (Some(b), Some(a)) => println!(
            "STEPS|before {b}|after {a}|lower {}|rollouts before {before_rollouts}|rollouts after {after_rollouts}|sha {sha}|measured",
            a < b
        ),
        (Some(b), None) => println!("STEPS|before {b}|after none|the weights lost the chain|rollouts before {before_rollouts}|rollouts after {after_rollouts}|sha {sha}|measured"),
        (None, Some(a)) => println!("STEPS|before none|after {a}|the weights found what a flat draw did not|rollouts before {before_rollouts}|rollouts after {after_rollouts}|sha {sha}|measured"),
        (None, None) => println!("STEPS|before none|after none|no chain either way|rollouts before {before_rollouts}|rollouts after {after_rollouts}|sha {sha}|measured"),
    }
    if let Some((steps, vars, chain)) = first {
        println!(
            "LEARNED|{steps} steps|{vars} vars|{}|rollouts {first_rollouts}|sha {sha}|measured",
            describe(chain)
        );
    }
    ExitCode::SUCCESS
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

#[cfg(test)]
mod tests {
    use super::*;
    use labeed::chain::rule_field;

    fn first() -> ([i64; VARS], [i64; VARS]) {
        ([2, 3, 0, 0], [6, 9, 0, 0])
    }

    /// The rule index for an operation, over two variables: the same arithmetic `rule_index` uses, written out so the
    /// test names a rule without asking the code under test to name it.
    fn at(op: usize, a: usize, b: usize) -> usize {
        (op * VARS + a) * VARS + b
    }

    /// The chain `x[1] *= 3; x[0] -= x[2]; x[0] *= 3`, which reaches `[2,3,0,0] -> [6,9,0,0]` in three steps.
    fn three() -> State {
        let mut chain: State = 0;
        chain = set_field(chain, 0, rule_field(at(3, 1, 3)));
        chain = set_field(chain, 1, rule_field(at(1, 0, 2)));
        set_field(chain, 2, rule_field(at(3, 0, 3)))
    }

    #[test]
    fn the_descent_brings_a_chain_down_and_what_comes_back_still_lands() {
        let (input, output) = first();
        let chain = three();
        assert!(reaches(chain, &input, &output), "the chain it starts from reaches");
        let (steps, vars, down) = descend(chain, &input, &output);
        assert!(reaches(down, &input, &output), "what comes back still lands on the output");
        assert!(
            (steps, vars) < cost(chain),
            "and it costs less than what went in: {} steps and {} vars against {:?}",
            steps,
            vars,
            cost(chain)
        );
        // The distortion: a problem nothing reaches is not brought down to a chain that does.
        let (_, _, missed) = descend(0, &input, &[6, 8, 0, 0]);
        assert!(!reaches(missed, &input, &[6, 8, 0, 0]));
    }

    #[test]
    fn the_policy_prefers_the_rule_it_was_shown_and_a_rollout_only_returns_a_chain_that_lands() {
        let (input, output) = first();
        // One rule, one state: the policy must prefer it there and only there.
        let mut policy = Policy::new();
        let wanted = at(3, 1, 3);
        policy.learn(&input, &output, 0, wanted, 4.0);
        assert_eq!(policy.best(&input, &output, 0).0, wanted, "the rule it was shown is the one it prefers");
        assert_ne!(policy.best(&[9, 9, 0, 0], &[1, 1, 0, 0], 4).0, usize::MAX);
        // And every chain a rollout hands back has been run and lands on the output - that is what a chain is.
        let chain = three();
        let (_, _, down) = descend(chain, &input, &output);
        let mut taught = Policy::new();
        teach(&mut taught, down, &input, &output, 1.0);
        let mut rng = Rng::new(0x5eed);
        let mut returned = 0;
        for _ in 0..2000 {
            if let Some((steps, vars, found)) = rollout(&input, &output, &taught, &mut rng) {
                assert!(reaches(found, &input, &output), "a rollout only returns a chain that lands");
                assert!(steps > 0 && vars > 0);
                returned += 1;
                if returned == 3 {
                    break;
                }
            }
        }
        assert!(returned > 0, "a policy taught a chain that reaches finds it again in this state");
    }

    #[test]
    fn an_empty_chain_teaches_nothing_and_the_same_seed_draws_the_same_chain() {
        let (input, output) = first();
        let mut taught = Policy::new();
        let (rules, moved) = teach(&mut taught, 0, &input, &output, 1.0);
        assert_eq!(rules, 0, "an empty chain has no rule to raise");
        assert_eq!(moved, 0.0);
        assert_eq!(taught.size(), 0.0);
        let mut one = Rng::new(0x5eed);
        let mut two = Rng::new(0x5eed);
        assert_eq!(
            rollout(&input, &output, &Policy::new(), &mut one).map(|(steps, _, _)| steps),
            rollout(&input, &output, &Policy::new(), &mut two).map(|(steps, _, _)| steps),
            "the same seed draws the same chain"
        );
    }
}
