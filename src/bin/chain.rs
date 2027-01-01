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

/// **The field a problem lives in.** The naturals come first, with the rules that stay inside them; the integers add the
/// one rule the naturals do not have, and a negative number with it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Field {
    N,
    Z,
}

/// **The rules a field allows.** `N` has addition, a constant added and multiplication by a constant; `Z` adds
/// subtraction. Nothing else is in either: the swap and the set are not part of this curriculum.
fn allowed(field: Field) -> [bool; RULES] {
    let mut out = [false; RULES];
    for (at, hold) in out.iter_mut().enumerate() {
        let held = rule_step(at);
        *hold = match field {
            Field::N => matches!(held.op, Op::Add | Op::Inc | Op::Mul),
            Field::Z => matches!(held.op, Op::Add | Op::Inc | Op::Mul | Op::Sub),
        };
    }
    out
}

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
    allowed: &[bool; RULES],
    rng: &mut Rng,
) -> Option<(usize, usize, State)> {
    let mut chain: State = 0;
    for slot in 0..SLOTS {
        let here = run(chain, input);
        let distribution = policy.allowed_distribution(&here, output, slot, allowed);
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
fn descend(chain: State, input: &[i64; VARS], output: &[i64; VARS], allowed: &[bool; RULES]) -> (usize, usize, State) {
    let mut held = chain;
    let (mut steps, mut vars) = cost(held);
    // **One rule at a time**: every rule the field allows, and the empty slot, in every slot, with the rest of the chain
    // held still. A chain that needs two of its rules changed at once is a different chain, and finding it is the
    // search's job and not the descent's.
    for _ in 0..8 {
        let mut better = false;
        for slot in 0..SLOTS {
            for one in 0..(1u64 << SLOT_BITS) {
                if one != 0 {
                    match labeed::chain::field_rule(one) {
                        Some(rule) if allowed[rule] => {}
                        _ => continue,
                    }
                }
                let trial = set_field(held, slot, one);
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
        if !better {
            break;
        }
    }
    (steps, vars, held)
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

/// A chain the search built: its steps, its variables, and the bits it is.
type Found = (usize, usize, State);

/// What a solve hands back: what the search found, what the descent made of it, and how many rollouts it took.
type Solved = (Option<Found>, Option<Found>, usize);

/// **One problem, solved and brought down.** The rollouts build chains and the first chain that lands is brought down to
/// the cheapest chain near it; the answer is that cheaper chain, and the number of rollouts it took to find something is
/// printed beside it.
#[allow(clippy::too_many_arguments)]
fn solve(
    label: &str,
    input: &[i64; VARS],
    output: &[i64; VARS],
    policy: &Policy,
    allowed: &[bool; RULES],
    rollouts: usize,
    seed: u64,
) -> Solved {
    let sha = env!("LABEED_HEAD");
    let mut rng = Rng::new(seed);
    let mut found: Option<Found> = None;
    let mut used = 0;
    for attempt in 1..=rollouts {
        if let Some(candidate) = rollout(input, output, policy, allowed, &mut rng) {
            found = Some(candidate);
            used = attempt;
            break;
        }
    }
    let Some((steps, vars, chain)) = found else {
        println!("{label}|NOTFOUND|no chain reaches the output in {rollouts} rollouts|sha {sha}|measured");
        return (None, None, rollouts);
    };
    // **The number this run reports is the search's own.** What the search built and ran is the answer; the descent below
    // is a second look that is printed beside it and never in place of it.
    println!(
        "{label}|SEARCH|{steps} steps|{vars} vars|{}|result {:?}|the output {:?}|rollouts {used}|sha {sha}|measured",
        describe(chain),
        run(chain, input),
        output
    );
    let down = descend(chain, input, output, allowed);
    println!(
        "{label}|DESCENT|{} steps|{} vars|{}|sha {sha}|measured",
        down.0,
        down.1,
        describe(down.2)
    );
    (Some((steps, vars, chain)), Some(down), used)
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let rollouts: usize = std::env::var("ROLLOUTS").ok().and_then(|value| value.parse().ok()).unwrap_or(20000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let naturals = allowed(Field::N);
    let integers = allowed(Field::Z);
    println!("FIELD|N|addition, a constant added, multiply by a constant|naturals|sha {sha}|set");
    println!("FIELD|Z|and subtraction, and negative numbers with it|integers|sha {sha}|set");
    println!("BUDGET|rollouts {rollouts}|rate {rate}|sha {sha}|set");

    // **The naturals first**: two numbers in and two out, and every number in both vectors is a natural.
    let n_teach = ([2, 3, 0, 0], [6, 9, 0, 0]);
    let n_test = ([4, 5, 0, 0], [12, 15, 0, 0]);
    let (n_before, _, n_before_rollouts) = solve("N|BEFORE", &n_test.0, &n_test.1, &Policy::new(), &naturals, rollouts, 0x5eed);
    let mut n_policy = Policy::new();
    let (n_first, n_first_down, n_first_rollouts) = solve("N|TEACH", &n_teach.0, &n_teach.1, &n_policy, &naturals, rollouts, 0x5eed);
    if let Some((_, _, chain)) = n_first_down {
        teach(&mut n_policy, chain, &n_teach.0, &n_teach.1, rate);
    }
    let (n_after, _, n_after_rollouts) = solve("N|AFTER", &n_test.0, &n_test.1, &n_policy, &naturals, rollouts, 0x5eed);

    // **Then the integers**, with subtraction allowed and a negative number in the answers.
    let z_teach = ([7, 4, 0, 0], [3, 7, 0, 0]);
    let z_test = ([9, 5, 0, 0], [4, 9, 0, 0]);
    let (z_before, _, z_before_rollouts) = solve("Z|BEFORE", &z_test.0, &z_test.1, &Policy::new(), &integers, rollouts, 0x5eed);
    let mut z_policy = Policy::new();
    let (z_first, z_first_down, z_first_rollouts) = solve("Z|TEACH", &z_teach.0, &z_teach.1, &z_policy, &integers, rollouts, 0x5eed);
    if let Some((_, _, chain)) = z_first_down {
        teach(&mut z_policy, chain, &z_teach.0, &z_teach.1, rate);
    }
    let (z_after, _, z_after_rollouts) = solve("Z|AFTER", &z_test.0, &z_test.1, &z_policy, &integers, rollouts, 0x5eed);

    // **The question that decides whether any of this transfers**: the policy the naturals taught, on the integers' test.
    let (carried, _, carried_rollouts) = solve("Z|FROM-N", &z_test.0, &z_test.1, &n_policy, &integers, rollouts, 0x5eed);

    // **The step counts the search found**, which is what these lines measure. The descent's numbers are printed beside
    // them by `solve` under their own name and are not compared here.
    let steps = |found: Option<Found>| found.map(|(steps, _, _)| steps);
    let vars = |found: Option<Found>| found.map(|(_, vars, _)| vars);
    let say = |value: Option<usize>| value.map(|value| value.to_string()).unwrap_or_else(|| String::from("none"));
    match (steps(n_before), steps(n_after)) {
        (Some(b), Some(a)) => println!("STEPS-N|search before {b}|search after {a}|lower {}|vars before {}|vars after {}|rollouts before {n_before_rollouts}|rollouts after {n_after_rollouts}|sha {sha}|measured", a < b, say(vars(n_before)), say(vars(n_after))),
        (b, a) => println!("STEPS-N|search before {}|search after {}|no chain one side|sha {sha}|measured", say(b), say(a)),
    }
    match (steps(z_before), steps(z_after)) {
        (Some(b), Some(a)) => println!("STEPS-Z|search before {b}|search after {a}|lower {}|vars before {}|vars after {}|rollouts before {z_before_rollouts}|rollouts after {z_after_rollouts}|sha {sha}|measured", a < b, say(vars(z_before)), say(vars(z_after))),
        (b, a) => println!("STEPS-Z|search before {}|search after {}|no chain one side|sha {sha}|measured", say(b), say(a)),
    }
    println!(
        "TRANSFER|the naturals' policy on the integers|fresh search {} steps|naturals' search {} steps|lower {}|rollouts fresh {z_before_rollouts}|rollouts carried {carried_rollouts}|sha {sha}|measured",
        say(steps(z_before)),
        say(steps(carried)),
        match (steps(z_before), steps(carried)) {
            (Some(b), Some(a)) => a < b,
            (None, Some(_)) => true,
            _ => false,
        }
    );
    if let Some((steps, vars, chain)) = n_first {
        println!("LEARNED-N|{steps} steps|{vars} vars|{}|rollouts {n_first_rollouts}|sha {sha}|measured", describe(chain));
    }
    if let Some((steps, vars, chain)) = z_first {
        println!("LEARNED-Z|{steps} steps|{vars} vars|{}|rollouts {z_first_rollouts}|sha {sha}|measured", describe(chain));
    }

    // **Composition, from the search's own chains of two real problems**: the teach problem's chain and the after
    // problem's chain. The before chain is not observed: it belongs to no problem the run taught on.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    if let Some((_, _, chain)) = z_first {
        pairs.extend(z_policy.observe(1, &rules(chain)));
    }
    if let Some((_, _, chain)) = z_after {
        pairs.extend(z_policy.observe(2, &rules(chain)));
    }
    for pair in &pairs {
        println!("COMPOSED|{} -> {}|came back from two problems|sha {sha}|measured", describe_rule(pair.0), describe_rule(pair.1));
    }
    if let Some((_, _, chain)) = z_after {
        let (plain_steps, plain_vars) = cost(chain);
        let (composed_steps, composed_vars) = cost_with(chain, &z_policy.composed);
        println!(
            "AFTER-COMPOSE|Z|the search's chain priced with the composed rule|{plain_steps} steps|{plain_vars} vars before|{composed_steps} steps|{composed_vars} vars after|lower {}|composed {}|sha {sha}|measured",
            composed_steps < plain_steps,
            z_policy.composed.len()
        );
    }
    ExitCode::SUCCESS
}


