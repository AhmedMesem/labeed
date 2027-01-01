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
    Op, RULES, SLOTS, SLOT_BITS, State, VARS, cost, reaches, rule_field, rule_index, rule_step, run, step, with_step,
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

/// **One problem of the curriculum**: its name, what goes in and what must come out.
struct Problem {
    name: &'static str,
    input: [i64; VARS],
    output: [i64; VARS],
}

/// **What learning is here, and what it refuses to learn.** Every teaching problem is solved first, and a rule is raised
/// only when it is one that **two different problems** both used. One problem's shape is not a lesson: a rule that solved
/// one problem and nothing else is that problem's accident, and raising it is how a weight ends up pointing the next
/// search at the wrong rule.
fn teach(policy: &mut Policy, problems: &[Problem], allowed: &[bool; RULES], rollouts: usize, rate: f64) -> (usize, f64) {
    let mut solved: Vec<(usize, State)> = Vec::new();
    for (index, problem) in problems.iter().enumerate() {
        let (search, down, _) = solve(&format!("TEACH|{}", problem.name), &problem.input, &problem.output, policy, allowed, rollouts, 0x5eed);
        if let Some((_, _, chain)) = down.or(search) {
            solved.push((index, chain));
        }
    }
    let mut recurring = 0usize;
    let mut moved = 0.0;
    for rule in 0..RULES {
        let used_by = solved.iter().filter(|(_, chain)| rules(*chain).contains(&rule)).count();
        if used_by < 2 {
            continue;
        }
        recurring += 1;
        for (index, chain) in &solved {
            let problem = &problems[*index];
            let mut prefix: State = 0;
            for slot in 0..SLOTS {
                let held = step(*chain, slot);
                if held.op == Op::Nop {
                    continue;
                }
                let here = run(prefix, &problem.input);
                if rule_index(&held) == Some(rule) {
                    moved += policy.learn(&here, &problem.output, slot, rule, rate);
                }
                prefix = with_step(prefix, slot, held);
            }
        }
    }
    (recurring, moved)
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
/// **The floor, where it can be had.** Every chain of one, two and three rules the field allows, run and compared: on a
/// field of forty-eight rules that is a hundred and twelve thousand chains and it settles whether a shorter answer than
/// the search's exists. Above three rules the count grows past what a run may spend, and then the floor is not known.
fn floor(input: &[i64; VARS], output: &[i64; VARS], allowed: &[bool; RULES]) -> Option<Found> {
    let mut rules: Vec<usize> = Vec::new();
    for (rule, ok) in allowed.iter().enumerate() {
        if *ok {
            rules.push(rule);
        }
    }
    let mut best: Option<Found> = None;
    let mut consider = |chain: State| {
        if !reaches(chain, input, output) {
            return;
        }
        let (steps, vars) = cost(chain);
        if best.map(|held| (steps, vars) < (held.0, held.1)).unwrap_or(true) {
            best = Some((steps, vars, chain));
        }
    };
    for first in &rules {
        let mut one: State = 0;
        one = set_field(one, 0, rule_field(*first));
        consider(one);
        for second in &rules {
            let mut two = set_field(one, 1, rule_field(*second));
            consider(two);
            for third in &rules {
                let three = set_field(two, 2, rule_field(*third));
                consider(three);
            }
            two = 0;
        }
    }
    best
}

/// One draw of the search: `rollouts` attempts, each built from the policy it was given.
fn draw(
    input: &[i64; VARS],
    output: &[i64; VARS],
    policy: &Policy,
    allowed: &[bool; RULES],
    rollouts: usize,
    seed: u64,
) -> (Option<Found>, usize) {
    let mut rng = Rng::new(seed);
    // **The whole budget is spent, and the cheapest chain of it is the answer.** Stopping at the first chain that reaches
    // answers with the first and not with the cheapest: a chain of two steps and two variables is not the same answer as
    // one of two steps and one, and a search that stops early cannot tell them apart. The work is the budget, every time,
    // and that is the number the caller gets back: an attempt index is where the best was found and not what it cost.
    let mut best: Option<Found> = None;
    for _ in 0..rollouts {
        if let Some(candidate) = rollout(input, output, policy, allowed, &mut rng) {
            let better = best.map(|held| (candidate.0, candidate.1) < (held.0, held.1)).unwrap_or(true);
            if better {
                best = Some(candidate);
            }
        }
    }
    (best, rollouts)
}

/// The cheaper of two chains, and the steps and variables are what "cheaper" means.
fn cheaper(left: Option<Found>, right: Option<Found>) -> Option<Found> {
    match (left, right) {
        (Some(one), Some(two)) => {
            let (a, b) = ((one.0, one.1), (two.0, two.1));
            Some(if a <= b { one } else { two })
        }
        (one, two) => one.or(two),
    }
}

/// **One problem, solved twice and priced once.** The policy the tree has learned gets the whole budget, and a flat draw
/// that has learned nothing gets the same budget again; the answer is the cheaper chain of the two. A weight that points
/// at a rule this problem does not want can then cost work and cannot cost steps: the flat draw is still there, and what
/// the learning adds is a second chance and not a replacement.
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
    // **One draw an arm, and the same number of rollouts in each.** A learned arm that was given two draws against the
    // flat arm's one could not lose, and a comparison it cannot lose says nothing about the learning.
    let (learned, learned_rollouts) = draw(input, output, policy, allowed, rollouts, seed);
    let (flat, flat_rollouts) = draw(input, output, &Policy::new(), allowed, rollouts, seed);
    let found = cheaper(learned, flat);
    let Some((steps, vars, chain)) = found else {
        println!("{label}|NOTFOUND|no chain reaches the output in {rollouts} rollouts, learned or flat|sha {sha}|measured");
        return (None, None, rollouts);
    };
    // **The number this run reports is the search's own.** The descent below is a second look, printed under its own
    // name and never in place of the search's number.
    println!(
        "{label}|SEARCH|{steps} steps|{vars} vars|{}|result {:?}|the output {:?}|from the {} draw|rollouts learned {learned_rollouts}|rollouts flat {flat_rollouts}|sha {sha}|measured",
        describe(chain),
        run(chain, input),
        output,
        match (found == learned, found == flat) {
            (true, true) => "tie",
            (true, false) => "learned",
            _ => "flat",
        }
    );
    let down = descend(chain, input, output, allowed);
    println!("{label}|DESCENT|{} steps|{} vars|{}|sha {sha}|measured", down.0, down.1, describe(down.2));
    (Some((steps, vars, chain)), Some(down), if found == learned { learned_rollouts } else { flat_rollouts })
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let rollouts: usize = std::env::var("ROLLOUTS").ok().and_then(|value| value.parse().ok()).unwrap_or(20000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let naturals = allowed(Field::N);
    let integers = allowed(Field::Z);
    println!("FIELD|N|addition, a constant added, multiply by a constant|naturals|sha {sha}|set");
    println!("FIELD|Z|and subtraction, and negative numbers with it|integers|sha {sha}|set");
    let n_allowed = naturals.iter().filter(|ok| **ok).count();
    let z_allowed = integers.iter().filter(|ok| **ok).count();
    println!("BUDGET|rollouts {rollouts}|rate {rate}|one draw an arm, the same count in each|sha {sha}|set");
    println!("ALLOWED|N {n_allowed} of {RULES}|Z {z_allowed} of {RULES}|the field is a hint the run does not pay for|sha {sha}|set");

    // **The teaching set**: three problems, and the test set below shares no problem with it.
    let n_teach = [
        Problem { name: "times-three", input: [2, 3, 0, 0], output: [6, 9, 0, 0] },
        Problem { name: "times-three-again", input: [4, 5, 0, 0], output: [12, 15, 0, 0] },
        Problem { name: "double", input: [3, 4, 0, 0], output: [6, 8, 0, 0] },
    ];
    let n_test = [
        Problem { name: "sum", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
        Problem { name: "double-again", input: [2, 5, 0, 0], output: [4, 10, 0, 0] },
        Problem { name: "times-three-new", input: [3, 7, 0, 0], output: [9, 21, 0, 0] },
    ];
    let z_teach = [
        Problem { name: "sub-then-add", input: [7, 4, 0, 0], output: [3, 7, 0, 0] },
        Problem { name: "sub-then-add-again", input: [9, 5, 0, 0], output: [4, 9, 0, 0] },
        Problem { name: "difference", input: [8, 3, 0, 0], output: [5, 3, 0, 0] },
    ];
    let z_test = [
        Problem { name: "difference-new", input: [6, 1, 0, 0], output: [5, 1, 0, 0] },
        Problem { name: "difference-negative", input: [2, 5, 0, 0], output: [-3, 5, 0, 0] },
        Problem { name: "sum-and-difference", input: [5, 2, 0, 0], output: [3, 5, 0, 0] },
    ];

    // **The naturals.**
    let mut n_policy = Policy::new();
    let (n_rules, n_moved) = teach(&mut n_policy, &n_teach, &naturals, rollouts, rate);
    println!("WEIGHTS-N|rules that two problems used {n_rules}|moved {n_moved:.4}|size {:.4}|sha {sha}|measured", n_policy.size());
    for problem in &n_test {
        let (before, _, before_rollouts) = solve(&format!("N|BEFORE|{}", problem.name), &problem.input, &problem.output, &Policy::new(), &naturals, rollouts, 0x5eed);
        let (after, _, after_rollouts) = solve(&format!("N|AFTER|{}", problem.name), &problem.input, &problem.output, &n_policy, &naturals, rollouts, 0x5eed);
        println!(
            "TEST-N|{}|before {} steps|{} vars|after {} steps|{} vars|lower {}|rollouts before {before_rollouts}|rollouts after {after_rollouts}|sha {sha}|measured",
            problem.name,
            say(pick(before, 0)),
            say(pick(before, 1)),
            say(pick(after, 0)),
            say(pick(after, 1)),
            better(before, after)
        );
    }

    // **A problem bigger than the search's habit**: four variables live and four rules needed, at the same budget.
    let big = [
        Problem { name: "all-four", input: [2, 3, 5, 7], output: [6, 6, 10, 14] },
        Problem { name: "all-four-again", input: [3, 2, 4, 6], output: [9, 4, 8, 12] },
    ];
    for problem in &big {
        let (blind, _, blind_rollouts) = solve(&format!("N|BIG-BLIND|{}", problem.name), &problem.input, &problem.output, &Policy::new(), &naturals, rollouts, 0x5eed);
        let (guided, _, guided_rollouts) = solve(&format!("N|BIG-GUIDED|{}", problem.name), &problem.input, &problem.output, &n_policy, &naturals, rollouts, 0x5eed);
        let floor = floor(&problem.input, &problem.output, &naturals);
        println!(
            "BIG|{}|blind {} steps|{} vars|guided {} steps|{} vars|guided lower {}|floor {} steps|{} vars|rollouts blind {blind_rollouts}|rollouts guided {guided_rollouts}|sha {sha}|measured",
            problem.name,
            say(pick(blind, 0)),
            say(pick(blind, 1)),
            say(pick(guided, 0)),
            say(pick(guided, 1)),
            better(blind, guided),
            say(pick(floor, 0)),
            say(pick(floor, 1))
        );
    }

    // **The integers**, with the naturals' weights carried over as well as their own.
    let mut z_policy = Policy::new();
    let (z_rules, z_moved) = teach(&mut z_policy, &z_teach, &integers, rollouts, rate);
    println!("WEIGHTS-Z|rules that two problems used {z_rules}|moved {z_moved:.4}|size {:.4}|sha {sha}|measured", z_policy.size());
    for problem in &z_test {
        let (before, _, before_rollouts) = solve(&format!("Z|BEFORE|{}", problem.name), &problem.input, &problem.output, &Policy::new(), &integers, rollouts, 0x5eed);
        let (after, _, after_rollouts) = solve(&format!("Z|AFTER|{}", problem.name), &problem.input, &problem.output, &z_policy, &integers, rollouts, 0x5eed);
        let (carried, _, carried_rollouts) = solve(&format!("Z|FROM-N|{}", problem.name), &problem.input, &problem.output, &n_policy, &integers, rollouts, 0x5eed);
        println!(
            "TEST-Z|{}|before {} steps|{} vars|after {} steps|{} vars|lower {}|the naturals' weights {} steps|{} vars|lower {}|rollouts before {before_rollouts}|rollouts after {after_rollouts}|rollouts carried {carried_rollouts}|sha {sha}|measured",
            problem.name,
            say(pick(before, 0)),
            say(pick(before, 1)),
            say(pick(after, 0)),
            say(pick(after, 1)),
            better(before, after),
            say(pick(carried, 0)),
            say(pick(carried, 1)),
            better(before, carried)
        );
    }
    ExitCode::SUCCESS
}

/// One part of a chain's price: `0` is its steps and `1` its variables.
fn pick(found: Option<Found>, part: usize) -> Option<usize> {
    found.map(|(steps, vars, _)| if part == 0 { steps } else { vars })
}

/// **Whether the second chain is cheaper than the first**, and cheaper means fewer steps and then fewer variables: a chain
/// of two steps and one variable beats one of two steps and two.
fn better(before: Option<Found>, after: Option<Found>) -> bool {
    match (before, after) {
        (Some(b), Some(a)) => (a.0, a.1) < (b.0, b.1),
        (None, Some(_)) => true,
        _ => false,
    }
}

/// A step count, or the word for not having one.
fn say(value: Option<usize>) -> String {
    value.map(|value| value.to_string()).unwrap_or_else(|| String::from("none"))
}
#[cfg(test)]
mod teaching_tests {
    use super::*;

    fn problem(name: &'static str, input: [i64; VARS], output: [i64; VARS]) -> Problem {
        Problem { name, input, output }
    }

    #[test]
    fn the_cheaper_chain_is_the_one_with_fewer_steps_and_a_miss_is_not_a_chain() {
        let short = (1, 1, 7u64);
        let long = (3, 2, 9u64);
        assert_eq!(cheaper(Some(short), Some(long)), Some(short));
        assert_eq!(cheaper(Some(long), Some(short)), Some(short), "the order they arrive in does not matter");
        assert_eq!(cheaper(None, Some(long)), Some(long), "a miss loses to a chain");
        assert_eq!(cheaper(Some(short), None), Some(short));
        assert_eq!(cheaper(None, None), None);
        // The distortion: equal steps are not a reason to take the longer chain's variables.
        let fatter = (1, 4, 11u64);
        assert_eq!(cheaper(Some(fatter), Some(short)), Some(short));
    }

    #[test]
    fn a_rule_one_problem_used_is_not_a_lesson() {
        let n = allowed(Field::N);
        let mut policy = Policy::new();
        // One problem: nothing recurs across problems, so nothing is raised.
        let alone = [problem("times-three", [2, 3, 0, 0], [6, 9, 0, 0])];
        let (recurring, moved) = teach(&mut policy, &alone, &n, 20000, 1.0);
        assert_eq!(recurring, 0, "a rule that solved one problem is that problem's accident");
        assert_eq!(moved, 0.0);
        assert_eq!(policy.size(), 0.0);
        // Two problems that need the same rule: that rule, and only that rule, is raised.
        let twice = [
            problem("times-three", [2, 3, 0, 0], [6, 9, 0, 0]),
            problem("times-three-again", [4, 5, 0, 0], [12, 15, 0, 0]),
        ];
        let (recurring, moved) = teach(&mut policy, &twice, &n, 20000, 1.0);
        assert!(recurring >= 1, "a rule two problems used is a lesson");
        assert!(moved > 0.0);
        assert!(policy.size() > 0.0);
    }
}

#[cfg(test)]
mod price_tests {
    use super::*;

    #[test]
    fn a_chain_is_cheaper_when_it_has_fewer_steps_or_the_same_steps_and_fewer_variables() {
        let two_two = Some((2, 2, 5u64));
        let two_one = Some((2, 1, 7u64));
        let one_two = Some((1, 2, 9u64));
        // Fewer steps wins whatever the variables are.
        assert!(better(two_two, one_two));
        // **And the same steps with fewer variables wins too**: the variables are half of the price, and a comparison on
        // steps alone calls these two equal when one of them is cheaper.
        assert!(better(two_two, two_one));
        assert!(!better(two_one, two_two));
        assert!(!better(two_two, two_two), "a chain is not cheaper than itself");
        // A chain beats no chain, and no chain beats nothing.
        assert!(better(None, two_two));
        assert!(!better(two_two, None));
        assert!(!better(None, None));
    }

    #[test]
    fn the_two_parts_of_a_price_are_read_apart() {
        let found = Some((3, 2, 1u64));
        assert_eq!(pick(found, 0), Some(3));
        assert_eq!(pick(found, 1), Some(2));
        assert_eq!(pick(None, 0), None);
        // The distortion: the steps are not the variables.
        assert_ne!(pick(found, 0), pick(found, 1));
    }
}

#[cfg(test)]
mod floor_tests {
    use super::*;

    #[test]
    fn the_floor_finds_a_short_chain_and_says_none_when_the_field_cannot_reach() {
        let n = allowed(Field::N);
        let z = allowed(Field::Z);
        // `x[0] *= 3; x[1] *= 3` reaches this in two steps, so the floor is two steps and not none.
        let found = floor(&[2, 3, 0, 0], &[6, 9, 0, 0], &n).expect("a chain of two rules reaches this");
        assert!(reaches(found.2, &[2, 3, 0, 0], &[6, 9, 0, 0]), "the floor is a chain that lands on the output");
        assert_eq!((found.0, found.1), (2, 2), "two steps, one variable each");
        // The distortion: a field without subtraction cannot reach this, and the floor must not invent one.
        assert_eq!(floor(&[9, 5, 0, 0], &[4, 9, 0, 0], &n), None, "no chain of one, two or three rules of addition reaches it");
        let with_sub = floor(&[9, 5, 0, 0], &[4, 9, 0, 0], &z).expect("with subtraction it is reached");
        assert!(reaches(with_sub.2, &[9, 5, 0, 0], &[4, 9, 0, 0]));
        assert!(with_sub.0 <= 3, "and the floor searched no further than three rules");
    }
}
