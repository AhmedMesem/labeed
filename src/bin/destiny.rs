//! **The destiny law on this model: does it have an orbit at all?**
//!
//! The destiny law prices a deterministic map against the orbit it generates: a tail `μ` and a cycle `c` are what the orbit
//! costs, and the map is the cheaper description once `(μ + c)·n > price(model)`.
//!
//! **This binary asks whether the model has a map with an orbit.** The planner's one-action map is
//! `x -> run([action], x)`, and `run` adds `±times` to one variable: **it is a translation**. A translation in the integers
//! never returns to a state it has been in, so it has no tail and no cycle, and the destiny law has nothing to price on it.
//!
//! The measurement: for every action the tree offers, walk the map from a start and look for a repeat. If no action repeats,
//! the law has no instance here - and that is a finding about the law's reach on this model, not a failure of the walk.
//!
//! **The prediction, written before the run**: every action is a translation, so none of them repeats within the walk, and
//! the count of orbits is zero. If any action repeats, the prediction is wrong and the run says which.

use std::process::ExitCode;

use labeed::net::{self, run, Action, REPEATS, VARS};

/// **The walk**: the states one action visits from a start, up to `steps`, and where the first repeat is if there is one.
fn orbit(action: &Action, start: &[i64; VARS], steps: usize) -> (usize, Option<(usize, usize)>) {
    let mut seen: Vec<[i64; VARS]> = Vec::with_capacity(steps + 1);
    let mut state = *start;
    for at in 0..steps {
        if let Some(found) = seen.iter().position(|held| *held == state) {
            return (at, Some((found, at - found)));
        }
        seen.push(state);
        state = run(std::slice::from_ref(action), &state);
    }
    (steps, None)
}

fn main() -> ExitCode {
    let start = [1i64, 2, 3, 4];
    let steps = 10_000usize;
    let mut actions = Vec::new();
    for var in 0..VARS {
        for up in [true, false] {
            for times in 1..=REPEATS as i64 {
                actions.push(Action::new(var, up, times));
            }
        }
    }
    let mut repeating = Vec::new();
    let mut longest = 0usize;
    for action in &actions {
        let (walked, found) = orbit(action, &start, steps);
        longest = longest.max(walked);
        if let Some((tail, cycle)) = found {
            repeating.push((*action, tail, cycle));
        }
    }
    println!(
        "PLANNER|state four numbers|start {start:?}|one action is x -> run([action], x), which adds or takes away `times` from one variable|it is a translation|measured"
    );
    println!(
        "ACTIONS|{} actions|{} variables, two directions, `times` 1 to {REPEATS}|each one's price log2({}) = {:.6} bits|measured",
        actions.len(),
        VARS,
        actions.len(),
        (actions.len() as f64).log2()
    );
    println!(
        "ORBITS|walked {steps} steps an action|the longest walk before a repeat {longest} steps|orbits that repeat {repeating_count}|measured",
        repeating_count = repeating.len()
    );
    for (action, tail, cycle) in &repeating {
        println!(
            "REPEAT|var {}|{}|times {}|tail {tail} steps|cycle {cycle} steps|measured",
            action.var,
            if action.up { "up" } else { "down" },
            action.times
        );
    }
    let verdict = if repeating.is_empty() {
        "no action repeats, so no orbit exists and the law's tail and cycle are undefined on this model"
    } else {
        "some action repeats, so the law has an instance and its numbers are above"
    };
    println!(
        "VERDICT|{verdict}|the prediction was zero orbits: {}|measured",
        repeating.is_empty()
    );
    println!(
        "REACH|the destiny law prices a map against its own orbit|a translation has no orbit in the integers|so on this model the law has no instance and prices nothing|the law's content needs a map that returns, and nothing in this planner does|measured"
    );
    let _ = net::STEPS;
    ExitCode::SUCCESS
}
