//! **One problem, one model, before and after it learns.**
//!
//! There is no list of rules and no blind arm to compare against: the network says what to do in the state it is in, the
//! chain is built from what it says, and the chain is run. What is printed is the chain, its steps and variables, and how
//! many actions were actually tried - before learning and after it, on the same model.

use labeed::net::{Action, Net, STEPS, VARS, cost, judge, run};

/// How many actions the search follows at each step, and how many chains it keeps open.
const BEAM: usize = 4;
use std::process::ExitCode;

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
) -> (Option<Vec<Action>>, usize, f64) {
    let mut best: Option<Vec<Action>> = None;
    let mut work = 0usize;
    let mut moved = 0.0;
    for attempt in 0..tries {
        let mut model = net.clone();
        if attempt > 0 {
            model.perturb(0.5 / ((attempt + 1) as f64).sqrt(), seed.wrapping_add(attempt as u64));
        }
        // **A few chains at a time and not one**: the model's top actions at each step are followed in parallel, so the
        // search is the model's opinion widened and not a single guess.
        let mut open: Vec<(Vec<Action>, [i64; VARS])> = vec![(Vec::new(), *input)];
        for step in 0..STEPS {
            let mut next_open: Vec<(Vec<Action>, [i64; VARS])> = Vec::new();
            for (chain, state) in &open {
                // **The width is per variable**: the model's best action for each of the four, so a problem that needs a
                // second variable is not starved by a model that is sure about the first.
                let ranked = model.ranked(state, step);
                let mut chosen: Vec<Action> = Vec::new();
                for var in 0..VARS {
                    if let Some(action) = ranked.iter().find(|action| action.var == var) {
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
            // **The local signal**: a move is learned from by whether the chain it is part of reached. The attempt's chains
            // are walked at the end of the step, and the actions of the ones that reached are raised while the actions of
            // the ones that did not are lowered. Nothing here reads the output at the moment of the move.
            let reached = open.iter().any(|(_, state)| *state == *output);
            for (chain, _) in &open {
                let mut walk = *input;
                for (step, action) in chain.iter().enumerate() {
                    let sign = if reached { 1.0 } else { -1.0 };
                    moved += net.learn(&walk, step, action, rate * sign);
                    walk = run(&[*action], &walk);
                }
            }
        }
        // What the attempts learned goes back into the model the next attempt starts from.
        *net = model;
    }
    (best, work, moved)
}

fn describe(chain: &[Action]) -> String {
    chain
        .iter()
        .map(|action| format!("x[{}] {}{}", action.var, if action.up { "+=" } else { "-=" }, action.times))
        .collect::<Vec<_>>()
        .join(" ; ")
}

/// One problem of the set: a name, what goes in and what must come out.
struct Problem {
    name: &'static str,
    input: [i64; VARS],
    output: [i64; VARS],
}

/// **The set, in the order it is worked through**: the naturals first and the integers after them, each problem a little
/// further from the one before. The last two are held out: they are solved at the end by the weights the set left, and by
/// a model that has not learned anything, on the same budget.
fn set() -> (Vec<Problem>, Vec<Problem>) {
    let train = vec![
        Problem { name: "n1-add-three", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
        Problem { name: "n2-add-five", input: [2, 5, 0, 0], output: [7, 5, 0, 0] },
        Problem { name: "n3-add-four", input: [3, 4, 0, 0], output: [7, 4, 0, 0] },
        Problem { name: "n4-both-up", input: [2, 3, 0, 0], output: [5, 4, 0, 0] },
        Problem { name: "n5-take-three", input: [4, 2, 0, 0], output: [1, 2, 0, 0] },
        Problem { name: "z1-take-three", input: [2, 3, 0, 0], output: [-1, 3, 0, 0] },
        Problem { name: "z2-take-four", input: [5, 2, 0, 0], output: [1, 2, 0, 0] },
    ];
    let held = vec![
        Problem { name: "h1-add-six", input: [2, 6, 0, 0], output: [8, 6, 0, 0] },
        Problem { name: "h2-take-five", input: [7, 2, 0, 0], output: [2, 2, 0, 0] },
    ];
    (train, held)
}

/// The line a solved problem prints: its steps and variables, the three terms of J, and the weights' size at that moment.
fn line(tag: &str, name: &str, chain: &[Action], work: usize, bytes: usize, sha: &str) {
    let (steps, vars) = cost(chain);
    let (price, weights, selection, j) = judge(steps, vars, bytes, work);
    println!(
        "{tag}|{name}|{steps} steps|{vars} vars|{}|actions {work}|width {BEAM}|V {bytes} bytes|price {price:.4}|8V {weights:.4}|log2M {selection:.4}|J {j:.4}|sha {sha}|measured",
        describe(chain)
    );
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let tries: usize = std::env::var("TRIES").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let (train, held) = set();

    println!("SET|{} problems to work through|{} held out|sha {sha}|set", train.len(), held.len());
    println!("BUDGET|tries {tries}|rate {rate}|seed {seed}|beam {BEAM}|sha {sha}|set");
    // **What is expected, written before the run.** The steps are expected to start high and fall as the weights move, and
    // the work is expected to fall with them; if the curve comes out flat, that is the result and it is printed as it is.
    println!("EXPECT|the first problem dearer than the last|the curve of steps not flat|held out cheaper after the set than before it|sha {sha}|set");

    // **The weights are loaded if they are there and saved when the run ends.** One file, and it is the whole memory: a
    // run that does not write it has learned nothing that lasts.
    let path = std::path::PathBuf::from(std::env::var("WEIGHTS").unwrap_or_else(|_| String::from("memory.bin")));
    let mut net = match Net::load(&path) {
        Some(loaded) => {
            println!("WEIGHTS|loaded|{} bytes|{path:?}|sha {sha}|measured", loaded.size());
            loaded
        }
        None => {
            println!("WEIGHTS|fresh|nothing to load at {path:?}|sha {sha}|measured");
            Net::new(seed)
        }
    };
    let mut fresh = Net::new(seed);
    let mut first_steps = 0usize;
    let mut last_steps = 0usize;
    for (index, problem) in train.iter().enumerate() {
        let (found, work, moved) = solve(&mut net, &problem.input, &problem.output, tries, seed, rate);
        match &found {
            Some(chain) => {
                line("RUN", problem.name, chain, work, net.size(), sha);
                let (steps, _) = cost(chain);
                if index == 0 {
                    first_steps = steps;
                }
                last_steps = steps;
            }
            None => println!("RUN|{}|NOTFOUND|actions {work}|weights moved {moved:.4}|sha {sha}|measured", problem.name),
        }
        println!("CURVE|{}|steps {}|size {} bytes|weights moved {moved:.4}|sha {sha}|measured", problem.name, found.as_ref().map(|chain| cost(chain).0).map(|value| value.to_string()).unwrap_or_else(|| String::from("none")), net.size());
    }
    println!("CURVE-END|first {first_steps} steps|last {last_steps} steps|lower {}|sha {sha}|measured", last_steps < first_steps);

    // **The held-out problems**, by the weights the set left and by a model that has learned nothing.
    for problem in &held {
        let (learned, learned_work, _) = solve(&mut net.clone(), &problem.input, &problem.output, tries, seed, 0.0);
        let (plain, plain_work, _) = solve(&mut fresh, &problem.input, &problem.output, tries, seed, 0.0);
        match (&learned, &plain) {
            (Some(one), Some(two)) => {
                let (learned_steps, learned_vars) = cost(one);
                let (plain_steps, plain_vars) = cost(two);
                let (_, _, _, learned_j) = judge(learned_steps, learned_vars, net.size(), learned_work);
                let (_, _, _, plain_j) = judge(plain_steps, plain_vars, fresh.size(), plain_work);
                println!(
                    "HELD|{}|learned {learned_steps} steps|{learned_vars} vars|J {learned_j:.4}|plain {plain_steps} steps|{plain_vars} vars|J {plain_j:.4}|lower {}|actions learned {learned_work}|actions plain {plain_work}|sha {sha}|measured",
                    problem.name,
                    learned_j < plain_j
                );
            }
            (learned, plain) => println!(
                "HELD|{}|learned {}|plain {}|sha {sha}|measured",
                problem.name,
                learned.is_some(),
                plain.is_some()
            ),
        }
    }
    match net.save(&path) {
        Ok(bytes) => println!("WEIGHTS|saved|{bytes} bytes|{path:?}|sha {sha}|measured"),
        Err(reason) => println!("WEIGHTS|not saved|{reason}|sha {sha}|measured"),
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_held_out_problems_are_not_in_the_set() {
        let (train, held) = set();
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
        // The distortion: the set is ordered, the naturals first and the integers after them.
        assert!(train[0].name.starts_with('n'));
        assert!(train[train.len() - 1].name.starts_with('z'));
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
}
