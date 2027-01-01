//! **One problem, one model, before and after it learns.**
//!
//! There is no list of rules and no blind arm to compare against: the network says what to do in the state it is in, the
//! chain is built from what it says, and the chain is run. What is printed is the chain, its steps and variables, and how
//! many actions were actually tried - before learning and after it, on the same model.

use labeed::net::{Action, Net, STEPS, VARS, cost, judge, reaches, run};

/// How many actions the search follows at each step, and how many chains it keeps open.
const BEAM: usize = 3;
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
                let ranked = model.ranked(state, step);
                for action in ranked.iter().take(BEAM) {
                    work += 1;
                    let before = distance(state, output);
                    let next = run(&[*action], state);
                    let after = distance(&next, output);
                    // **The signal is the move itself**: closer and the action is raised in this state, further and it is
                    // lowered. No solved problem is needed for this, and no store is written to.
                    let sign = if after < before { 1.0 } else { -1.0 };
                    moved += model.learn(state, step, action, rate * sign);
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

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let tries: usize = std::env::var("TRIES").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);

    // **The one problem**: add one variable to another.
    let input: [i64; VARS] = [2, 3, 0, 0];
    let output: [i64; VARS] = [5, 3, 0, 0];
    println!("PROBLEM|input {input:?}|output {output:?}|sha {sha}|set");
    println!("BUDGET|tries {tries}|rate {rate}|seed {seed}|sha {sha}|set");

    // **The model learns on the first problem while it solves it**, and the second problem is solved by the weights that
    // left and by a model that has not learned anything yet.
    let mut net = Net::new(seed);
    let (first, first_work, moved) = solve(&mut net, &input, &output, tries, seed, rate);
    match &first {
        Some(chain) => println!("TEACH|{}|{}|actions tried {first_work}|weights moved {moved:.4}|sha {sha}|measured", describe(chain), {
            let (steps, vars) = cost(chain);
            format!("{steps} steps|{vars} vars")
        }),
        None => println!("TEACH|NOTFOUND|actions tried {first_work}|weights moved {moved:.4}|sha {sha}|measured"),
    }
    println!("WEIGHTS|after the first problem|size {} bytes|sha {sha}|measured", net.size());

    let second_input: [i64; VARS] = [2, 5, 0, 0];
    let second_output: [i64; VARS] = [7, 5, 0, 0];
    println!("PROBLEM|second|input {second_input:?}|output {second_output:?}|sha {sha}|set");
    let mut fresh = Net::new(seed);
    let (before, before_work, _) = solve(&mut fresh, &second_input, &second_output, tries, seed, 0.0);
    match &before {
        Some(chain) => {
            let (steps, vars) = cost(chain);
            let (price, weights, selection, j) = judge(steps, vars, net.size(), before_work);
            println!(
                "BEFORE|{steps} steps|{vars} vars|{}|actions tried {before_work}|price {price:.4}|8V {weights:.4}|log2M {selection:.4}|J {j:.4}|sha {sha}|measured",
                describe(chain)
            );
        }
        None => println!("BEFORE|NOTFOUND|no chain reaches the output|actions tried {before_work}|sha {sha}|measured"),
    }

    let mut learned = net.clone();
    let (after, after_work, _) = solve(&mut learned, &second_input, &second_output, tries, seed, 0.0);
    match &after {
        Some(chain) => {
            let (steps, vars) = cost(chain);
            let (price, weights, selection, j) = judge(steps, vars, net.size(), after_work);
            println!(
                "AFTER|{steps} steps|{vars} vars|{}|actions tried {after_work}|price {price:.4}|8V {weights:.4}|log2M {selection:.4}|J {j:.4}|sha {sha}|measured",
                describe(chain)
            );
            let before_steps = before.as_ref().map(|held| cost(held).0).unwrap_or(steps);
            let before_vars = before.as_ref().map(|held| cost(held).1).unwrap_or(vars);
            let (_, _, _, before_j) = judge(before_steps, before_vars, net.size(), before_work);
            let (_, _, _, after_j) = judge(steps, vars, net.size(), after_work);
            println!(
                "JUDGE|before J {before_j:.4}|after J {after_j:.4}|lower {}|before {before_steps} steps|{before_vars} vars|after {steps} steps|{vars} vars|actions before {before_work}|actions after {after_work}|sha {sha}|measured",
                after_j < before_j
            );
            println!(
                "STEPS|before {}|after {steps}|lower {}|vars before {}|vars after {vars}|actions before {before_work}|actions after {after_work}|sha {sha}|measured",
                before.as_ref().map(|held| cost(held).0).map(|value| value.to_string()).unwrap_or_else(|| String::from("none")),
                before.as_ref().map(|held| cost(held).0 > steps).unwrap_or(true),
                before.as_ref().map(|held| cost(held).1).map(|value| value.to_string()).unwrap_or_else(|| String::from("none")),
            );
        }
        None => println!("AFTER|NOTFOUND|no chain reaches the output|actions tried {after_work}|sha {sha}|measured"),
    }
    if let Some(chain) = &before {
        debug_assert!(reaches(chain, &input, &output));
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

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
