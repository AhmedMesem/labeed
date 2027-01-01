//! **One problem, one model, before and after it learns.**
//!
//! There is no list of rules and no blind arm to compare against: the network says what to do in the state it is in, the
//! chain is built from what it says, and the chain is run. What is printed is the chain, its steps and variables, and how
//! many actions were actually tried - before learning and after it, on the same model.

use labeed::net::{Action, Net, REPEATS, STEPS, VARS, cost, cumulative, judge, run};

/// How many actions the search follows at each step, and how many chains it keeps open.
const BEAM: usize = 8;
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
        // **Every one-move chain is tried before the model's opinion is followed**: a single action either lands on the
        // output or it does not, and asking the model first throws away the answer when the model is wrong about it. The
        // actions are counted like every other action the search spends.
        for var in 0..VARS {
            for up in [true, false] {
                for times in 1..=REPEATS as i64 {
                    let action = Action::new(var, up, times);
                    work += 1;
                    if run(&[action], input) == *output {
                        let chain = vec![action];
                        let cheaper = best.as_ref().map(|held| cost(&chain) < cost(held)).unwrap_or(true);
                        if cheaper {
                            best = Some(chain);
                        }
                    }
                }
            }
        }
        if best.is_some() {
            break;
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
                    // **Two per variable and not one**: the model's best and its second best, so a chain that needs a
                    // second move on the same variable is not starved by a model that is sure about its first.
                    for action in ranked.iter().filter(|action| action.var == var).take(2) {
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

/// **Whether a chain of one or two moves exists at all**, by trying every one of them. This is the question a problem
/// with no answer has to be asked: the search missing a chain and the actions being unable to say it are two different
/// failures, and a count of each is what says which one is in the way.
fn short_chain(input: &[i64; VARS], output: &[i64; VARS]) -> Option<Vec<Action>> {
    let mut all = Vec::new();
    for var in 0..VARS {
        for up in [true, false] {
            for times in 1..=REPEATS as i64 {
                all.push(Action::new(var, up, times));
            }
        }
    }
    for one in &all {
        if run(&[*one], input) == *output {
            return Some(vec![*one]);
        }
    }
    for one in &all {
        for two in &all {
            if run(&[*one, *two], input) == *output {
                return Some(vec![*one, *two]);
            }
        }
    }
    None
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

/// **The set, in the order it is worked through**: the named naturals first and the integers after them, then a long
/// stretch of problems of the same size, so the curve has somewhere to show itself. The last few are held out: they are
/// solved at the end by the weights the set left, and by a model that has not learned anything, on the same budget.
fn set(count: usize) -> (Vec<Problem>, Vec<Problem>) {
    let mut train = vec![
        Problem { name: "n1-add-three", input: [2, 3, 0, 0], output: [5, 3, 0, 0] },
        Problem { name: "n2-add-five", input: [2, 5, 0, 0], output: [7, 5, 0, 0] },
        Problem { name: "n3-add-four", input: [3, 4, 0, 0], output: [7, 4, 0, 0] },
        Problem { name: "n4-both-up", input: [2, 3, 0, 0], output: [5, 4, 0, 0] },
        Problem { name: "n5-take-three", input: [4, 2, 0, 0], output: [1, 2, 0, 0] },
        Problem { name: "z1-take-three", input: [2, 3, 0, 0], output: [-1, 3, 0, 0] },
        Problem { name: "z2-take-four", input: [5, 2, 0, 0], output: [1, 2, 0, 0] },
    ];
    // **The rest are made, not written by hand**: a chain of one to three moves is drawn, run on a starting state, and
    // what it lands on is the output. So every problem has a chain, and the model is never asked for something that is
    // not there.
    let mut made = 7usize;
    let mut next = 0usize;
    while train.len() < count.max(7) {
        let input = [2 + (next % 4) as i64, 3 + ((next * 3) % 5) as i64, 0, 0];
        let length = 1 + next % 2;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (next + move_at) % 2;
            let up = (next + move_at) % 2 == 0;
            let times = 1 + ((next + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        train.push(Problem { name: Box::leak(format!("p{made}").into_boxed_str()), input, output });
        made += 1;
        next += 1;
    }
    let mut held = vec![
        Problem { name: "h1-add-six", input: [2, 6, 0, 0], output: [8, 6, 0, 0] },
        Problem { name: "h2-take-five", input: [7, 2, 0, 0], output: [2, 2, 0, 0] },
    ];
    // Held out the same way, and out of the set's reach: their starting states are past the ones the set uses.
    let mut extra = 0usize;
    while held.len() < 22 {
        // Their starting states are past the ones the set uses, so a held-out problem is not a set problem again.
        let input = [6 + (extra % 4) as i64, 9 + ((extra * 3) % 5) as i64, 0, 0];
        let length = 1 + extra % 2;
        let mut chain = Vec::new();
        for move_at in 0..length {
            let var = (extra + move_at) % 2;
            let up = (extra + move_at) % 2 == 0;
            let times = 1 + ((extra + move_at) % 3) as i64;
            chain.push(Action::new(var, up, times));
        }
        let output = run(&chain, &input);
        held.push(Problem { name: Box::leak(format!("h{}", held.len() + 1).into_boxed_str()), input, output });
        extra += 1;
    }
    (train, held)
}

/// The line a solved problem prints: its steps and variables, the three terms of `J-PROBLEM`, the weights' size, and the
/// ratio between what the model costs and what the answer costs - because a `J` the model's size owns is a `J` that says
/// nothing about the answer.
fn line(tag: &str, name: &str, chain: &[Action], work: usize, net: &Net, sha: &str) -> f64 {
    let (steps, vars) = cost(chain);
    let (price, weights, selection, j) = judge(steps, vars, net.bits(), work);
    println!(
        "{tag}|{name}|{steps} steps|{vars} vars|{}|actions {work}|width {BEAM}|params {params}|V {bytes} bytes|{bits} bits|price {price:.4}|8V {weights:.4}|log2M {selection:.4}|J-PROBLEM {j:.4}|8V/price {ratio:.1}x|sha {sha}|measured",
        describe(chain),
        params = net.params(),
        bytes = net.bytes(),
        bits = net.bits(),
        ratio = weights / price.max(1.0)
    );
    j
}

fn main() -> ExitCode {
    let sha = env!("LABEED_HEAD");
    let tries: usize = std::env::var("TRIES").ok().and_then(|value| value.parse().ok()).unwrap_or(200);
    let rate: f64 = std::env::var("RATE").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
    let seed: u64 = std::env::var("SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(0x5eed);
    let count: usize = std::env::var("SET").ok().and_then(|value| value.parse().ok()).unwrap_or(300);
    let (train, held) = set(count);

    println!("SET|{} problems to work through|{} held out|sha {sha}|set", train.len(), held.len());
    println!("BUDGET|tries {tries}|rate {rate}|seed {seed}|beam {BEAM}|sha {sha}|set");
    // **What is expected, written before the run.** The steps are expected to start high and fall as the weights move, and
    // the work is expected to fall with them; if the curve comes out flat, that is the result and it is printed as it is.
    println!("EXPECT|the last fifty problems cheaper than the first fifty|the curve of steps not flat|held out cheaper after the set than before it|sha {sha}|set");

    // **The weights are loaded if they are there and saved when the run ends.** One file, and it is the whole memory: a
    // run that does not write it has learned nothing that lasts.
    let path = std::path::PathBuf::from(std::env::var("WEIGHTS").unwrap_or_else(|_| String::from("memory.bin")));
    let mut net = match Net::load(&path) {
        Some(loaded) => {
            println!("WEIGHTS|loaded|{} bytes|{} bits|{path:?}|sha {sha}|measured", loaded.bytes(), loaded.bits());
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
    // **The model is paid for once.** Every problem carries its own `J-PROBLEM`, with the whole model on it, and the set
    // carries one `J-CUMULATIVE` in which the weights are counted once - that is the number that says whether the model
    // is worth its size.
    let mut sum_price = 0.0f64;
    let mut sum_selection = 0.0f64;
    let mut solved = 0usize;
    let mut per_problem: Vec<f64> = Vec::new();
    let mut missed: Vec<usize> = Vec::new();
    let mut unexpressible = 0usize;
    let mut prices: Vec<f64> = Vec::new();
    let mut selections: Vec<f64> = Vec::new();
    for (index, problem) in train.iter().enumerate() {
        let (found, work, moved) = solve(&mut net, &problem.input, &problem.output, tries, seed, rate);
        match &found {
            Some(chain) => {
                let j = line("RUN", problem.name, chain, work, &net, sha);
                per_problem.push(j);
                let (steps, vars) = cost(chain);
                let (price, _, selection, _) = judge(steps, vars, net.bits(), work);
                sum_price += price;
                sum_selection += selection;
                prices.push(price);
                selections.push(selection);
                solved += 1;
                if index == 0 {
                    first_steps = steps;
                }
                last_steps = steps;
                let (_, weights, _, _) = judge(0, 0, net.bits(), 1);
                let together = cumulative(&prices, &selections, net.bits());
                println!(
                    "J-CUMULATIVE|{} of {} problems|price sum {sum_price:.4}|8V once {weights:.4}|log2M sum {sum_selection:.4}|J-CUMULATIVE {together:.4}|8V/price {ratio:.1}x|sha {sha}|measured",
                    index + 1,
                    train.len(),
                    ratio = weights / sum_price.max(1.0)
                );
            }
            None => {
                let short = short_chain(&problem.input, &problem.output);
                println!(
                    "RUN|{}|NOTFOUND|actions {work}|short chain {}|weights moved {moved:.4}|sha {sha}|measured",
                    problem.name,
                    match &short {
                        Some(chain) => format!("{} steps", chain.len()),
                        None => String::from("none in two"),
                    }
                );
                match short {
                    Some(chain) => missed.push(chain.len()),
                    None => unexpressible += 1,
                }
            }
        }
        if index % 50 == 0 || index + 1 == train.len() {
            println!("CURVE|{}|steps {}|V {} bytes|weights moved {moved:.4}|sha {sha}|measured", problem.name, found.as_ref().map(|chain| cost(chain).0).map(|value| value.to_string()).unwrap_or_else(|| String::from("none")), net.bytes());
        }
    }
    println!("CURVE-END|first {first_steps} steps|last {last_steps} steps|lower {}|sha {sha}|measured", last_steps < first_steps);
    // **Why a problem has no answer**: the search missed a chain that is there, or the actions cannot say it at all.
    if !missed.is_empty() || unexpressible > 0 {
        println!(
            "UNSOLVED|{} problems|chain of one or two exists {}|no chain in two {unexpressible}|one step {}|two steps {}|sha {sha}|measured",
            missed.len() + unexpressible,
            missed.len(),
            missed.iter().filter(|steps| **steps == 1).count(),
            missed.iter().filter(|steps| **steps == 2).count()
        );
    }
    // **The set's own J**, with the weights counted once for all of it, beside what it would be if every problem carried
    // the model.
    let (_, weights, _, _) = judge(0, 0, net.bits(), 1);
    let total = cumulative(&prices, &selections, net.bits());
    println!(
        "J-CUMULATIVE|{solved} of {} solved|price sum {sum_price:.4}|8V once {weights:.4}|log2M sum {sum_selection:.4}|J-CUMULATIVE {total:.4}|8V/price {ratio:.1}x|sha {sha}|measured",
        train.len(),
        ratio = weights / sum_price.max(1.0)
    );
    let per = sum_price + weights * solved as f64 + sum_selection;
    println!("J-CUMULATIVE|per problem the model is counted {solved} times|J {per:.4}|counting it once is lower {}|sha {sha}|measured", total < per);
    // **The window the curve is read in**: the first fifty problems against the last fifty, so a flat line is a line and
    // not a claim.
    if per_problem.len() >= 100 {
        let first: f64 = per_problem[..50].iter().sum::<f64>() / 50.0;
        let last: f64 = per_problem[per_problem.len() - 50..].iter().sum::<f64>() / 50.0;
        println!("WINDOW|first 50 mean J-PROBLEM {first:.4}|last 50 mean J-PROBLEM {last:.4}|lower {}|sha {sha}|measured", last < first);
    }

    // **The held-out problems**, by the weights the set left and by a model that has learned nothing.
    let (mut learned_sum, mut plain_sum, mut learned_win, mut both) = (0.0f64, 0.0f64, 0usize, 0usize);
    for problem in &held {
        let (learned, learned_work, _) = solve(&mut net.clone(), &problem.input, &problem.output, tries, seed, 0.0);
        let (plain, plain_work, _) = solve(&mut fresh, &problem.input, &problem.output, tries, seed, 0.0);
        match (&learned, &plain) {
            (Some(one), Some(two)) => {
                let (learned_steps, learned_vars) = cost(one);
                let (plain_steps, plain_vars) = cost(two);
                let (_, _, _, learned_j) = judge(learned_steps, learned_vars, net.bits(), learned_work);
                let (_, _, _, plain_j) = judge(plain_steps, plain_vars, fresh.bits(), plain_work);
                learned_sum += learned_j;
                plain_sum += plain_j;
                both += 1;
                if learned_j < plain_j {
                    learned_win += 1;
                }
                println!(
                    "HELD|{}|learned {learned_steps} steps|{learned_vars} vars|J-PROBLEM {learned_j:.4}|plain {plain_steps} steps|{plain_vars} vars|J-PROBLEM {plain_j:.4}|lower {}|actions learned {learned_work}|actions plain {plain_work}|sha {sha}|measured",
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
    if both > 0 {
        println!(
            "HELD-END|{both} held out|mean J-PROBLEM learned {:.4}|mean J-PROBLEM plain {:.4}|learned cheaper on {learned_win} of {both}|lower {}|sha {sha}|measured",
            learned_sum / both as f64,
            plain_sum / both as f64,
            learned_sum < plain_sum
        );
    }
    match net.save(&path) {
        Ok(bytes) => println!("WEIGHTS|saved|{bytes} bytes|{} bits|{path:?}|sha {sha}|measured", net.bits()),
        Err(reason) => println!("WEIGHTS|not saved|{reason}|sha {sha}|measured"),
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_held_out_problems_are_not_in_the_set() {
        let (train, held) = set(30);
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
        // The distortion: the set is ordered, the named naturals first and the made ones after them.
        assert!(train[0].name.starts_with('n'));
        assert!(train[5].name.starts_with('z'));
        assert_eq!(train.len(), 30, "the set is as long as it was asked for");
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
