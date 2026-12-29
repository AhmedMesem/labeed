//! **The gate a claim has to pass before it is called a decision, and the order the claims are worth trying in.**
//!
//! A change is worth making when the worst it could be still beats what it costs:
//!
//! `N·(ΔH + σ) + 8·ΔV + c·ΔT·N < −σ·N`
//!
//! The left side is the change in `J` read pessimistically: the price moves by the measured `ΔH` plus its own `σ`, every
//! weight it adds or removes is paid at eight bits, and the work it adds or removes is paid at `c` bits a MAC on every
//! position the model prices. The right side is the same `σ` read as a gain that has to be there at all - a change whose
//! whole improvement is inside its own error is not a decision, it is a measurement that has not been made.
//!
//! **One change, or a list of them.** With `DH`, `SIGMA` and `N` in the environment the gate answers for one change. With
//! `CHANGES` naming a file it answers for every line of it and prints them in the order they are worth trying, each with
//! the term that decided it - the price, the weights or the work - because a list sorted by a total says nothing about
//! which of the three is the one being fought.
//!
//! **`σ` is never smaller than `FLOOR`.** The floor is the smallest difference this ground can tell from zero, so a claim
//! that arrives with a tighter error than the floor is claiming a resolution the measurement does not have.
//!
//! **A decision with no number is `no-number`, not accepted.** QK-norm was closed by a free diagnostic and 3-bit by a
//! neighbouring arm; neither has a `ΔH` of its own, and a gate that waved them through because the arithmetic had nothing
//! to chew on would be a procedural exception wearing the shape of a pass.
//!
//! **A price cannot be read off the decision it is judging.** `c` converts a MAC into bits, and the honest way to get it
//! is a lever that is not the one on trial. `DECISION` and `C_SOURCE` name the two, and when they are the same the gate
//! says so instead of answering.

use rutrix::knobs::real;

/// A number from the environment, or nothing: an absent key is the difference between a measurement and a guess, and the
/// gate reports it instead of filling it in.
fn given(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|value| value.parse().ok())
}

/// One change: what it does to the price, to the weights and to the work, with the error on the price.
struct Change {
    name: String,
    dh: f64,
    sigma: f64,
    dv: f64,
    dt: f64,
}

/// What one change does to `J`, read both ways: `point` is the change itself and `worst` is the change plus its error.
struct Answer {
    point: f64,
    worst: f64,
    limit: f64,
    dominant: &'static str,
}

fn answer(change: &Change, n: f64, c: f64, floor: f64) -> Answer {
    let sigma = change.sigma.max(floor);
    let price = n * change.dh;
    let weights = 8.0 * change.dv;
    let work = c * change.dt * n;
    let point = price + weights + work;
    let worst = n * sigma + point;
    let terms = [("price", price), ("weights", weights), ("work", work)];
    let dominant = terms
        .iter()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("no NaN in a sum of numbers"))
        .map(|(name, _)| *name)
        .unwrap_or("none");
    Answer { point, worst, limit: -sigma * n, dominant }
}

/// **Every change in a file, in the order they are worth trying.** Each line is `name DH SIGMA DV DT`, and a line whose
/// `DH` is not a number is a change with no number: it is printed with `no-number` and sorted last, because a claim
/// nobody has measured cannot outrank one that was.
fn ranked(path: &str, n: f64, c: f64, floor: f64) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(reason) => {
            eprintln!("CHANGES|{path}: {reason}");
            std::process::exit(2);
        }
    };
    let mut numbered: Vec<(String, Answer)> = Vec::new();
    let mut unnumbered: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 5 {
            unnumbered.push(format!("{} (a line needs a name and four numbers)", fields.first().copied().unwrap_or("")));
            continue;
        }
        let parsed: Option<Vec<f64>> = fields[1..5].iter().map(|value| value.parse().ok()).collect();
        let Some(values) = parsed else {
            unnumbered.push(fields[0].to_string());
            continue;
        };
        let change = Change {
            name: fields[0].to_string(),
            dh: values[0],
            sigma: values[1],
            dv: values[2],
            dt: values[3],
        };
        numbered.push((change.name.clone(), answer(&change, n, c, floor)));
    }
    // The biggest gain first: the change that moves `J` furthest down is the one to try first.
    numbered.sort_by(|a, b| a.1.point.partial_cmp(&b.1.point).expect("no NaN in a sum of numbers"));
    for (at, (name, answer)) in numbered.iter().enumerate() {
        let verdict = if answer.worst < answer.limit { "accepted" } else { "rejected" };
        println!(
            "RANK|{}|{name}|dJ {:.1}|worst {:.1}|limit {:.1}|verdict {verdict}|dominant {}|measured",
            at + 1,
            answer.point,
            answer.worst,
            answer.limit,
            answer.dominant
        );
    }
    for name in &unnumbered {
        println!("RANK|-|{name}|dJ -|worst -|limit -|verdict no-number|dominant none|assumed");
    }
}

fn main() {
    let n = given("N");
    let c = given("C").unwrap_or(0.0);
    let floor = real("FLOOR", 0.0);

    if let Ok(path) = std::env::var("CHANGES") {
        let Some(n) = n else {
            println!("GATE|worst -|limit -|verdict no-number|dominant none|assumed");
            return;
        };
        ranked(&path, n, c, floor);
        return;
    }

    let dh = given("DH");
    let sigma = given("SIGMA");
    let dv = given("DV").unwrap_or(0.0);
    let dt = given("DT").unwrap_or(0.0);

    let (Some(dh), Some(sigma), Some(n)) = (dh, sigma, n) else {
        // The three the constraint cannot be formed without. A missing one is the answer, not a zero.
        println!("GATE|worst -|limit -|verdict no-number|dominant none|assumed");
        return;
    };

    let circular = match (std::env::var("DECISION"), std::env::var("C_SOURCE")) {
        (Ok(decided), Ok(source)) => decided == source && dt != 0.0,
        _ => false,
    };
    if circular {
        println!("GATE|worst -|limit -|verdict no-independent-price|dominant none|assumed");
        return;
    }

    let change = Change { name: String::new(), dh, sigma, dv, dt };
    let answer = answer(&change, n, c, floor);
    let verdict = if answer.worst < answer.limit { "accepted" } else { "rejected" };
    let measured = if std::env::var("ASSUMED").is_ok() { "assumed" } else { "measured" };
    println!(
        "GATE|worst {:.2}|limit {:.2}|verdict {verdict}|dominant {}|{measured}",
        answer.worst, answer.limit, answer.dominant
    );
}
