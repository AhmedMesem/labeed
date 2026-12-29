//! **The gate a claim has to pass before it is called a decision, and the order the claims are worth trying in.**
//!
//! A change is worth making when the worst it could be still beats what it costs:
//!
//! `N·(ΔH + σ) + ΔV·(8 + 4·ρ·c·N) + c·ΔT·N < −σ·N`
//!
//! The left side is the change in `J` read pessimistically: the price moves by the measured `ΔH` plus its own `σ`, every
//! weight it adds or removes is paid at eight bits of storage **and** at what it costs to read it once per position, and
//! the work it adds or removes is paid at `c` bits a MAC on every position the model prices. The read term is Law 18: a
//! cell is `4` bytes in memory, one byte costs `ρ` MACs and a MAC costs `c` bits, so a cell costs `8 + 4·ρ·c·N` bits over
//! the run - 55.4 at `N = 1,192,559`, against the 8 the older form priced. The old form is the case `ρ = 0`.
//!
//! **Five things the gate refuses before it does any arithmetic**, because each is a claim that would otherwise enter as
//! a number: a `σ` with no evaluation point named (a floor borrowed from another point is an assumption, not a floor); a
//! structural arm - one that changes the activation or the shape - read at fewer than three seeds, or read against the
//! base's spread instead of its own; a figure that came from a paper or another ground, which orders the queue and does
//! not decide; and a change to `ΔV` or `ΔT` with no checkpoint measurement behind it, unless it says why that measurement
//! is impossible. The right side is the same `σ` read as a gain that has to be there at all - a change whose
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

/// One change: what it does to the price, to the weights and to the work, with the error on the price, and the shape of
/// the arm that produced it. `from` and `to` are two step counts the arm was read at, `span` and `window` are the two
/// numbers a context claim is made of, and `tools` are the tools two grounds were built with.
struct Change {
    name: String,
    dh: f64,
    sigma: f64,
    dv: f64,
    dt: f64,
    from: Option<f64>,
    to: Option<f64>,
    span: Option<f64>,
    window: Option<f64>,
    tools: Vec<String>,
    at: Option<f64>,
    points: Vec<(f64, f64)>,
    /// The seeds the arm was read at. A structural arm needs three.
    seeds: Option<f64>,
    /// The arm changes the activation or the shape of the computation, so its spread is not the base's.
    structural: bool,
    /// The number came from a paper or another ground: it may order the queue, it may not decide.
    prior: bool,
    /// The checkpoint was measured, so the worst the arm can do is known before it is trained.
    checked: bool,
    /// Why the checkpoint measurement cannot be made. An arm with neither is refused.
    nocheck: Option<String>,
}

/// **The floor at the point an arm was read at.** The floor is not a property of the ground, it is a property of the
/// ground at a step count: three seeds at 20,000 steps spread 0.0381 and three at 400,000 spread 0.0020, nineteen times
/// tighter. So a verdict reads the floor from the point its own arm names, and an arm that names no point, or a point the
/// table has no floor for, has no floor rather than somebody else's.
struct Floors(Vec<(f64, f64)>);

impl Floors {
    fn named(text: &str) -> Floors {
        Floors(
            text.split(',')
                .filter_map(|pair| {
                    let (at, floor) = pair.split_once(':')?;
                    Some((at.trim().parse().ok()?, floor.trim().parse().ok()?))
                })
                .collect(),
        )
    }

    fn at(&self, point: f64) -> Option<f64> {
        self.0.iter().find(|(at, _)| *at == point).map(|(_, floor)| *floor)
    }
}

/// **The `ΔH` a change has to beat.** The gate accepts when `n·(ΔH + σ) + 8·ΔV + c·ΔT·n < −σ·n`, and every term except
/// the first is known before the arm is run, so the bar on `ΔH` is `−2σ − (8·ΔV + c·ΔT·n)/n`. A change whose `ΔH` is not
/// under its bar is a measurement to make, not a decision to take.
fn bar(change: &Change, n: f64, c: f64, rho: f64, sigma: f64) -> f64 {
    let bits = given("BITS").unwrap_or(8.0);
    -2.0 * sigma - (cell(bits, c, rho, n) * change.dv + c * change.dt * n) / n
}

/// **What one cell costs over the run.** Eight bits of storage plus the read: `4` bytes in memory, `ρ` MACs a byte, `c`
/// bits a MAC, `N` positions. 55.4 bits at `N = 1,192,559` against the 8 the older form priced, and the term that turned
/// the ranking of every structural idea over.
fn cell(bits: f64, c: f64, rho: f64, n: f64) -> f64 {
    // **What is read is what is stored.** The bytes on the wire are `bits/8` and dequantizing them is register work after
    // the read, so the read costs `(bits/8)*rho` multiply-adds and not four bytes whatever the width. A cell is then
    // `bits + (bits/8)*rho*c*n` bits in `J`: at 8 bits, 19.9 against the 55.4 the four-byte form priced.
    bits + (bits / 8.0) * rho * c * n
}

/// **The three laws a verdict is read through, before the arithmetic.** A verdict that ignores the shape of the arm is a
/// number about an experiment nobody ran: a "more steps" arm whose slope is under the ground's floor has stopped, a
/// context claim that leaves `WINDOW` where it was cannot have moved the context, and two tools are two grounds.
fn judged(change: &Change, answer: &Answer, floor: f64, run_window: Option<f64>) -> &'static str {
    // **A prior orders the queue and does not decide.** A figure from a paper, another project or another ground is a
    // reason to try something first; it is not a measurement of this model on this text, and the gate says which it is
    // reading rather than letting the two look the same on one line.
    if change.prior {
        return "prior";
    }
    // **A structural arm is judged on its own spread.** Changing the activation or the shape makes the run itself more
    // variable - 0.0262 against a base's 0.0020 on the same ground - so the base's floor is the wrong one and one seed is
    // a coin: the first seed of the rectifier read -0.0356 and the three read -0.0040 +- 0.0281.
    if change.structural {
        if change.seeds.unwrap_or(1.0) < 3.0 {
            return "structural-one-seed";
        }
        if !change.sigma.is_finite() || change.sigma <= 0.0 {
            return "structural-no-spread";
        }
    }
    // **A floor with no point is somebody else's floor.** Sigma is a function of the evaluation point and it does not
    // fall monotonically, so it is read where the decision is made or it is not read at all.
    if change.at.is_none() {
        return "sigma-without-point";
    }
    // **A change to V or T is bounded from a checkpoint before it is trained.** The loss of the arm applied to a trained
    // walk is the worst the arm can do, and if that already exceeds the allowance the run is not worth making. An arm
    // that says why the measurement is impossible is read on its numbers and carries the reason.
    if (change.dv != 0.0 || change.dt != 0.0) && !change.checked && change.nocheck.is_none() {
        return "no-checkpoint";
    }
    if change.tools.len() > 1 && change.tools.windows(2).any(|pair| pair[0] != pair[1]) {
        return "two-tools";
    }
    if change.span.is_some() || change.window.is_some() {
        let moved = matches!((change.window, run_window), (Some(claimed), Some(run)) if (claimed - run).abs() > f64::EPSILON);
        if !moved {
            return "zero-by-construction";
        }
    }
    // **The slope is read on the points, not on the means of the points.** A mean over the last four points of a run that
    // is still falling reads as flat, because the last point - the best one - is averaged with the three before it. The
    // slope is the least-squares line through the points themselves, per 100,000 steps, and it is read against the floor
    // at the end of the run: 0.0048 per 100,000 is a stopped walk against 0.0381 and a moving one against 0.0020.
    if let Some(slope) = change.slope()
        && slope.abs() < floor
    {
        return "stopped";
    }
    if answer.worst < answer.limit { "accepted" } else { "rejected" }
}

impl Change {
    /// **The slope of the walk over the points it was read at**, per 100,000 steps, or from the two ends when only the
    /// ends are given. `None` when the arm is not a "more steps" arm.
    fn slope(&self) -> Option<f64> {
        if self.points.len() >= 2 {
            let count = self.points.len() as f64;
            let mean_step = self.points.iter().map(|(step, _)| step).sum::<f64>() / count;
            let mean_price = self.points.iter().map(|(_, price)| price).sum::<f64>() / count;
            let (mut top, mut bottom) = (0.0, 0.0);
            for (step, price) in &self.points {
                let step = step / 100_000.0;
                top += (step - mean_step / 100_000.0) * (price - mean_price);
                bottom += (step - mean_step / 100_000.0).powi(2);
            }
            return (bottom > 0.0).then_some(top / bottom);
        }
        match (self.from, self.to) {
            (Some(from), Some(to)) if to > from => Some(self.dh / ((to - from) / 100_000.0)),
            _ => None,
        }
    }
}

/// The `key=value` fields a line may carry after its four numbers.
fn extra(change: &mut Change, fields: &[&str]) {
    for field in fields {
        // **A flag with no value is still a flag.** `checked`, `structural` and `prior` say what kind of number the line
        // carries and carry none themselves, so they are read before the `key=value` split rather than falling through it.
        match *field {
            "checked" => {
                change.checked = true;
                continue;
            }
            "structural" => {
                change.structural = true;
                continue;
            }
            "prior" => {
                change.prior = true;
                continue;
            }
            _ => {}
        }
        let Some((key, value)) = field.split_once('=') else { continue };
        match key {
            "from" => change.from = value.parse().ok(),
            "to" => change.to = value.parse().ok(),
            "span" => change.span = value.parse().ok(),
            "window" => change.window = value.parse().ok(),
            "tool" => change.tools.push(value.to_string()),
            "seeds" => change.seeds = value.parse().ok(),
            "nocheck" => change.nocheck = Some(value.replace('_', " ")),
            "at" => change.at = value.parse().ok(),
            "points" => {
                change.points = value
                    .split(';')
                    .filter_map(|pair| {
                        let (step, price) = pair.split_once(':')?;
                        Some((step.trim().parse().ok()?, price.trim().parse().ok()?))
                    })
                    .collect()
            }
            _ => {}
        }
    }
}

/// What one change does to `J`, read both ways: `point` is the change itself and `worst` is the change plus its error.
struct Answer {
    point: f64,
    worst: f64,
    limit: f64,
    dominant: &'static str,
}

fn answer(change: &Change, n: f64, c: f64, rho: f64, floor: f64) -> Answer {
    let bits = given("BITS").unwrap_or(8.0);
    let sigma = change.sigma.max(floor);
    let price = n * change.dh;
    let weights = cell(bits, c, rho, n) * change.dv;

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
fn ranked(path: &str, n: f64, c: f64, rho: f64, floor: f64) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(reason) => {
            eprintln!("CHANGES|{path}: {reason}");
            std::process::exit(2);
        }
    };
    let mut numbered: Vec<(String, Change, Answer, f64)> = Vec::new();
    let mut unnumbered: Vec<String> = Vec::new();
    let mut floorless: Vec<String> = Vec::new();
    let floors = Floors::named(&std::env::var("FLOORS").unwrap_or_default());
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
        // **A number that is not a number is no number.** `nan` parses as a float and would be sorted and compared as
        // one, so a line carrying it is read as a claim with nothing measured rather than as a claim with an error.
        let Some(values) = parsed.filter(|values: &Vec<f64>| values.iter().all(|value| value.is_finite())) else {
            unnumbered.push(fields[0].to_string());
            continue;
        };
        let mut change = Change {
            name: fields[0].to_string(),
            dh: values[0],
            sigma: values[1],
            dv: values[2],
            dt: values[3],
            from: None,
            to: None,
            span: None,
            window: None,
            tools: Vec::new(),
            at: None,
            points: Vec::new(),
            seeds: None,
            structural: false,
            prior: false,
            checked: false,
            nocheck: None,
        };
        extra(&mut change, &fields[5..]);
        let here = match change.at {
            Some(point) => floors.at(point),
            None => Some(floor),
        };
        let Some(here) = here else {
            floorless.push(format!("{} (no floor at {} steps)", change.name, change.at.unwrap_or(0.0)));
            continue;
        };
        let verdict = answer(&change, n, c, rho, here);
        numbered.push((change.name.clone(), change, verdict, here));
    }
    // The biggest gain first: the change that moves `J` furthest down is the one to try first.
    numbered.sort_by(|a, b| a.2.point.partial_cmp(&b.2.point).expect("no NaN in a sum of numbers"));
    let run_window = given("WINDOW");
    for (at, (name, change, answer, here)) in numbered.iter().enumerate() {
        let sigma = change.sigma.max(*here);
        let verdict = judged(change, answer, *here, run_window);
        let point = match change.at {
            Some(point) => format!("{point}"),
            None => "-".to_string(),
        };
        println!(
            "RANK|{}|{name}|at {point}|floor {here:.4}|slope {}|dJ {:.1}|worst {:.1}|limit {:.1}|verdict {verdict}|dominant {}|bar dh {:.4}|measured",
            at + 1,
            change.slope().map_or("-".to_string(), |slope| format!("{slope:.4}")),
            answer.point,
            answer.worst,
            answer.limit,
            answer.dominant,
            bar(change, n, c, rho, sigma)
        );
    }
    for name in &floorless {
        println!("RANK|-|{name}|at -|floor -|dJ -|worst -|limit -|verdict no-floor-at-point|dominant none|assumed");
    }
    for name in &unnumbered {
        println!("RANK|-|{name}|dJ -|worst -|limit -|verdict no-number|dominant none|assumed");
    }
}

fn main() {
    let n = given("N");
    let c = given("C").unwrap_or(0.0);
    // The price of a byte in MACs, measured on the machine the model runs on: 0.475 +- 0.024, and flat in buffer size.
    let rho = given("RHO").unwrap_or(0.475);
    let floor = real("FLOOR", 0.0);

    if let Ok(path) = std::env::var("CHANGES") {
        let Some(n) = n else {
            println!("GATE|worst -|limit -|verdict no-number|dominant none|assumed");
            return;
        };
        ranked(&path, n, c, rho, floor);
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

    let mut change = Change {
        name: String::new(),
        dh,
        sigma,
        dv,
        dt,
        from: None,
        to: None,
        span: None,
        window: None,
        tools: Vec::new(),
        at: None,
        points: Vec::new(),
        seeds: None,
        structural: false,
        prior: false,
        checked: false,
        nocheck: None,
    };
    let extra_fields: Vec<String> = std::env::var("SHAPE").map(|v| v.split_whitespace().map(|s| s.to_string()).collect()).unwrap_or_default();
    let borrowed: Vec<&str> = extra_fields.iter().map(String::as_str).collect();
    extra(&mut change, &borrowed);
    let floors = Floors::named(&std::env::var("FLOORS").unwrap_or_default());
    let Some(here) = change.at.map_or(Some(floor), |point| floors.at(point)) else {
        println!("GATE|worst -|limit -|verdict no-floor-at-point|dominant none|assumed");
        return;
    };
    let answer = answer(&change, n, c, rho, here);
    let verdict = judged(&change, &answer, here, given("WINDOW"));
    let measured = if std::env::var("ASSUMED").is_ok() { "assumed" } else { "measured" };
    println!(
        "GATE|worst {:.2}|limit {:.2}|verdict {verdict}|dominant {}|floor {here:.4}|{measured}",
        answer.worst, answer.limit, answer.dominant
    );
}
