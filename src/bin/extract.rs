//! **The law as a product of priced factors, found rather than fitted.**
//!
//! `fit()` takes a form we wrote and returns its numbers. This takes the numbers and returns a form: the model is
//! `y = c · Π fᵢ`, each factor a priced move, and the search adds a factor only when the bits it saves on the residuals are
//! more than the bits it costs to name.
//!
//! **The factors are a closed set, and its size is part of the price.** A factor is one of:
//! - `x^p`, an input raised to a power from a grid of `P` values,
//! - `(x - s)`, an input shifted by `s` from a grid of `S` values - the lag, when the input is a day,
//! - `log x`, the one nonlinearity that is not a power,
//! - `1[x ∈ class]`, an indicator, which is how a law that differs by surface is written. **Not implemented yet**: the
//!   enum below has three factors and this is not one of them, so a law that differs by surface cannot be written here.
//!   The line stays because it is the next factor, not because it is here.
//!
//! Naming a factor costs `log2` of the grid it was chosen from, so a finer grid pays more. The constant costs the bits its
//! own precision needs, and every residual costs `log2(1 + |r|/step)` at the precision the data was written with. **A
//! factor that does not pay is not added**, and the search stops there.
//!
//! Only multiplication and addition are in the model's arithmetic: a product of factors, and a constant multiplying it.

use std::process::ExitCode;

/// **Where the two numbers came from.** `A` and `T` are the NASA NSSDCA Planetary Fact Sheet's mean distance and
/// orbital period - a published measurement, not a choice of this tree. The planet names beside them are a label the
/// lines print, not a quantity a run picked, so they are named in `REGISTRY`.
#[allow(dead_code)]
const CLAIMS: [&str; 2] = ["A", "T"];

/// Mean distance from the Sun, `10^6 km`, NASA NSSDCA Planetary Fact Sheet (metric).
const A: [f64; 8] = [57.9, 108.2, 149.6, 228.0, 778.5, 1432.0, 2867.0, 4515.0];
/// Orbital period, days, same source.
const T: [f64; 8] = [88.0, 224.7, 365.2, 687.0, 4331.0, 10747.0, 30589.0, 59800.0];
const NAMES: [&str; 8] = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"];

/// The grid the exponent is drawn from, and its size is what an exponent costs.
/// How many offsets a shift factor may be drawn from, and its size is what a shift costs.
const SHIFTS: usize = 8;

const POWERS: [f64; 7] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.333_333_3];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Factor {
    Power { column: usize, power: f64 },
    Shift { column: usize, shift: f64 },
    Log { column: usize },
}

impl Factor {
    /// **What it costs to name.** A factor's name is one symbol out of the family the search draws from: `POWERS.len()`
    /// powers, `shifts` offsets and one logarithm. Pricing each kind separately gave three codes - `log2 7`, `log2 8` and
    /// `log2 2` - and their Kraft sum is `7/2^2.81 + 8/2^3 + 1/2 = 2.5`, which is over one: three separate codes cannot be
    /// one prefix code, and the factor's *kind* rode along for free. One code over the union is `log2(7 + 8 + 1) = 4` bits,
    /// and `1.32` bits more than the three names were charging.
    fn bits(&self, shifts: usize) -> f64 {
        ((POWERS.len() + shifts + 1) as f64).log2()
    }

    fn value(&self, columns: &[Vec<f64>], at: usize) -> f64 {
        match self {
            Factor::Power { column, power } => columns[*column][at].powf(*power),
            Factor::Shift { column, shift } => columns[*column][at] - *shift,
            Factor::Log { column } => columns[*column][at].ln(),
        }
    }
}

/// **One model**: a constant and the factors it multiplies.
#[derive(Clone, Debug)]
struct Model {
    factors: Vec<Factor>,
}

impl Model {
    fn predict(&self, columns: &[Vec<f64>], at: usize, constant: f64) -> f64 {
        let mut out = constant;
        for factor in &self.factors {
            out *= factor.value(columns, at);
        }
        out
    }

    /// **The constant in closed form.** A product of factors means `ln y = ln c + Σ ln fᵢ`, so the constant is the mean of
    /// `ln y - Σ ln fᵢ`. Estimating it as a slope through the origin, which this did first, folds the intercept into the
    /// exponent and returns a constant that is wrong by a factor of the input's own scale - and the search then prefers a
    /// cheaper exponent to a right one.
    fn constant(&self, columns: &[Vec<f64>], y: &[f64]) -> f64 {
        let mut total = 0.0;
        let mut count = 0.0;
        for (at, target) in y.iter().enumerate() {
            let mut product = 1.0;
            let mut positive = *target > 0.0;
            for factor in &self.factors {
                let value = factor.value(columns, at);
                if value <= 0.0 {
                    positive = false;
                }
                product *= value;
            }
            if positive && product > 0.0 {
                total += target.ln() - product.ln();
                count += 1.0;
            }
        }
        if count > 0.0 {
            return (total / count).exp();
        }
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (at, target) in y.iter().enumerate() {
            let mut product = 1.0;
            for factor in &self.factors {
                product *= factor.value(columns, at);
            }
            numerator += product * target;
            denominator += product * product;
        }
        if denominator.abs() < 1e-12 {
            return y.iter().sum::<f64>() / y.len() as f64;
        }
        numerator / denominator
    }

    /// **The price of the model**: the constant at the data's precision, every factor's name, and every residual.
    fn bits(&self, columns: &[Vec<f64>], y: &[f64], step: f64, shifts: usize) -> f64 {
        let constant = self.constant(columns, y);
        let high = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let low = y.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut total = ((high - low) / step).log2();
        for factor in &self.factors {
            total += factor.bits(shifts);
        }
        for (at, target) in y.iter().enumerate() {
            let guess = self.predict(columns, at, constant);
            let residual = (target - guess).abs() / step;
            total += (1.0 + residual).log2();
        }
        total
    }

    fn worst(&self, columns: &[Vec<f64>], y: &[f64]) -> f64 {
        let constant = self.constant(columns, y);
        (0..y.len())
            .map(|at| (y[at] - self.predict(columns, at, constant)).abs())
            .fold(0.0f64, f64::max)
    }
}

fn main() -> ExitCode {
    // **The precision the data is written with**: one part in 1024 of the range of each quantity.
    let t_high = T.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let t_low = T.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_step = (t_high - t_low) / 1024.0;
    let columns: Vec<Vec<f64>> = vec![A.to_vec()];
    let names = ["a"];
    let y: Vec<f64> = T.to_vec();

    // **The table is the alternative**: eight periods written at that precision.
    let table_bits = 8.0 * ((t_high - t_low) / t_step).log2();
    // **The names are one code, and the Kraft sum says whether they are one code.** `<= 1` is what makes a prefix code;
    // three names priced separately summed to `2.5` and the kind of factor was free.
    let kraft = (POWERS.len() as f64) * 2f64.powf(-Factor::Power { column: 0, power: 0.5 }.bits(SHIFTS))
        + (SHIFTS as f64) * 2f64.powf(-Factor::Shift { column: 0, shift: 0.0 }.bits(SHIFTS))
        + 2f64.powf(-Factor::Log { column: 0 }.bits(SHIFTS));
    println!(
        "NAMES|power {}|shift {SHIFTS}|log 1|name bits {:.2}|kraft sum {kraft:.3}|one code {}|measured",
        POWERS.len(),
        Factor::Power { column: 0, power: 0.5 }.bits(SHIFTS),
        kraft <= 1.0
    );
    println!("TABLE|bits {table_bits:.0}|eight periods written down|measured");

    // **The empty model**: a constant, and every residual.
    let mut model = Model { factors: Vec::new() };
    let mut bits = model.bits(&columns, &y, t_step, 1);
    println!(
        "STEP|0 factors|bits {bits:.1}|worst {:.3} days|J {bits:.1}|measured",
        model.worst(&columns, &y)
    );

    // **The search**: add the factor that lowers the price most, and stop when none does.
    let mut path = vec![format!("0:{bits:.1}")];
    let low = columns[0].iter().cloned().fold(f64::INFINITY, f64::min);
    let high = columns[0].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    for round in 1..=4 {
        let mut best: Option<(f64, Factor)> = None;
        for (column, _column) in columns.iter().enumerate() {
            for power in POWERS {
                let mut trial = model.clone();
                trial.factors.push(Factor::Power { column, power });
                let price = trial.bits(&columns, &y, t_step, 1);
                if round == 1 && std::env::var("CAND").map(|value| value != "0").unwrap_or(false) {
                    let c = trial.constant(&columns, &y);
                    println!("CAND|{} ^{power}|constant {c:.6}|bits {price:.1}|worst {:.1}|measured", names[column], trial.worst(&columns, &y));
                }
                if best.as_ref().map(|(held, _)| price < *held).unwrap_or(true) {
                    best = Some((price, Factor::Power { column, power }));
                }
            }
            let mut trial = model.clone();
            trial.factors.push(Factor::Log { column });
            let price = trial.bits(&columns, &y, t_step, 1);
            if best.as_ref().map(|(held, _)| price < *held).unwrap_or(true) {
                best = Some((price, Factor::Log { column }));
            }
            // **A shift is a factor too.** On a distance it is a different origin; on a day it is the lag, which is the
            // factor the planet is there to find. The grid is `SHIFTS` offsets across the column's own range, and its size
            // is what naming a shift costs.
            for step in 1..=SHIFTS {
                let shift = low + (high - low) * step as f64 / (SHIFTS as f64 + 1.0);
                let mut trial = model.clone();
                trial.factors.push(Factor::Shift { column, shift });
                let price = trial.bits(&columns, &y, t_step, SHIFTS);
                if best.as_ref().map(|(held, _)| price < *held).unwrap_or(true) {
                    best = Some((price, Factor::Shift { column, shift }));
                }
            }
        }
        match best {
            Some((price, factor)) if price < bits => {
                model.factors.push(factor);
                bits = price;
                let constant = model.constant(&columns, &y);
                println!(
                    "STEP|{round} factors|added {factor:?}|bits {bits:.1}|constant {constant:.6}|worst {:.3} days|J {bits:.1}|measured",
                    model.worst(&columns, &y)
                );
                path.push(format!("{round}:{bits:.1}"));
            }
            Some((price, factor)) => {
                println!(
                    "REFUSE|{round} factors|the best next factor {factor:?} prices {price:.1} against {bits:.1}|not added|measured"
                );
                break;
            }
            None => break,
        }
    }

    // **What came back.**
    let constant = model.constant(&columns, &y);
    println!("LAW|{}|constant {constant:.6}|bits {bits:.1}|factors {}|measured", {
        let mut text = String::new();
        for factor in &model.factors {
            text.push_str(&match factor {
                Factor::Power { column, power } => format!("{}^{power}", names[*column]),
                Factor::Shift { column, shift } => format!("({}-{shift})", names[*column]),
                Factor::Log { column } => format!("log {}", names[*column]),
            });
        }
        if text.is_empty() { "y = c".to_string() } else { format!("y = c * {text}") }
    }, model.factors.len());
    println!("PATH|{}|measured", path.join(" "));

    // **The comparison the search is worth**: the law against the table, and the worst residual against the precision.
    let worst = model.worst(&columns, &y);
    let mut rows = String::new();
    for at in 0..y.len() {
        rows.push_str(&format!("{} {:.1} {:.1} | ", NAMES[at], y[at], model.predict(&columns, at, constant)));
    }
    println!("ROWS|{rows}|measured");
    println!(
        "VERDICT|law {bits:.1}|table {table_bits:.0}|cheaper {}|worst {worst:.3} days|a step {t_step:.3}|residual inside a step {}|measured",
        bits < table_bits,
        worst <= t_step
    );
    ExitCode::SUCCESS
}
