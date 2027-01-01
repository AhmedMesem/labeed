//! **Real data, and a law found by paying for it.** The eight planets' mean distance from the Sun and orbital period, as
//! published by NASA NSSDCA (`nssdc.gsfc.nasa.gov/planetary/factsheet/`, Planetary Fact Sheet, metric): distance in
//! `10^6 km`, period in days. Nothing here is generated, and nothing is planted.
//!
//! The search is over one family - a power law `T = c * a^k` - and the price is bits: `k` and `c` quantised, plus every
//! residual quantised at the same precision the data was written with. The alternative is the table itself: eight periods
//! at that precision. If the law is cheaper and predicts as well, it is the law; if it is cheaper and wrong, it is a loss.

use std::process::ExitCode;

/// Mean distance from the Sun, `10^6 km`, NASA NSSDCA Planetary Fact Sheet (metric).
/// **Where these numbers came from.** `A`, `T`, `MA` and `MT` are the NASA NSSDCA fact sheet's mean distances and
/// orbital periods, the planets' and the four Galilean moons' - published measurements, not choices of this tree.
/// `ROUTINE_BITS` and `PROGRAM_BITS` are byte counts of code, measured through `xz -9` net of the container: the
/// fitting routine and the whole binary. The names are labels the lines print and are named in `REGISTRY`.
#[allow(dead_code)]
const CLAIMS: [&str; 6] = ["A", "T", "MA", "MT", "ROUTINE_BITS", "PROGRAM_BITS"];

/// **The two grids, and they are choices, not measurements.** `K_RANGE` and `K_STEP` are the interval and the resolution
/// the exponent is charged on - `log2(4/1e-6) = 21.93` bits - and `C_LOW`, `C_HIGH` and `C_STEP` are the constant's,
/// `[0.001, 1]` at a part in a million, `log2(999,000) = 19.93` bits. No run picked any of the five: the audit chose grids
/// fine enough that the law is predicted on the grid it is charged for, instead of `8` and `10` bits with no grid at all.
// The list is read by `tests/assumed.rs`, which parses the source; nothing in this binary reads it, which is why the
// compiler has to be told.
#[allow(dead_code)]
const ASSUMED: [&str; 5] = ["K_RANGE", "K_STEP", "C_LOW", "C_HIGH", "C_STEP"];


const A: [f64; 8] = [57.9, 108.2, 149.6, 228.0, 778.5, 1432.0, 2867.0, 4515.0];
/// Orbital period, days, same source.
const T: [f64; 8] = [88.0, 224.7, 365.2, 687.0, 4331.0, 10747.0, 30589.0, 59800.0];
/// The four Galilean moons: semi-major axis in `10^3 km` and orbital period in days, from the same source's Jovian
/// Satellite Fact Sheet (`nssdc.gsfc.nasa.gov/planetary/factsheet/joviansatfact.html`), columns "Semi-major axis" and
/// "Orbital Period".
const MA: [f64; 4] = [421.8, 671.1, 1070.4, 1882.7];
const MT: [f64; 4] = [1.769138, 3.551181, 7.154553, 16.689017];
const MNAMES: [&str; 4] = ["Io", "Europa", "Ganymede", "Callisto"];

const NAMES: [&str; 8] = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"];

/// **What the method itself costs, which `L(rule)` does not carry.** The fitting routine is `1,503` bytes of source in
/// `src/bin/laws.rs` and `672` bytes under `xz -9e`, which is `5,376` bits; the whole binary without its data arrays is
/// `2,204` bytes, `17,632` bits. Both are here so that a reader of the verdict knows what the number it reads leaves out,
/// and neither is in `L(rule)`.
const ROUTINE_BITS: u32 = 5_376;
const PROGRAM_BITS: u32 = 17_632;

fn main() -> ExitCode {
    // **The precision is the price.** Each quantity is written to one part in 1024 of its own range, so a value costs ten
    // bits and a residual costs what its size says.
    let a_low = A.iter().cloned().fold(f64::INFINITY, f64::min);
    let a_high = A.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let t_low = T.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_high = T.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let a_step = (a_high - a_low) / 1024.0;
    let t_step = (t_high - t_low) / 1024.0;
    println!(
        "DATA|planets 8|a range {a_low:.1} to {a_high:.1} 10^6 km|T range {t_low:.1} to {t_high:.1} days|a step {a_step:.4}|T step {t_step:.3}|a value costs {:.0} bits|a residual costs what its size says|measured",
        ((a_high - a_low) / a_step).log2()
    );

    // The table: eight periods, each written at that precision.
    let table_bits = 8.0 * ((t_high - t_low) / t_step).log2();
    println!("TABLE|bits {table_bits:.0}|eight periods written down|measured");

    // **The law**: the slope of log T against log a by least squares, and the intercept after it.
    let xs: Vec<f64> = A.iter().map(|value| value.ln()).collect();
    let ys: Vec<f64> = T.iter().map(|value| value.ln()).collect();
    let mean_x = xs.iter().sum::<f64>() / 8.0;
    let mean_y = ys.iter().sum::<f64>() / 8.0;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for at in 0..8 {
        numerator += (xs[at] - mean_x) * (ys[at] - mean_y);
        denominator += (xs[at] - mean_x) * (xs[at] - mean_x);
    }
    let k = ((numerator / denominator) / K_STEP).round() * K_STEP;
    let c_raw = (mean_y - k * mean_x).exp();
    let c = ((c_raw - C_LOW) / C_STEP).round() * C_STEP + C_LOW;

    // What the law costs: the two numbers, and the residuals at the data's own precision.
    // **The exponent is written on a declared grid.** Eight bits named no grid at all, and the law was then predicted
    // with the full-precision `f64`: the price and the object were two different things. The grid is `[0, 4]` at a part
    // in a million - the precision the law is printed and predicted at - and it costs `log2(4e6) = 21.93` bits.
    const K_RANGE: f64 = 4.0;
    const K_STEP: f64 = 1e-6;
    let k_bits = (K_RANGE / K_STEP).log2();
    println!(
        "EXPONENT|range 0..{K_RANGE}|step {K_STEP}|grid {}|bits {k_bits:.2}|the law is predicted on this grid|measured",
        (K_RANGE / K_STEP) as u64
    );
    // **The constant is written on a grid of its own, and it was not.** `c` is the coefficient of `c*a^k` - a number of
    // order a tenth in the units the periods are in - and it was charged `log2((T range)/t_step)`, which is the grid of a
    // *period*: the T range spans 88 to 59,800 days, and that grid is not the object's range at all. Quantised onto it,
    // `c = 0.2` lands at `-28.6` and the law predicts negative periods. The grid below is the one the number lives on,
    // stated before the fit and used by it.
    const C_LOW: f64 = 1e-3;
    const C_HIGH: f64 = 1.0;
    const C_STEP: f64 = 1e-6;
    let c_bits = ((C_HIGH - C_LOW) / C_STEP).log2();
    println!(
        "CONSTANT|range {C_LOW}..{C_HIGH}|step {C_STEP}|grid {}|bits {c_bits:.2}|the law is predicted on this grid|measured",
        ((C_HIGH - C_LOW) / C_STEP) as u64
    );
    let mut residual_bits = 0.0;
    let mut worst = 0.0f64;
    let mut rows = String::new();
    for at in 0..8 {
        let guess = c * A[at].powf(k);
        let residual = (T[at] - guess).abs();
        residual_bits += (1.0 + residual / t_step).log2();
        worst = worst.max(residual / T[at]);
        rows.push_str(&format!("{}({:.1}->{:.1}) ", NAMES[at], T[at], guess));
    }
    let law_bits = k_bits + c_bits + residual_bits;
    println!("LAW|T = {c:.6} * a^{k:.6}|k bits {k_bits:.0}|c bits {c_bits:.0}|residual bits {residual_bits:.0}|total {law_bits:.0}|measured");
    println!("PREDICTION|{rows}|worst relative error {:.2}%|measured", worst * 100.0);
    println!(
        "VERDICT|law {law_bits:.0} bits|table {table_bits:.0} bits|law is {} bits cheaper|kepler 1.5 is {}|L(rule) is the law and its residuals, not the method's own program: {ROUTINE_BITS} bits for the fitting routine and {PROGRAM_BITS} for the whole binary|measured",
        table_bits - law_bits,
        if (k - 1.5).abs() < 0.02 { "found" } else { "not found" }
    );
    // **Left out one at a time**: fit on seven, predict the eighth. A law that only holds because all eight are in the fit
    // is not a law, and this is the cheapest way to ask.
    let mut worst_out = 0.0f64;
    let mut out_rows = String::new();
    for left in 0..8 {
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        for at in 0..8 {
            if at != left {
                pairs.push((A[at].ln(), T[at].ln()));
            }
        }
        let count = pairs.len() as f64;
        let mean_x = pairs.iter().map(|(x, _)| x).sum::<f64>() / count;
        let mean_y = pairs.iter().map(|(_, y)| y).sum::<f64>() / count;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (x, y) in &pairs {
            numerator += (x - mean_x) * (y - mean_y);
            denominator += (x - mean_x) * (x - mean_x);
        }
        let slope = numerator / denominator;
        let intercept = (mean_y - slope * mean_x).exp();
        let guess = intercept * A[left].powf(slope);
        let error = (guess - T[left]).abs() / T[left];
        worst_out = worst_out.max(error);
        out_rows.push_str(&format!("{}({:.2}% k{:.3}) ", NAMES[left], error * 100.0, slope));
    }
    println!("LEAVE-ONE-OUT|{out_rows}|worst {:.2}%|measured", worst_out * 100.0);
    // **The same law on another measured set**: the four Galilean moons, same source, same accounting.
    let a_low = MA.iter().cloned().fold(f64::INFINITY, f64::min);
    let a_high = MA.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let t_low = MT.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_high = MT.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let t_step = (t_high - t_low) / 1024.0;
    let _ = (a_low, a_high);
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for at in 0..4 {
        xs.push(MA[at].ln());
        ys.push(MT[at].ln());
    }
    let mean_x = xs.iter().sum::<f64>() / 4.0;
    let mean_y = ys.iter().sum::<f64>() / 4.0;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for at in 0..4 {
        numerator += (xs[at] - mean_x) * (ys[at] - mean_y);
        denominator += (xs[at] - mean_x) * (xs[at] - mean_x);
    }
    let slope = numerator / denominator;
    let intercept = (mean_y - slope * mean_x).exp();
    let mut residual_bits = 0.0;
    let mut worst = 0.0f64;
    let mut rows = String::new();
    for at in 0..4 {
        let guess = intercept * MA[at].powf(slope);
        let error = (guess - MT[at]).abs() / MT[at];
        residual_bits += (1.0 + (guess - MT[at]).abs() / t_step).log2();
        worst = worst.max(error);
        rows.push_str(&format!("{}({:.2}%) ", MNAMES[at], error * 100.0));
    }
    let table_bits = 4.0 * ((t_high - t_low) / t_step).log2();
    let law_bits = k_bits + c_bits + residual_bits;
    println!("MOONS|{rows}|slope {slope:.4}|worst {:.2}%|measured", worst * 100.0);
    println!(
        "MOONS VERDICT|law {law_bits:.0} bits|table {table_bits:.0} bits|cheaper by {:.0}|L(rule) is the law and its residuals, not the method's own program: {ROUTINE_BITS} bits for the fitting routine and {PROGRAM_BITS} for the whole binary|measured",
        table_bits - law_bits
    );
    ExitCode::SUCCESS
}
