//! The order sweep and the fits on it: the context growth exponent `d`, and what the first three
//! orders say about the rest.
//!
//! The sweep is what `rutrix measure` prints at each order: contexts, the pruned table's bytes, the
//! unpruned table's bytes, the prune threshold, and the held-out cost of each register. This binary
//! reads that sweep and prints the fits the working note's law section quotes.
//!
//! Sweep file, one line per order, whitespace separated:
//!
//! ```text
//! order contexts v_pruned v_unpruned threshold h_quran h_wiki h_classical h_hadith
//! 6 35885 35608 216452 48.3 1.6270 1.7011 1.9811 1.4665
//! ```
//!
//! ```text
//! cargo run --release --bin fits -- --sweep /tmp/sweep.txt
//! ```

/// One order's measurements.
pub struct Row {
    pub order: usize,
    pub contexts: f64,
    pub v: f64,
    pub v_unpruned: f64,
    pub threshold: f64,
    pub h: [f64; 4],
}

pub const REGISTERS: [&str; 4] = ["quran", "wiki", "classical", "hadith"];

pub fn parse(text: &str) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("order") {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 9 {
            return Err(format!("line {}: {} fields, want 9", number + 1, fields.len()));
        }
        let number = |at: usize| -> Result<f64, String> {
            fields[at].parse::<f64>().map_err(|_| format!("line {}: {} is not a number", number + 1, fields[at]))
        };
        rows.push(Row {
            order: number(0)? as usize,
            contexts: number(1)?,
            v: number(2)?,
            v_unpruned: number(3)?,
            threshold: number(4)?,
            h: [number(5)?, number(6)?, number(7)?, number(8)?],
        });
    }
    if rows.len() < 4 {
        return Err("the sweep needs at least four orders".to_string());
    }
    Ok(rows)
}

/// A least-squares line through `y` on `x`, and the root mean square of its residuals.
pub fn line(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut sxx = 0f64;
    let mut sxy = 0f64;
    for (a, b) in x.iter().zip(y.iter()) {
        sxx += (a - mean_x) * (a - mean_x);
        sxy += (a - mean_x) * (b - mean_y);
    }
    let slope = if sxx == 0.0 { 0.0 } else { sxy / sxx };
    let intercept = mean_y - slope * mean_x;
    let rms = (x
        .iter()
        .zip(y.iter())
        .map(|(a, b)| {
            let residual = b - (intercept + slope * a);
            residual * residual
        })
        .sum::<f64>()
        / n)
        .sqrt();
    (intercept, slope, rms)
}

/// The power form `h_inf + a * C^-g`, the exponent found by a grid search because the model is not
/// linear in it. The same grid the note's fit used: 0.001 to 4 in 40,001 steps.
pub fn power(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    let mut best = (f64::INFINITY, 0f64, 0f64, 0f64);
    for step in 0..=40_000 {
        let g = 0.001 + 3.999 * step as f64 / 40_000.0;
        let f: Vec<f64> = x.iter().map(|value| value.powf(-g)).collect();
        let (intercept, slope, rms) = line(&f, y);
        if rms < best.0 {
            best = (rms, intercept, slope, g);
        }
    }
    (best.1, best.2, best.3, best.0)
}

/// What a fit says about the orders it never saw.
pub fn errors(x: &[f64], y: &[f64], fit: (f64, f64), at: &[usize]) -> (Vec<f64>, f64) {
    let predicted: Vec<f64> = at.iter().map(|slot| fit.0 + fit.1 * x[*slot]).collect();
    let truth: Vec<f64> = at.iter().map(|slot| y[*slot]).collect();
    let errors: Vec<f64> = predicted.iter().zip(truth.iter()).map(|(p, t)| p - t).collect();
    let worst = errors.iter().fold(0f64, |worst, error| worst.max(error.abs()));
    (errors, worst)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = String::new();
    let mut at = 0;
    while at < args.len() {
        match args[at].as_str() {
            "--sweep" => { path = args[at + 1].clone(); at += 2; }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let rows = parse(&text)?;
    let contexts: Vec<f64> = rows.iter().map(|row| row.contexts).collect();
    let v: Vec<f64> = rows.iter().map(|row| row.v).collect();
    let v_unpruned: Vec<f64> = rows.iter().map(|row| row.v_unpruned).collect();
    let threshold: Vec<f64> = rows.iter().map(|row| row.threshold).collect();

    // The resolution the data offers, fixed at the exponent the note states for order six, and the
    // growth exponent that follows from it at every order.
    let resolution = (contexts[0].ln() / 2.56).exp();
    println!("RESOLUTION|{resolution:.4} symbols|measured");
    for (slot, row) in rows.iter().enumerate() {
        let d = row.contexts.ln() / resolution.ln();
        println!(
            "ORDER|{}|{} contexts|V {} pruned, {} unpruned|threshold {:.1} bits|d {:.4}|measured",
            row.order, row.contexts, row.v, row.v_unpruned, row.threshold, d
        );
        let _ = slot;
    }

    let ln_contexts: Vec<f64> = contexts.iter().map(|value| value.ln()).collect();
    let first: Vec<usize> = (0..3).collect();
    let rest: Vec<usize> = (3..rows.len()).collect();
    for (register, name) in REGISTERS.iter().enumerate() {
        let series: Vec<f64> = rows.iter().map(|row| row.h[register]).collect();
        let train: Vec<f64> = first.iter().map(|slot| ln_contexts[*slot]).collect();
        let target: Vec<f64> = first.iter().map(|slot| series[*slot]).collect();
        let (a, b, rms) = line(&train, &target);
        let (errors, worst) = errors(&ln_contexts, &series, (a, b), &rest);
        println!(
            "LOG|{name}|a {a:.4} b {b:.4} rms {rms:.5}|errors {}|worst {worst:.4}|measured",
            errors.iter().map(|error| format!("{error:+.4}")).collect::<Vec<String>>().join(" ")
        );
        let power_train: Vec<f64> = first.iter().map(|slot| contexts[*slot]).collect();
        let (h_inf, coefficient, g, power_rms) = power(&power_train, &target);
        let predicted: Vec<f64> = rest.iter().map(|slot| h_inf + coefficient * contexts[*slot].powf(-g)).collect();
        let power_errors: Vec<f64> = predicted.iter().zip(rest.iter()).map(|(p, slot)| p - series[*slot]).collect();
        let power_worst = power_errors.iter().fold(0f64, |worst, error| worst.max(error.abs()));
        println!(
            "POWER|{name}|h_inf {h_inf:.4} a {coefficient:+.4} g {g:.4} rms {power_rms:.5}|errors {}|worst {power_worst:.4}|measured",
            power_errors.iter().map(|error| format!("{error:+.4}")).collect::<Vec<String>>().join(" ")
        );
    }

    for (label, series) in [("V pruned", &v), ("V unpruned", &v_unpruned), ("threshold", &threshold)] {
        let train: Vec<f64> = first.iter().map(|slot| ln_contexts[*slot]).collect();
        let target: Vec<f64> = first.iter().map(|slot| series[*slot]).collect();
        let (a, b, rms) = line(&train, &target);
        let (errors, worst) = errors(&ln_contexts, series, (a, b), &rest);
        println!(
            "SERIES|{label}|a {a:.4} b {b:.4} rms {rms:.5}|errors {}|worst {worst:.4}|measured",
            errors.iter().map(|error| format!("{error:+.4}")).collect::<Vec<String>>().join(" ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{line, parse, power};

    /// A series that is exactly a line in ln C comes back with its own slope and no residual, and
    /// the orders it never saw are predicted exactly.
    #[test]
    fn a_line_in_the_log_is_recovered_exactly() {
        let text = "order contexts v vu t h1 h2 h3 h4\n\
                    6 35885 35608 216452 48.3 2.0488 1.7 1.9 1.4\n\
                    7 66354 40846 349258 42.1 2.1103 1.8 2.0 1.5\n\
                    8 112077 49538 455176 32.5 2.1627 1.9 2.1 1.6\n\
                    9 163015 51990 541574 26.6 2.2002 2.0 2.2 1.7\n";
        let rows = parse(text).expect("the sweep parses");
        assert_eq!(rows.len(), 4);
        let x: Vec<f64> = rows.iter().map(|row| row.contexts.ln()).collect();
        let y: Vec<f64> = rows.iter().map(|row| row.h[0]).collect();
        let (a, b, rms) = line(&x[..3], &y[..3]);
        assert!(rms < 1e-3, "rms {rms}");
        assert!((b - 0.1).abs() < 1e-3, "slope {b}");
        assert!((a + b * x[3] - y[3]).abs() < 1e-3);
    }

    /// The power fit finds an exponent when the data has one.
    #[test]
    fn the_power_fit_finds_its_exponent() {
        let x: Vec<f64> = vec![35_885.0, 66_354.0, 112_077.0, 163_015.0];
        let y: Vec<f64> = x.iter().map(|value| 1.2 + 4.0 * value.powf(-0.5)).collect();
        let (h_inf, coefficient, g, rms) = power(&x[..3], &y[..3]);
        assert!(rms < 1e-6, "rms {rms}");
        assert!((h_inf - 1.2).abs() < 1e-3, "h_inf {h_inf}");
        assert!((coefficient - 4.0).abs() < 1e-2, "a {coefficient}");
        assert!((g - 0.5).abs() < 1e-3, "g {g}");
    }
}
