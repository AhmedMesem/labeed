//! **The gate a claim has to pass before it is called a decision.**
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
//! **`σ` is never smaller than `FLOOR`.** The floor is the smallest difference this ground can tell from zero, so a claim
//! that arrives with a tighter error than the floor is claiming a resolution the measurement does not have.
//!
//! **A decision with no number is `no-number`, not accepted.** QK-norm was closed by a free diagnostic and 3-bit by a
//! neighbouring arm; neither has a `ΔH` of its own, and a gate that waved them through because the arithmetic had nothing
//! to chew on would be a procedural exception wearing the shape of a pass.
//!
//! **A price cannot be read off the decision it is judging.** `c` converts a MAC into bits, and the honest way to get it
//! is a lever that is not the one on trial: a price measured on FF=32 and then used to pass or fail FF=32 is a number
//! agreeing with itself. `DECISION` and `C_SOURCE` name the two, and when they are the same the gate says so.

use rutrix::knobs::real;

/// A number from the environment, or nothing: an absent key is the difference between a measurement and a guess, and the
/// gate reports it instead of filling it in.
fn given(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|value| value.parse().ok())
}

fn main() {
    let dh = given("DH");
    let sigma = given("SIGMA");
    let dv = given("DV").unwrap_or(0.0);
    let dt = given("DT").unwrap_or(0.0);
    let n = given("N");
    let c = given("C").unwrap_or(0.0);
    let floor = real("FLOOR", 0.0);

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

    let sigma = sigma.max(floor);
    let price = n * (dh + sigma);
    let weights = 8.0 * dv;
    // The work is per symbol and the price is paid on every position, so the term carries `N` with it.
    let work = c * dt * n;
    let worst = price + weights + work;
    let limit = -sigma * n;

    // Which term decided it: the one that moves `worst` furthest toward the verdict's side.
    let terms = [("price", price), ("weights", weights), ("work", work)];
    let dominant = terms
        .iter()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("no NaN in a sum of numbers"))
        .map(|(name, _)| *name)
        .unwrap_or("none");

    let verdict = if worst < limit { "accepted" } else { "rejected" };
    let measured = if std::env::var("ASSUMED").is_ok() { "assumed" } else { "measured" };
    println!("GATE|worst {worst:.2}|limit {limit:.2}|verdict {verdict}|dominant {dominant}|{measured}");
}
