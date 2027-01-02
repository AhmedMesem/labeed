//! **`step!`: a step declared once, and the macro derives the code, the price line and the test.**
//!
//! The tree this replaces carried its numbers in code: a width here, a ceiling there, a count beside
//! them, and a reader had to find each one to know what the model cost. Here a step is one declaration -
//! what it computes, what it reads, which law it answers to, what it pays in bits and what it earns in
//! bits - and the macro writes the three things that have to agree with it: the function, the `STEP` line
//! the run prints, and the check that measures the balance.
//!
//! **The counter is on the code and it is in bits.** Each declaration's confidence is `earns - pays`, a
//! number in bits, and not a tally of claims: a declaration that names no measurement does not build,
//! because the only way to get a balance is to run the measurement the declaration names. A declaration
//! is confident exactly as far as its bits are positive, and the run prints the verdict beside the number.
//!
//! Nothing in the model counts. The declarations below are the whole list of what the model does, and
//! their pays add up to `8V + log2 M`, which is the model term of `J` and not a fourth number: a test
//! holds that sum, so a step that quietly costs more than it declares is a red build.

use crate::latent::Map;
use crate::Balance;

/// One declaration: the name is the module, and everything else is what the macro derives from.
///
/// `pays` and `earns` are functions and not numbers, because a price that is a number is a number that
/// stops being true when the shape changes. The macro calls them; it does not remember them.
#[macro_export]
macro_rules! step {
    (
        name: $name:ident,
        model: $model:ty,
        formula: $formula:literal,
        reads: [$($read:literal),* $(,)?],
        law: $law:literal,
        pays: $pays:path,
        earns: $earns:path $(,)?
    ) => {
        pub mod $name {
            use $crate::Balance;

            /// What the step computes, in the spelling the derivation uses.
            pub const FORMULA: &str = $formula;
            /// The variables it reads.
            pub const READS: &[&str] = &[$($read),*];
            /// The law it answers to.
            pub const LAW: &str = $law;

            /// What the step pays, in bits.
            pub fn pays(model: &$model, steps: usize) -> f64 {
                $pays(model, steps)
            }

            /// What the step earns, in bits, measured on the text it is given.
            pub fn earns(model: &$model, text: &[u8], steps: usize) -> f64 {
                $earns(model, text, steps)
            }

            /// The balance: pays and earns, in bits, and nothing counted.
            pub fn balance(model: &$model, text: &[u8], steps: usize) -> Balance {
                Balance::new(pays(model, steps), earns(model, text, steps))
            }

            /// The line the run prints for this declaration.
            pub fn line(model: &$model, text: &[u8], steps: usize) -> String {
                let b = balance(model, text, steps);
                format!(
                    "STEP|{}|pays {:.4}|earns {:.4}|balance {:.4}|pays {:.6e} J|balance {:.6e} J|{}|law {}|reads {}|formula {}|measured",
                    stringify!($name),
                    b.pays,
                    b.earns,
                    b.net(),
                    $crate::joules(b.pays),
                    $crate::joules(b.net()),
                    if b.holds() { "holds" } else { "loses" },
                    LAW,
                    READS.join(","),
                    FORMULA,
                )
            }

            /// The check the generated test runs: the balance is measured, and a balance that is not a
            /// number is a red. The verdict travels in the line; the measurement is what a test can hold.
            pub fn check(model: &$model, text: &[u8], steps: usize) -> Balance {
                let b = balance(model, text, steps);
                assert!(
                    b.pays.is_finite() && b.earns.is_finite(),
                    "{} pays {} and earns {}: a balance that is not a number is not a balance",
                    stringify!($name),
                    b.pays,
                    b.earns,
                );
                assert!(b.pays > 0.0, "{} costs nothing, so it does nothing", stringify!($name));
                b
            }
        }
    };
}

step! {
    name: chain,
    model: crate::latent::Map,
    formula: "h <- h + eta*(tanh(W.h + b) - h)",
    reads: ["W", "b", "eta", "h"],
    law: "state",
    pays: crate::latent::pays_chain,
    earns: crate::latent::earn_chain,
}

step! {
    name: attention,
    model: crate::latent::Map,
    formula: "c = W.h_T + sum_s A_s*W.h_s, A = softmax((W.h_T).(W.h_s)/sqrt(d))",
    reads: ["W", "h_T", "h_s"],
    law: "destiny",
    pays: crate::latent::pays_attention,
    earns: crate::latent::earn_attention,
}

step! {
    name: readout,
    model: crate::latent::Map,
    formula: "p(bit=1) = sigmoid(u.c)",
    reads: ["u", "c"],
    law: "state",
    pays: crate::latent::pays_readout,
    earns: crate::latent::earn_readout,
}

step! {
    name: facttable,
    model: crate::facts::Facts,
    formula: "row <- (c, x) iff N*(H_new - H_old) + 8*(k+1) < 0",
    reads: ["k", "sure", "rows", "text"],
    law: "state",
    pays: crate::facts::pays_facts,
    earns: crate::facts::earn_facts,
}

/// The three `STEP` lines, in the order the model runs them.
pub fn lines(map: &Map, text: &[u8], steps: usize) -> Vec<String> {
    vec![
        chain::line(map, text, steps),
        attention::line(map, text, steps),
        readout::line(map, text, steps),
    ]
}

/// The three balances, measured.
pub fn checks(map: &Map, text: &[u8], steps: usize) -> Vec<Balance> {
    vec![
        chain::check(map, text, steps),
        attention::check(map, text, steps),
        readout::check(map, text, steps),
    ]
}
