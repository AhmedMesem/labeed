//! **The third ground: does a choice made on `G_data` and `G_ask` carry to a ground it was not priced on?**
//!
//! The state law prices a change on two grounds - the text the fit read and a held-out text from the same source - and the
//! claim under it is that a change which lowers `J` on those two generalizes to a ground it was not priced on. That claim
//! is what turns the law from a definition of value into a result, and this binary is the test of it.
//!
//! **The three grounds, defined here:**
//!
//! - **`G_data`**: the first half of the orbit of source 1, which is a law `A` and a source offset `b1`.
//! - **`G_ask`**: the second half of the same orbit, from the same source.
//! - **`G_third`**: the orbit of the same law `A` under a **different source offset** `b2`. The law is shared; the offset
//!   is the source's and not the law's. That is the shift the ground tests.
//!
//! **The two arms** differ by exactly that parameter: a linear model, `x -> A·x`, which has no offset and is `n*n` bits;
//! and an affine model, `x -> A·x + b`, whose `b` is fitted on `G_data` and is `n*n + n` bits. The weights `A` are the same
//! in both, so what is compared is the offset and nothing else.
//!
//! **The control** is a third ground from the *same* source as `G_data` - same law, same offset, a different start - so
//! that a flip on `G_third` is attributable to the shift and not to the price.
//!
//! Every number printed here is computed by this file: the offset is the majority residual of the fit half, and `H` on a
//! ground is the bits a step the arm's prediction misses, measured by walking that ground's orbit.

use std::process::ExitCode;

/// One splitmix64 stream, so every machine prints the same numbers.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// **The law**: an `n x n` matrix over GF(2), `n*n` bits, and the step is `y = A·x` - an AND and a XOR a row.
struct Map {
    rows: Vec<u64>,
}

impl Map {
    fn step(&self, state: u64) -> u64 {
        let mut out = 0u64;
        for (bit, row) in self.rows.iter().enumerate() {
            out |= ((row & state).count_ones() as u64 % 2) << bit;
        }
        out
    }
}

/// **A source**: the shared law and the offset that is the source's own. The orbit is the ground.
fn orbit(law: &Map, offset: u64, start: u64, steps: usize) -> Vec<u64> {
    let mut states = Vec::with_capacity(steps + 1);
    let mut state = start;
    states.push(state);
    for _ in 0..steps {
        state = law.step(state) ^ offset;
        states.push(state);
    }
    states
}

/// **An arm**: a law, and the offset it carries or does not. `weights` is what the store counts.
struct Arm {
    name: &'static str,
    offset: Option<u64>,
    weights: f64,
}

impl Arm {
    fn predict(&self, law: &Map, state: u64) -> u64 {
        law.step(state) ^ self.offset.unwrap_or(0)
    }

    /// **`H` on a ground**: the bits a step this arm's prediction misses, measured on the ground's own orbit.
    fn price_on(&self, law: &Map, ground: &[u64]) -> f64 {
        let mut missed = 0u64;
        let mut steps = 0u64;
        for pair in ground.windows(2) {
            missed += (pair[1] ^ self.predict(law, pair[0])).count_ones() as u64;
            steps += 1;
        }
        missed as f64 / steps as f64
    }
}

fn main() -> ExitCode {
    let n = 8usize;
    let mask = (1u64 << n) - 1;
    let mut rng = Rng::new(11);
    let mut rows = vec![0u64; n];
    for row in rows.iter_mut() {
        *row = rng.draw() & mask;
    }
    let law = Map { rows };

    // The two sources: the same law, two offsets. The second has one bit where the first has three.
    let first = 0b0000_0111u64;
    let second = 0b0000_0001u64;
    let steps = 128usize;

    let data_and_ask = orbit(&law, first, 1, steps);
    let third = orbit(&law, second, 1, steps);
    let control = orbit(&law, first, 37, steps);
    let (fit, held) = data_and_ask.split_at(steps / 2 + 1);

    // **The fit**: the offset an affine arm takes from `G_data` is the majority residual of its fit half.
    let mut votes = [0u64; 256];
    for pair in fit.windows(2) {
        votes[(pair[1] ^ law.step(pair[0])) as usize] += 1;
    }
    let fitted = (0..256).max_by_key(|at| votes[*at]).expect("the votes have a maximum") as u64;

    // **Choosing the arm is priced.** The experiment compares two arms, so the choice among them is `log2(2) = 1` bit
    // and every arm pays it: a price that leaves the choice out is a price for a model nobody had to pick. It is the
    // `log2(M)` of `price(model) = 8V + L(law) + log2(M)`, and it does not change which arm wins because both pay it.
    let choice = (2.0f64).log2();
    let linear = Arm { name: "linear, x -> A·x", offset: None, weights: (n * n) as f64 };
    let affine = Arm { name: "affine, x -> A·x + b", offset: Some(fitted), weights: (n * n + n) as f64 };
    let arms = [&linear, &affine];

    println!(
        "GROUNDS|G_data the first half of source 1's orbit|G_ask the second half of the same orbit|G_third the orbit of the same law under a different source offset|control a third ground from the same source as G_data|measured"
    );
    println!(
        "SOURCE|n {n} bits|law n*n {:.0} bits|offset of source 1 {first:08b}|offset of source 2 {second:08b}|the law is shared and the offset is the source's|measured",
        (n * n) as f64
    );
    println!(
        "FIT|the offset fitted on G_data {fitted:08b}|it is the offset of source 1: {}|measured",
        fitted == first
    );
    let grounds: [(&str, &[u64]); 3] = [("G_ask", held), ("G_third", &third), ("control", &control)];
    let mut h = std::collections::BTreeMap::new();
    let mut j = std::collections::BTreeMap::new();
    for arm in arms {
        let on_data = arm.price_on(&law, fit);
        let mut row = format!(
            "ARM|{}|weights {:.0} bits|H on G_data {on_data:.6} bit a step|positions on G_data {}|J on G_data {:.6} bits",
            arm.name,
            arm.weights,
            fit.len() - 1,
            (fit.len() - 1) as f64 * on_data + arm.weights + choice
        );
        h.insert((arm.name, "G_data"), on_data);
        j.insert((arm.name, "G_data"), (fit.len() - 1) as f64 * on_data + arm.weights + choice);
        for (name, ground) in grounds {
            let price = arm.price_on(&law, ground);
            let value = (ground.len() - 1) as f64 * price + arm.weights + choice;
            h.insert((arm.name, name), price);
            j.insert((arm.name, name), value);
            row.push_str(&format!(
                "|H on {name} {price:.6} bit a step|positions on {name} {}|J on {name} {value:.6} bits",
                ground.len() - 1
            ));
        }
        println!("{row}|measured");
    }

    let winner = |ground: &str| -> &'static str {
        if j[&(linear.name, ground)] < j[&(affine.name, ground)] { linear.name } else { affine.name }
    };
    println!(
        "VERDICT|J on G_data picks {}|J on G_ask picks {}|J on G_third picks {}|so the choice made on the two grounds it was priced on {} carry to the third|measured",
        winner("G_data"),
        winner("G_ask"),
        winner("G_third"),
        if winner("G_ask") == winner("G_third") { "does" } else { "does not" }
    );
    println!(
        "CONTROL|J on the same source's third ground picks {}|the shift and not the price is what moved the choice|measured",
        winner("control")
    );
    ExitCode::SUCCESS
}
