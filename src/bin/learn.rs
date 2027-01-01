//! **A law whose reads are learned: each bit picks the bits it reads, with a weight each, and the weights are paid for.**
//!
//! The fixed window is a guess: every bit reads its neighbours. Here bit `i` carries a weight on every bit `j`, a weight of
//! zero means it does not read it, and the sign says whether the bit enters inverted. The key is the pattern of what it
//! reads, so the law can express any selection the fixed window can and others it cannot. **The weights are part of `J`**:
//! `n * n` ternary weights at `log2 3` bits each, plus one table a bit of `2^reads` entries.
//!
//! The training is a loop written here: one weight at a time, refit that bit's table by majority, keep the change only when
//! `J` falls. Two worlds are measured on the same trajectory settings - one planted by the fixed window, one planted by a
//! selection - because a learned law can only win where the fixed window is the wrong description.

use std::process::ExitCode;
use labeed::knobs;
use labeed::world::{Rng, Trajectory};

/// The learned law: a ternary weight on every (bit, source) pair, and a table a bit over the pattern it reads.
#[derive(Clone, Debug)]
pub struct Learned {
    pub n: usize,
    pub weights: Vec<i8>,
    pub tables: Vec<Vec<u8>>,
}

impl Learned {
    fn blank(n: usize) -> Learned {
        Learned { n, weights: vec![0; n * n], tables: (0..n).map(|_| vec![0u8; 1]).collect() }
    }

    fn reads(&self, bit: usize) -> Vec<usize> {
        (0..self.n).filter(|source| self.weights[bit * self.n + source] != 0).collect()
    }

    fn key(&self, state: u16, bit: usize) -> usize {
        let mut key = 0usize;
        let mut slot = 0;
        for source in 0..self.n {
            let weight = self.weights[bit * self.n + source];
            if weight != 0 {
                let value = ((state >> source) & 1) as usize ^ ((weight < 0) as usize);
                key |= value << slot;
                slot += 1;
            }
        }
        key
    }

    fn step(&self, state: u16) -> u16 {
        let mut out = 0u16;
        for bit in 0..self.n {
            out |= (self.tables[bit][self.key(state, bit)] as u16) << bit;
        }
        out
    }

    /// **What the law costs**: every weight, plus its rules counted the way the fixed window's are - equal rules are one
    /// rule, and the assignment and the order are paid for.
    fn bits(&self) -> f64 {
        self.weight_bits() + self.table_bits()
    }

    fn weight_bits(&self) -> f64 {
        (self.n * self.n) as f64 * 3f64.log2()
    }

    fn table_bits(&self) -> f64 {
        let mut distinct: Vec<(Vec<usize>, Vec<u8>)> = Vec::new();
        for bit in 0..self.n {
            let rule = (self.reads(bit), self.tables[bit].clone());
            if !distinct.contains(&rule) {
                distinct.push(rule);
            }
        }
        let tables: f64 = distinct.iter().map(|(_, table)| table.len() as f64).sum();
        tables + (self.n as f64) * (distinct.len() as f64).log2() + (self.n as f64).log2()
    }

    /// The table a bit gets: the majority of what the trajectory says its bit becomes, per pattern.
    fn fit_table(&mut self, bit: usize, pairs: &[(u16, u16)]) {
        let entries = 1usize << self.reads(bit).len();
        let mut votes = vec![(0usize, 0usize); entries];
        for (state, next) in pairs {
            let key = self.key(*state, bit);
            if ((*next >> bit) & 1) as usize == 1 {
                votes[key].1 += 1;
            } else {
                votes[key].0 += 1;
            }
        }
        self.tables[bit] = votes.iter().map(|(zeros, ones)| (ones > zeros) as u8).collect();
    }
}

/// The fixed window law, the baseline: a table a bit on `w` bits around it on a ring.
fn window_key(n: usize, w: usize, state: u16, bit: usize) -> usize {
    let mut key = 0usize;
    let left = w / 2;
    for at in 0..w {
        let source = (bit + n + at).wrapping_sub(left) % n;
        key = (key << 1) | ((state >> source) & 1) as usize;
    }
    key
}

fn window_step(n: usize, w: usize, tables: &[u8], state: u16) -> u16 {
    let width = 1usize << w;
    let mut out = 0u16;
    for bit in 0..n {
        out |= ((tables[bit * width + window_key(n, w, state, bit)] & 1) as u16) << bit;
    }
    out
}

/// The window law fitted to a trajectory at one width, and what it costs.
fn window_fit(n: usize, w: usize, pairs: &[(u16, u16)]) -> (Vec<u8>, usize, f64) {
    let width = 1usize << w;
    let mut tables = vec![0u8; n * width];
    for bit in 0..n {
        let mut votes = vec![(0usize, 0usize); width];
        for (state, next) in pairs {
            let key = window_key(n, w, *state, bit);
            if ((*next >> bit) & 1) as usize == 1 {
                votes[key].1 += 1;
            } else {
                votes[key].0 += 1;
            }
        }
        for (key, (zeros, ones)) in votes.iter().enumerate() {
            tables[bit * width + key] = (ones > zeros) as u8;
        }
    }
    let wrong = pairs.iter().filter(|(state, next)| window_step(n, w, &tables, *state) != *next).count();
    let law_bits = window_bits(n, w, &tables);
    (tables, wrong, law_bits)
}

/// **The price of a fixed window law, in one place.** A window of `w` bits is a table of `2^w` entries a bit; two bits
/// whose tables agree share one table, so the store is the distinct tables, the `n` choices of which table each bit reads
/// (`log2` of the distinct count a bit), and the `n!` assignment of tables to bits. The planted law and the fitted law are
/// the same object and are priced by the same function: a run that printed the planted law at `n·2^w` and the fitted one at
/// this price would be quoting two prices for one law, and the `J` it compares them on would be the difference between the
/// two prices and not between the two laws.
fn window_bits(n: usize, w: usize, tables: &[u8]) -> f64 {
    let width = 1usize << w;
    let mut distinct: Vec<&[u8]> = Vec::new();
    for bit in 0..n {
        let table = &tables[bit * width..(bit + 1) * width];
        if !distinct.contains(&table) {
            distinct.push(table);
        }
    }
    (distinct.len() * width) as f64 + (n as f64) * (distinct.len() as f64).log2() + (n as f64).log2()
}

fn wrong_of(law: &Learned, pairs: &[(u16, u16)]) -> usize {
    pairs.iter().filter(|(state, next)| law.step(*state) != *next).count()
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 8);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let max_w = knobs::number("MAXW", 4);
    let position = (steps as f64).log2() + (n as f64).log2();
    let memorize = n as f64 * (steps + 1) as f64;
    println!("MEMORIZE|bits {memorize:.0}|{} states at {n} bits|measured", steps + 1);

    // **World A** is the world the fixed window was measured on: the same draws in the same order as `rules`.
    let mut rng = Rng::new(seed);
    let planted_w = 3;
    let width = 1usize << planted_w;
    let mut rule_a = vec![0u8; width];
    let mut rule_b = vec![0u8; width];
    for entry in rule_a.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    for entry in rule_b.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    let mut fixed_tables = vec![0u8; n * width];
    for bit in 0..n {
        let rule = if bit % 2 == 0 { &rule_a } else { &rule_b };
        fixed_tables[bit * width..(bit + 1) * width].copy_from_slice(rule);
    }
    let start_a = rng.below(1u64 << n) as u16;
    let world_a = Trajectory::walk_local(
        |state| window_step(n, planted_w, &fixed_tables, state),
        n,
        start_a,
        steps,
        noise,
        &mut rng,
    );

    // **World B** is planted by a selection: each bit reads three bits of its own, with signs.
    let mut planted = Learned::blank(n);
    for bit in 0..n {
        let mut taken = 0;
        while taken < 3 {
            let source = rng.below(n as u64) as usize;
            if planted.weights[bit * n + source] == 0 {
                planted.weights[bit * n + source] = if rng.below(2) == 0 { 1 } else { -1 };
                taken += 1;
            }
        }
    }
    for bit in 0..n {
        let entries = 1usize << planted.reads(bit).len();
        planted.tables[bit] = (0..entries).map(|_| rng.below(2) as u8).collect();
    }
    let start_b = rng.below(1u64 << n) as u16;
    let world_b = Trajectory::walk_local(|state| planted.step(state), n, start_b, steps, noise, &mut rng);

    for (name, trajectory, truth_bits) in [
        ("A fixed window planted", &world_a, window_bits(n, planted_w, &fixed_tables)),
        ("B selection planted", &world_b, planted.bits()),
    ] {
        let pairs = trajectory.pairs();
        println!(
            "WORLD|{name}|n {n}|steps {steps}|noise rate {noise}|noise events {}|truth bits {truth_bits:.0}|measured",
            trajectory.noise.len()
        );
        // The fixed window, grown over its width.
        let mut best_fixed: Option<(f64, usize, usize, f64)> = None;
        for w in 1..=max_w.min(n - 1) {
            let (_, wrong, law_bits) = window_fit(n, w, &pairs);
            let j = law_bits + position * wrong as f64;
            if best_fixed.as_ref().map(|(held, _, _, _)| j < *held).unwrap_or(true) {
                best_fixed = Some((j, w, wrong, law_bits));
            }
        }
        let (j_fixed, w_fixed, wrong_fixed, law_fixed) = best_fixed.expect("a width");
        println!(
            "FIXED|window {w_fixed}|law bits {law_fixed:.0}|wrong {wrong_fixed}|J {j_fixed:.0}|measured"
        );

        // **The training**: for each bit, add the read that lowers its own error most, and stop when none does. The bit's
        // own error is what a wrong transition is made of, so this is the same `J` read one bit at a time.
        let mut law = Learned::blank(n);
        for bit in 0..n {
            law.fit_table(bit, &pairs);
        }
        let bit_error = |law: &Learned, bit: usize| -> usize {
            pairs.iter().filter(|(state, next)| (((law.step(*state) ^ *next) >> bit) & 1) == 1).count()
        };
        let mut rounds = 0;
        loop {
            rounds += 1;
            let mut improved = false;
            for bit in 0..n {
                let held = bit_error(&law, bit);
                let mut best = (held, 0usize, 0i8);
                for source in 0..n {
                    if law.weights[bit * n + source] != 0 {
                        continue;
                    }
                    for candidate in [1i8, -1] {
                        law.weights[bit * n + source] = candidate;
                        law.fit_table(bit, &pairs);
                        let error = bit_error(&law, bit);
                        if error < best.0 {
                            best = (error, source, candidate);
                        }
                        law.weights[bit * n + source] = 0;
                    }
                }
                law.fit_table(bit, &pairs);
                if best.0 < held {
                    law.weights[bit * n + best.1] = best.2;
                    law.fit_table(bit, &pairs);
                    improved = true;
                }
            }
            if !improved || rounds >= 12 {
                break;
            }
        }
        // **Swaps**: a read that was picked early can be the wrong one. Replace one selected read with one that is not,
        // while that lowers the bit's own error, and stop when nothing does.
        let mut swaps = 0;
        loop {
            swaps += 1;
            let mut improved = false;
            for bit in 0..n {
                let held = bit_error(&law, bit);
                let chosen = law.reads(bit);
                let mut best = (held, 0usize, 0usize, 0i8);
                for out in chosen.iter().copied() {
                    let sign = law.weights[bit * n + out];
                    for into in 0..n {
                        if law.weights[bit * n + into] != 0 {
                            continue;
                        }
                        for candidate in [1i8, -1] {
                            law.weights[bit * n + out] = 0;
                            law.weights[bit * n + into] = candidate;
                            law.fit_table(bit, &pairs);
                            let error = bit_error(&law, bit);
                            if error < best.0 {
                                best = (error, out, into, candidate);
                            }
                            law.weights[bit * n + into] = 0;
                            law.weights[bit * n + out] = sign;
                        }
                    }
                }
                law.fit_table(bit, &pairs);
                if best.0 < held {
                    law.weights[bit * n + best.1] = 0;
                    law.weights[bit * n + best.2] = best.3;
                    law.fit_table(bit, &pairs);
                    improved = true;
                }
            }
            if !improved || swaps >= 6 {
                break;
            }
        }
        // **The floor**: the same learned shape given the planted window's reads for free, so the weights' price is the only
        // thing left in the difference. If even this loses, the weights are what lost.
        let mut oracle = Learned::blank(n);
        for bit in 0..n {
            for at in 0..planted_w {
                let source = (bit + n + at).wrapping_sub(planted_w / 2) % n;
                oracle.weights[bit * n + source] = 1;
            }
            oracle.fit_table(bit, &pairs);
        }
        let wrong_oracle = wrong_of(&oracle, &pairs);
        let j_oracle = oracle.bits() + position * wrong_oracle as f64;
        println!(
            "ORACLE|weight bits {:.0}|table bits {:.0}|wrong {wrong_oracle}|J {j_oracle:.0}|measured",
            oracle.weight_bits(),
            oracle.table_bits()
        );
        let wrong_learned = wrong_of(&law, &pairs);
        let j_learned = law.bits() + position * wrong_learned as f64;
        let reads: usize = (0..n).map(|bit| law.reads(bit).len()).sum();
        println!(
            "LEARNED|rounds {rounds}|swaps {swaps}|weight bits {:.0}|table bits {:.0}|reads a bit {:.1}|wrong {wrong_learned}|J {j_learned:.0}|measured",
            law.weight_bits(),
            law.table_bits(),
            reads as f64 / n as f64
        );
        println!(
            "VERDICT|{name}|J fixed {j_fixed:.0}|J learned {j_learned:.0}|learned minus fixed {:+.0}|learned wins {}|oracle minus fixed {:+.0}|measured",
            j_learned - j_fixed,
            j_learned < j_fixed,
            j_oracle - j_fixed
        );
    }
    ExitCode::SUCCESS
}
