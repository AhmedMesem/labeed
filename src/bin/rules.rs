//! **Rules, not one split: every bit is a local rule on a window of its neighbours, and equal rules are one sublaw.**
//!
//! The law is a table a bit - `n` small functions, each reading a window of `w` bits around its own position on a ring, and
//! each returning one bit. Bits whose tables came out identical are one rule, and that is what a sublaw is here: one rule
//! the space repeats.
//!
//! **The search grows, it does not enumerate.** It starts at `w = 1` and widens the window by one bit at a time, keeping the
//! wider one only when `J` falls. The alternative - every scope of every size - is a different experiment and is printed
//! beside it as the count of what was *not* looked at.
//!
//! `J` = the distinct rules' tables + which rule each bit uses + the width + the details (`log2(steps) + log2(n)` a
//! transition the law cannot explain).

use std::process::ExitCode;
use labeed::world::{Rng, Trajectory};
use labeed::knobs;

/// A law: one table a bit, `2^w` entries of one bit each, read from the window around the bit.
#[derive(Clone, Debug)]
pub struct Local {
    pub n: usize,
    pub w: usize,
    /// `n * 2^w` entries, bit `i`'s table at `i * 2^w .. (i+1) * 2^w`.
    pub tables: Vec<u8>,
}

impl Local {
    /// The window around bit `i`, as a key: the bits `i - w/2 .. i + w/2` on a ring, the first one the high bit.
    pub fn key(&self, state: u16, bit: usize) -> usize {
        let mut key = 0usize;
        let left = self.w / 2;
        for at in 0..self.w {
            let source = (bit + self.n + at).wrapping_sub(left) % self.n;
            key = (key << 1) | ((state >> source) & 1) as usize;
        }
        key
    }

    pub fn step(&self, state: u16) -> u16 {
        let width = 1usize << self.w;
        let mut out = 0u16;
        for bit in 0..self.n {
            let entry = self.tables[bit * width + self.key(state, bit)];
            out |= ((entry & 1) as u16) << bit;
        }
        out
    }

    /// **The rules as distinct tables**, in order of first use: the sublaw structure.
    pub fn distinct(&self) -> Vec<Vec<u8>> {
        let width = 1usize << self.w;
        let mut seen: Vec<Vec<u8>> = Vec::new();
        for bit in 0..self.n {
            let table = self.tables[bit * width..(bit + 1) * width].to_vec();
            if !seen.contains(&table) {
                seen.push(table);
            }
        }
        seen
    }

    /// Which rule each bit uses, as an index into `distinct`.
    pub fn use_of(&self) -> Vec<usize> {
        let width = 1usize << self.w;
        let rules = self.distinct();
        (0..self.n)
            .map(|bit| {
                let table = &self.tables[bit * width..(bit + 1) * width];
                rules.iter().position(|rule| rule == table).expect("every table is one of the distinct ones")
            })
            .collect()
    }

    /// **What the law costs**: the distinct rules' tables, which rule each bit uses, and the width it reads at.
    /// The width is not a number the law carries on its own: it is a choice out of the `widths` the run tries, so it
    /// costs `log2(widths)` and not `log2(w+1)` - which was a self-delimiting code for `w` that happened to give the same
    /// number at `w = 3` and was a bit short at `w = 1`.
    pub fn bits(&self, widths: usize) -> f64 {
        let rules = self.distinct().len() as f64;
        let width = (1usize << self.w) as f64;
        rules * width + (self.n as f64) * rules.log2() + (widths as f64).log2()
    }

    pub fn line(&self, widths: usize) -> String {
        format!(
            "LAW|n {}|window {}|rules {}|use {:?}|bits {:.0}|set",
            self.n,
            self.w,
            self.distinct().len(),
            self.use_of(),
            self.bits(widths)
        )
    }
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let max_w = knobs::number("MAXW", 4);
    let mut rng = Rng::new(seed);

    // **The planted law**: two rules on a window of three, one used by the even bits and one by the odd ones.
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
    let mut tables = vec![0u8; n * width];
    for bit in 0..n {
        let rule = if bit % 2 == 0 { &rule_a } else { &rule_b };
        tables[bit * width..(bit + 1) * width].copy_from_slice(rule);
    }
    let truth = Local { n, w: planted_w, tables };
    let start = rng.below(1u64 << n) as u16;
    let trajectory = Trajectory::walk_local(|state| truth.step(state), n, start, steps, noise, &mut rng);
    println!(
        "WORLD|n {n}|states {}|steps {steps}|noise rate {noise}|start {start:x}|noise events {}|the search sees the states only|measured",
        1u64 << n,
        trajectory.noise.len()
    );
    println!("{}", truth.line(max_w));

    let pairs = trajectory.pairs();
    let position = (steps as f64).log2() + (n as f64).log2();
    let memorize = n as f64 * (steps + 1) as f64;
    println!("MEMORIZE|bits {memorize:.0}|{} states at {n} bits|measured", steps + 1);
    // **The width is a choice, and it is charged as one**: `max_w` widths are tried, so the law that keeps one of them
    // carries `log2(max_w)` bits for saying which.
    println!("WIDTH|widths tried {max_w}|choice {:.2} bits|charged to the law and to the planted one alike|measured", (max_w as f64).log2());

    // **The growth**: one width at a time, kept only while `J` falls.
    let mut best: Option<(f64, Local, usize)> = None;
    let mut path: Vec<String> = Vec::new();
    for w in 1..=max_w {
        let candidate = fit(n, w, &pairs, position);
        let wrong = pairs.iter().filter(|(state, next)| candidate.step(*state) != *next).count();
        let j = candidate.bits(max_w) + position * wrong as f64;
        path.push(format!("w{w}:{j:.0}"));
        if best.as_ref().map(|(held, _, _)| j < *held).unwrap_or(true) {
            best = Some((j, candidate, wrong));
        }
    }
    let (j, law, wrong) = best.expect("a width is always tried");
    let truth_wrong = pairs.iter().filter(|(state, next)| truth.step(*state) != *next).count();
    let truth_j = truth.bits(max_w) + position * truth_wrong as f64;
    println!("GROWTH|{}|measured", path.join(" "));
    println!(
        "SEARCH|window {}|rules {}|law bits {:.0}|wrong {}|J {j:.0}|measured",
        law.w,
        law.distinct().len(),
        law.bits(max_w),
        wrong
    );
    println!(
        "TRUTH|window {}|rules {}|law bits {:.0}|wrong {truth_wrong}|J {truth_j:.0}|the planted rules|set",
        truth.w,
        truth.distinct().len(),
        truth.bits(max_w)
    );
    // **What was not looked at**: every scope of every size, which is the enumeration this run does not do.
    let scopes: f64 = (1..=max_w).map(|w| combinations(n, w) as f64).sum();
    println!(
        "SCOPES|tried {max_w} widths|not tried {scopes:.0} scopes|a scope search is a different experiment|measured"
    );
    println!(
        "VERDICT|search {j:.0}|truth {truth_j:.0}|memorize {memorize:.0}|below memorize {}|window recovered {}|above truth {:.0}|measured",
        j < memorize,
        law.w == truth.w,
        j - truth_j
    );
    ExitCode::SUCCESS
}

/// **The fit at one width**: every bit's table is the majority of the transitions that read its window.
fn fit(n: usize, w: usize, pairs: &[(u16, u16)], _position: f64) -> Local {
    let width = 1usize << w;
    let mut votes = vec![vec![[0usize; 2]; width]; n];
    let blank = Local { n, w, tables: vec![0u8; n * width] };
    for (state, next) in pairs {
        for (bit, per_bit) in votes.iter_mut().enumerate() {
            let key = blank.key(*state, bit);
            let value = ((next >> bit) & 1) as usize;
            per_bit[key][value] += 1;
        }
    }
    let mut tables = vec![0u8; n * width];
    for (bit, per_bit) in votes.iter().enumerate() {
        for (key, counts) in per_bit.iter().enumerate() {
            tables[bit * width + key] = (counts[1] > counts[0]) as u8;
        }
    }
    Local { n, w, tables }
}

fn combinations(n: usize, k: usize) -> u64 {
    let mut out = 1u64;
    for i in 0..k {
        out = out * (n as u64 - i as u64) / (i as u64 + 1);
    }
    out
}
