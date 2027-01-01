//! **Rules of different sizes in one world, and a growth that adds them one at a time.**
//!
//! A rule has a scope - any set of bits - and a table that rewrites the bits of its scope. The rules are applied in the
//! order they were added, so a later rule overwrites what an earlier one wrote, and a bit no rule covers keeps its value:
//! **a bit with no rule costs nothing**, and that is stated rather than charged.
//!
//! `J` keeps its meaning: the distinct rules' tables, the scope of each rule, the order, and the details. The scope is not
//! free - naming a set of `k` bits out of `n` costs `log2 C(n, k)` - and the order costs `log2` of the number of orders.
//!
//! The growth adds the rule that lowers `J` most and stops when no rule does. It never enumerates the space of rule sets;
//! what it does not look at is printed.

use std::process::ExitCode;
use labeed::knobs;
use labeed::world::{Rng, Trajectory};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    pub reads: u16,
    pub writes: u16,
    pub table: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct Mixed {
    pub n: usize,
    pub rules: Vec<Rule>,
}

impl Mixed {
    pub fn apply_rule(&self, state: u16, rule: &Rule) -> u16 {
        let key = key_of(state, rule.reads, self.n);
        let value = rule.table[key];
        let mut out = state;
        let mut slot = 0;
        for bit in 0..self.n {
            if rule.writes >> bit & 1 == 1 {
                out &= !(1 << bit);
                out |= (((value >> slot) & 1) as u16) << bit;
                slot += 1;
            }
        }
        out
    }

    pub fn step(&self, state: u16) -> u16 {
        let mut out = state;
        for rule in &self.rules {
            out = self.apply_rule(out, rule);
        }
        out
    }

    /// **What the law costs**: each rule's table and scope, and the order of the rules.
    pub fn bits(&self) -> f64 {
        let mut total = 0.0;
        for rule in &self.rules {
            let reads = rule.reads.count_ones() as usize;
            let writes = rule.writes.count_ones() as usize;
            total += (writes as f64) * (1u32 << reads) as f64
                + combinations(self.n, reads).log2()
                + combinations(reads, writes).log2();
        }
        // **The order is `log2(m!)`, not `log2(m)·m`.** `m` rules applied in an order are one of `m!` sequences,
        // and `m·log2(m)` is the count for `m` independent choices - at `m = 2` it charges `2` bits where the two
        // orders are `1`. The equal rules are not folded together here: two rules that rewrite the same bits are two
        // rules the growth added, and a dedup would make the price depend on a comparison the growth never makes.
        if self.rules.len() > 1 {
            for count in 1..=self.rules.len() {
                total += (count as f64).log2();
            }
        }
        total
    }

    pub fn line(&self) -> String {
        let scopes: Vec<String> = self.rules.iter().map(|rule| format!("{:x}/{:x}", rule.reads, rule.writes)).collect();
        format!("LAW|n {}|rules {}|scopes {}|bits {:.0}|set", self.n, self.rules.len(), scopes.join(","), self.bits())
    }
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let max_k = knobs::number("MAXK", 4);
    // `FIRSTK` pins the size of the first rule's scope, so a run can ask whether the size of the first step is what traps
    // the growth, without adding lookahead.
    let first_k = knobs::number("FIRSTK", 0);
    let mut rng = Rng::new(seed);

    // **The planted law**: a rule on bits 0 and 1, and a rule on bits 0 to 3 that overwrites the first one's bits.
    let mut first = Rule { reads: 0b0011, writes: 0b0011, table: Vec::new() };
    for _ in 0..4 {
        first.table.push(rng.below(4) as u8);
    }
    let mut second = Rule { reads: 0b1111, writes: 0b1100, table: Vec::new() };
    for _ in 0..16 {
        second.table.push(rng.below(4) as u8);
    }
    let truth = Mixed { n, rules: vec![first, second] };
    let start = rng.below(1u64 << n) as u16;
    let trajectory = Trajectory::walk_local(|state| truth.step(state), n, start, steps, noise, &mut rng);
    println!(
        "WORLD|n {n}|states {}|steps {steps}|noise rate {noise}|noise events {}|the search sees the states only|measured",
        1u64 << n,
        trajectory.noise.len()
    );
    println!("{}", truth.line());
    let pairs = trajectory.pairs();
    let position = (steps as f64).log2() + (n as f64).log2();
    let memorize = n as f64 * (steps + 1) as f64;
    println!("MEMORIZE|bits {memorize:.0}|{} states at {n} bits|measured", steps + 1);

    // **The growth**: add the rule that lowers `J` most, and stop when none does.
    let mut law = Mixed { n, rules: Vec::new() };
    let mut path: Vec<String> = Vec::new();
    let mut evaluated = 0usize;
    loop {
        let mut best: Option<(f64, Rule, usize)> = None;
        for reads in 1..(1u16 << n) {
            let k = reads.count_ones() as usize;
            if k > max_k {
                continue;
            }
            if first_k > 0 && law.rules.is_empty() && k != first_k {
                continue;
            }
            let mut writes = reads;
            while writes != 0 {
                evaluated += 1;
                let table = fit_table(&law, reads, writes, &pairs);
                let mut candidate = law.clone();
                candidate.rules.push(Rule { reads, writes, table });
                let wrong = pairs.iter().filter(|(state, next)| candidate.step(*state) != *next).count();
                let j = candidate.bits() + position * wrong as f64;
                if best.as_ref().map(|(held, _, _)| j < *held).unwrap_or(true) {
                    best = Some((j, candidate.rules.last().cloned().expect("the rule just added"), wrong));
                }
                writes = (writes - 1) & reads;
            }
        }
        let Some((j, rule, wrong)) = best else { break };
        let mut next = law.clone();
        next.rules.push(rule.clone());
        let current = law.bits() + position * pairs.iter().filter(|(state, next)| law.step(*state) != *next).count() as f64;
        if j >= current {
            break;
        }
        path.push(format!("+{:x}/{:x}:{j:.0}/{wrong}", rule.reads, rule.writes));
        law = next;
    }
    let wrong = pairs.iter().filter(|(state, next)| law.step(*state) != *next).count();
    let j = law.bits() + position * wrong as f64;
    let truth_wrong = pairs.iter().filter(|(state, next)| truth.step(*state) != *next).count();
    let truth_j = truth.bits() + position * truth_wrong as f64;
    println!("GROWTH|{}|measured", if path.is_empty() { "nothing paid".to_string() } else { path.join(" ") });
    let covered = law.rules.iter().fold(0u16, |held, rule| held | rule.writes);
    let uncovered = n - covered.count_ones() as usize;
    println!(
        "NORULE|bits without a rule {uncovered}|of {n}|they cost 0 bits|stated",
    );
    println!("SEARCH|{}|wrong {wrong}|J {j:.0}|rules tried {evaluated}|measured", law.line());
    println!("TRUTH|{}|wrong {truth_wrong}|J {truth_j:.0}|the planted rules|set", truth.line());
    println!(
        "VERDICT|search {j:.0}|truth {truth_j:.0}|memorize {memorize:.0}|below memorize {}|same rules {}|above truth {:.0}|measured",
        j < memorize,
        law.rules == truth.rules,
        j - truth_j
    );
    ExitCode::SUCCESS
}

/// **The table a rule gets under a scope**: the majority of what the trajectory says its bits become, read after the rules
/// already in the law have run.
fn key_of(state: u16, mask: u16, n: usize) -> usize {
    let mut key = 0usize;
    let mut slot = 0;
    for bit in 0..n {
        if mask >> bit & 1 == 1 {
            key |= (((state >> bit) & 1) as usize) << slot;
            slot += 1;
        }
    }
    key
}

fn fit_table(law: &Mixed, reads: u16, writes: u16, pairs: &[(u16, u16)]) -> Vec<u8> {
    let entries = 1usize << reads.count_ones();
    let targets = 1usize << writes.count_ones();
    let mut votes = vec![vec![0usize; targets]; entries];
    for (state, next) in pairs {
        let after = law.step(*state);
        votes[key_of(after, reads, law.n)][key_of(*next, writes, law.n)] += 1;
    }
    (0..entries)
        .map(|key| {
            let mut pick = 0usize;
            for value in 1..targets {
                if votes[key][value] > votes[key][pick] {
                    pick = value;
                }
            }
            pick as u8
        })
        .collect()
}

fn combinations(n: usize, k: usize) -> f64 {
    let mut out = 1.0f64;
    for i in 0..k {
        out = out * (n - i) as f64 / (i + 1) as f64;
    }
    out
}
