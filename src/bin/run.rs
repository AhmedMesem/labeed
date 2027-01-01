//! **One run: plant a law, walk it with noise, and find the law from the states alone.**
//!
//! The search is a closed form over the splits of the bits: for each split the two tables are the majority of what the
//! trajectory shows, and `J` prices the law and the noise it does not explain. The splits are half the partitions of `n`
//! bits into two halves of `n/2` - `35` at `n = 8`, `126` at `n = 10` - so the search is exhaustive and the answer is exact:
//! at these widths a tree would be a tree around a known answer.

use std::process::ExitCode;
use labeed::world::{Law, Rng, Shape, Trajectory};
use labeed::knobs;

struct Candidate {
    low: u16,
    wrong: usize,
    j: f64,
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 8);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let mut rng = Rng::new(seed);

    let half = n / 2;
    let entries = 1usize << half;
    let mut low_table = vec![0u8; entries];
    let mut high_table = vec![0u8; entries];
    for entry in low_table.iter_mut() {
        *entry = rng.below(entries as u64) as u8;
    }
    for entry in high_table.iter_mut() {
        *entry = rng.below(entries as u64) as u8;
    }
    // The planted split is the first `half` bits.
    let truth = Law { n, low: ((1u32 << half) - 1) as u16, low_table, high_table };
    let start = rng.below(1u64 << n) as u16;
    let trajectory = Trajectory::walk(&truth, start, steps, noise, &mut rng);
    println!(
        "WORLD|n {n}|states {}|steps {steps}|noise rate {noise}|start {start:x}|noise events {}|the search sees the states only|measured",
        1u64 << n,
        trajectory.noise.len()
    );
    println!("{}", truth.line());

    let memorize = n as f64 * (steps + 1) as f64;
    let pairs = trajectory.pairs();
    let position = (steps as f64).log2() + (n as f64).log2();
    // **The split is a shape the law carries, and it was free.** `Law::bits()` prices the two tables and nothing for
    // which `h` of the `n` bits are the low half; a law that does not say which half it reads is not a law. The mask is
    // one of `C(n, h)` sets, less the one bit that says which half is called low - a mask and its complement with the
    // two tables swapped are the same law, which is why the search keeps `mask & 1` and why `recovered` accepts the
    // complement. At `n = 8` that is `log2 C(8,4) - 1 = log2 35 = 5.13` bits, charged to the search's law and to the
    // planted one alike, so the verdict moves by the same amount on both sides.
    let whole = Law::whole_bits(n) + position * count_wrong_whole(&pairs) as f64;
    println!("MEMORIZE|bits {memorize:.0}|{} states at {n} bits|measured", steps + 1);
    println!("WHOLE|bits {whole:.0}|{} for the table plus the noise it leaves|measured", Law::whole_bits(n));

    let mut best: Option<Candidate> = None;
    let mut runner: Option<f64> = None;
    let mut evaluated = 0usize;
    for mask in 0..=((1u32 << n) - 1) as u16 {
        if mask.count_ones() as usize != half || mask & 1 == 0 {
            continue;
        }
        evaluated += 1;
        let candidate = fit(n, mask, &pairs, position);
        if best.as_ref().map(|held| candidate.j < held.j).unwrap_or(true) {
            if let Some(held) = best.take() {
                runner = Some(runner.map(|r: f64| r.min(held.j)).unwrap_or(held.j));
            }
            best = Some(candidate);
        } else {
            runner = Some(runner.map(|r: f64| r.min(candidate.j)).unwrap_or(candidate.j));
        }
    }
    let best = best.expect("a split is always found");
    let runner = runner.unwrap_or(f64::INFINITY);
    let truth_candidate = fit(n, truth.low, &pairs, position);
    println!(
        "SEARCH|low {:x}|splits {evaluated}|law bits {:.0}|noise bits {:.0}|wrong {}|J {:.0}|measured",
        best.low,
        truth.bits() + mask_bits(n),
        best.j - (truth.bits() + mask_bits(n)),
        best.wrong,
        best.j
    );
    println!(
        "TRUTH|low {:x}|law bits {:.0}|noise bits {:.0}|wrong {}|J {:.0}|the planted split|set",
        truth.low,
        truth.bits() + mask_bits(n),
        truth_candidate.j - (truth.bits() + mask_bits(n)),
        truth_candidate.wrong,
        truth_candidate.j
    );

    // **The constraint, and it is the capacity that is the cap.** `B_cap` is `n` bits: the most a state of this space can
    // hold. It is not the cost of the details, which is a different number with a different meaning; `slack` is printed so
    // that a reader sees how far inside the capacity the bound sits.
    let shape = Shape::of(&truth);
    let cap = n as f64;
    let bound = ((shape.mu + shape.dim) as f64).log2();
    println!(
        "SHAPE|mu {}|cycle states {}|dim {}|B cap {cap:.0}|log2(mu+dim) {bound:.2}|slack {:.2}|constraint holds {}|trivial at this n|measured",
        shape.mu,
        shape.cycle_states,
        shape.dim,
        cap - bound,
        bound <= cap
    );
    let recovered = best.low == truth.low || best.low == truth.high();
    println!(
        "VERDICT|search {:.0}|runner up {runner:.0}|margin {:.0}|truth {:.0}|memorize {memorize:.0}|whole {whole:.0}|below memorize {}|below whole {}|split recovered {}|above truth {:.0}|measured",
        best.j,
        runner - best.j,
        truth_candidate.j,
        best.j < memorize,
        best.j < whole,
        recovered,
        best.j - truth_candidate.j
    );
    ExitCode::SUCCESS
}

/// **The fit under one split**: each table entry is the majority of the transitions that read it, and the mismatches are the
/// noise the law does not explain.
fn fit(n: usize, low: u16, pairs: &[(u16, u16)], position: f64) -> Candidate {
    let half = n / 2;
    let entries = 1usize << half;
    let blank = Law { n, low, low_table: vec![0; entries], high_table: vec![0; entries] };
    let high = blank.high();
    let mut low_votes = vec![vec![0usize; entries]; entries];
    let mut high_votes = vec![vec![0usize; entries]; entries];
    for (state, next) in pairs {
        low_votes[blank.key(*state, low)][blank.key(*next, low)] += 1;
        high_votes[blank.key(*state, high)][blank.key(*next, high)] += 1;
    }
    let low_table: Vec<u8> = (0..entries).map(|entry| majority(&low_votes[entry])).collect();
    let high_table: Vec<u8> = (0..entries).map(|entry| majority(&high_votes[entry])).collect();
    let law = Law { n, low, low_table, high_table };
    let wrong = pairs.iter().filter(|(state, next)| law.step(*state) != *next).count();
    Candidate { low, wrong, j: law.bits() + mask_bits(n) + position * wrong as f64 }
}

/// **What the split itself costs**: `log2 C(n, n/2)` masks, less the one bit the low/high naming absorbs.
fn mask_bits(n: usize) -> f64 {
    (combinations(n, n / 2).log2() - 1.0).max(0.0)
}

/// `C(n, k)` as a real, so a log of it is the bits a set costs.
fn combinations(n: usize, k: usize) -> f64 {
    let mut out = 1.0f64;
    for i in 0..k {
        out = out * (n - i) as f64 / (i + 1) as f64;
    }
    out
}

fn majority(votes: &[usize]) -> u8 {
    let mut pick = 0usize;
    for value in 1..votes.len() {
        if votes[value] > votes[pick] {
            pick = value;
        }
    }
    pick as u8
}

fn count_wrong_whole(pairs: &[(u16, u16)]) -> f64 {
    let mut table = vec![0u16; 1 << 16];
    let mut seen = vec![false; 1 << 16];
    for (state, next) in pairs {
        if !seen[*state as usize] {
            table[*state as usize] = *next;
            seen[*state as usize] = true;
        }
    }
    pairs.iter().filter(|(state, next)| table[*state as usize] != *next).count() as f64
}
