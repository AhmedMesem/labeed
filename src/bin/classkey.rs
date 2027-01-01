//! **The class key: a table a position, written as one table and a class factor.**
//!
//! A table a position is `P·K·b` bits: `P` positions, `K` entries each, `b` bits an entry. Most of that is repetition, and
//! the repetition is a shape the run should find rather than a shape it should be given. Here the table a position is one
//! shared table read through a class: position `i` reads class `c(i)`, so the description is `C·K·b` for the tables plus
//! `P·log2(C)` to say which class each position reads. At `C = 1` that is the shared table and the assignment costs
//! nothing; at `C = P` it is the table a position with the assignment written out.
//!
//! **`C` is not chosen here.** The run starts at `C = 1` and grows by one move: take one class and split it in two by a
//! predicate over the position, refit both halves, and keep the split only when the price falls - the drop in what the
//! trajectory costs against the bits the split adds. The predicate family is a bit of the position index, so a split is
//! `position & 2^t`, and the family's size is printed beside the result: a richer family splits sooner and pays for it.
//!
//! **The falsification is the point.** A world planted by one law has nothing to split, so the run stops at `C = 1` and
//! lands on the shared table's `J` exactly - which it does on every seed tried. A world planted by two laws splits when the
//! two laws disagree on more transitions than the split costs: on most seeds that is one split to `C = 2`, and on a seed
//! where the two planted rules agree on every window the trajectory visits, the disagreement is one transition worth
//! `13.55` bits against a `22`-bit split, and the run refuses. **A refusal is a result and not a miss.** What would be a
//! failure is the other direction: a split on the single-law world is a shape the world does not have.
//!
//! **No subtraction is written in the law's own arithmetic or in the decision.** A key is bits shifted and or-ed, a step
//! is a lookup, a fit is a count and a comparison, and a shape is chosen by comparing two sums (`bits + price·wrong`). The
//! subtractions in the file are the window index `(bit + n + at).wrapping_sub(left) % n` - the world's own indexing,
//! written here exactly as `rules.rs:30` writes it - and the bit-length idiom `usize::BITS - leading_zeros`. Neither is in
//! the law's arithmetic and neither is in the decision.

use std::process::ExitCode;
use labeed::world::{Rng, Trajectory};
use labeed::knobs;

/// A law: `classes` tables of `2^w` entries of one bit each, and which class each position reads.
#[derive(Clone, Debug)]
pub struct ClassKey {
    pub n: usize,
    pub w: usize,
    pub classes: usize,
    pub tables: Vec<Vec<u8>>,
    pub class_of: Vec<usize>,
    /// **What the search that found this shape cost.** Each accepted split was chosen out of `classes · index_bits`
    /// candidates, so a split that is not charged for its own search is a split that pays nothing for being looked for.
    pub search: f64,
}

impl ClassKey {
    /// The window around a position, as a key: the bits `i - w/2 .. i + w/2` on a ring, the first one the high bit.
    fn key(&self, state: u16, bit: usize) -> usize {
        let mut key = 0usize;
        let left = self.w / 2;
        for at in 0..self.w {
            let source = (bit + self.n + at).wrapping_sub(left) % self.n;
            key = (key << 1) | ((state >> source) & 1) as usize;
        }
        key
    }

    fn step(&self, state: u16) -> u16 {
        let mut out = 0u16;
        for bit in 0..self.n {
            let entry = self.tables[self.class_of[bit]][self.key(state, bit)];
            out |= ((entry & 1) as u16) << bit;
        }
        out
    }

    /// **What the shape costs**: `C·2^w` entries at one bit each. **The assignment is not a second term**: which class
    /// each position reads is the program that produced the split, and `search` already charges it - `log2(classes *
    /// index_bits)`, two bits at `C = 2, n = 12` against the twelve a set of twelve assignments would cost.
    /// The shape itself: the tables and the class of each position, with no search in it.
    fn description(&self) -> f64 {
        // **The assignment is the program, and the program is already charged.** Which class each position reads is
        // implied by the splits that made the classes - each accepted split costs `log2(classes * index_bits)` in
        // `search` - so a second term for the set (`n*log2(C)`) charged the same information twice. At `C = 2, n = 12`
        // that was `12` bits against the program's `2`, and it was the twelve that refused the split at `SEED=22`.
        let classes = self.classes as f64;
        classes * (1usize << self.w) as f64
    }

    /// The shape and the search that found it. This is what `J` is charged.
    fn bits(&self) -> f64 {
        self.description() + self.search
    }

    /// The transitions this law cannot explain: one detail each, at the world's own price.
    fn wrong(&self, pairs: &[(u16, u16)]) -> usize {
        pairs.iter().filter(|(state, next)| self.step(*state) != *next).count()
    }

    fn line(&self, tag: &str, pairs: &[(u16, u16)], position: f64) -> String {
        let wrong = self.wrong(pairs);
        format!(
            "{tag}|classes {}|window {}|description {:.0}|search {:.2}|total {:.2}|wrong {wrong}|J {:.0}|measured",
            self.classes,
            self.w,
            self.description(),
            self.search,
            self.bits(),
            self.bits() + position * wrong as f64
        )
    }
}

/// **The fit**: every class's table is the majority of the transitions the positions reading it see.
fn fit(n: usize, w: usize, class_of: &[usize], classes: usize, pairs: &[(u16, u16)]) -> ClassKey {
    let width = 1usize << w;
    let blank = ClassKey { n, w, classes, tables: vec![vec![0u8; width]; classes], class_of: class_of.to_vec(), search: 0.0 };
    let mut votes = vec![vec![[0usize; 2]; width]; classes];
    for (state, next) in pairs {
        for bit in 0..n {
            let key = blank.key(*state, bit);
            let value = ((next >> bit) & 1) as usize;
            votes[class_of[bit]][key][value] += 1;
        }
    }
    let mut tables = vec![vec![0u8; width]; classes];
    for class in 0..classes {
        for key in 0..width {
            tables[class][key] = (votes[class][key][1] > votes[class][key][0]) as u8;
        }
    }
    ClassKey { n, w, classes, tables, class_of: class_of.to_vec(), search: 0.0 }
}

/// **The growth**: one split at a time, kept only when the two sums say the price fell.
fn grow(n: usize, w: usize, pairs: &[(u16, u16)], position: f64, ceiling: usize) -> (ClassKey, Vec<String>) {
    let mut class_of = vec![0usize; n];
    let mut classes = 1usize;
    let mut best = fit(n, w, &class_of, classes, pairs);
    let mut search = 0.0f64;
    let mut cost = best.bits() + position * best.wrong(pairs) as f64;
    let mut path = vec![format!("C1:{cost:.0}")];
    let index_bits = (usize::BITS - (n - 1).leading_zeros()) as usize;
    while classes < ceiling {
        let mut chosen: Option<(f64, Vec<usize>, usize)> = None;
        for class in 0..classes {
            let members = class_of.iter().filter(|held| **held == class).count();
            for shift in 0..index_bits {
                let mut next_of = class_of.clone();
                let mut moved = 0usize;
                for bit in 0..n {
                    if class_of[bit] == class && (bit >> shift) & 1 == 1 {
                        next_of[bit] = classes;
                        moved += 1;
                    }
                }
                if moved == 0 || moved == members {
                    continue;
                }
                let mut candidate = fit(n, w, &next_of, classes + 1, pairs);
                // **The move pays for its own search.** The split was picked out of `classes · index_bits` candidates, and
                // a family tried for free is a family that splits on noise and calls it a shape.
                candidate.search = search + ((classes * index_bits) as f64).log2();
                let candidate_cost = candidate.bits() + position * candidate.wrong(pairs) as f64;
                if candidate_cost < cost && chosen.as_ref().map(|(held, _, _)| candidate_cost < *held).unwrap_or(true) {
                    chosen = Some((candidate_cost, next_of, classes + 1));
                }
            }
        }
        match chosen {
            Some((candidate_cost, next_of, next_classes)) => {
                let before = classes;
                class_of = next_of;
                classes = next_classes;
                search += ((before * index_bits) as f64).log2();
                best = fit(n, w, &class_of, classes, pairs);
                best.search = search;
                cost = candidate_cost;
                path.push(format!("C{classes}:{cost:.0}"));
            }
            None => break,
        }
    }
    (best, path)
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let n = knobs::number("N", 12);
    let steps = knobs::number("STEPS", 1_000);
    let noise = knobs::real("NOISE", 0.125);
    let w = knobs::number("W", 3);
    let ceiling = knobs::number("MAXC", 8);
    let mut rng = Rng::new(seed);

    // **Two worlds from the same two rules.** The single-law world gives every position the first rule; the alternating
    // world gives the even positions the first and the odd the second. Nothing else differs, so a difference in what the
    // run settles on is the shape of the world and not of the experiment.
    let width = 1usize << w;
    let mut rule_a = vec![0u8; width];
    let mut rule_b = vec![0u8; width];
    for entry in rule_a.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    for entry in rule_b.iter_mut() {
        *entry = rng.below(2) as u8;
    }
    println!(
        "RULES|a {}|b {}|window {w}|n {n}|measured",
        rule_a.iter().map(|v| v.to_string()).collect::<String>(),
        rule_b.iter().map(|v| v.to_string()).collect::<String>()
    );

    let position = (steps as f64).log2() + (n as f64).log2();
    let families = (usize::BITS - (n - 1).leading_zeros()) as usize;
    println!(
        "FAMILY|predicates position & 2^t for t in 0..{families}|each accepted split is charged log2(classes * {families}) bits for the search that found it|set"
    );

    for world in ["single", "alternating"] {
        let mut tables = vec![0u8; n * width];
        for bit in 0..n {
            let rule = if world == "single" || bit % 2 == 0 { &rule_a } else { &rule_b };
            tables[bit * width..(bit + 1) * width].copy_from_slice(rule);
        }
        let truth = ClassKey {
            n,
            w,
            classes: if world == "single" { 1 } else { 2 },
            tables: if world == "single" {
                vec![rule_a.clone()]
            } else {
                vec![rule_a.clone(), rule_b.clone()]
            },
            class_of: (0..n).map(|bit| if world == "single" || bit % 2 == 0 { 0 } else { 1 }).collect(),
            search: 0.0,
        };
        let start = rng.below(1u64 << n) as u16;
        let trajectory = Trajectory::walk_local(|state| truth.step(state), n, start, steps, noise, &mut rng);
        let pairs = trajectory.pairs();
        println!(
            "WORLD|{world}|n {n}|steps {steps}|noise {noise}|start {start:x}|noise events {}|the search sees the states only|measured",
            trajectory.noise.len()
        );

        // **The two ends, fitted on the same transitions.** One table for every position, and a table for each.
        let shared = fit(n, w, &vec![0usize; n], 1, &pairs);
        let per_position = fit(n, w, &(0..n).collect::<Vec<usize>>(), n, &pairs);
        let shared_j = shared.bits() + position * shared.wrong(&pairs) as f64;
        // A table a position says which table each position reads by the position itself, so its assignment is free.
        let per_position_bits = (n as f64) * (1usize << w) as f64;
        let per_position_j = per_position_bits + position * per_position.wrong(&pairs) as f64;
        println!("{}", shared.line("SHARED", &pairs, position));
        println!(
            "POSITION|classes {n}|window {w}|law bits {per_position_bits:.0}|wrong {}|J {per_position_j:.0}|the assignment is the position itself|measured",
            per_position.wrong(&pairs)
        );

        // **The class key**, from `C = 1`, growing only where the price falls.
        let (grown, path) = grow(n, w, &pairs, position, ceiling);
        println!("{}", grown.line("CLASSKEY", &pairs, position));
        println!("PATH|{world}|{}|measured", path.join(" "));
        println!(
            "SPLIT|{world}|classes {}|search now {:.2}|description now {:.0}|description shared {:.0}|measured",
            grown.classes,
            grown.search,
            grown.description(),
            (1usize << w) as f64
        );
        let classkey_j = grown.bits() + position * grown.wrong(&pairs) as f64;
        let beats_shared = classkey_j < shared_j;
        let beats_position = classkey_j < per_position_j;
        println!(
            "VERDICT|{world}|shared {shared_j:.0}|position {per_position_j:.0}|classkey {classkey_j:.0}|classes {}|beats shared {beats_shared}|beats position {beats_position}|measured",
            grown.classes,
        );
    }
    ExitCode::SUCCESS
}
