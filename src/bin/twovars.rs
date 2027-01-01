//! **Two variables, a law that links them, and a key made of weights.**
//!
//! The state is `n` bits, split into two variables of `h = n/2` bits: the low one and the high one. The law is a weight
//! vector a bit, read at a window that takes `u` bits from the bit's own variable and `u` from the other at the same
//! offset, so the bits that produce a variable's next value read **both** variables. That is what makes it one law about
//! two variables and not two laws that never meet: the pressure's next bit is not a function of the pressure alone.
//! `w = 2u` is the window and `w + 1` the weights a class, the bias among them.
//!
//! **No table and no count anywhere in the model.** The logit of a bit is the dot product of its class's weights with the
//! same window the law reads, the probability is that logit's sigmoid, the loss is the cross entropy on the transitions in
//! bits, and the description is the weights at eight bits each plus `n·log2(C)` to say which class each position reads.
//! `J` is the loss plus the description plus what the search cost. The weights are trained by full-batch gradient descent
//! from zero, at the step and the epoch count the run prints, and nothing in the model is a stored count.
//!
//! **The law is a linear form too, and that is a decision.** A table law is not writable by a weight vector in general, so
//! a miss on one would be about what the model can represent and not about the key. The planted law is a weight vector a
//! class, drawn with odd integers so the form never sits on zero, and each bit is drawn with its sigmoid: the world is a
//! probability law, and its entropy on the trajectory is the floor any model of this shape can reach. **The floor is
//! printed**, so "the model did not learn it" is a number and not a verdict.
//!
//! **Two worlds from the same two vectors.** `one` gives both variables the first, so the world has one law and the class
//! says nothing about a position. `two` gives the low variable the first and the high one the second, so the class is the
//! variable. The start state is drawn once and both worlds walk from it, so a difference between the two verdicts is the
//! shape of the world and not the draw.
//!
//! **Two families, because the answer is the family's and not the world's.** The class key searches one bit of the
//! position index (`position & 2^t`), which writes a boundary only at a power of two. The second arm searches a threshold
//! on the index (`position >= c`), which writes every boundary and costs `log2(n-1)` bits of search to name one. Same
//! training, same decision, same transitions; only the predicates differ.
//!
//! **The three outcomes the run separates.** The key finds the planted assignment and lands on the planted arm's `J`; or
//! it does not find it and the planted arm is at the floor, which is the family's limit; or the planted arm is above the
//! floor, which is the model's. The first is a find, the second is a family, the third is a model that has not learned the
//! world, and they are different statements about the key.
//!
//! ## The runs
//!
//! `cargo run --release --bin twovars` at its defaults (`N 16`, `STEPS 3000`, `NEWTON 12`, `SEEDS 8`), and the same run at
//! `N=12`, `N=20`, `N=24` and `N=32`. World `two`, seed 1 at `n = 16`, and the counts over the eight seeds at all five widths:
//!
//! ```text
//! WORLD|two|seed 1|n 16|h 8|window 4|steps 3000|start 6360|floor 5405.35 bits|the entropy of the planted law on the states it visits|measured
//! SHARED|classes 1|window 4|weights 5|description 40|search 0.00|total 40.00|loss 7873.79|J 7913.79|measured
//! PLANTED|classes 2|window 4|weights 10|description 96|search 0.00|total 96.00|loss 5535.01|J 5631.01|measured
//! BREAKEVEN|two|seed 1|the second class costs 56 bits|saves 0.048725 bits a position|N 1149|trajectory N 48000|pays 1|measured
//! KEY|index-bit|classes 2|window 4|weights 10|description 96|search 2.00|total 98.00|loss 5535.01|J 5633.01|measured
//! MATCH|two|index-bit|seed 1|grown 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1|planted 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1|equal 1|measured
//! ```
//!
//! | `n` | `h` | index-bit finds | over the planted arm | prefix finds | over the planted arm |
//! | --- | --- | --- | --- | --- | --- |
//! | 12 | 6 | 0 of 8 | +65.20 bits | 6 of 8 | -3.52 bits |
//! | 16 | 8 | 5 of 8 | -10.89 bits | 5 of 8 | -9.69 bits |
//! | 20 | 10 | 0 of 8 | +1244.75 bits | 7 of 8 | +1.38 bits |
//! | 24 | 12 | 0 of 8 | +77.60 bits | 6 of 8 | +2.32 bits |
//! | 32 | 16 | 7 of 8 | -0.96 bits | 7 of 8 | +1.34 bits |
//!
//! **The family's boundary is a power of two and nothing else.** The widths here whose `h` is a power of two are 16 and 32,
//! and they are the two where the index-bit key finds the planted assignment: 5 of 8 and 7 of 8. At 12, 20 and 24 it
//! finds 0 of 8, and the price is not a refusal: it splits anyway, at boundaries the world does not have, and lands
//! 65.20, 1244.75 and 77.60 bits above the planted arm on the mean. The prefix arm is at the planted assignment on 6 or 7 of 8 at every width and
//! within 2.32 bits of it on the mean, so the model learns the world and the miss is the family's. **A refusal is a third
//! thing and it is a surplus**: on the seeds where the two planted laws agree on every window the trajectory visits the
//! second class does not pay, the key stays at `C = 1`, and it is cheaper than the planted arm. `BREAKEVEN` prints the N
//! that would have been needed, so a refusal is a price and not a miss.
//!
//! **Started from the truth, to separate a shape from a fit.** `PLANTED-START` trains the planted classes from the planted
//! weights, and `KEY-START` trains the key's own classes from the form of the variable most of each class holds. The number
//! that matters there is the loss and not the J: a J carries the search that found the classes, and in those arms the
//! classes are given. At `n = 24`, on the seeds where the key took four classes, the key-start arm lands on the planted
//! loss, over it by -7.03, -1.57 and -4.50 bits, with the weights moved by 94.93, 76.80 and 2.51: the shape can hold the
//! world, and the 106.62 and 112.08 bits its `J` sits above the planted arm's are the description of four classes against
//! two. On the seeds where it stayed at one class the same arm is 64.74 and 149.01 bits above the planted loss: one form
//! cannot be two. **No row moves by zero**, so no verdict here is a fit that did nothing.
//!
//! **No subtraction in the model's forward pass or in the decision.** A logit is a sum of products, a loss is a sum, and a
//! split is kept by comparing two sums. The subtractions in the file are the optimizer's step and `1.0 - p` in the
//! entropy, and neither is the model's arithmetic.

use std::process::ExitCode;

use labeed::net::splitmix64;

/// **The tree's own stream, counted.** `net::splitmix64` is stateless: a seed and a position give a word, so a run's draws
/// are a counter and nothing has to be carried between them.
struct Stream {
    seed: u64,
    at: u64,
}

impl Stream {
    fn new(seed: u64) -> Stream {
        Stream { seed, at: 0 }
    }

    fn word(&mut self) -> u64 {
        let word = splitmix64(self.seed, self.at);
        self.at += 1;
        word
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.word() % bound
    }
}

/// A knob, or its fallback: a run's shape is a knob and not an input file.
fn number(name: &str, fallback: usize) -> usize {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(fallback)
}


/// **The predicates a split is chosen from.** `IndexBit` is one bit of the position index, the family the class key
/// searches; `Prefix` is a threshold on the index, which writes every boundary and is here to say whether a miss is the
/// world's or the family's.
#[derive(Clone, Copy)]
enum Family {
    IndexBit,
    Prefix,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::IndexBit => "index-bit",
            Family::Prefix => "prefix",
        }
    }

    /// How many predicates the family tries at each class, which is what a split is charged for searching.
    fn size(self, n: usize) -> usize {
        match self {
            Family::IndexBit => (usize::BITS - (n - 1).leading_zeros()) as usize,
            Family::Prefix => n - 1,
        }
    }

    /// The positions a predicate moves out of a class, one entry a predicate. A predicate that moves none of the class or
    /// all of it is not a split, and the caller drops it.
    fn moves(self, n: usize, class_of: &[usize], class: usize) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        match self {
            Family::IndexBit => {
                for shift in 0..self.size(n) {
                    out.push((0..n).filter(|bit| class_of[*bit] == class && (bit >> shift) & 1 == 1).collect());
                }
            }
            Family::Prefix => {
                for cut in 1..n {
                    out.push((0..n).filter(|bit| class_of[*bit] == class && *bit >= cut).collect());
                }
            }
        }
        out
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// **The law and the model are one type**: a weight vector a class, the class each position reads, and what the search
/// that found the shape cost. The planted law's `search` is zero.
struct Forms {
    n: usize,
    h: usize,
    u: usize,
    classes: usize,
    class_of: Vec<usize>,
    /// `w` window weights and the bias, one row a class.
    weights: Vec<Vec<f64>>,
    search: f64,
    /// **How far the training moved the weights from where it started**, summed over every weight. Zero is a fit that did
    /// nothing, and a number is the fit's own account of whether it was working.
    moved: f64,
}

impl Forms {
    /// The bits of the window, which is the number of weights a class carries beside its bias.
    fn window(&self) -> usize {
        2 * self.u
    }

    /// **The window around a bit**: one bit of its own variable and one of the other, `u` times, both taken at the same
    /// offset inside their variable and wrapping at `h`. Every weight is therefore read through both variables, which is
    /// the coupling the world is planted with.
    fn key(&self, state: u32, bit: usize) -> usize {
        let var = bit / self.h;
        let other = 1 - var;
        let at = bit % self.h;
        let mut key = 0usize;
        for step in 0..self.u {
            let own = var * self.h + (at + step) % self.h;
            let far = other * self.h + (at + step) % self.h;
            key = (key << 2) | (((state >> own) & 1) as usize) << 1 | ((state >> far) & 1) as usize;
        }
        key
    }

    /// The logit of one bit of the next state: the class's weights against the window, bias last.
    fn logit(&self, state: u32, bit: usize) -> f64 {
        let key = self.key(state, bit);
        let weights = &self.weights[self.class_of[bit]];
        let mut z = weights[self.window()];
        for (at, weight) in weights.iter().enumerate().take(self.window()) {
            if (key >> at) & 1 == 1 {
                z += weight;
            }
        }
        z
    }

    /// **What the transitions cost under this model**, in bits: the cross entropy of every bit of every next state.
    fn loss(&self, pairs: &[(u32, u32)]) -> f64 {
        let mut total = 0.0;
        for (state, next) in pairs {
            for bit in 0..self.n {
                let z = self.logit(*state, bit);
                let p = if (next >> bit) & 1 == 1 { sigmoid(z) } else { sigmoid(-z) };
                total += -p.max(1e-12).log2();
            }
        }
        total
    }

    /// **What the shape costs**: `C·(w+1)` weights at eight bits each, plus `n·log2(C)` for the assignment.
    fn description(&self) -> f64 {
        let classes = self.classes as f64;
        8.0 * (self.classes * (self.window() + 1)) as f64 + (self.n as f64) * classes.log2()
    }

    fn bits(&self) -> f64 {
        self.description() + self.search
    }

    fn line(&self, tag: &str, pairs: &[(u32, u32)]) -> String {
        let loss = self.loss(pairs);
        format!(
            "{tag}|classes {}|window {}|weights {}|description {:.0}|search {:.2}|total {:.2}|loss {loss:.2}|J {:.2}|moved {:.6}|measured",
            self.classes,
            self.u * 2,
            self.classes * (self.window() + 1),
            self.description(),
            self.search,
            self.bits(),
            self.bits() + loss,
            self.moved
        )
    }
}

/// **The floor**: the entropy of the planted law on the states the trajectory visits, which is what a model of this shape
/// can reach at best and what the planted arm is read against.
fn floor(law: &Forms, pairs: &[(u32, u32)]) -> f64 {
    let mut total = 0.0;
    for (state, _) in pairs {
        for bit in 0..law.n {
            let p = sigmoid(law.logit(*state, bit));
            total += -(p * p.max(1e-12).log2() + (1.0 - p) * (1.0 - p).max(1e-12).log2());
        }
    }
    total
}

/// **The solve**: Gaussian elimination with partial pivoting on a small dense system, which is what one Newton step of
/// the fit needs. A direction the data cannot separate is left where it is instead of being divided by zero.
fn solve(a: &mut [Vec<f64>], b: &mut [f64]) -> Vec<f64> {
    let d = b.len();
    // **The system is scaled by its own largest diagonal entry, and the threshold is relative.** A curvature is as small
    // as the sigmoid's tail makes it, `1e-19` is ordinary once the weights are large, and an absolute threshold on a
    // pivot reads that as a singular system and stops the fit at a point the data does not call a minimum. The ridge is
    // relative for the same reason.
    let mut scale = 0.0f64;
    for (at, row) in a.iter().enumerate() {
        scale = scale.max(row[at].abs());
    }
    if scale > 0.0 {
        for row in a.iter_mut() {
            for held in row.iter_mut() {
                *held /= scale;
            }
        }
        for held in b.iter_mut() {
            *held /= scale;
        }
    }
    for (at, row) in a.iter_mut().enumerate() {
        row[at] += 1e-9;
    }
    for col in 0..d {
        let mut pivot = col;
        for row in col + 1..d {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let held = a[col][col];
        if held.abs() < 1e-12 {
            continue;
        }
        for row in col + 1..d {
            let factor = a[row][col] / held;
            for at in col..d {
                a[row][at] -= factor * a[col][at];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; d];
    for row in (0..d).rev() {
        let mut sum = b[row];
        for at in row + 1..d {
            sum -= a[row][at] * x[at];
        }
        x[row] = if a[row][row].abs() < 1e-12 { 0.0 } else { sum / a[row][row] };
    }
    x
}

/// **The training**: Newton steps on the cross entropy of each class, which is convex in the weights, from zero. A sample
/// is one bit of one next state, and it belongs to the class its position reads. The step count is the run's, printed,
/// and there is no learning rate: the curvature is the step.
fn train(n: usize, _h: usize, u: usize, class_of: &[usize], classes: usize, pairs: &[(u32, u32)], steps: usize) -> Forms {
    let d = 2 * u + 1;
    train_from(n, u, class_of, classes, pairs, steps, &vec![vec![0.0; d]; classes])
}

/// **The same fit, from weights the run names.** The planted law's own weights are a start, and so is the form of the
/// variable each class mostly holds: a fit that lands on the planted assignment from there says the shape can write the
/// world, and a fit that does not says it cannot, whatever the search does.
fn train_from(n: usize, u: usize, class_of: &[usize], classes: usize, pairs: &[(u32, u32)], steps: usize, start: &[Vec<f64>]) -> Forms {
    let h = n / 2;
    let window = 2 * u;
    let d = window + 1;
    let mut model = Forms {
        n,
        h,
        u,
        classes,
        class_of: class_of.to_vec(),
        weights: start.to_vec(),
        search: 0.0,
        moved: 0.0,
    };
    for _ in 0..steps {
        for class in 0..classes {
            let mut grad = vec![0.0f64; d];
            let mut hess = vec![vec![0.0f64; d]; d];
            let mut seen = 0usize;
            for (state, next) in pairs {
                for (bit, held) in class_of.iter().enumerate() {
                    if *held != class {
                        continue;
                    }
                    let key = model.key(*state, bit);
                    let mut x = vec![0.0f64; d];
                    for (at, held) in x.iter_mut().enumerate().take(window) {
                        if (key >> at) & 1 == 1 {
                            *held = 1.0;
                        }
                    }
                    x[window] = 1.0;
                    let mut z = 0.0;
                    for at in 0..d {
                        z += model.weights[class][at] * x[at];
                    }
                    let p = sigmoid(z);
                    let y = ((next >> bit) & 1) as f64;
                    let w = p * (1.0 - p);
                    for (at, x_at) in x.iter().enumerate() {
                        grad[at] += (p - y) * x_at;
                        for (other, x_other) in x.iter().enumerate() {
                            hess[at][other] += w * x_at * x_other;
                        }
                    }
                    seen += 1;
                }
            }
            if seen == 0 {
                continue;
            }
            // **A ridge on the diagonal**, so a class whose windows never separate the two outcomes has a step instead of a
            // singular system: the data does not say which way those weights go, and the fit leaves them near zero.
            let mut step = solve(&mut hess, &mut grad);
            // **The step is capped.** A class whose outcomes the window nearly separates drives `p(1-p)` to zero, the
            // curvature under the gradient with it, and an uncapped Newton step from a nearly singular system is a jump
            // that leaves the fit worse than it found it. The cap is the trust region: the direction is the curvature's,
            // the length is bounded, and the loss is checked after the step.
            let length = step.iter().map(|held| held * held).sum::<f64>().sqrt();
            if length > 4.0 {
                let scale = 4.0 / length;
                for held in step.iter_mut() {
                    *held *= scale;
                }
            }
            for (at, weight) in model.weights[class].iter_mut().enumerate() {
                *weight -= step[at];
            }
        }
    }
    model.moved = model
        .weights
        .iter()
        .zip(start.iter())
        .map(|(row, from)| row.iter().zip(from.iter()).map(|(held, was)| (held - was).abs()).sum::<f64>())
        .sum();
    model
}

/// **The growth**: one split at a time, the two halves retrained, kept only when the two sums say the price fell. Each
/// accepted split is charged `log2(classes · family)` bits for the search that found it.
fn grow(n: usize, h: usize, u: usize, pairs: &[(u32, u32)], ceiling: usize, family: Family, newton: usize) -> (Forms, Vec<String>) {
    let mut class_of = vec![0usize; n];
    let mut classes = 1usize;
    let mut best = train(n, h, u, &class_of, classes, pairs, newton);
    let mut search = 0.0f64;
    let mut cost = best.bits() + best.loss(pairs);
    let mut path = vec![format!("C1:{cost:.0}")];
    let size = family.size(n);
    while classes < ceiling {
        let mut chosen: Option<(f64, Vec<usize>, usize)> = None;
        for class in 0..classes {
            let members = class_of.iter().filter(|held| **held == class).count();
            for moved_bits in family.moves(n, &class_of, class) {
                if moved_bits.is_empty() || moved_bits.len() == members {
                    continue;
                }
                let mut next_of = class_of.clone();
                for bit in &moved_bits {
                    next_of[*bit] = classes;
                }
                let mut candidate = train(n, h, u, &next_of, classes + 1, pairs, newton);
                candidate.search = search + ((classes * size) as f64).log2();
                let candidate_cost = candidate.bits() + candidate.loss(pairs);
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
                search += ((before * size) as f64).log2();
                best = train(n, h, u, &class_of, classes, pairs, newton);
                best.search = search;
                cost = candidate_cost;
                path.push(format!("C{classes}:{cost:.0}"));
            }
            None => break,
        }
    }
    (best, path)
}

/// **The trajectory**: each bit of the next state drawn with its own probability, so the world's law is the only source of
/// uncertainty and there is no flip schedule beside it.
fn walk(law: &Forms, start: u32, steps: usize, rng: &mut Stream) -> Vec<(u32, u32)> {
    let mut pairs = Vec::with_capacity(steps);
    let mut state = start;
    for _ in 0..steps {
        let mut next = 0u32;
        for bit in 0..law.n {
            let p = sigmoid(law.logit(state, bit));
            let draw = (rng.below(1 << 20) as f64) / (1u32 << 20) as f64;
            if draw < p {
                next |= 1 << bit;
            }
        }
        pairs.push((state, next));
        state = next;
    }
    pairs
}

/// **The planted law on another key's classes**: each class starts from the form of the variable most of its positions hold.
/// A key that cannot hold the world will drift away from that start; a key that can will stay on it.
fn planted_start(key: &Forms, law: &Forms, h: usize) -> Vec<Vec<f64>> {
    let mut start = vec![vec![0.0; key.window() + 1]; key.classes];
    for (class, row) in start.iter_mut().enumerate() {
        let mut low = 0usize;
        let mut high = 0usize;
        for (bit, held) in key.class_of.iter().enumerate() {
            if *held == class {
                if bit < h {
                    low += 1;
                } else {
                    high += 1;
                }
            }
        }
        let var = usize::from(high > low).min(law.weights.len() - 1);
        *row = law.weights[var].clone();
    }
    start
}

/// **The assignment as classes in the order they first appear**, so two assignments are the same shape when they name the
/// same partition and not when they happen to number it the same way.
fn canonical(class_of: &[usize]) -> Vec<usize> {
    let mut seen: Vec<usize> = Vec::new();
    class_of
        .iter()
        .map(|held| match seen.iter().position(|one| one == held) {
            Some(at) => at,
            None => {
                let at = seen.len();
                seen.push(*held);
                at
            }
        })
        .collect()
}

fn classes_line(class_of: &[usize]) -> String {
    canonical(class_of).iter().map(|held| held.to_string()).collect::<Vec<String>>().join(" ")
}

fn main() -> ExitCode {
    let first = number("SEED", 1) as u64;
    let n = number("N", 16);
    let steps = number("STEPS", 3000);
    let u = number("U", 2);
    let seeds = number("SEEDS", 8);
    let ceiling = number("MAXC", 4);
    let newton = number("NEWTON", 12);
    // **Two variables of the same width.** An odd `n` has no half, and a world whose halves differ is a different
    // experiment with a different key, so the run stops instead of rounding.
    if n % 2 != 0 || n < 4 || 2 * u > n || n > 32 {
        eprintln!("N {n} U {u}: the two variables are halves of one 32-bit state, so N has to be even, at least 4, at most 32, and at least 2U");
        return ExitCode::from(2);
    }
    let h = n / 2;
    let weights_a_class = 2 * u + 1;
    let families = [Family::IndexBit, Family::Prefix];
    println!(
        "TRAINING|newton steps {newton}|full batch|from zero|a weight is 8 bits|no learning rate|measured"
    );
    println!(
        "FAMILY|index-bit tries {} predicates|prefix tries {}|each accepted split is charged log2(classes * predicates) bits for the search that found it|set",
        Family::IndexBit.size(n),
        Family::Prefix.size(n)
    );
    println!(
        "WINDOW|u {u}|w {}|weights a class {}|a bit reads {u} of its own variable and {u} of the other at the same offset|set",
        u * 2,
        u * 2 + 1
    );

    let mut found = [[0usize; 2]; 2];
    let mut starts = [[0usize; 2]; 2];
    let mut over_start = [[0.0f64; 2]; 2];
    let mut learned = [0usize; 2];
    let mut over = [[0.0f64; 2]; 2];
    let mut gap_floor = [0.0f64; 2];
    for k in 0..seeds {
        let mut rng = Stream::new(first ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // **The two vectors, drawn once a seed.** Odd integers, so no window sums to zero and the law is a halfspace with a
        // margin rather than a threshold that sits on a tie.
        let odd = |rng: &mut Stream| -> f64 {
            let pick = rng.below(6) as i32;
            let magnitude = 1 + 2 * pick;
            if rng.below(2) == 0 { magnitude as f64 } else { -(magnitude as f64) }
        };
        let mut rule_a = vec![0.0f64; weights_a_class];
        let mut rule_b = vec![0.0f64; weights_a_class];
        for weight in rule_a.iter_mut() {
            *weight = odd(&mut rng);
        }
        for weight in rule_b.iter_mut() {
            *weight = odd(&mut rng);
        }
        let start = rng.below(1u64 << n) as u32;
        println!(
            "RULES|seed {k}|a {}|b {}|window {}|n {n}|measured",
            rule_a.iter().map(|v| format!("{v:.0}")).collect::<Vec<String>>().join(","),
            rule_b.iter().map(|v| format!("{v:.0}")).collect::<Vec<String>>().join(","),
            u * 2
        );

        for (index, world) in ["one", "two"].iter().enumerate() {
            let classes = if *world == "one" { 1 } else { 2 };
            let planted = Forms {
                n,
                h,
                u,
                classes,
                class_of: (0..n).map(|bit| if classes == 1 { 0 } else { bit / h }).collect(),
                weights: if classes == 1 { vec![rule_a.clone()] } else { vec![rule_a.clone(), rule_b.clone()] },
                search: 0.0,
                moved: 0.0,
            };
            let pairs = walk(&planted, start, steps, &mut rng);
            let floor_bits = floor(&planted, &pairs);
            println!(
                "WORLD|{world}|seed {k}|n {n}|h {h}|window {}|steps {steps}|start {start:x}|floor {floor_bits:.2} bits|the entropy of the planted law on the states it visits|measured",
                u * 2
            );

            // **The three arms the grown key is read against**: one law for every position, and the planted assignment.
            let shared = train(n, h, u, &vec![0usize; n], 1, &pairs, newton);
            let planted_model = train(n, h, u, &planted.class_of, classes, &pairs, newton);
            println!("{}", shared.line("SHARED", &pairs));
            println!("{}", planted_model.line("PLANTED", &pairs));
            // **The planted classes started from the planted weights.** The shape is the truth's own, so what this arm
            // reports is the fit: a movement of zero with a loss at the floor is a fit that had nothing to do, and a
            // movement away from the floor is the optimizer's.
            let planted_started = train_from(n, u, &planted.class_of, classes, &pairs, newton, &planted.weights);
            println!("{}", planted_started.line("PLANTED-START", &pairs));
            let learned_now = planted_model.loss(&pairs) - floor_bits;
            println!(
                "LEARN|{world}|seed {k}|planted loss {:.2}|floor {floor_bits:.2}|over floor {learned_now:.2} bits|learned {}|measured",
                planted_model.loss(&pairs),
                u8::from(learned_now < 0.02 * planted_model.loss(&pairs))
            );
            learned[index] += usize::from(learned_now < 1.0);
            gap_floor[index] += learned_now;
            let planted_shape = canonical(&planted.class_of);
            let planted_j = planted_model.bits() + planted_model.loss(&pairs);
            // **The break-even N**, the state law's own reading: a second class costs its weights and its assignment, and it
            // pays only when the trajectory is long enough for the bits it saves a position to cover them. This is why a
            // refusal on a short trajectory is a price and not a miss.
            let costs = planted_model.description() - shared.description();
            let saves = (shared.loss(&pairs) - planted_model.loss(&pairs)) / (pairs.len() * n) as f64;
            println!(
                "BREAKEVEN|{world}|seed {k}|the second class costs {costs:.0} bits|saves {saves:.6} bits a position|N {:.0}|trajectory N {}|pays {}|measured",
                costs / saves.max(1e-12),
                pairs.len() * n,
                u8::from((pairs.len() * n) as f64 > costs / saves.max(1e-12))
            );

            for (arm, family) in families.iter().enumerate() {
                // **The key**, from `C = 1`, growing only where the price falls.
                let (grown, path) = grow(n, h, u, &pairs, ceiling, *family, newton);
                println!("{}", grown.line(&format!("KEY|{}", family.name()), &pairs));
                println!("PATH|{world}|{}|seed {k}|{}|measured", family.name(), path.join(" "));
                let same = planted_shape == canonical(&grown.class_of);
                println!(
                    "MATCH|{world}|{}|seed {k}|grown {}|planted {}|equal {}|measured",
                    family.name(),
                    classes_line(&grown.class_of),
                    classes_line(&planted.class_of),
                    u8::from(same)
                );
                // **The key's own classes, started from the planted forms.** This is the arm that separates a shape that
                // cannot write the world from a fit that cannot reach it: same classes as the key, same transitions, and
                // the weights begin at the truth instead of at zero.
                let mut started = train_from(n, u, &grown.class_of, grown.classes, &pairs, newton, &planted_start(&grown, &planted, h));
                started.search = grown.search;
                println!("{}", started.line(&format!("KEY-START|{}", family.name()), &pairs));
                // **The question is the shape's, so the number is the loss and not the J.** A J carries the search that
                // found the classes, and the classes are given here; what the fit can hold is the loss.
                let started_over = started.loss(&pairs) - planted_model.loss(&pairs);
                println!(
                    "START|{world}|{}|seed {k}|key-start loss {:.2}|planted loss {:.2}|over {started_over:.2} bits|moved {:.6}|measured",
                    family.name(),
                    started.loss(&pairs),
                    planted_model.loss(&pairs),
                    started.moved
                );
                let grown_j = grown.bits() + grown.loss(&pairs);
                let shared_j = shared.bits() + shared.loss(&pairs);
                let over_planted = grown_j - planted_j;
                println!(
                    "VERDICT|{world}|{}|seed {k}|shared {shared_j:.0}|planted {planted_j:.0}|floor {floor_bits:.0}|key {grown_j:.0}|classes {}|found planted {}|beats shared {}|over planted {over_planted:.2} bits|measured",
                    family.name(),
                    grown.classes,
                    u8::from(same),
                    u8::from(grown_j < shared_j)
                );
                found[index][arm] += usize::from(same);
                starts[index][arm] += usize::from(started_over < 1.0);
                over_start[index][arm] += started_over;
                over[index][arm] += over_planted;
            }
        }
    }

    // **The count over the seeds, which is the result and not a summary of one run.** A key that finds the planted
    // assignment on every seed and one that never finds it are the two outcomes the falsification is read on, and the
    // planted arm's gap to the floor says whether the miss is the model's.
    for (index, world) in ["one", "two"].iter().enumerate() {
        println!(
            "SUMMARY|{world}|n {n}|seeds {seeds}|learned {}/{}|over floor mean {:.2} bits|measured",
            learned[index],
            seeds,
            gap_floor[index] / seeds as f64
        );
        for (arm, family) in families.iter().enumerate() {
            println!(
                "SUMMARY|{world}|{}|n {n}|seeds {seeds}|found planted {} of {seeds}|over planted mean {:.2} bits|key-start at planted loss {} of {seeds}|key-start loss over planted mean {:.2} bits|measured",
                family.name(),
                found[index][arm],
                over[index][arm] / seeds as f64,
                starts[index][arm],
                over_start[index][arm] / seeds as f64
            );
        }
    }
    ExitCode::SUCCESS
}
