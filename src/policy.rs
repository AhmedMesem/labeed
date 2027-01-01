//! **The transformer: the state in, a distribution over the rules out, and its weights are the only memory.**
//!
//! There is no table of rules and no store of chains. What the tree learns is a weight on each (rule, feature) pair, and
//! the whole of the memory is those weights: the state - the vector the chain has produced so far, the output it is
//! aiming at, and the slot it is filling - goes in, a score for every rule comes out, and a softmax turns the scores into
//! the distribution the search draws its next rule from.
//!
//! A chain that reaches comes back and raises the weight of every rule it used, in the state that rule was used in. That
//! is the update, and it happens during the search and not in a stage.

use crate::chain::{RULES, VARS};

/// What a state is read as: a constant, the slot being filled, and the four numbers. **The target is not in here**: a
/// policy that is shown how far it is from the answer is reading the answer, and a rule it picks because the answer is
/// next to it has learned nothing that carries to a problem whose answer is somewhere else.
pub const FEATURES: usize = 2 + VARS;

/// **The weights, and nothing else.** One row a rule, one column a feature: `RULES * FEATURES` numbers.
#[derive(Clone, PartialEq, Debug)]
pub struct Policy {
    pub w: Vec<[f64; FEATURES]>,
    /// **The pairs seen once, and the problem each was seen in.** A pair seen in one problem is not yet a rule: it has to
    /// come back in a **different** problem that needed it before it is composed. A pair that only repeats inside one
    /// problem is one problem's shape and not something the tree has learned.
    pub seen: Vec<(usize, usize, usize)>,
    /// **The composed rules**: pairs that came back, and are now one rule each.
    pub composed: Vec<(usize, usize)>,
}

/// The features of a state: the slot being filled and the numbers the chain has produced. Everything is divided by eight
/// so that a run on bigger numbers cannot swamp the weights, and the slot by six so it sits beside them. The output is
/// **not** a feature: what the policy knows is the state it is in, and what it is aiming at is the problem's, not its own.
pub fn features(state: &[i64; VARS], _output: &[i64; VARS], slot: usize) -> [f64; FEATURES] {
    let mut out = [0.0; FEATURES];
    out[0] = 1.0;
    out[1] = slot as f64 / 6.0;
    for index in 0..VARS {
        out[2 + index] = state[index] as f64 / 8.0;
    }
    out
}

impl Policy {
    /// **Nothing learned yet**: every weight zero, so every rule scores the same and the distribution is flat. A fresh
    /// policy has no preference and the search has to find one.
    pub fn new() -> Policy {
        Policy { w: vec![[0.0; FEATURES]; RULES], seen: Vec::new(), composed: Vec::new() }
    }

    /// **What composition is here**: the adjacent pairs of a chain that reached are written down, and a pair that comes
    /// back from a second problem is stored as one rule. The order of the chain is what makes a pair a pair: the same two
    /// rules the other way round is a different rule.
    pub fn observe(&mut self, problem: usize, chain: &[usize]) -> Vec<(usize, usize)> {
        let mut fresh = Vec::new();
        for pair in chain.windows(2) {
            let held = (pair[0], pair[1]);
            if self.composed.contains(&held) {
                continue;
            }
            match self.seen.iter().find(|(first, second, _)| (*first, *second) == held) {
                Some((_, _, from)) if *from != problem => {
                    self.composed.push(held);
                    fresh.push(held);
                }
                Some(_) => {}
                None => self.seen.push((held.0, held.1, problem)),
            }
        }
        fresh
    }

    /// Whether a pair is one rule now.
    pub fn knows(&self, pair: (usize, usize)) -> bool {
        self.composed.contains(&pair)
    }

    /// The score of every rule in a state: the weights' row for the rule, read against the state's features.
    pub fn scores(&self, state: &[i64; VARS], output: &[i64; VARS], slot: usize) -> [f64; RULES] {
        let f = features(state, output, slot);
        let mut scores = [0.0f64; RULES];
        for (at, row) in self.w.iter().enumerate() {
            let mut sum = 0.0;
            for (index, feature) in f.iter().enumerate() {
                sum += row[index] * feature;
            }
            scores[at] = sum;
        }
        scores
    }

    /// **The distribution the search draws from**: a softmax over the scores, with the largest score taken out first so a
    /// weight that grew large cannot overflow it.
    pub fn distribution(&self, state: &[i64; VARS], output: &[i64; VARS], slot: usize) -> [f64; RULES] {
        let scores = self.scores(state, output, slot);
        let largest = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut out = [0.0f64; RULES];
        let mut total = 0.0;
        for (at, score) in scores.iter().enumerate() {
            let weight = (score - largest).exp();
            out[at] = weight;
            total += weight;
        }
        if total > 0.0 {
            for value in out.iter_mut() {
                *value /= total;
            }
        } else {
            for value in out.iter_mut() {
                *value = 1.0 / RULES as f64;
            }
        }
        out
    }

    /// **What learning is here**: the rule that was used in this state is raised, feature by feature, and the rest are
    /// lowered by the share the distribution gave them. A rule used where it was not expected gains the most, and a rule
    /// the policy already trusted gains almost nothing - which is the ordinary softmax update and not a rule of its own.
    pub fn learn(&mut self, state: &[i64; VARS], output: &[i64; VARS], slot: usize, rule: usize, rate: f64) -> f64 {
        let f = features(state, output, slot);
        let p = self.distribution(state, output, slot);
        let mut moved = 0.0;
        for at in 0..RULES {
            let share = if at == rule { 1.0 - p[at] } else { -p[at] };
            for (index, feature) in f.iter().enumerate() {
                let step = rate * share * feature;
                self.w[at][index] += step;
                moved += step.abs();
            }
        }
        moved
    }

    /// **The distribution over the rules a field allows.** A rule the field does not allow gets no share at all, and the
    /// rest are scaled back up to one: a policy trained on the naturals does not spend a draw on a subtraction when the
    /// run is over the naturals, and it does not pretend the shares it would have given are still shares.
    pub fn allowed_distribution(
        &self,
        state: &[i64; VARS],
        output: &[i64; VARS],
        slot: usize,
        allowed: &[bool; RULES],
    ) -> [f64; RULES] {
        let mut p = self.distribution(state, output, slot);
        let mut total = 0.0;
        for (at, share) in p.iter_mut().enumerate() {
            if !allowed[at] {
                *share = 0.0;
            }
            total += *share;
        }
        if total > 0.0 {
            for share in p.iter_mut() {
                *share /= total;
            }
        }
        p
    }

    /// The rule the policy prefers in a state, and the share it gave it.
    pub fn best(&self, state: &[i64; VARS], output: &[i64; VARS], slot: usize) -> (usize, f64) {
        let p = self.distribution(state, output, slot);
        let mut chosen = 0;
        for at in 1..RULES {
            if p[at] > p[chosen] {
                chosen = at;
            }
        }
        (chosen, p[chosen])
    }

    /// The weights' total size, so a run can say whether anything was learned at all.
    pub fn size(&self) -> f64 {
        self.w.iter().flat_map(|row| row.iter()).map(|value| value.abs()).sum()
    }
}

impl Default for Policy {
    fn default() -> Policy {
        Policy::new()
    }
}
