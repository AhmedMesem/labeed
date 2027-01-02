//! **The fact table: a row of `(context -> next)` outside the weights, written at run time, read only
//! when the model is not sure.**
//!
//! The tree prices a model by `J = N·H + 8·V + log2(M)`, and a row of text is a fact about the text that
//! the weights do not hold. Memorising one costs `k + 1` bytes of store and saves the bits the model
//! spends on the positions it answers, so the law decides it the same way it decides a weight: a row pays
//! exactly when the bits it saves are more than `8·(k + 1)`, which is `N > 8·ΔV/|ΔH|` with the row's own
//! `ΔV` and its own history as the `N`.
//!
//! **A row is read only when the model is not sure.** The margin between the model's first and second
//! prediction is its own confidence, and `sure` is how wide that margin has to be before the table is
//! consulted: a row that overrides a model that already knows is a row that costs answers, which is the
//! shape `6c00ba4` gave the store in `net.rs`. `margin < sure` is the read and the write condition both.
//!
//! **A row is written only after it has paid.** The first time a context is seen the row has no history
//! and no evidence, so it is a candidate and not a row: the model's bits and the row's bits are added up
//! over the occurrences of that context, and the row is written at the occurrence where
//! `(H_new - H_old)·N + 8·(k + 1) < 0`. Every decision is a [`Gate`], printed with the four numbers, so a
//! write that costs more than it earns is a line and not a belief. The store is monotone: a row is never
//! taken back, and the run prints the rows that paid and the candidates that never did.

use std::collections::HashMap;

/// What a stored row gives its own byte: the row is a claim, and a claim that is right is not free.
///
/// `1 - 1/256` leaves every other byte of the vocabulary a share, so a row that is wrong costs a finite
/// and a large number of bits instead of an infinity. A row is right for `0.0056` bits and wrong for
/// `15.99`, which is the honest price of a memorised answer.
pub const ROW_RIGHT: f64 = 1.0 - 1.0 / 256.0;

/// The bits a row spends on one position: `-log2(ROW_RIGHT)` when the byte is the row's, and
/// `-log2((1 - ROW_RIGHT)/255)` when it is not.
pub fn row_bits(right: bool) -> f64 {
    if right {
        -ROW_RIGHT.log2()
    } else {
        -((1.0 - ROW_RIGHT) / 255.0).log2()
    }
}

/// One decision: the context at a position, the margin that made the table speak, the bits the model
/// spent on the context's occurrences, the bits the row would have spent, the bytes the row costs and
/// the `ΔJ` the decision was made on.
#[derive(Clone, Debug)]
pub struct Gate {
    /// The position in the stream the decision was made at.
    pub at: usize,
    /// The model's margin between its first and second prediction, in probability.
    pub margin: f64,
    /// `H_old·N`: the bits the model spent on this context's occurrences.
    pub old: f64,
    /// `H_new·N`: the bits the row would have spent on the same occurrences.
    pub new: f64,
    /// `ΔV`: the row's bytes.
    pub dv: usize,
    /// `N·(H_new - H_old) + 8·ΔV`: negative is a row that pays.
    pub dj: f64,
    /// Whether the row was written.
    pub wrote: bool,
}

impl Gate {
    /// The line the run prints for this decision.
    pub fn line(&self) -> String {
        format!(
            "GATE|at {}|margin {:.6}|old {:.4}|new {:.4}|dV {}|dJ {:.4}|{}|computed",
            self.at,
            self.margin,
            self.old,
            self.new,
            self.dv,
            self.dj,
            if self.wrote { "wrote" } else { "refused" },
        )
    }
}

/// A context the table has seen and has not written yet: the byte it would hold and the bits so far.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    byte: u8,
    old: f64,
    new: f64,
    seen: usize,
}

/// The table, its candidates, and the bits its rows have answered for.
#[derive(Clone, Debug)]
pub struct Facts {
    /// The context width in bytes: a row is `k` bytes of context and one byte of next.
    pub k: usize,
    /// The margin below which the table is read and written: `6c00ba4`'s `SURE`.
    pub sure: f64,
    /// The rows, in the order they were written.
    pub rows: Vec<(Vec<u8>, u8)>,
    index: HashMap<Vec<u8>, u8>,
    pending: HashMap<Vec<u8>, Candidate>,
    /// Every decision, in the order it was made.
    pub gates: Vec<Gate>,
    /// The candidates that were measured and did not pay.
    pub refused: usize,
    /// The bits the rows have answered for: `Σ (H_model - H_row)` over the positions a row answered.
    pub saved: f64,
    /// The positions a row answered.
    pub answered: usize,
}

impl Facts {
    /// An empty table: `k` bytes of context, and `sure` as the margin the model has to fall below.
    pub fn new(k: usize, sure: f64) -> Facts {
        Facts {
            k,
            sure,
            rows: Vec::new(),
            index: HashMap::new(),
            pending: HashMap::new(),
            gates: Vec::new(),
            refused: 0,
            saved: 0.0,
            answered: 0,
        }
    }

    /// The store in bytes: `k + 1` a row, the context and the byte it answers with.
    pub fn bytes(&self) -> usize {
        self.rows.len() * (self.k + 1)
    }

    /// The byte a row holds for this context, when the table has one.
    pub fn get(&self, context: &[u8]) -> Option<u8> {
        self.index.get(context).copied()
    }

    /// Put a row in without a gate: the one way a store is rebuilt from a file, where the decision was
    /// already made and paid for at the run that wrote it.
    pub fn insert(&mut self, context: &[u8], next: u8) {
        if self.index.contains_key(context) {
            return;
        }
        self.index.insert(context.to_vec(), next);
        self.rows.push((context.to_vec(), next));
    }

    /// The rows written so far.
    pub fn written(&self) -> usize {
        self.rows.len()
    }

    /// **The gate.** A context the model was unsure about is measured against the row it would hold, and
    /// the row is written at the occurrence where its `ΔJ` turns negative.
    ///
    /// `model_bits` is what the model spent on this position, `margin` its confidence, and `at` where in
    /// the stream the position is. The return is whether a row was written.
    pub fn observe(&mut self, context: &[u8], next: u8, model_bits: f64, at: usize, margin: f64) -> bool {
        if self.index.contains_key(context) {
            return false;
        }
        let entry = self.pending.entry(context.to_vec()).or_insert(Candidate {
            byte: next,
            old: 0.0,
            new: 0.0,
            seen: 0,
        });
        entry.old += model_bits;
        entry.new += row_bits(entry.byte == next);
        entry.seen += 1;
        let (old, new) = (entry.old, entry.new);
        let dv = self.k + 1;
        // `ΔJ = N·(H_new - H_old) + 8·ΔV`: the bits the row spends minus the bits it saves, plus its
        // store. Negative is a row that pays for itself on the occurrences it has been measured on.
        let dj = (new - old) + 8.0 * dv as f64;
        let wrote = dj < 0.0;
        self.gates.push(Gate { at, margin, old, new, dv, dj, wrote });
        if wrote {
            let byte = self.pending.remove(context).map(|c| c.byte).unwrap_or(next);
            self.index.insert(context.to_vec(), byte);
            self.rows.push((context.to_vec(), byte));
        } else {
            self.refused += 1;
        }
        wrote
    }

    /// **The read.** The bits this position costs when the model is unsure and the table may answer:
    /// the row's bits when it has a row, the model's when it does not. The saving is added to `saved`,
    /// which is what the declaration in `step.rs` earns against the store.
    pub fn read(&mut self, context: &[u8], next: u8, model_bits: f64, margin: f64) -> f64 {
        if margin >= self.sure {
            return model_bits;
        }
        match self.get(context) {
            Some(byte) => {
                let bits = row_bits(byte == next);
                self.saved += model_bits - bits;
                self.answered += 1;
                bits
            }
            None => model_bits,
        }
    }
}

/// What the table pays: its store, in bits.
pub fn pays_facts(facts: &Facts, _steps: usize) -> f64 {
    8.0 * facts.bytes() as f64
}

/// What the table earns: the bits its rows have answered for, accumulated at read time.
///
/// The text is the text the rows were measured on and is not read again here: a row is written at run
/// time and its earning is the reads it has had, which is the number `saved` carries.
pub fn earn_facts(facts: &Facts, _text: &[u8], _steps: usize) -> f64 {
    facts.saved
}
