//! **The bigram: the baseline the transformer has to beat, priced in the same bits.**
//!
//! A bigram reads one byte and gives a distribution over the next. It is the cheapest model that uses the
//! order of the text at all, it is trained by counting, and it has no gradient to check. Its `H` is the
//! number a model that reads a window has to be below to be worth reading a window: the map of `latent.rs`
//! is above it, and the run prints both on the same held-out text so the comparison is a line and not a
//! claim.
//!
//! **The table is not priced as the model's store.** The counts are a table of the text, not a weight that
//! was learned by descent, and pricing 65,536 counts at eight bits each would make the baseline a model
//! of 512,000 bits that no run here trains. The bigram is a baseline for `H` and the line says so; `J` is
//! printed for the models whose store is weights, and the bigram's `V` is printed beside its table so a
//! reader can see what was left out of the price and why.

use crate::BITS;
use crate::token::VOCAB;

/// **The counts, and the smoothing they are read with.** `k` is added to every cell so a pair the training
/// text never held is unlikely rather than impossible; a zero would make a held-out pair cost infinite
/// bits and the mean would be the smoothing's arithmetic rather than the text's.
#[derive(Clone, Debug)]
pub struct Bigram {
    pub counts: Vec<f64>,
    pub k: f64,
}

impl Bigram {
    /// A table of zeros, one cell for every ordered pair of bytes.
    pub fn new(k: f64) -> Bigram {
        Bigram { counts: vec![0.0; VOCAB * VOCAB], k }
    }

    /// Count the pairs a text holds, each adjacent pair once.
    pub fn train(&mut self, text: &[u8]) {
        for pair in text.windows(2) {
            self.counts[pair[0] as usize * VOCAB + pair[1] as usize] += 1.0;
        }
    }

    /// The chance of `next` after `previous`, smoothed by `k` over the whole vocabulary.
    pub fn chance(&self, previous: u8, next: u8) -> f64 {
        let row = previous as usize * VOCAB;
        let total: f64 = self.counts[row..row + VOCAB].iter().sum();
        (self.counts[row + next as usize] + self.k) / (total + self.k * VOCAB as f64)
    }

    /// **`H` on a text, in bits a bit.** The text is read as the bytes it is, and a pair the table never
    /// held costs what the smoothing says and not an infinity.
    pub fn bits_per_bit(&self, text: &[u8]) -> (f64, usize) {
        if text.len() < 2 {
            return (1.0, 0);
        }
        let mut bits = 0.0;
        for pair in text.windows(2) {
            bits += -self.chance(pair[0], pair[1]).log2();
        }
        let positions = text.len() - 1;
        (bits / (positions as f64 * BITS as f64), positions)
    }

    /// The table's store in bytes, for the line that says what the baseline would cost if it were a model:
    /// one count a cell at eight bits, and `VOCAB²` cells.
    pub fn bytes(&self) -> usize {
        VOCAB * VOCAB
    }
}
