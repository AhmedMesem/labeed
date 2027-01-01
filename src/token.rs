//! **The tokenizer: a byte is a token, and the round trip is the identity.**
//!
//! A text is bytes, a token is one of them, and the vocabulary is the two hundred and fifty-six values a
//! byte can take. There is no merge table, so there is no table to store: the vocabulary is the range
//! itself, `0..=255`, and `V` for the tokenizer is zero bytes and not a number that was forgotten.
//!
//! **A learned vocabulary was not carried, and the price is why.** A byte-pair vocabulary of `V` tokens
//! carries `V - 256` merges, each a pair of token ids, and a pair is two bytes at the width the store is
//! written at: a 4,096-token vocabulary would carry 3,840 merges, 7,680 bytes, and `61,440` bits of store
//! before the model has read a position. The law prices that, and the run prints `V` with the tokenizer's
//! share in it, so a vocabulary that is added later is a line that moves rather than a paragraph.
//!
//! The identity is checked in both directions on every byte value and on the fixture the suite reads:
//! `decode(encode(text)) == text` for a text that is not the corpus and not a sentence chosen to pass.

/// The tokens a byte can be: the vocabulary, and the range itself.
pub const VOCAB: usize = 256;

/// **The tokenizer, and nothing in it.** There is no table to hold, so the type holds nothing: the
/// vocabulary is the byte range and a token is its index in that range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tokenizer;

impl Tokenizer {
    /// A text as tokens, one token a byte, in the order the text is written.
    pub fn encode(&self, text: &[u8]) -> Vec<u16> {
        text.iter().map(|byte| *byte as u16).collect()
    }

    /// Tokens as a text, the inverse of [`Tokenizer::encode`] on every token the vocabulary holds.
    pub fn decode(&self, tokens: &[u16]) -> Vec<u8> {
        tokens.iter().map(|token| (*token & 0xff) as u8).collect()
    }

    /// The vocabulary a model at this tokenizer is read out over: the token count, which is also the `M`
    /// of the selection term, `log2(256) = 8` bits.
    pub fn vocab(&self) -> usize {
        VOCAB
    }

    /// The store the vocabulary costs, in bytes: none, because the vocabulary is the byte range.
    pub fn bytes(&self) -> usize {
        0
    }
}
