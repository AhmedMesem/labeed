//! The encoder and the decoder: bytes to symbols and symbols to bytes, total over every byte.
//!
//! The tokenizer this replaces kept only Arabic runs of three characters or more, so spaces and
//! short words were never symbols at all and the tail of a rare word was swallowed by `<unk>`.
//! Nine point one percent of the evaluation file was therefore free, and no bits a byte figure
//! measured on it stood on the same ground as the unigram, the bigram or the byte counter.
//!
//! This encoder is total by construction. The symbol set is the 256 single bytes plus every word
//! the training text contains, and a word is a maximal run of Arabic-block code points. A word
//! that is not in the learned set is not swallowed: it is spelled out as its own bytes, so the
//! decoder always gets the exact bytes back and `encode` then `decode` is the identity on any
//! input at all, including input that is not valid UTF-8.
//!
//! Every symbol also has its element in the Eisenstein ring `Z[w]`: the identity of a symbol is the
//! integer `k` written as `k + 0*w`, and a step of position is multiplication by `w`. The power
//! `w^p` is computed by multiplication in the ring, not by a cosine: `w^2 = -1 - w` and `w^3 = 1`,
//! so the powers are exact integers and the rotation closes inside the algebra. That matters
//! beyond taste: `w^k` as a function of `k` only ever takes three values, so it cannot name more
//! than three symbols, and any scheme that hands each symbol `w^k` literally names the first three
//! and repeats. Identity is the integer; the rotation is `w`.

use std::collections::HashMap;

/// One symbol of the encoder: the 256 bytes, then one entry per word of the learned text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoder {
    words: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, u32>,
}

impl Encoder {
    /// Learn every word of the text. Nothing is dropped and nothing is cut off at a count: the
    /// point of the encoder is that the symbols cover the bytes, so the vocabulary is whatever the
    /// text contains.
    pub fn learn(bytes: &[u8]) -> Self {
        let mut index: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut words: Vec<Vec<u8>> = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            match unit(bytes, at) {
                Some((code, width)) if arabic(code) => {
                    let start = at;
                    at += width;
                    while at < bytes.len() {
                        match unit(bytes, at) {
                            Some((next, width)) if arabic(next) => at += width,
                            _ => break,
                        }
                    }
                    let word = &bytes[start..at];
                    if !index.contains_key(word) {
                        index.insert(word.to_vec(), (words.len() + 256) as u32);
                        words.push(word.to_vec());
                    }
                }
                Some((_, width)) => at += width,
                None => at += 1,
            }
        }
        Encoder { words, index }
    }

    /// How many symbols the set has: the 256 bytes plus the words.
    pub fn symbols(&self) -> usize {
        self.words.len() + 256
    }

    /// How many words the set has.
    pub fn words(&self) -> usize {
        self.words.len()
    }

    /// The bytes a symbol stands for. Always defined: an id under 256 is that one byte.
    pub fn bytes_of(&self, id: u32) -> Vec<u8> {
        if id < 256 {
            vec![id as u8]
        } else {
            self.words[(id - 256) as usize].clone()
        }
    }

    /// Bytes to symbols. Every byte lands in exactly one symbol: a word takes its run, every other
    /// byte takes itself. A word the set does not have is spelled as its own bytes.
    pub fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len() / 4 + 1);
        let mut at = 0;
        while at < bytes.len() {
            match unit(bytes, at) {
                Some((code, width)) if arabic(code) => {
                    let start = at;
                    at += width;
                    while at < bytes.len() {
                        match unit(bytes, at) {
                            Some((next, width)) if arabic(next) => at += width,
                            _ => break,
                        }
                    }
                    match self.index.get(&bytes[start..at]) {
                        Some(id) => out.push(*id),
                        None => out.extend(bytes[start..at].iter().map(|byte| *byte as u32)),
                    }
                }
                Some((_, width)) => {
                    // a non-Arabic code point keeps its own bytes as separate symbols
                    for offset in 0..width {
                        out.push(bytes[at + offset] as u32);
                    }
                    at += width;
                }
                None => {
                    out.push(bytes[at] as u32);
                    at += 1;
                }
            }
        }
        out
    }

    /// Symbols back to bytes. The inverse of `encode` for every input, including the ones whose
    /// words are not in the set, because those were spelled rather than replaced.
    pub fn decode(&self, symbols: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for id in symbols {
            if *id < 256 {
                out.push(*id as u8);
            } else {
                out.extend_from_slice(&self.words[(*id - 256) as usize]);
            }
        }
        out
    }

    /// The element of a symbol in `Z[w]`: its identity is the integer `id`, written `id + 0*w`.
    pub fn element(&self, id: u32) -> (i64, i64) {
        (id as i64, 0)
    }
}

/// One code point at `at`: its value and its width in bytes. `None` when the bytes there are not a
/// valid encoding, which the encoder handles by taking the single byte as its own symbol.
fn unit(bytes: &[u8], at: usize) -> Option<(u32, usize)> {
    let first = bytes[at];
    let (width, mut code) = match first {
        0x00..=0x7f => return Some((first as u32, 1)),
        0xc2..=0xdf => (2, (first & 0x1f) as u32),
        0xe0..=0xef => (3, (first & 0x0f) as u32),
        0xf0..=0xf4 => (4, (first & 0x07) as u32),
        _ => return None,
    };
    if at + width > bytes.len() {
        return None;
    }
    for offset in 1..width {
        let next = bytes[at + offset];
        if next & 0xc0 != 0x80 {
            return None;
        }
        code = (code << 6) | (next & 0x3f) as u32;
    }
    Some((code, width))
}

/// The Arabic block, where a run of code points is a word, without the punctuation that sits in
/// the same block: a comma is a symbol of its own, so that «كتب،» and «كتب» are one word and not
/// two. The marks and the tatweel stay in the word, because they belong to its letters.
fn arabic(code: u32) -> bool {
    let punctuation = matches!(code, 0x060c | 0x060d | 0x061b | 0x061c | 0x061e | 0x061f | 0x06d4)
        || (0x066a..=0x066d).contains(&code);
    (0x0600..=0x06ff).contains(&code) && !punctuation
}

// ---- the ring Z[w]: a + b*w, with w^2 = -1 - w and w^3 = 1 ----

/// The product of two elements: `(a + bw)(c + dw) = ac + (ad + bc)w + bd w^2`, and `w^2 = -1 - w`.
pub fn mul(x: (i64, i64), y: (i64, i64)) -> (i64, i64) {
    let (a, b) = x;
    let (c, d) = y;
    (a * c - b * d, a * d + b * c - b * d)
}

/// The conjugate, which multiplies with the element to its norm: `conj(a + bw) = (a - b) - b*w`.
pub fn conj(x: (i64, i64)) -> (i64, i64) {
    (x.0 - x.1, -x.1)
}

/// The norm, always a non-negative integer: `N(a + bw) = a^2 - ab + b^2`.
pub fn norm(x: (i64, i64)) -> i64 {
    x.0 * x.0 - x.0 * x.1 + x.1 * x.1
}

/// `w^p` by multiplication in the ring: `(1,0)`, `(0,1)`, `(-1,-1)` and round again.
pub fn omega(power: i64) -> (i64, i64) {
    let mut out = (1, 0);
    for _ in 0..power.rem_euclid(3) {
        out = mul(out, (0, 1));
    }
    out
}

/// Division by proportion: the `q` with `y*q` nearest to `x`, and the remainder `x - y*q`, whose
/// norm is under the norm of `y`. This is the Euclidean division of `Z[w]`, and it is the only
/// division the model needs: the normalisation at the output is one of these per position.
///
/// The identity is cited, not argued. It is the entry `eisenstein_divmod` in
/// `crates/burhan/library.proofs` of sigha-app/Sigha, line 2379 at `c9549c08` (2026-12-26): for a
/// divisor beta whose norm is `S(Dp)` and any dividend alpha there are a quotient and a remainder
/// with `alpha = beta*q + r` and `3*N(r) <= N(beta)`. That is the bound this function returns, not
/// the weaker `N(r) < N(beta)` that follows from it, and the test asserts it as written on two
/// boxes of dividends and divisors. The quotient is the nearest lattice point, and the nine points
/// around the rounded one are compared because rounding each coordinate separately can land half a
/// step away, so the nearest of them is the one whose remainder is smallest.
pub fn divide(x: (i64, i64), y: (i64, i64)) -> ((i64, i64), (i64, i64)) {
    let n = norm(y);
    if n == 0 {
        return ((0, 0), x);
    }
    let top = mul(x, conj(y));
    let round = |value: i64| -> i64 {
        if value >= 0 {
            (2 * value + n) / (2 * n)
        } else {
            -((-2 * value + n) / (2 * n))
        }
    };
    let mut best = (round(top.0), round(top.1));
    let mut best_remainder = remainder(x, y, best);
    for step in [(-1i64, -1i64), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] {
        let q = (best.0 + step.0, best.1 + step.1);
        let r = remainder(x, y, q);
        if norm(r) < norm(best_remainder) {
            best = q;
            best_remainder = r;
        }
    }
    (best, best_remainder)
}

/// `x - y*q`.
fn remainder(x: (i64, i64), y: (i64, i64), q: (i64, i64)) -> (i64, i64) {
    let product = mul(y, q);
    (x.0 - product.0, x.1 - product.1)
}

/// The inverse, as the proportion `1 / x`: `conj(x) / N(x)`, exact when the norm is one.
pub fn inverse(x: (i64, i64)) -> ((i64, i64), (i64, i64)) {
    divide((1, 0), x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_powers_of_w_are_three_and_they_close() {
        assert_eq!(omega(0), (1, 0));
        assert_eq!(omega(1), (0, 1));
        assert_eq!(omega(2), (-1, -1));
        assert_eq!(omega(3), (1, 0));
        assert_eq!(omega(-1), (-1, -1));
        assert_eq!(mul((0, 1), (0, 1)), (-1, -1));
        // w^2 + w + 1 = 0
        let two = mul((0, 1), (0, 1));
        assert_eq!((two.0 + 1, two.1 + 1), (0, 0));
    }

    #[test]
    fn the_conjugate_times_the_element_is_the_norm() {
        for a in -6i64..6 {
            for b in -6i64..6 {
                let x = (a, b);
                assert_eq!(mul(x, conj(x)), (norm(x), 0), "{x:?}");
                assert!(norm(x) >= 0);
            }
        }
    }

    #[test]
    fn division_leaves_a_remainder_under_the_divisor() {
        for a in -7i64..7 {
            for b in -7i64..7 {
                for c in -5i64..5 {
                    for d in -5i64..5 {
                        let y = (c, d);
                        if norm(y) == 0 {
                            continue;
                        }
                        let x = (a, b);
                        let (q, r) = divide(x, y);
                        assert_eq!(mul(y, q), (x.0 - r.0, x.1 - r.1), "{x:?} {y:?}");
                        assert!(3 * norm(r) <= norm(y), "{x:?} {y:?} {q:?} {r:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_bound_holds_at_the_divisors_own_norm_on_a_bigger_box() {
        for a in -24i64..24 {
            for b in -24i64..24 {
                for c in -24i64..24 {
                    for d in -24i64..24 {
                        let y = (c, d);
                        if norm(y) == 0 {
                            continue;
                        }
                        let x = (a, b);
                        let (q, r) = divide(x, y);
                        assert_eq!(mul(y, q), (x.0 - r.0, x.1 - r.1), "{x:?} {y:?}");
                        assert!(3 * norm(r) <= norm(y), "{x:?} {y:?} {q:?} {r:?} N(r)={}", norm(r));
                    }
                }
            }
        }
    }

    #[test]
    fn the_inverse_is_one_over_the_element() {
        for x in [(3, -2), (5, 1), (-4, 3), (1, 0), (0, 1)] {
            let (q, r) = inverse(x);
            let product = mul(x, q);
            assert_eq!(product, (1 - r.0, -r.1), "{x:?}");
        }
    }

    #[test]
    fn the_round_trip_is_the_identity_on_every_byte() {
        let mut text: Vec<u8> = (0..=255u8).collect();
        text.extend_from_slice("كتب الطالب الدرس، ثم كتبه مرة أخرى".as_bytes());
        text.extend_from_slice(&[0x00, 0xff, 0x20, 0x0a]);
        let encoder = Encoder::learn(&text);
        let symbols = encoder.encode(&text);
        assert_eq!(encoder.decode(&symbols), text);
    }

    #[test]
    fn a_word_the_set_never_saw_is_spelled_and_comes_back() {
        let encoder = Encoder::learn("كتب".as_bytes());
        let text = "مدرسة".as_bytes();
        let symbols = encoder.encode(text);
        assert!(symbols.iter().all(|id| *id < 256));
        assert_eq!(encoder.decode(&symbols), text);
    }

    #[test]
    fn a_word_is_one_symbol_and_its_bytes_are_its_own() {
        let encoder = Encoder::learn("كتب الطالب".as_bytes());
        let symbols = encoder.encode("كتب الطالب".as_bytes());
        assert_eq!(symbols.len(), 3);
        assert_eq!(encoder.bytes_of(symbols[0]), "كتب".as_bytes());
        assert_eq!(encoder.bytes_of(symbols[1]), b" ");
    }

    #[test]
    fn the_punctuation_stays_out_of_the_word() {
        let encoder = Encoder::learn("كتب، ثم".as_bytes());
        let symbols = encoder.encode("كتب، ثم".as_bytes());
        // the word, the comma's own bytes, the space, the word
        assert_eq!(symbols.len(), 1 + 2 + 1 + 1);
        assert_eq!(encoder.decode(&symbols), "كتب، ثم".as_bytes());
    }
}
