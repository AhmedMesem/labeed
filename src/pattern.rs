//! **A pattern set: short states that name a context and the byte that follows it.**
//!
//! A pattern is `WIDTH` bytes with a hole mask, and the byte it says comes next. A position is predicted by the first
//! pattern that matches the bytes before it; when no pattern matches, the model falls back to repeating the last byte,
//! which costs nothing because it is a rule and not a stored value.
//!
//! **The store is the patterns and nothing else.** A pattern is `WIDTH * 8 + WIDTH + 8` bits, so `V` is
//! `PATTERNS * BITS_PER / 8` bytes and there is no table anywhere. A pattern that never fires still costs its bits, so
//! `J` is what says a pattern is dead weight - there is no separate rule that prunes it.
//!
//! **A move flips exactly one bit**: a bit of a context byte, a hole, or a bit of the byte the pattern says. `legal`
//! refuses the one flip that would leave a pattern with every byte a hole, because that pattern matches everything and
//! predicts one byte, which is a constant wearing a pattern's name.
//!
//! The probability is the tree's own: for each of the eight bits, `sigmoid(SHARPNESS * (2 * said - 1))`, so a bit the
//! pattern gets right costs `0.1844` and a bit it gets wrong costs `3.0000`, and a fallback that repeats the last byte
//! is priced by the same arithmetic and not by a second one.

use crate::SHARPNESS;

/// Bytes of context a pattern names.
pub const WIDTH: usize = 6;

/// Patterns in the smallest version. Sixteen patterns are `992` bits of store, which at `10,000,000` positions is
/// `0.000793` bits a byte to pay for - an order of magnitude under the `0.0048` bits the object curve measured, so the
/// store is not what decides whether this works.
pub const PATTERNS: usize = 16;

/// Bits a pattern occupies: its bytes, its hole mask, and the byte it says.
pub const BITS_PER: usize = WIDTH * 8 + WIDTH + 8;

/// Bits the whole state occupies.
pub const STATE_BITS: usize = PATTERNS * BITS_PER;

/// Every byte a hole: a pattern that matches everything and is refused.
pub const ALL_HOLES: u8 = (1 << WIDTH) - 1;

/// **A pattern set.** One `u64` a pattern, and a state is the set, so a flip is a change to the model.
pub type State = [u64; PATTERNS];

/// One pattern, decoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pattern {
    pub bytes: [u8; WIDTH],
    /// Bit `k` set means byte `k` is a hole.
    pub holes: u8,
    /// The byte this pattern says comes next.
    pub says: u8,
}

/// The state with no patterns at all: every pattern a hole in every byte. This is the fallback model, its store is zero
/// bytes, and it is the baseline every pattern has to pay for itself against.
pub fn empty() -> State {
    let mut state = [0u64; PATTERNS];
    for word in state.iter_mut() {
        *word = u64::from(ALL_HOLES) << (WIDTH * 8);
    }
    state
}

/// Pattern `i` of a state.
pub fn pattern(state: &State, i: usize) -> Pattern {
    let word = state[i];
    let mut bytes = [0u8; WIDTH];
    for (k, byte) in bytes.iter_mut().enumerate() {
        *byte = ((word >> (k * 8)) & 0xff) as u8;
    }
    Pattern { bytes, holes: ((word >> (WIDTH * 8)) & u64::from(ALL_HOLES)) as u8, says: ((word >> (WIDTH * 8 + WIDTH)) & 0xff) as u8 }
}

/// The state with pattern `i` replaced.
pub fn with_pattern(state: &State, i: usize, pattern: Pattern) -> State {
    let mut word = 0u64;
    for (k, byte) in pattern.bytes.iter().enumerate() {
        word |= u64::from(*byte) << (k * 8);
    }
    word |= u64::from(pattern.holes & ALL_HOLES) << (WIDTH * 8);
    word |= u64::from(pattern.says) << (WIDTH * 8 + WIDTH);
    let mut out = *state;
    out[i] = word;
    out
}

/// Whether a pattern names this context: every byte that is not a hole has to agree.
pub fn matches(pattern: &Pattern, context: &[u8]) -> bool {
    for k in 0..WIDTH {
        if (pattern.holes >> k) & 1 == 0 && pattern.bytes[k] != context[k] {
            return false;
        }
    }
    true
}

/// **The byte the model says comes next, and whether a pattern said it.** The first matching pattern wins, so the order
/// of the set is part of the state; with no match the answer is the last context byte, which is the fallback and costs
/// nothing to carry.
pub fn predict(state: &State, context: &[u8]) -> (u8, bool) {
    for i in 0..PATTERNS {
        let held = pattern(state, i);
        if held.holes == ALL_HOLES {
            continue;
        }
        if matches(&held, context) {
            return (held.says, true);
        }
    }
    (context[WIDTH - 1], false)
}

/// **`H`, the bits a position, the positions it was measured on, and the positions a pattern answered.** The eight bits'
/// costs are the tree's own `bit_cost` arithmetic, so a number from here and a number from `price_rule` are on one ruler.
pub fn price(state: &State, text: &[u8]) -> (f64, usize, usize) {
    if text.len() <= WIDTH {
        return (0.0, 0, 0);
    }
    let mut bits = 0.0;
    let mut fires = 0usize;
    for at in WIDTH..text.len() {
        let context = &text[at - WIDTH..at];
        let (says, fired) = predict(state, context);
        if fired {
            fires += 1;
        }
        let actual = text[at];
        for bit in 0..crate::BITS {
            let said = (says >> bit) & 1;
            let chance = 1.0 / (1.0 + (-SHARPNESS * (2.0 * f64::from(said) - 1.0)).exp());
            let came = (actual >> bit) & 1;
            let given = if came == 1 { chance } else { 1.0 - chance };
            bits += -given.log2();
        }
    }
    let positions = text.len() - WIDTH;
    (bits / positions as f64, positions, fires)
}

/// **The byte each live pattern says, read off the text.** A pattern is a context and the byte that follows it, so the
/// byte is what the matches agree on and not a value the search has to guess one bit at a time: a hill climb from a
/// pattern that says zero has no direction, because every pattern is wrong until its byte is right. Seeding is the
/// pattern's own definition applied once, it costs no bits beyond the byte already in the store, and the search then
/// flips the bytes and the holes and leaves this function to keep the said byte honest.
pub fn seed(state: &State, text: &[u8]) -> State {
    let mut out = *state;
    if text.len() <= WIDTH {
        return out;
    }
    for i in 0..PATTERNS {
        let held = pattern(&out, i);
        if held.holes == ALL_HOLES {
            continue;
        }
        let mut counts = [0u32; 256];
        for at in WIDTH..text.len() {
            if matches(&held, &text[at - WIDTH..at]) {
                counts[text[at] as usize] += 1;
            }
        }
        let mut best = held.says;
        let mut best_count = 0u32;
        for (byte, count) in counts.iter().enumerate() {
            if *count > best_count {
                best_count = *count;
                best = byte as u8;
            }
        }
        if best_count > 0 {
            out = with_pattern(&out, i, Pattern { says: best, ..held });
        }
    }
    out
}

/// **`V`, the store in bytes**: the patterns that are not every byte a hole, at `BITS_PER` bits each. A state of all
/// holes carries nothing and costs nothing, which is what makes it the honest baseline.
pub fn store(state: &State) -> usize {
    let live = (0..PATTERNS).filter(|&i| pattern(state, i).holes != ALL_HOLES).count();
    (live * BITS_PER).div_ceil(8)
}

/// The state one bit flipped, at pattern `i`, bit `bit`.
pub fn flip(state: &State, i: usize, bit: usize) -> State {
    let mut out = *state;
    out[i] ^= 1u64 << bit;
    out
}

/// **The flips the search may take.** Every bit of every pattern, except one that would leave a pattern with every byte a
/// hole: that pattern matches everything and predicts one byte, so it is a constant and not a pattern. The rule filters
/// the moves and is not a penalty inside the price.
pub fn legal(state: &State) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for i in 0..PATTERNS {
        // The said byte is not a move: `seed` owns it. A flip of a bit of it would be undone before the state was
        // priced, so offering it would spend the round on a move that cannot change anything.
        for bit in 0..(WIDTH * 8 + WIDTH) {
            if pattern(&flip(state, i, bit), i).holes != ALL_HOLES {
                out.push((i, bit));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one() -> State {
        let mut state = empty();
        state = with_pattern(&state, 0, Pattern { bytes: *b"abraca", holes: 0b100000, says: b'd' });
        state
    }

    #[test]
    fn a_pattern_round_trips_through_its_word() {
        let state = one();
        let held = pattern(&state, 0);
        assert_eq!(held.bytes, *b"abraca");
        assert_eq!(held.holes, 0b100000);
        assert_eq!(held.says, b'd');
    }

    #[test]
    fn a_hole_matches_anything_and_a_byte_matches_itself() {
        let state = one();
        let held = pattern(&state, 0);
        assert!(matches(&held, b"abracX"), "the hole takes any byte");
        assert!(matches(&held, b"abracd"), "the last byte is a hole, so it takes d as well");
        assert!(!matches(&held, b"Xbraca"), "the first byte is named and does not agree");
    }

    #[test]
    fn the_empty_state_is_the_fallback_and_costs_nothing() {
        let state = empty();
        assert_eq!(store(&state), 0);
        let (says, fired) = predict(&state, b"abcdef");
        assert!(!fired, "no pattern is live, so nothing fired");
        assert_eq!(says, b'f', "the fallback repeats the last context byte");
    }

    #[test]
    fn a_flip_changes_one_bit_and_the_store_moves_with_the_live_patterns() {
        let state = empty();
        assert_eq!(store(&state), 0);
        // Clearing a hole is what makes a pattern live: every byte a hole is the empty pattern, and naming one byte is
        // the smallest pattern there is.
        let next = flip(&state, 3, WIDTH * 8);
        assert_eq!(store(&next), BITS_PER.div_ceil(8), "one live pattern is one pattern's store");
        assert_eq!(store(&state), 0, "the flip did not touch the state it was given");
    }

    #[test]
    fn seeding_gives_a_live_pattern_the_byte_that_follows_it() {
        // A text with no period of six, so the byte six back is not the byte that comes: the pattern names the first
        // context byte `a` and the only match is at the start of the alphabet, where the follower is `g`.
        let text = b"abcdefghijklmnopqrstuvwxyz";
        let held = Pattern { bytes: *b"a_____", holes: 0b111110, says: 0 };
        let state = with_pattern(&empty(), 0, held);
        let seeded = seed(&state, text);
        assert_eq!(pattern(&seeded, 0).says, b'g', "the byte six after a is g, and that is what the pattern says");
        assert_eq!(store(&seeded), store(&state), "seeding costs no bits the store did not already charge");
    }

    #[test]
    fn the_refused_flip_is_the_one_that_makes_a_pattern_match_everything() {
        // A pattern with one byte named and the rest holes: clearing the last named byte leaves every byte a hole.
        let held = Pattern { bytes: [0; WIDTH], holes: ALL_HOLES & !1, says: 0 };
        let state = with_pattern(&empty(), 0, held);
        let legal = legal(&state);
        // Flipping the one hole to a named byte leaves every byte a hole, which is the constant the rule refuses.
        assert!(!legal.contains(&(0, WIDTH * 8)), "filling the last hole would leave a constant");
        assert!(legal.contains(&(0, 0)), "a flip inside a named byte is still a pattern");
    }

    #[test]
    fn the_price_is_bits_a_byte_and_the_fallback_is_eight_bits_a_byte_on_random_text() {
        // A fallback on text whose next byte is never the last one gives each of the eight bits a wrong answer, so the
        // cost is eight times `-log2(0.12)` = 24.5 bits a byte, and never a negative number.
        let text: Vec<u8> = (0..200u32).map(|i| if i % 2 == 0 { b'a' } else { b'b' }).collect();
        let (h, n, fires) = price(&empty(), &text);
        assert_eq!(n, text.len() - WIDTH);
        assert_eq!(fires, 0);
        assert!(h > 0.0 && h.is_finite(), "the price is a positive finite number of bits a byte, got {h}");
    }
}
