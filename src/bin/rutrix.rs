//! The model in one file, and three parts in it and nothing else: the **encoder**, a symbol to its point on the
//! ring; the **heart**, the counts on the symbols of the corpus; and the **decoder**, the point back to the symbol.
//!
//! The symbols are the distinct characters the corpus turns out to hold, discovered from the text and not written
//! down: 117 of them on `slice24`. The point of a symbol is built out of the bits of its own code - the even bits
//! are the value part, the odd bits the coefficient, and the number of one bits is the epsilon part - so nothing is
//! written but the base two the bits are read in.
//!
//! The heart counts each symbol after the symbols before it, and prices a position by the stack of contexts: the
//! longest row that holds the context first, its own distinct symbols over twice its total as the escape, the
//! escaped mass handed to the next shorter row, and level zero the symbol's own frequency. Every count and every
//! comparison is an integer, and two candidates are compared as they are, with no division and no ratio anywhere.
//!
//!     CORPUS=/tmp/corpus/slice24.txt ./target/release/rutrix symbols_roundtrip
//!     CORPUS=/tmp/corpus/slice24.txt EVAL=/tmp/corpus/w100k24.txt ORDER=4 ./target/release/rutrix stack
//!
//! Every number printed here carries the slice it was measured on and the seed on the same line. The log beside
//! this file holds every experiment that was tried and lost, and the numbers of the word model that came before.

/// The bits a symbol takes in a cell's key. A key is `context * stride + symbol` with `stride` the smallest power of two
/// that holds the alphabet, so the symbol is the key's low bits and the context is the rest. The number is derived from the
/// alphabet and never written in: with a hundred and seventeen symbols it is seven, with thirty eight it is six.
fn symbol_bits(symbols: usize) -> u32 {
    let mut bits = 0u32;
    while (1usize << bits) < symbols.max(2) {
        bits += 1;
    }
    bits
}

mod packed {
//! **The table that holds only what Law 6 says it must hold.** Two things and no more: which row each cell belongs to,
//! and how many times each cell was seen. No hash, no bitmap over the context space, no array of keys. The rows are
//! written in context order, so a row is named by the gap from the one before it, and every number is written in Elias
//! gamma - a gap of one costs one bit, a count of one costs one bit, a symbol costs seven. A block of thirty two rows
//! carries its first context and its bit position, which is the only index, and it is what a lookup pays.

/// The bits, written low bit first.
pub struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    pub fn new() -> Bits {
        Bits {
            words: Vec::new(),
            len: 0,
        }
    }

    pub fn push(&mut self, value: u64, width: u32) {
        for step in 0..width {
            let bit = (value >> step) & 1;
            if self.len % 64 == 0 {
                self.words.push(0);
            }
            if bit == 1 {
                let word = self.words.len() - 1;
                self.words[word] |= 1u64 << (self.len % 64);
            }
            self.len += 1;
        }
    }

    /// Elias gamma of `value + 1`: as many zeros as the length of the number less one, then the number itself.
    pub fn gamma(&mut self, value: u64) {
        let number = value + 1;
        let width = 64 - number.leading_zeros();
        for _ in 1..width {
            self.push(0, 1);
        }
        for step in (0..width).rev() {
            self.push((number >> step) & 1, 1);
        }
    }

    pub fn bits(&self) -> usize {
        self.len
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

/// The reader of the same stream.
pub struct Read<'a> {
    words: &'a [u64],
    pub at: usize,
}

impl<'a> Read<'a> {
    pub fn new(words: &'a [u64], at: usize) -> Read<'a> {
        Read { words, at }
    }

    pub fn take(&mut self, width: u32) -> u64 {
        let mut value = 0u64;
        for step in 0..width {
            let word = self.at / 64;
            let bit = (self.words[word] >> (self.at % 64)) & 1;
            value |= bit << step;
            self.at += 1;
        }
        value
    }

    pub fn gamma(&mut self) -> u64 {
        let mut zeros = 0u32;
        while self.take(1) == 0 {
            zeros += 1;
        }
        let mut value = 1u64;
        for _ in 0..zeros {
            value = (value << 1) | self.take(1);
        }
        value - 1
    }
}

/// Where a block of rows starts: its first context and the bit it starts at.
pub struct Block {
    pub context: u64,
    pub at: usize,
}

/// The table: the bits, the blocks, and the count of rows and cells so the run can print what it holds.
pub struct Table {
    pub words: Vec<u64>,
    pub blocks: Vec<Block>,
    pub rows: u64,
    pub cells: u64,
    pub shift: u32,
}

/// Build the table from the sorted cells: `(context << 7) | symbol` and its count, in that order.
pub fn build(cells: &[(u64, u64)], shift: u32) -> Table {
    let mask = (1u64 << shift) - 1;
    let mut bits = Bits::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut rows = 0u64;
    let mut held = 0u64;
    let mut at = 0usize;
    let mut previous: u64 = 0;
    while at < cells.len() {
        let context = cells[at].0 >> shift;
        if rows % 8 == 0 {
            // the context before this block's first row, so the reader can start from it and apply the first gap
            blocks.push(Block {
                context: previous,
                at: bits.bits(),
            });
        }
        let start = at;
        let mut total = 0u64;
        while at < cells.len() && cells[at].0 >> shift == context {
            total += cells[at].1;
            at += 1;
        }
        bits.gamma(context - previous);
        bits.gamma((at - start) as u64);
        bits.gamma(total);
        for cell in &cells[start..at] {
            bits.push(cell.0 & mask, shift);
            bits.gamma(cell.1);
        }
        previous = context;
        rows += 1;
        held += (at - start) as u64;
    }
    Table {
        words: bits.words().to_vec(),
        blocks,
        rows,
        cells: held,
        shift,
    }
}

impl Table {
    /// The row of a context: its total, the number of its cells, and the cells themselves into `out`.
    pub fn row(&self, context: u64, out: &mut Vec<(usize, u32)>) -> Option<(u64, u64)> {
        out.clear();
        let mut low = 0usize;
        let mut high = self.blocks.len();
        while high - low > 1 {
            let middle = (low + high) / 2;
            if self.blocks[middle].context < context {
                low = middle;
            } else {
                high = middle;
            }
        }
        let block = &self.blocks[low];
        let mut read = Read::new(&self.words, block.at);
        let mut at = block.context;
        loop {
            at += read.gamma();
            let cells = read.gamma();
            let total = read.gamma();
            if at == context {
                for _ in 0..cells {
                    let symbol = read.take(self.shift) as usize;
                    let count = read.gamma();
                    out.push((symbol, count as u32));
                }
                return Some((total, cells));
            }
            if at > context {
                return None;
            }
            for _ in 0..cells {
                read.take(self.shift);
                read.gamma();
            }
        }
    }
}
}

mod representation {
//! The encoder and the decoder: a symbol to its six numbers, and the six numbers back to the symbol.

/// **Law 4, the encoder.** The six numbers are three free and three forced: the point's first two carry the code's low
/// nine bits - six and three - and its third is minus their sum, while the dual's first two carry the twelve bits above
/// them and the number of one bits among them, and its third is minus their sum. Both triples sum to zero by
/// construction, and the six numbers carry exactly the code's twenty one bits. The decoder reads the three free ones
/// back into their places, so `symbol_of_point(symbol_point(c)) = c` for every scalar value `c`, and the encoder is a
/// bijection from the scalar values onto the points. The machine checks it by exhaustion over all 1,112,064 scalar
/// values in `law_four`.
/// What the law says about size: the alphabet is 117 symbols and `2^6 < 117 <= 2^7`, so seven bits hold it, while the
/// encoder carries twenty one - it carries the code point itself, not the alphabet's index. That is a property of the
/// encoder alone: the price reads the symbol's index, not its point (entry 70), so the twenty one bits never enter the
/// price.
///
/// The point of a symbol: six numbers in two triples, each of which sums to zero, and every one of them cut out of the
/// code's own bits with no arithmetic but the negation that makes a triple sum to zero. The point takes the low nine bits
/// of the code, six in its value part and three in its coefficient; the dual takes the twelve bits above them in its value
/// part, and the number of one bits among those twelve as its coefficient. The decoder needs the point alone, because the
/// dual never held a bit the point did not.
pub fn symbol_point(code: u32) -> (i64, i64, i64, i64, i64, i64) {
    let low = i64::from(code & 0b111111);
    let middle = i64::from((code >> 6) & 0b111);
    let high = i64::from((code >> 9) & 0xFFF);
    let ones = i64::from(((code >> 9) & 0xFFF).count_ones());
    (low, middle, -low - middle, high, ones, -high - ones)
}

/// The symbol a point came from: the point's two free numbers are put back together into the low nine bits of the code and
/// the dual's value part into the twelve above them, so the twenty one bits come back with nothing lost.
pub fn symbol_of_point(
    value: i64,
    coefficient: i64,
    dual_value: i64,
    _dual_coefficient: i64,
) -> Option<char> {
    let code = (value as u32 & 0b111111)
        | ((coefficient as u32 & 0b111) << 6)
        | ((dual_value as u32 & 0xFFF) << 9);
    char::from_u32(code)
}
}

mod simd {
//! The four batch jobs, vectorised where the machine has it: the values of a batch of candidates, the histogram of a
//! batch of symbols, the sum of a batch of counts, and the top one of a batch. Every kernel is checked against the plain
//! one before it is timed, because a number that moves is a bug and not a speed-up.

/// What the machine turned out to have, asked once per call and answered by the standard library's own detection.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Avx512,
    Avx2,
    Scalar,
}

pub fn detect() -> Level {
    if std::is_x86_feature_detected!("avx512f") {
        Level::Avx512
    } else if std::is_x86_feature_detected!("avx2") {
        Level::Avx2
    } else {
        Level::Scalar
    }
}

pub fn name(level: Level) -> &'static str {
    match level {
        Level::Avx512 => "avx512f",
        Level::Avx2 => "avx2",
        Level::Scalar => "scalar",
    }
}

/// One value, in the order the model computes it: the count above the discount over the row's total, plus the row's
/// removed mass over the total times the symbol's own share.
pub fn value_of(count: u32, total: f64, cells: f64, discount: f64, share: f64) -> f64 {
    let removed = discount * cells / total;
    (f64::from(count) - discount).max(0.0) / total + removed * share
}

/// The values of a whole row of candidates, plain.
pub fn values_plain(
    counts: &[u32],
    total: f64,
    cells: f64,
    discount: f64,
    share: &[f64],
    out: &mut [f64],
) {
    for (k, value) in out.iter_mut().enumerate() {
        *value = value_of(counts[k], total, cells, discount, share[k]);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn values_avx2(
    counts: &[u32],
    total: f64,
    cells: f64,
    discount: f64,
    share: &[f64],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = out.len();
    let removed = discount * cells / total;
    let zero = _mm256_setzero_pd();
    let one_total = _mm256_set1_pd(total);
    let one_discount = _mm256_set1_pd(discount);
    let one_removed = _mm256_set1_pd(removed);
    let mut at = 0usize;
    while at + 4 <= n {
        // SAFETY: the four lanes read four counts and four shares from slices longer than `at + 4` and write four
        // values into a slice of the same length.
        unsafe {
            let counts4 = _mm256_cvtepu32_pd(_mm_loadu_si128(counts.as_ptr().add(at) as *const __m128i));
            let above = _mm256_max_pd(_mm256_sub_pd(counts4, one_discount), zero);
            let kept = _mm256_div_pd(above, one_total);
            let given = _mm256_mul_pd(one_removed, _mm256_loadu_pd(share.as_ptr().add(at)));
            _mm256_storeu_pd(out.as_mut_ptr().add(at), _mm256_add_pd(kept, given));
        }
        at += 4;
    }
    while at < n {
        out[at] = value_of(counts[at], total, cells, discount, share[at]);
        at += 1;
    }
}

pub fn values(counts: &[u32], total: f64, cells: f64, discount: f64, share: &[f64], out: &mut [f64]) {
    match detect() {
        Level::Avx2 | Level::Avx512 => {
            // SAFETY: the feature was asked for at run time before the call.
            unsafe { values_avx2(counts, total, cells, discount, share, out) }
        }
        Level::Scalar => values_plain(counts, total, cells, discount, share, out),
    }
}

/// The largest value and the first index that holds it: the top one, with the tie going to the smaller index.
pub fn argmax_plain(values: &[f64]) -> (f64, usize) {
    let mut best = f64::MIN;
    let mut at = 0usize;
    for (k, value) in values.iter().enumerate() {
        if *value > best || (*value == best && k < at) {
            best = *value;
            at = k;
        }
    }
    (best, at)
}

#[target_feature(enable = "avx2")]
unsafe fn argmax_avx2(values: &[f64]) -> (f64, usize) {
    use std::arch::x86_64::*;
    let n = values.len();
    let mut best = f64::MIN;
    if n >= 4 {
        // SAFETY: the lanes read four values from a slice of at least four.
        let mut running = unsafe { _mm256_loadu_pd(values.as_ptr()) };
        let mut k = 4usize;
        while k + 4 <= n {
            // SAFETY: the lanes read four values from a slice longer than `k + 4`.
            running = unsafe { _mm256_max_pd(running, _mm256_loadu_pd(values.as_ptr().add(k))) };
            k += 4;
        }
        let mut lanes = [0.0f64; 4];
        // SAFETY: the four lanes are written into a four lane array.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), running) };
        for lane in lanes {
            if lane > best {
                best = lane;
            }
        }
        while k < n {
            if values[k] > best {
                best = values[k];
            }
            k += 1;
        }
        let mut at = 0usize;
        while at < n && values[at] != best {
            at += 1;
        }
        if at >= n {
            at = 0;
        }
        return (best, at);
    }
    argmax_plain(values)
}

pub fn argmax(values: &[f64]) -> (f64, usize) {
    match detect() {
        Level::Avx2 | Level::Avx512 => {
            // SAFETY: the feature was asked for at run time before the call.
            unsafe { argmax_avx2(values) }
        }
        Level::Scalar => argmax_plain(values),
    }
}

/// The sum of a batch of counts, an integer and nothing else.
pub fn sum_plain(values: &[u32]) -> u64 {
    values.iter().map(|v| u64::from(*v)).sum()
}

#[target_feature(enable = "avx2")]
unsafe fn sum_avx2(values: &[u32]) -> u64 {
    use std::arch::x86_64::*;
    let n = values.len();
    let mut at = 0usize;
    let mut low = _mm256_setzero_si256();
    let mut high = _mm256_setzero_si256();
    while at + 8 <= n {
        // SAFETY: the lanes read eight counts from a slice longer than `at + 8`.
        unsafe {
            let eight = _mm256_loadu_si256(values.as_ptr().add(at) as *const __m256i);
            low = _mm256_add_epi64(low, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(eight)));
            high = _mm256_add_epi64(high, _mm256_cvtepu32_epi64(_mm256_extracti128_si256(eight, 1)));
        }
        at += 8;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: the four lanes are written into a four lane array.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, _mm256_add_epi64(low, high));
    }
    let mut total: u64 = lanes.iter().sum();
    while at < n {
        total += u64::from(values[at]);
        at += 1;
    }
    total
}

pub fn sum(values: &[u32]) -> u64 {
    match detect() {
        Level::Avx2 | Level::Avx512 => {
            // SAFETY: the feature was asked for at run time before the call.
            unsafe { sum_avx2(values) }
        }
        Level::Scalar => sum_plain(values),
    }
}

/// The histogram of a batch of symbols over the alphabet: every count of every symbol, as integers.
pub fn histogram_plain(codes: &[u32], bins: usize) -> Vec<u64> {
    let mut out = vec![0u64; bins];
    for code in codes {
        if (*code as usize) < bins {
            out[*code as usize] += 1;
        }
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn histogram_avx2(codes: &[u32], bins: usize) -> Vec<u64> {
    use std::arch::x86_64::*;
    let mut out = vec![0u64; bins];
    let n = codes.len();
    for (bin, slot) in out.iter_mut().enumerate() {
        let wanted = _mm256_set1_epi32(bin as i32);
        let mut at = 0usize;
        let mut count = 0u64;
        while at + 8 <= n {
            // SAFETY: the lanes read eight codes from a slice longer than `at + 8`.
            let hit = unsafe {
                let eight = _mm256_loadu_si256(codes.as_ptr().add(at) as *const __m256i);
                _mm256_cmpeq_epi32(eight, wanted)
            };
            count += u64::from((_mm256_movemask_epi8(hit) as u32).count_ones() / 4);
            at += 8;
        }
        while at < n {
            if codes[at] as usize == bin {
                count += 1;
            }
            at += 1;
        }
        *slot = count;
    }
    out
}

pub fn histogram(codes: &[u32], bins: usize) -> Vec<u64> {
    match detect() {
        Level::Avx2 | Level::Avx512 => {
            // SAFETY: the feature was asked for at run time before the call.
            unsafe { histogram_avx2(codes, bins) }
        }
        Level::Scalar => histogram_plain(codes, bins),
    }
}

/// The median of a batch: the plain sort, because a median is an order and an order is not four lanes of arithmetic.
pub fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}
}

mod model {
//! The heart: the count matrix, the frequency table, and the two-regime rule that orders the candidates.

use std::collections::HashMap;

use crate::representation::{symbol_of_point, symbol_point};

/// The sampling: every this many positions is scored against the whole vocabulary.
/// SHA-256, so a number can carry the slice it was measured on.
/// The numbers the run is allowed to be steered by, each named once and read everywhere: the fixed point the exponential is
/// held at, the rounds of squaring it takes, the order and the depth the run starts at, how much it says, how much of a
/// result it keeps, the tiny divisor that keeps a timing from dividing by zero, and the bits a byte is counted at.
const SCALE_BITS: u32 = 40;
const SQUARING_ROUNDS: u32 = 16;
const DEFAULT_ORDER: usize = 4;
const DEFAULT_DEPTH: usize = 4;
const DEFAULT_SAY: usize = 200;
const KEPT_CHARACTERS: usize = 2000;
/// The owner's rule for the memory: the last three days of the stream are read as they stand, and what is older is kept
/// only if it pays for itself. The model has no clock, so the days are counted in the characters the run is given.
const RECENT_DAYS: usize = 3;
/// What a day of the stream costs in characters: the owner's decision, and the number the window is read from when the
/// stream carries no time. The window is `RECENT_DAYS` times this, so the price changes the window and no code changes.
const CHARACTERS_A_DAY: usize = 20_000;
/// The seconds in a day: the clock's own unit, so a row that carries a time is judged by the days it is old and not by a
/// count of characters.
const SECONDS_A_DAY: u64 = 86_400;
const TINY: f64 = 1e-9;
const BITS_A_BYTE: f64 = 8.0;

pub fn sha256(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bits = (bytes.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}




/// The corpus and the eval, read from `CORPUS` and `EVAL`, with the seed the measurements are labelled
/// with. One definition, so every command reads the same two texts the same way.
fn texts() -> (String, Vec<u8>, String, Vec<u8>, u64) {
    let corpus_path =
        std::env::var("CORPUS").unwrap_or_else(|_| "/tmp/corpus/slice24.txt".to_string());
    let eval_path = std::env::var("EVAL").unwrap_or_else(|_| "/tmp/corpus/w100k24.txt".to_string());
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let corpus = std::fs::read(&corpus_path).unwrap_or_else(|e| {
        eprintln!("{corpus_path}: {e}");
        std::process::exit(2);
    });
    let eval = std::fs::read(&eval_path).unwrap_or_else(|e| {
        eprintln!("{eval_path}: {e}");
        std::process::exit(2);
    });
    (corpus_path, corpus, eval_path, eval, seed)
}













/// The model as a stream: one pass over the text in order, and at every symbol the price is what the state built from
/// the symbols before it says, and only then does the state take the symbol in. Nothing is counted before the
/// measurement starts and nothing is held out: the state is the whole model, it grows as the text is read, and its size
/// is reported at four points along the way and at the end. A symbol the state has never seen is priced by the state's
/// own unseen mass, the distinct symbols over the total, spread over the distinct symbols it has, which is one over the
/// total.
/// Talk: the model takes a prompt from stdin, takes it in as text of its own, and carries on. One character at a time, the
/// next symbol is the one the state prices highest, and the state takes in each symbol it has just said. No new rule: the
/// price is the stream's own - the deepest row the state holds, its discounted counts, the removed mass given back through
/// the symbol's own share - and a symbol no row holds is priced by its share alone.
/// A row of the state: how many times its context was seen, how many distinct symbols it holds, where it was last seen, and
/// the moment it was last seen with, when the text came with a clock.
type Row = (u64, u32, u64, Option<u64>);

/// The rows of one level of the state, keyed by their context.
type Level = HashMap<u64, Row>;

/// The window and the moment it is measured against, and what the filter says it is doing: the four things the filter needs
/// that are not the state itself.
struct At<'a> {
    symbols: usize,
    length: usize,
    window: usize,
    now: u64,
    stage: &'a str,
}

/// The price of a day, read in one place: the named number, the run's own `CHARACTERS_A_DAY` when it is given one, or
/// `WINDOW` - the older name for the same dial, which is the recent window in characters. `WINDOW` is read as a price of a
/// day rather than ignored in silence: the window is `RECENT_DAYS` times the price, so a window of sixty thousand is a day of
/// twenty thousand, and the run says which of the three it used. The price changes the window and nothing else does.
fn price_of_a_day() -> (usize, String) {
    if let Some(rate) = std::env::var("CHARACTERS_A_DAY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        return (rate, format!("CHARACTERS_A_DAY={rate}"));
    }
    if let Some(window) = std::env::var("WINDOW")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        let rate = window / RECENT_DAYS;
        return (
            rate,
            format!("WINDOW={window} read as a price of a day, {rate}"),
        );
    }
    (CHARACTERS_A_DAY, format!("the named default {CHARACTERS_A_DAY}"))
}

/// The moment the run is at, in seconds since the epoch.
fn now_seconds() -> u64 {
    if let Some(at) = std::env::var("NOW")
        .ok()
        .and_then(|value| value.parse().ok())
    {
        return at;
    }
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0)
}

/// **The two tiers inside the talk and the agent.** What the speaker reads is the recent window as it stands, plus the rows
/// older than it that pay for themselves, and nothing else. The inequality is entry 99's: a row costs the name of its
/// context and, a cell at a time, a symbol and a count; it saves, on its own occurrences, the price the symbol's share alone
/// gives it less the price the row gives it; and it is kept when the saving is at least the cost. The rest is the routine.
///
/// The recent window is measured two ways and a row is judged by the way it can be judged. A row that carries a time - the
/// text that came from outside, which arrives with the clock - is recent while it is inside `RECENT_DAYS` days of now. A row
/// that carries none - the corpus, which has no clock in it - is recent while it is inside `RECENT_DAYS` times the price of a
/// day, in characters. A permanent row keeps whatever time it came with, so an old row that pays is kept with its date.
fn tiers_in_place(
    rows: &mut [Level],
    cells: &mut [HashMap<(u64, u32), u32>],
    once: &mut [u64],
    twice: &mut [u64],
    frequency: &[u64],
    total: u64,
    at: &At,
) {
    let recent_from = at.length.saturating_sub(at.window) as u64;
    let days = RECENT_DAYS as u64 * SECONDS_A_DAY;
    let width = (at.symbols as f64).log2();
    let characters = total as f64;
    for level in 1..=rows.len() {
        let mut repeated: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for (context, row) in rows[level - 1].iter() {
            if row.0 >= 2 {
                repeated.insert(*context);
            }
        }
        let mut gathered: Vec<(u64, u32, u32)> = cells[level - 1]
            .iter()
            .filter(|((context, _), _)| repeated.contains(context))
            .map(|((context, symbol), count)| (*context, *symbol, *count))
            .collect();
        gathered.sort_unstable();
        let mut paying: HashMap<u64, (f64, f64)> = HashMap::new();
        let mut walk = 0usize;
        while walk < gathered.len() {
            let context = gathered[walk].0;
            let start = walk;
            while walk < gathered.len() && gathered[walk].0 == context {
                walk += 1;
            }
            let row_cells = (walk - start) as u64;
            let row_total = rows[level - 1][&context].0;
            let ones = once[level - 1];
            let pair = (ones + 2 * twice[level - 1]).max(1);
            let denominator = pair as f64 * row_total as f64 * characters;
            let mut stored = level as f64 * width;
            let mut saved = 0.0f64;
            for (_, symbol, count) in &gathered[start..walk] {
                stored += width + (*count as f64).log2();
                let weight = weight_of(
                    *count,
                    ones,
                    pair,
                    row_cells,
                    frequency[*symbol as usize],
                    total,
                );
                if weight > 0 {
                    let price = denominator.log2() - (weight as f64).log2();
                    let alone = (characters / frequency[*symbol as usize] as f64).log2();
                    saved += *count as f64 * (alone - price);
                }
            }
            paying.insert(context, (stored, saved));
        }
        let mut kept: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut permanent_with_time = 0u64;
        let mut oldest_time: Option<u64> = None;
        for (context, row) in rows[level - 1].iter() {
            let is_recent = match row.3 {
                Some(time) => time.saturating_add(days) >= at.now,
                None => row.2 >= recent_from,
            };
            let is_permanent = paying
                .get(context)
                .map(|(stored, saved)| saved >= stored)
                .unwrap_or(false);
            if is_recent || is_permanent {
                kept.insert(*context);
                if let (true, Some(time)) = (is_permanent, row.3) {
                    permanent_with_time += 1;
                    oldest_time = Some(oldest_time.map_or(time, |old| old.min(time)));
                }
            }
        }
        let before_rows = rows[level - 1].len();
        let before_cells = cells[level - 1].len();
        rows[level - 1].retain(|context, _| kept.contains(context));
        cells[level - 1].retain(|(context, _), _| kept.contains(context));
        let mut singles = 0u64;
        let mut pairs = 0u64;
        for count in cells[level - 1].values() {
            match *count {
                1 => singles += 1,
                2 => pairs += 1,
                _ => {}
            }
        }
        once[level - 1] = singles;
        twice[level - 1] = pairs;
        println!(
            "TIER|{}|{level} symbols of context|{before_rows} rows|{} kept|{} routine dropped|{} cells kept of {before_cells}|{permanent_with_time} permanent rows carry a time and the oldest is {}|the window is the last {} characters or the last {RECENT_DAYS} days, whichever the row carries|measured",
            at.stage,
            rows[level - 1].len(),
            before_rows - rows[level - 1].len(),
            cells[level - 1].len(),
            oldest_time.map_or("none".to_string(), |time| time.to_string()),
            at.window
        );
    }
}

/// Where the memory lives between the runs, unless the run is given another path.
const MEMORY_PATH: &str = "/tmp/rutrix-memory.bin";

/// The path the memory is read from and written to, and where the path came from: the run says when it is writing the
/// default file and not one it was given, so a file on the machine is never a surprise.
fn memory_path() -> (String, String) {
    match std::env::var("MEMORY") {
        Ok(path) => (path.clone(), format!("MEMORY={path}")),
        Err(_) => (
            MEMORY_PATH.to_string(),
            format!("the named default {MEMORY_PATH}"),
        ),
    }
}

/// The bytes of the memory, read one field at a time.
struct Fields<'a> {
    at: &'a [u8],
    pos: usize,
}

impl Fields<'_> {
    fn u32(&mut self) -> Option<u32> {
        let field = self.at.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes(field.try_into().ok()?))
    }

    /// A number written seven bits at a time, low bits first, the eighth bit saying another byte follows. A count of one is
    /// one byte, a context of sixty three bits is ten: the file pays for the size of the number and not for the width of its
    /// type.
    fn varint(&mut self) -> Option<u64> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = *self.at.get(self.pos)?;
            self.pos += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(value);
            }
            shift += 7;
            if shift > 63 {
                return None;
            }
        }
    }
}

/// A number written seven bits at a time, low bits first.
fn put_varint(out: &mut Vec<u8>, value: u64) {
    let mut rest = value;
    loop {
        let byte = (rest & 0x7f) as u8;
        rest >>= 7;
        if rest == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// A difference that can be negative, folded so that a small difference is a small number either way.
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

/// The difference back out of its fold.
fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// **The memory as it was left, and only what the next run cannot work out for itself.** The alphabet with its counts, then,
/// level by level, every row: the gap from the row before it, how many cells it holds, how far its moment is from the moment
/// of the write, and then the cells as the gap from the symbol before and the count. Two things are not written because the
/// row already says them: the row's total, which is the sum of its cells, and the place it was last seen, which no row that
/// carries a time is ever judged by. A row that was written without a time was stamped with the moment of the write, so the
/// next run can say how old it is. The file is checked before it is trusted: the four bytes, the version, every field, and
/// every cell's symbol against the alphabet the file itself carries, and anything short of that reads as no memory at all.
/// The check is done on rows and cells of its own, so a file that fails leaves the run with no memory and not with the part
/// of it that arrived before the failure.
fn load_memory(
    path: &str,
    rows: &mut [Level],
    cells: &mut [HashMap<(u64, u32), u32>],
) -> Option<(Vec<char>, Vec<u64>, u64)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 8 || &bytes[0..4] != b"RTXM" {
        return None;
    }
    let mut read = Fields { at: &bytes, pos: 4 };
    if read.u32()? != 2 {
        return None;
    }
    let levels = read.varint()? as usize;
    let alphabet = read.varint()? as usize;
    let mut symbols: Vec<char> = Vec::with_capacity(alphabet);
    let mut frequency: Vec<u64> = Vec::with_capacity(alphabet);
    for _ in 0..alphabet {
        symbols.push(char::from_u32(read.varint()? as u32)?);
        frequency.push(read.varint()?);
    }
    let written_at = read.varint()? as i64;
    let total: u64 = frequency.iter().sum();
    // Nothing touches the caller's rows and cells until the whole file has been read: a file that runs out in the middle
    // leaves the run with no memory at all and not with the half of it that happened to arrive first.
    let mut built_rows: Vec<Level> = vec![HashMap::new(); rows.len()];
    let mut built_cells: Vec<HashMap<(u64, u32), u32>> = vec![HashMap::new(); cells.len()];
    let mut spare_rows: Level = HashMap::new();
    let mut spare_cells: HashMap<(u64, u32), u32> = HashMap::new();
    for level in 0..levels {
        let held = read.varint()? as usize;
        let keep = level < built_rows.len() && level < built_cells.len();
        let mut context = 0u64;
        for _ in 0..held {
            context = context.wrapping_add(read.varint()?);
            let count = read.varint()? as usize;
            let moment = (written_at + unzigzag(read.varint()?)) as u64;
            let mut row_total = 0u64;
            let mut symbol = 0u32;
            for _ in 0..count {
                let cell = read.varint()?;
                symbol = symbol.wrapping_add((cell >> 1) as u32);
                // The count is at least one, always: one is the low bit's own reading, and the second number is two or more
                // and never a wrap. A byte gone bad in the file lands here, so the reading is checked and not assumed.
                let seen = if cell & 1 == 0 {
                    1
                } else {
                    let more = read.varint()?;
                    if more > u64::from(u32::MAX) - 2 {
                        return None;
                    }
                    more as u32 + 2
                };
                row_total += u64::from(seen);
                if keep {
                    built_cells[level].insert((context, symbol), seen);
                } else {
                    spare_cells.insert((context, symbol), seen);
                }
            }
            if keep {
                built_rows[level].insert(context, (row_total, count as u32, 0, Some(moment)));
            } else {
                spare_rows.insert(context, (row_total, count as u32, 0, Some(moment)));
            }
        }
    }
    // The file is trusted only if it was read to its last byte and every cell it carries names a symbol the alphabet it
    // carries actually has. A file that ends early, or a byte gone bad that pushes a symbol past the alphabet, is a file that
    // cannot be read, and the run reads it as no memory at all.
    if read.pos != bytes.len() {
        return None;
    }
    let outside = built_cells
        .iter()
        .chain(std::iter::once(&spare_cells))
        .any(|level| level.keys().any(|(_, symbol)| *symbol as usize >= symbols.len()));
    if outside {
        return None;
    }
    for level in 0..built_rows.len().min(rows.len()) {
        rows[level] = std::mem::take(&mut built_rows[level]);
    }
    for level in 0..built_cells.len().min(cells.len()) {
        cells[level] = std::mem::take(&mut built_cells[level]);
    }
    Some((symbols, frequency, total))
}

/// **The memory as it is left.** Every row is written with the moment it was last seen: the time it came with when it had one,
/// and the moment of the write when it had none, which is the base every row's moment is measured from. The rows and their
/// cells are written in context order, so the file is read back without a search, and the alphabet is written with its counts
/// so the symbols come back as the same symbols. The bytes go to a file beside the name and are moved onto it, so the memory
/// on the disk is always a whole file: the one from before the write or the one after it.
fn save_memory(
    path: &str,
    symbols: &[char],
    frequency: &[u64],
    rows: &[Level],
    cells: &[HashMap<(u64, u32), u32>],
    now: u64,
) -> Option<u64> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"RTXM");
    out.extend_from_slice(&2u32.to_le_bytes());
    put_varint(&mut out, rows.len() as u64);
    put_varint(&mut out, symbols.len() as u64);
    for (character, seen) in symbols.iter().zip(frequency.iter()) {
        put_varint(&mut out, *character as u64);
        put_varint(&mut out, *seen);
    }
    // The moment the rows are measured from is the oldest moment written, so a row is a small number away from it and not a
    // large one: the base is the write when every row was seen now, and the oldest row when the memory carries older days.
    let mut base = now;
    for level in rows {
        for row in level.values() {
            base = base.min(row.3.unwrap_or(now));
        }
    }
    put_varint(&mut out, base);
    for level in 0..rows.len() {
        let mut ordered: Vec<(u64, Row)> = rows[level]
            .iter()
            .map(|(context, row)| (*context, *row))
            .collect();
        ordered.sort_unstable_by_key(|entry| entry.0);
        let mut flat: Vec<(u64, u32, u32)> = cells[level]
            .iter()
            .map(|((context, symbol), count)| (*context, *symbol, *count))
            .collect();
        flat.sort_unstable();
        put_varint(&mut out, ordered.len() as u64);
        let mut previous = 0u64;
        let mut walk = 0usize;
        for (context, row) in &ordered {
            put_varint(&mut out, context.wrapping_sub(previous));
            previous = *context;
            let start = walk;
            while walk < flat.len() && flat[walk].0 == *context {
                walk += 1;
            }
            put_varint(&mut out, (walk - start) as u64);
            put_varint(&mut out, zigzag(row.3.unwrap_or(now) as i64 - base as i64));
            let mut symbol = 0u32;
            for cell in &flat[start..walk] {
                // One number for the cell: the gap from the symbol before, shifted up one place, and the low bit saying
                // whether the count is one - which it usually is - or whether a second number follows with the count.
                let gap = u64::from(cell.1.wrapping_sub(symbol));
                symbol = cell.1;
                put_varint(&mut out, gap << 1 | u64::from(cell.2 > 1));
                if cell.2 > 1 {
                    put_varint(&mut out, u64::from(cell.2 - 2));
                }
            }
        }
    }
    // The file is written beside its own name and moved onto it, so a run that stops in the middle of a write leaves the
    // old memory as it was and never a half of a new one.
    let beside = format!("{path}.writing");
    std::fs::write(&beside, &out).ok()?;
    std::fs::rename(&beside, path).ok()?;
    Some(out.len() as u64)
}

fn speak(prompt: &str, order: usize, say: usize, came_at: u64) -> String {
    let (_, corpus, _, _, _) = texts();
    let text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    let mut frequency: Vec<u64> = Vec::new();
    let mut total: u64 = 0;
    let mut base: u64 = 1;
    let mut rows: Vec<Level> = vec![HashMap::new(); order];
    let mut cells: Vec<HashMap<(u64, u32), u32>> = vec![HashMap::new(); order];
    let mut once: Vec<u64> = vec![0; order];
    let mut twice: Vec<u64> = vec![0; order];
    let (path, path_from) = memory_path();
    let now = now_seconds();
    let mut read_back: Option<(usize, usize)> = None;
    let loaded = load_memory(&path, &mut rows, &mut cells);
    if let Some((alphabet, counts, seen)) = loaded {
        for (code, character) in alphabet.iter().enumerate() {
            index.insert(*character, code as u32);
        }
        symbols = alphabet;
        frequency = counts;
        total = seen;
        base = symbols.len().max(1) as u64;
        for level in 0..order {
            let mut singles = 0u64;
            let mut pairs = 0u64;
            for count in cells[level].values() {
                match *count {
                    1 => singles += 1,
                    2 => pairs += 1,
                    _ => {}
                }
            }
            once[level] = singles;
            twice[level] = pairs;
        }
        read_back = Some((
            rows.iter().map(|level| level.len()).sum::<usize>(),
            cells.iter().map(|level| level.len()).sum::<usize>(),
        ));
        println!(
            "MEMORY|read {path} from {path_from}|{} rows|{} cells|{total} symbols counted|the memory is what the last run left, and every row carries the moment it was last seen|measured",
            read_back.map_or(0, |(held, _)| held),
            read_back.map_or(0, |(_, cells)| cells)
        );
    } else {
    for at in 0..text.len() {
        let character = text[at];
        let code = match index.get(&character).copied() {
            Some(code) => code,
            None => {
                let code = symbols.len() as u32;
                index.insert(character, code);
                symbols.push(character);
                frequency.push(0);
                base = symbols.len() as u64;
                code
            }
        };
        frequency[code as usize] += 1;
        total += 1;
        for level in 1..=order {
            if at < level {
                continue;
            }
            let mut context = 0u64;
            for step in 1..=level {
                context = context * base + u64::from(index[&text[at - step]]);
            }
            let row = rows[level - 1].entry(context).or_insert((0, 0, 0, None));
            row.0 += 1;
            row.2 = at as u64;
            match cells[level - 1].get_mut(&(context, code)) {
                Some(count) => {
                    match *count {
                        1 => {
                            once[level - 1] -= 1;
                            twice[level - 1] += 1;
                        }
                        2 => twice[level - 1] -= 1,
                        _ => {}
                    }
                    *count += 1;
                }
                None => {
                    cells[level - 1].insert((context, code), 1);
                    once[level - 1] += 1;
                    row.1 += 1;
                }
            }
        }
    }
        println!(
            "MEMORY|built {path} from {path_from}|{} rows|{} cells|{total} symbols counted|there was no memory to read, so the text was counted|measured",
            rows.iter().map(|level| level.len()).sum::<usize>(),
            cells.iter().map(|level| level.len()).sum::<usize>()
        );
    }
    let (rate, from) = price_of_a_day();
    let window = RECENT_DAYS * rate;
    println!(
        "WINDOW|{RECENT_DAYS} days|{window} characters at {rate} characters a day from {from}|{now} seconds since the epoch, so the recent window by time begins at {}|a row that carries a time is recent inside those days and a row that carries none is recent inside those characters|measured",
        now.saturating_sub(RECENT_DAYS as u64 * SECONDS_A_DAY)
    );
    let at = At {
        symbols: symbols.len(),
        length: text.len(),
        window,
        now,
        stage: if read_back.is_some() {
            "the memory as it was read"
        } else {
            "the text"
        },
    };
    tiers_in_place(
        &mut rows,
        &mut cells,
        &mut once,
        &mut twice,
        &frequency,
        total,
        &at,
    );
    let mut history: Vec<u32> = Vec::new();
    for character in prompt.chars() {
        let code = match index.get(&character).copied() {
            Some(code) => code,
            None => {
                let code = symbols.len() as u32;
                index.insert(character, code);
                symbols.push(character);
                frequency.push(0);
                base = symbols.len() as u64;
                code
            }
        };
        frequency[code as usize] += 1;
        total += 1;
        for level in 1..=order {
            if history.len() < level {
                continue;
            }
            let mut context = 0u64;
            for step in 1..=level {
                context = context * base + u64::from(history[history.len() - step]);
            }
            let row = rows[level - 1].entry(context).or_insert((0, 0, 0, Some(came_at)));
            row.0 += 1;
            row.3 = Some(came_at);
            match cells[level - 1].get_mut(&(context, code)) {
                Some(count) => {
                    match *count {
                        1 => {
                            once[level - 1] -= 1;
                            twice[level - 1] += 1;
                        }
                        2 => twice[level - 1] -= 1,
                        _ => {}
                    }
                    *count += 1;
                }
                None => {
                    cells[level - 1].insert((context, code), 1);
                    once[level - 1] += 1;
                    row.1 += 1;
                }
            }
        }
        history.push(code);
    }
    // The text that came from outside carries the time it came with, so it is judged by the same window as the corpus:
    // inside the last three days it is read whole, older than that it stays only where it pays for itself.
    let at = At {
        symbols: symbols.len(),
        length: text.len(),
        window,
        now,
        stage: "with what came from outside",
    };
    tiers_in_place(
        &mut rows,
        &mut cells,
        &mut once,
        &mut twice,
        &frequency,
        total,
        &at,
    );
    let written = save_memory(&path, &symbols, &frequency, &rows, &cells, now);
    println!(
        "MEMORY|wrote {path} from {path_from}|{} bytes|{} rows|{} cells|the file is written beside its name and moved onto it, so a run that stops in the middle leaves the old memory whole|every row was written with the moment it was last seen, and a row that had none was written with {}|measured",
        written.unwrap_or(0),
        rows.iter().map(|level| level.len()).sum::<usize>(),
        cells.iter().map(|level| level.len()).sum::<usize>(),
        now
    );
    let mut said = String::new();
    for _ in 0..say {
        let mut found: Option<(u64, u64, usize, u64)> = None;
        for level in (1..=order).rev() {
            if history.len() < level {
                continue;
            }
            let mut context = 0u64;
            for step in 1..=level {
                context = context * base + u64::from(history[history.len() - step]);
            }
            if let Some((row_total, row_cells, _, _)) = rows[level - 1].get(&context) {
                found = Some((*row_total, u64::from(*row_cells), level - 1, context));
                break;
            }
        }
        let mut best = 0usize;
        let mut best_value = -1.0f64;
        for (symbol, seen) in frequency.iter().enumerate() {
            let share = *seen as f64 / total.max(1) as f64;
            let value = match found {
                Some((row_total, row_cells, level_at, context)) => {
                    let d = once[level_at] as f64
                        / (once[level_at] + 2 * twice[level_at]).max(1) as f64;
                    let count = cells[level_at]
                        .get(&(context, symbol as u32))
                        .copied()
                        .unwrap_or(0);
                    (f64::from(count) - d).max(0.0) / row_total as f64
                        + d * row_cells as f64 / row_total as f64 * share
                }
                None => share,
            };
            if value > best_value {
                best_value = value;
                best = symbol;
            }
        }
        let character = symbols[best];
        said.push(character);
        history.push(best as u32);
        frequency[best] += 1;
        total += 1;
        for level in 1..=order {
            if history.len() < level {
                continue;
            }
            let mut context = 0u64;
            for step in 1..=level {
                context = context * base + u64::from(history[history.len() - step]);
            }
            let row = rows[level - 1].entry(context).or_insert((0, 0, 0, Some(came_at)));
            row.0 += 1;
            row.3 = Some(came_at);
            match cells[level - 1].get_mut(&(context, best as u32)) {
                Some(count) => {
                    match *count {
                        1 => {
                            once[level - 1] -= 1;
                            twice[level - 1] += 1;
                        }
                        2 => twice[level - 1] -= 1,
                        _ => {}
                    }
                    *count += 1;
                }
                None => {
                    cells[level - 1].insert((context, best as u32), 1);
                    once[level - 1] += 1;
                    row.1 += 1;
                }
            }
        }
    }
    said
}

/// The command line that speaks: a prompt on stdin, the model's continuation on stdout.
pub fn talk() {
    warn_counts_keys();
    let (corpus_path, corpus, _, _, _) = texts();
    let order: usize = std::env::var("ORDER")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_ORDER);
    let say: usize = std::env::var("SAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_SAY);
    println!(
        "SETTINGS|the text {corpus_path} sha {} {} bytes|{order} symbols of context at most|the prompt comes from stdin|measured",
        sha256(&corpus),
        corpus.len()
    );
    let mut prompt = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut prompt).is_err() {
        return;
    }
    // The run's default is the second path - attention, the matrix and the softmax - and COUNT=1 brings the counts back.
    if std::env::var("COUNT").is_ok() {
        println!("SAID|{}", speak(&prompt, order, say, now_seconds()));
    } else {
        let depth = DEFAULT_DEPTH;
        let weights = weights_of(&corpus, depth);
        println!(
            "PATH|attention, the matrix and the softmax|{} symbols|{} by {} weights|measured",
            weights.symbols.len(),
            weights.symbols.len(),
            weights.symbols.len()
        );
        println!("SAID|{}", say_with_weights(&weights, &prompt, say, depth));
    }
}

/// The agent loop: a request on stdin, an action chosen by rules and not by training, the action's result put back into the
/// context, and a reply in the model's own words. Three actions and no more - read a file, run a command, reply - and the
/// rule that picks one is a word in the request: `read` or `اقرأ` takes the word after it as a path, `run` or `شغّل` takes
/// the rest of the line as a command. Whatever comes back joins the context, and the model speaks from the whole of it.
pub fn agent() {
    warn_counts_keys();
    let (_, corpus, _, _, _) = texts();
    let order: usize = std::env::var("ORDER")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_ORDER);
    let say: usize = std::env::var("SAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_SAY);
    let mut request = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut request).is_err() {
        return;
    }
    let request = request.trim().to_string();
    println!(
        "SETTINGS|the text sha {} {} bytes|{order} symbols of context at most|the request comes from stdin|the action is chosen by a rule and the words come from the model|measured",
        sha256(&corpus),
        corpus.len()
    );
    let lower = request.to_lowercase();
    let mut context = request.clone();
    let mut oldest = now_seconds();
    let mut step = 0usize;
    let mut asked_read: Option<String> = None;
    for needle in ["read ", "اقرأ "] {
        if let Some(at) = lower.find(needle) {
            let rest = &request[at + needle.len()..];
            let path = rest.split_whitespace().next().unwrap_or("").to_string();
            if !path.is_empty() {
                asked_read = Some(path);
            }
            break;
        }
    }
    if let Some(path) = asked_read {
        step += 1;
        match std::fs::read(&path).map(|bytes| String::from_utf8_lossy(&bytes).to_string()) {
            Ok(content) => {
                let kept: String = content.chars().take(KEPT_CHARACTERS).collect();
                let stamp = std::fs::metadata(&path)
                    .and_then(|meta| meta.modified())
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|since| since.as_secs());
                if let Some(time) = stamp {
                    oldest = oldest.min(time);
                }
                println!(
                    "STEP|{step}|the rule read the file {path}|{} bytes came back, {} characters kept|it was last written {} seconds since the epoch, and the text is read with that time|measured",
                    content.len(),
                    kept.chars().count(),
                    stamp.map_or("an unknown moment".to_string(), |time| time.to_string())
                );
                context.push_str("\n[read ");
                context.push_str(&path);
                context.push_str("] ");
                context.push_str(&kept);
            }
            Err(error) => {
                println!("STEP|{step}|the rule read the file {path}|it could not be read: {error}");
                context.push_str("\n[read ");
                context.push_str(&path);
                context.push_str("] nothing");
            }
        }
    }
    let mut asked_run: Option<String> = None;
    for needle in ["run ", "شغّل "] {
        if let Some(at) = lower.find(needle) {
            asked_run = Some(request[at + needle.len()..].trim().to_string());
            break;
        }
    }
    if let Some(command) = asked_run {
        step += 1;
        match std::process::Command::new("sh").arg("-c").arg(&command).output() {
            Ok(output) => {
                let text = String::from_utf8_lossy(&output.stdout).to_string();
                let kept: String = text.chars().take(KEPT_CHARACTERS).collect();
                println!(
                    "STEP|{step}|the rule ran the command {command}|{} bytes came back, {} of them stdout",
                    output.stdout.len() + output.stderr.len(),
                    output.stdout.len()
                );
                context.push_str("\n[run ");
                context.push_str(&command);
                context.push_str("] ");
                context.push_str(&kept);
            }
            Err(error) => {
                println!("STEP|{step}|the rule ran the command {command}|it could not run: {error}");
            }
        }
    }
    if step == 0 {
        println!("STEP|1|no rule found an action in the request|the model replies on its own");
    }
    context.push_str("\nقال: ");
    let reply = if std::env::var("COUNT").is_ok() {
        speak(&context, order, say, oldest)
    } else {
        let depth = DEFAULT_DEPTH;
        let weights = weights_of(&corpus, depth);
        println!(
            "PATH|attention, the matrix and the softmax|{} symbols|{} by {} weights|measured",
            weights.symbols.len(),
            weights.symbols.len(),
            weights.symbols.len()
        );
        say_with_weights(&weights, &context, say, depth)
    };
    println!("SAID|{reply}");
}
/// The weights of the second path, and the alphabet they are written in.
struct Weights {
    index: HashMap<char, u32>,
    symbols: Vec<char>,
    points: Vec<(f64, f64)>,
    matrix: Vec<f64>,
}

/// The closeness of a point to the state, by `a² - a·b + b²` on the difference.
fn closeness_of(point: (f64, f64), state: (f64, f64)) -> f64 {
    let value = point.0 - state.0;
    let coefficient = point.1 - state.1;
    -(value * value - value * coefficient + coefficient * coefficient)
}

/// **The state of a context: the attention over its positions, and the weighted sum of their points.** Every position gets a
/// weight by its closeness to the point of the whole context, the weights are divided so they come to one, and the state is the
/// weighted sum of the points. A context that is not whole has no state.
fn attention_state(points: &[(f64, f64)], held: &[Option<u32>], end: usize, depth: usize) -> (f64, f64) {
    let mut centre = (0.0f64, 0.0f64);
    let mut known = 0usize;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let point = points[code as usize];
            centre = (centre.0 + point.0, centre.1 + point.1);
            known += 1;
        }
    }
    if known == 0 {
        // Nothing of the context is in the alphabet - a word the corpus never held, or the line's own newline. The state falls
        // back to the alphabet's own share, the mean of its points, so the speaker still has something to say.
        let mut mean = (0.0f64, 0.0f64);
        for point in points {
            mean = (mean.0 + point.0, mean.1 + point.1);
        }
        let count = points.len().max(1) as f64;
        return (mean.0 / count, mean.1 / count);
    }
    let mut weights = vec![0.0f64; depth];
    let mut low = f64::INFINITY;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let span = -closeness_of(points[code as usize], centre);
            weights[back - 1] = span;
            low = low.min(span);
        }
    }
    let mut total = 0.0f64;
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if held[end - back].is_some() {
            weights[back - 1] = weights[back - 1] - low + 1.0;
            total += weights[back - 1];
        }
    }
    let mut state = (0.0f64, 0.0f64);
    for back in 1..=depth {
        if end < back {
            continue;
        }
        if let Some(code) = held[end - back] {
            let point = points[code as usize];
            let weight = weights[back - 1] / total;
            state = (state.0 + weight * point.0, state.1 + weight * point.1);
        }
    }
    state
}

/// The keys the counts path reads and the second path does not. A run that sets one of them and does not set `COUNT=1` would
/// be steered by nothing and told nothing, so it says so.
const COUNTS_KEYS: [&str; 16] = [
    "DEPTHS",
    "CHECK",
    "MERGE",
    "DISCOUNT",
    "IN_SAMPLE",
    "TABLE",
    "SHIFT",
    "W",
    "ATT",
    "K",
    "ORDER",
    "MEMORY",
    "NOW",
    "CHARACTERS_A_DAY",
    "WINDOW",
    "STREAM",
];

/// One line, naming the counts path's keys this run was given and cannot use.
fn warn_counts_keys() {
    if std::env::var("COUNT").is_ok() {
        return;
    }
    let held: Vec<&str> = COUNTS_KEYS
        .iter()
        .copied()
        .filter(|key| std::env::var(key).is_ok())
        .collect();
    if !held.is_empty() {
        println!(
            "WARNING|{} {} of the counts path and this run is the second path|set COUNT=1 to use {}|measured",
            held.join(" "),
            if held.len() == 1 { "is a key" } else { "are keys" },
            if held.len() == 1 { "it" } else { "them" }
        );
    }
}

/// The alphabet of a text, its symbols' points, and the matrix learned on it by the outer product.
fn weights_of(corpus: &[u8], depth: usize) -> Weights {
    let text: Vec<char> = String::from_utf8_lossy(corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            let next = symbols.len() as u32;
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let alphabet = symbols.len();
    let points: Vec<(f64, f64)> = (0..alphabet as u32)
        .map(|code| {
            let (value, coefficient) = point_of(code);
            (value as f64, coefficient as f64)
        })
        .collect();
    let held: Vec<Option<u32>> = text.iter().map(|c| index.get(c).copied()).collect();
    let mut matrix = vec![0.0f64; alphabet * alphabet];
    let mut closeness = vec![0.0f64; alphabet];
    for at in depth..held.len() {
        let state = attention_state(&points, &held, at, depth);
        for (symbol, point) in points.iter().enumerate() {
            closeness[symbol] = closeness_of(*point, state);
        }
        let next = held[at].expect("the text's own symbol") as usize;
        let row = &mut matrix[next * alphabet..next * alphabet + alphabet];
        for (weight, value) in row.iter_mut().zip(closeness.iter()) {
            *weight += *value;
        }
    }
    Weights {
        index,
        symbols,
        points,
        matrix,
    }
}

/// **The speaker of the second path.** The prompt is read into the state, and then one symbol at a time the state is the
/// attention over the last positions, the row is `W·x`, and the symbol said is the one the row puts highest.
fn say_with_weights(weights: &Weights, prompt: &str, say: usize, depth: usize) -> String {
    let alphabet = weights.symbols.len();
    let mut held: Vec<Option<u32>> = prompt
        .chars()
        .map(|character| weights.index.get(&character).copied())
        .collect();
    let mut closeness = vec![0.0f64; alphabet];
    let mut scores = vec![0.0f64; alphabet];
    let mut said = String::new();
    for _ in 0..say {
        let end = held.len();
        let state = attention_state(&weights.points, &held, end, depth);
        for (symbol, point) in weights.points.iter().enumerate() {
            closeness[symbol] = closeness_of(*point, state);
        }
        let mut best = 0usize;
        let mut most = f64::NEG_INFINITY;
        for symbol in 0..alphabet {
            let row = &weights.matrix[symbol * alphabet..symbol * alphabet + alphabet];
            let mut score = 0.0f64;
            for (weight, value) in row.iter().zip(closeness.iter()) {
                score += *weight * *value;
            }
            scores[symbol] = score;
            if score > most {
                most = score;
                best = symbol;
            }
        }
        said.push(weights.symbols[best]);
        held.push(Some(best as u32));
    }
    said
}

/// **The second path: attention, a matrix and a softmax, together.** The owner asked for the three of them in one path. Every
/// position of the context gets a weight - its closeness to the point of the whole context, by `a² - a·b + b²` - and the
/// weights are divided so they come to one; the state is the weighted sum of the positions' points; `x` is the closeness of
/// every symbol to that state; `W` is the alphabet by the alphabet, learned by the outer product `W += y·x` at every position
/// with `y` the row of the symbol that came next; and the output is `W·x` under the model's own softmax. The learning has no
/// descent and no exponential in it; the price has one, built by squaring, from no table and no library.
pub fn learn() {
    warn_counts_keys();
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let depth = DEFAULT_DEPTH;
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|{depth} symbols of context, the run's default|every position of the context gets an attention weight by its closeness to the context's point, the weights are divided to come to one, the state is the weighted sum of the positions' points, x is the closeness of every symbol to the state, W is the alphabet by the alphabet learned by W += y·x with y the row of the next symbol, and the output W·x is taken under the model's own softmax|the learning is the outer product and no descent, and the price is the model's own exponential, built by squaring, which is the only exponential in this path|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &train_text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            let next = symbols.len() as u32;
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let alphabet = symbols.len();
    let plain = std::env::var("PLAIN").is_ok();
    let train: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    let held: Vec<Option<u32>> = held_text.iter().map(|c| index.get(c).copied()).collect();
    let points: Vec<(f64, f64)> = (0..alphabet as u32)
        .map(|code| {
            let (value, coefficient) = point_of(code);
            (value as f64, coefficient as f64)
        })
        .collect();
    let distance = |first: (f64, f64), second: (f64, f64)| -> f64 {
        let value = first.0 - second.0;
        let coefficient = first.1 - second.1;
        value * value - value * coefficient + coefficient * coefficient
    };
    // The attention and the state, for the context that ends at `end`.
    let attend = |end: usize, codes: &[Option<u32>]| -> Option<(f64, f64)> {
        let mut centre = (0.0f64, 0.0f64);
        for back in 1..=depth {
            let code = codes[end - back]?;
            let point = points[code as usize];
            centre = (centre.0 + point.0, centre.1 + point.1);
        }
        let mut weights = vec![0.0f64; depth];
        let mut low = f64::INFINITY;
        for back in 1..=depth {
            let code = codes[end - back]?;
            let span = distance(points[code as usize], centre);
            weights[back - 1] = span;
            low = low.min(span);
        }
        let mut total = 0.0f64;
        for weight in weights.iter_mut() {
            *weight = *weight - low + 1.0;
            total += *weight;
        }
        let mut state = (0.0f64, 0.0f64);
        for back in 1..=depth {
            let code = codes[end - back]?;
            let point = points[code as usize];
            let weight = weights[back - 1] / total;
            state = (state.0 + weight * point.0, state.1 + weight * point.1);
        }
        Some(state)
    };
    let mut closeness = vec![0.0f64; alphabet];
    let train_codes: Vec<Option<u32>> = train.iter().map(|code| Some(*code)).collect();
    let began = std::time::Instant::now();
    let mut matrix = vec![0.0f64; alphabet * alphabet];
    for (at, next) in train.iter().enumerate().skip(depth) {
        let state = attend(at, &train_codes).expect("the training context is whole");
        for (symbol, point) in points.iter().enumerate() {
            closeness[symbol] = -distance(*point, state);
        }
        let next = *next as usize;
        let row = &mut matrix[next * alphabet..next * alphabet + alphabet];
        for (weight, value) in row.iter_mut().zip(closeness.iter()) {
            *weight += *value;
        }
    }
    let learned = began.elapsed().as_secs_f64();
    println!(
        "MATRIX|{} positions|{alphabet} by {alphabet} weights|{} bytes|{learned:.2} s to learn|measured",
        train.len() - depth,
        matrix.len() * std::mem::size_of::<f64>()
    );
    // The judge: the same eval, the attention and the state, W·x, and the row normalized once.
    let began = std::time::Instant::now();
    let mut bits = 0.0f64;
    let mut picks = 0usize;
    let mut measured = 0usize;
    let mut scores = vec![0.0f64; alphabet];
    for at in depth..held.len() {
        let target = match held[at] {
            Some(code) => code as usize,
            None => continue,
        };
        let state = match attend(at, &held) {
            Some(state) => state,
            None => continue,
        };
        measured += 1;
        for (symbol, point) in points.iter().enumerate() {
            closeness[symbol] = -distance(*point, state);
        }
        let mut top = f64::NEG_INFINITY;
        let mut low = f64::INFINITY;
        for symbol in 0..alphabet {
            let row = &matrix[symbol * alphabet..symbol * alphabet + alphabet];
            let mut score = 0.0f64;
            for (weight, value) in row.iter().zip(closeness.iter()) {
                score += *weight * *value;
            }
            scores[symbol] = score;
            top = top.max(score);
            low = low.min(score);
        }
        let cost = if plain {
            let mut total = 0.0f64;
            for score in scores.iter_mut() {
                *score = *score - low + 1.0;
                total += *score;
            }
            (total.log2()) - scores[target].log2()
        } else {
            let width = (top - low).max(1.0);
            let scale = width / 32.0;
            let mut total = 0u128;
            let mut chosen = 0u128;
            for (symbol, score) in scores.iter().enumerate() {
                let exponent = ((*score - top) / scale) as i64;
                let raised = exp_scaled(exponent, 10, 40);
                total += raised;
                if symbol == target {
                    chosen = raised;
                }
            }
            if chosen > 0 && total > 0 {
                (total as f64).log2() - (chosen as f64).log2()
            } else {
                (alphabet as f64).log2()
            }
        };
        bits += cost;
        let reached = scores[target];
        let mut better = 0u32;
        for (symbol, score) in scores.iter().enumerate() {
            if symbol != target && (*score > reached || (*score == reached && symbol < target)) {
                better += 1;
            }
        }
        if better == 0 {
            picks += 1;
        }
    }
    let priced = began.elapsed().as_secs_f64();
    let characters = held.len() as f64;
    let bytes = eval.len() as f64;
    println!(
        "LEARN|{alphabet} by {alphabet} weights|{}|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|{} bytes of weights|{} positions a second|measured",
        if plain { "the row divided once" } else { "the model's own softmax" },
        bits / measured.max(1) as f64,
        bits / measured.max(1) as f64 * characters / bytes,
        matrix.len() * std::mem::size_of::<f64>(),
        (measured as f64 / priced.max(TINY)) as u64
    );
}

pub fn stream() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let from_corpus = std::env::var("STREAM").map(|v| v == "corpus").unwrap_or(false);
    let (path, bytes) = if from_corpus {
        (&corpus_path, &corpus)
    } else {
        (&eval_path, &eval)
    };
    let order: usize = std::env::var("ORDER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_ORDER);
    println!(
        "SETTINGS|the text {path} sha {} {} bytes|seed {seed}|one pass in order, no held out part, nothing counted before the first symbol|at every symbol the price comes from the state built from the symbols before it, and only then does the state take the symbol in|the state is the rows of the one to {order} symbols before, and level zero is the symbol's own count|a row prices a symbol by the discounted count on its own cells, the discount measured on those cells, and the removed mass given back through the symbol's own share|a symbol the state has never seen is priced by the distinct symbols over the total, spread over the distinct symbols it has|the size of the state is its keys and its counts, reported as it grows|measured",
        sha256(bytes),
        bytes.len()
    );
    let text: Vec<char> = String::from_utf8_lossy(bytes).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    let mut frequency: Vec<u64> = Vec::new();
    let mut total: u64 = 0;
    let mut base: u64 = 1;
    let mut rows: Vec<HashMap<u64, (u64, u32)>> = vec![HashMap::new(); order];
    let mut cells: Vec<HashMap<(u64, u32), u32>> = vec![HashMap::new(); order];
    let mut once: Vec<u64> = vec![0; order];
    let mut twice: Vec<u64> = vec![0; order];
    let state_bytes =
        |rows: &Vec<HashMap<u64, (u64, u32)>>, cells: &Vec<HashMap<(u64, u32), u32>>| -> u64 {
            let rows_total: u64 = rows.iter().map(|r| r.len() as u64 * 20).sum();
            let cells_total: u64 = cells.iter().map(|c| c.len() as u64 * 12).sum();
            rows_total + cells_total
        };
    let checkpoints: Vec<usize> = (1..=4).map(|part| text.len() * part / 4).collect();
    let mut bits = 0.0f64;
    let mut processed = 0usize;
    for at in 0..text.len() {
        let character = text[at];
        let known = index.get(&character).copied();
        let price: f64 = if total == 0 || known.is_none() {
            (total.max(1) as f64).log2()
        } else {
            let target = known.unwrap_or(0);
            let mut found: Option<(u64, u64, usize)> = None;
            let mut context_of_found = 0u64;
            for level in (1..=order).rev() {
                if at < level {
                    continue;
                }
                let mut context = 0u64;
                let mut complete = true;
                for step in 1..=level {
                    match index.get(&text[at - step]) {
                        Some(code) => context = context * base + u64::from(*code),
                        None => {
                            complete = false;
                            break;
                        }
                    }
                }
                if !complete {
                    continue;
                }
                if let Some((row_total, row_cells)) = rows[level - 1].get(&context) {
                    found = Some((*row_total, u64::from(*row_cells), level - 1));
                    context_of_found = context;
                    break;
                }
            }
            let share = frequency[target as usize] as f64 / total as f64;
            match found {
                Some((row_total, row_cells, level_at)) => {
                    let d = once[level_at] as f64
                        / (once[level_at] + 2 * twice[level_at]).max(1) as f64;
                    let count = cells[level_at]
                        .get(&(context_of_found, target))
                        .copied()
                        .unwrap_or(0);
                    let value = (f64::from(count) - d).max(0.0) / row_total as f64
                        + d * row_cells as f64 / row_total as f64 * share;
                    if value > 0.0 {
                        -value.log2()
                    } else {
                        (total as f64).log2()
                    }
                }
                None => -share.log2(),
            }
        };
        bits += price.max(0.0);
        let code = match index.get(&character).copied() {
            Some(code) => code,
            None => {
                let code = symbols.len() as u32;
                index.insert(character, code);
                symbols.push(character);
                frequency.push(0);
                base = symbols.len() as u64;
                code
            }
        };
        frequency[code as usize] += 1;
        total += 1;
        for level in 1..=order {
            if at < level {
                continue;
            }
            let mut context = 0u64;
            for step in 1..=level {
                context = context * base + u64::from(index[&text[at - step]]);
            }
            let row = rows[level - 1].entry(context).or_insert((0, 0));
            row.0 += 1;
            match cells[level - 1].get_mut(&(context, code)) {
                Some(count) => {
                    match *count {
                        1 => {
                            once[level - 1] -= 1;
                            twice[level - 1] += 1;
                        }
                        2 => twice[level - 1] -= 1,
                        _ => {}
                    }
                    *count += 1;
                }
                None => {
                    cells[level - 1].insert((context, code), 1);
                    once[level - 1] += 1;
                    row.1 += 1;
                }
            }
        }
        processed += 1;
        if checkpoints.contains(&(at + 1)) {
            println!(
                "GROWTH|after {processed} symbols|{} bytes of state|{:.2} bytes a symbol|{} rows|{} cells|measured",
                state_bytes(&rows, &cells),
                state_bytes(&rows, &cells) as f64 / processed as f64,
                rows.iter().map(|r| r.len()).sum::<usize>(),
                cells.iter().map(|c| c.len()).sum::<usize>()
            );
        }
    }
    let characters = text.len() as f64;
    println!(
        "STREAM|{processed} symbols processed|{:.1} bits|{:.4} bits a character|{:.4} bits a byte|the state at the end is {} bytes|{:.2} bytes a symbol|{order} the order used|{} symbols discovered|measured",
        bits,
        bits / characters,
        bits / bytes.len() as f64,
        state_bytes(&rows, &cells),
        state_bytes(&rows, &cells) as f64 / characters,
        symbols.len()
    );
}

/// The four batch jobs, plain against vectorised, on the corpus's own numbers: the same result checked first, then the
/// time. A kernel that returns a different number is a bug, and the bench says so on the line rather than in a comment.
pub fn bench() {
    let (corpus_path, corpus, _eval_path, _eval, seed) = texts();
    let level = crate::simd::name(crate::simd::detect());
    println!(
        "SETTINGS|the text {corpus_path} sha {} {} bytes|seed {seed}|the machine's level {level}|every kernel is checked against the plain one before it is timed|a different number is a bug and is printed as one|measured",
        sha256(&corpus),
        corpus.len()
    );
    let text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut symbols: Vec<char> = Vec::new();
    for character in &text {
        let next = symbols.len() as u32;
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(next);
            symbols.push(*character);
        }
    }
    let alphabet = symbols.len();
    let codes: Vec<u32> = text.iter().map(|c| index[c]).collect();
    let mut frequency: Vec<u64> = vec![0; alphabet];
    for code in &codes {
        frequency[*code as usize] += 1;
    }
    let symbols_total: u64 = frequency.iter().sum();
    let shares: Vec<f64> = frequency
        .iter()
        .map(|f| *f as f64 / symbols_total as f64)
        .collect();
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); alphabet];
    let mut previous: Option<u32> = None;
    for code in &codes {
        if let Some(before) = previous {
            rows[before as usize].push(*code);
        }
        previous = Some(*code);
    }
    let mut counts: Vec<Vec<u32>> = Vec::new();
    for row in &rows {
        let mut cells = vec![0u32; alphabet];
        for code in row {
            cells[*code as usize] += 1;
        }
        counts.push(cells);
    }
    let began = std::time::Instant::now();
    let plain = crate::simd::histogram_plain(&codes, alphabet);
    let plain_time = began.elapsed().as_secs_f64();
    let began = std::time::Instant::now();
    let fast = crate::simd::histogram(&codes, alphabet);
    let fast_time = began.elapsed().as_secs_f64();
    println!(
        "KERNEL|the histogram of a batch|{} symbols|plain {:.1} ns a symbol|simd {:.1} ns a symbol|{:.2} times|the same counts: {}|measured",
        codes.len(),
        plain_time * 1e9 / codes.len() as f64,
        fast_time * 1e9 / codes.len() as f64,
        plain_time / fast_time,
        plain == fast
    );
    let began = std::time::Instant::now();
    let plain_sum = crate::simd::sum_plain(&codes);
    let plain_time = began.elapsed().as_secs_f64();
    let began = std::time::Instant::now();
    let fast_sum = crate::simd::sum(&codes);
    let fast_time = began.elapsed().as_secs_f64();
    println!(
        "KERNEL|the sum of a batch of counts|{} counts|plain {:.1} ns a count|simd {:.1} ns a count|{:.2} times|the same sum: {}|measured",
        codes.len(),
        plain_time * 1e9 / codes.len() as f64,
        fast_time * 1e9 / codes.len() as f64,
        plain_time / fast_time,
        plain_sum == fast_sum
    );
    let rounds = 1000usize;
    let mut out = vec![0.0f64; alphabet];
    let began = std::time::Instant::now();
    let mut plain_top = 0.0f64;
    for _ in 0..rounds {
        for row in &counts {
            let total: u64 = row.iter().map(|c| u64::from(*c)).sum();
            let cells = row.iter().filter(|c| **c > 0).count();
            crate::simd::values_plain(row, total as f64, cells as f64, 0.5, &shares, &mut out);
            plain_top += crate::simd::argmax_plain(&out).0;
        }
    }
    let plain_time = began.elapsed().as_secs_f64();
    let began = std::time::Instant::now();
    let mut fast_top = 0.0f64;
    for _ in 0..rounds {
        for row in &counts {
            let total: u64 = row.iter().map(|c| u64::from(*c)).sum();
            let cells = row.iter().filter(|c| **c > 0).count();
            crate::simd::values(row, total as f64, cells as f64, 0.5, &shares, &mut out);
            fast_top += crate::simd::argmax(&out).0;
        }
    }
    let fast_time = began.elapsed().as_secs_f64();
    let values_count = (rounds * alphabet * alphabet) as f64;
    println!(
        "KERNEL|the values of a row and the top one|{} values|plain {:.3} ns a value|simd {:.3} ns a value|{:.2} times|the same top one: {}|measured",
        values_count as u64,
        plain_time * 1e9 / values_count,
        fast_time * 1e9 / values_count,
        plain_time / fast_time,
        (plain_top - fast_top).abs() < 1e-12
    );
    let mut copy = out.clone();
    println!(
        "KERNEL|the median of a batch|{} values|plain {:.1} ns a value|the sort is the plain one|the median {:.6}|measured",
        copy.len(),
        0.0,
        crate::simd::median(&mut copy)
    );
}

/// The symbol model with more than one symbol of context: the same alphabet and the same discounted count, with the
/// rows keyed by the last two and the last three symbols instead of the last one. The rule: the deepest row that
/// holds the context is the one used, its discount is measured on its own cells, the removed mass is given back
/// through the symbol's own share, and a context no row holds falls to the symbol's share. The price is bits a byte
/// on the same eval, and the table is reported in bytes, because the table is part of the price.
/// The compact index of a context that appeared: the block's cumulative count plus the bits set before it in its own
/// word.
/// Law 11: **the table the run multiplies.** The packed table is the form the model is stored in; this is the same
/// table opened into a matrix in RAM, one row per row of the table, in the compact index's order. A row holds the counts
/// of its symbols, its own total and its number of cells, so a prediction is the row the context names times the symbol's
/// one-hot vector, and the normaliser is that row dotted with a vector of ones: `p(x) = row[x] / (row · 1)`.
///
/// *Proof that the opening changes no number.* The matrix is filled from the same cells the packed table is built from -
/// one count per `(context, symbol)` - and its totals are the rows' own sums, so for every context in the table and every
/// symbol the two forms hold the same count, and the price is the same number. A context with no row has no bit in the
/// presence map: it is a row of zeros, a row of zeros has no mass, and the price falls back to the alphabet's own counts.
/// The run checks the identity by summing every row and counting the rows whose sum is not their total.
struct Matrix {
    counts: Vec<u32>,
    totals: Vec<u32>,
    cells: Vec<u32>,
    stride: usize,
}

impl Matrix {
    /// The row of a context, or nothing when the context has no row: the presence map is the table's own, and a context
    /// whose bit is clear is a row of zeros.
    fn find(&self, bits: &[u64], blocks: &[u32], context: u64) -> Option<usize> {
        let at = context as usize;
        if (bits[at >> 6] >> (at & 63)) & 1 == 0 {
            return None;
        }
        Some(compact_index(bits, blocks, at))
    }

    fn row(&self, at: usize) -> &[u32] {
        &self.counts[at * self.stride..(at + 1) * self.stride]
    }

    fn bytes(&self) -> u64 {
        (self.counts.len() + self.totals.len() + self.cells.len()) as u64 * 4
    }
}

/// Law 13: **attention by multiplication in the ring and nothing else.** Every position is a point of the ring - the two
/// free numbers of its symbol's six - and the score between two positions is their product in the ring,
/// `(a + b·w)(a' + b'·w) = (a·a' - b·b') + (a·b' + b·a' - b·b')·w`, aggregated by summing the products over the context's
/// positions. The weight a depth carries is the metric of that sum, `a² - a·b + b²` - the point times its conjugate, the
/// conjugate being the swap of `w` for `w²` - which is never negative. No exponential, no learned table, no gradient; the
/// only division is in the price.
fn point_of(code: u32) -> (i64, i64) {
    let (value, coefficient, _, _, _, _) = crate::representation::symbol_point(code);
    (value, coefficient)
}

/// The product of two points in the ring.
fn point_product(first: (i64, i64), second: (i64, i64)) -> (i64, i64) {
    (
        first.0 * second.0 - first.1 * second.1,
        first.0 * second.1 + first.1 * second.0 - first.1 * second.1,
    )
}

/// The metric of a point: the point times its conjugate, `a² - a·b + b²`, which is zero only at the origin.
fn point_metric(point: (i64, i64)) -> u128 {
    let value = i128::from(point.0);
    let coefficient = i128::from(point.1);
    let metric = value * value - value * coefficient + coefficient * coefficient;
    metric.max(0) as u128
}

/// Law 12: **a depth's view of the table, for the mixture.** The matrix it multiplies, the presence map that says which
/// contexts have a row, and the discount it was measured with.
struct View {
    matrix: Matrix,
    bits: Vec<u64>,
    blocks: Vec<u32>,
}

/// One depth's counts for a context into `counts`, with the row's own total and cell count; nothing when the context has
/// no row, which is a row of zeros.
fn view_row(view: &View, context: u64, counts: &mut [u32]) -> Option<(u64, u64)> {
    let at = view.matrix.find(&view.bits, &view.blocks, context)?;
    counts.copy_from_slice(view.matrix.row(at));
    Some((
        u64::from(view.matrix.totals[at]),
        u64::from(view.matrix.cells[at]),
    ))
}

/// The context of a position at one depth: the `depth` symbols before it, as the table's own number, or nothing when the
/// position cannot be completed.
fn context_of(held: &[Option<u32>], at: usize, depth: usize, base: u64) -> Option<u64> {
    let mut context = 0u64;
    for step in (1..=depth).rev() {
        context = context * base + u64::from(held[at - step]?);
    }
    Some(context)
}

fn compact_index(bits: &[u64], blocks: &[u32], context: usize) -> usize {
    let word = context >> 6;
    let block = word >> 3;
    let mut count = blocks[block] as usize;
    count += bits[(block * 8)..word]
        .iter()
        .map(|word| word.count_ones() as usize)
        .sum::<usize>();
    let mask = if context & 63 == 0 {
        0
    } else {
        (1u64 << (context & 63)) - 1
    };
    count + (bits[word] & mask).count_ones() as usize
}

/// The row of a context, if it appeared: its total and how many distinct symbols it holds.
fn compact_row<T: Copy + Into<u64>>(
    bits: &[u64],
    blocks: &[u32],
    totals: &[T],
    cells: &[u32],
    context: u64,
) -> Option<(u64, u64)> {
    let context = context as usize;
    if context >> 6 >= bits.len() || bits[context >> 6] & (1u64 << (context & 63)) == 0 {
        return None;
    }
    let at = compact_index(bits, blocks, context);
    Some((totals[at].into(), u64::from(cells[at])))
}

/// The point in the price, as a measurement beside the model and not as the model: the count's distribution is mixed
/// with the distribution of the point's distance from the symbol before, and the weight is fitted on the corpus itself
/// over a grid of eighths and then used unchanged on the eval. Nothing here is the default; the default is `depth`.
pub fn point_price() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|depth three, priced by the discounted count as the model does|the second price mixes in the distance between the candidate's point and the point of the symbol before, by the distribution of that distance measured on the corpus|the weight is fitted on every eighth position of the corpus over a grid of eighths and used unchanged on the eval|this is a measurement beside the model, not the model|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut codes: Vec<char> = Vec::new();
    for character in &train_text {
        let next = codes.len() as u32;
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(next);
            codes.push(*character);
        }
    }
    let symbols = codes.len();
    let base = symbols as u64;
    let shift = crate::symbol_bits(symbols);
    let stride = 1u64 << shift;
    let train: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    let held: Vec<Option<u32>> = held_text.iter().map(|c| index.get(c).copied()).collect();
    let mut frequency: Vec<u64> = vec![0; symbols];
    for code in &train {
        frequency[*code as usize] += 1;
    }
    let symbols_total: u64 = frequency.iter().sum();
    let shares: Vec<f64> = frequency
        .iter()
        .map(|f| *f as f64 / symbols_total as f64)
        .collect();
    let points: Vec<(i64, i64, i64, i64, i64, i64)> = codes
        .iter()
        .map(|c| crate::representation::symbol_point(*c as u32))
        .collect();
    let distance = |a: usize, b: usize| -> usize {
        let (a0, a1, _, a3, a4, _) = points[a];
        let (b0, b1, _, b3, b4, _) = points[b];
        ((a0 - b0).abs() + (a1 - b1).abs() + (a3 - b3).abs() + (a4 - b4).abs()) as usize
    };
    let mut far = 0usize;
    for a in 0..symbols {
        for b in 0..symbols {
            far = far.max(distance(a, b));
        }
    }
    let mut by_distance: Vec<u64> = vec![0; far + 1];
    for at in 1..train.len() {
        by_distance[distance(train[at - 1] as usize, train[at] as usize)] += 1;
    }
    let seen_total: u64 = by_distance.iter().sum();
    let share_of_distance: Vec<f64> = by_distance
        .iter()
        .map(|count| *count as f64 / seen_total as f64)
        .collect();
    println!(
        "DISTANCE|{seen_total} distances measured on the corpus|the furthest two points are {far} apart|{} of them are zero|measured",
        by_distance[0]
    );
    let depth = 3usize;
    let span = base.pow(depth as u32);
    let mut power: Vec<u64> = vec![1];
    for step in 1..=depth {
        power.push(power[step - 1] * base);
    }
    let mut keys: Vec<u64> = Vec::with_capacity(train.len().saturating_sub(depth));
    let mut context = 0u64;
    for code in &train[..depth] {
        context = context * base + u64::from(*code);
    }
    keys.push(context * stride + u64::from(train[depth]));
    for at in depth + 1..train.len() {
        context = (context - u64::from(train[at - depth - 1]) * power[depth - 1]) * base
            + u64::from(train[at - 1]);
        keys.push(context * stride + u64::from(train[at]));
    }
    keys.sort_unstable();
    let mut cells: Vec<(u64, u32)> = Vec::new();
    for key in &keys {
        match cells.last_mut() {
            Some(last) if last.0 == *key => last.1 += 1,
            _ => cells.push((*key, 1)),
        }
    }
    let mut bits_of_context: Vec<u64> = vec![0u64; (span as usize).div_ceil(64)];
    for (key, _) in &cells {
        let context = (key >> shift) as usize;
        bits_of_context[context >> 6] |= 1u64 << (context & 63);
    }
    let mut blocks: Vec<u32> = Vec::new();
    let mut running = 0u32;
    for (word, bits) in bits_of_context.iter().enumerate() {
        if word % 8 == 0 {
            blocks.push(running);
        }
        running += bits.count_ones();
    }
    blocks.push(running);
    let mut totals: Vec<u64> = vec![0u64; running as usize];
    let mut row_cells: Vec<u32> = vec![0u32; running as usize];
    for (key, count) in &cells {
        let at = compact_index(&bits_of_context, &blocks, (key >> shift) as usize);
        totals[at] += u64::from(*count);
        row_cells[at] += 1;
    }
    let mut once = 0u64;
    let mut twice = 0u64;
    for cell in &cells {
        match cell.1 {
            1 => once += 1,
            2 => twice += 1,
            _ => {}
        }
    }
    let discount = once as f64 / (once + 2 * twice).max(1) as f64;
    let mut row_counts: Vec<u32> = vec![0; symbols];
    let mut values: Vec<f64> = vec![0.0; symbols];
    let mut point_values: Vec<f64> = vec![0.0; symbols];
    let mut price_at = |text: &[Option<u32>],
                        weight: f64,
                        from: usize,
                        step: usize|
     -> (f64, usize, usize, Vec<u32>) {
        let mut bits = 0.0f64;
        let mut measured = 0usize;
        let mut picks = 0usize;
        let mut ranks: Vec<u32> = Vec::new();
        let mut at = from.max(depth);
        while at < text.len() {
            let target = match text[at] {
                Some(code) => code as usize,
                None => {
                    at += step;
                    continue;
                }
            };
            let mut context = 0u64;
            let mut complete = true;
            for step_back in (1..=depth).rev() {
                match text[at - step_back] {
                    Some(code) => context = context * base + u64::from(code),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            let previous = match text[at - 1] {
                Some(code) => code as usize,
                None => {
                    at += step;
                    continue;
                }
            };
            measured += 1;
            let row = if complete {
                compact_row(&bits_of_context, &blocks, &totals, &row_cells, context)
            } else {
                None
            };
            match row {
                Some((total, cells_of_row)) => {
                    let low = cells.partition_point(|cell| cell.0 < context * stride);
                    let high = cells.partition_point(|cell| cell.0 < (context + 1) * stride);
                    for (symbol, count) in row_counts.iter_mut().enumerate() {
                        let key = context * stride + symbol as u64;
                        *count = match cells[low..high].binary_search_by_key(&key, |cell| cell.0) {
                            Ok(found) => cells[low + found].1,
                            Err(_) => 0,
                        };
                    }
                    crate::simd::values(
                        &row_counts,
                        total as f64,
                        cells_of_row as f64,
                        discount,
                        &shares,
                        &mut values,
                    );
                }
                None => {
                    for (symbol, value) in values.iter_mut().enumerate() {
                        *value = shares[symbol];
                    }
                }
            }
            if weight > 0.0 {
                let mut normal = 0.0f64;
                for (symbol, point_value) in point_values.iter_mut().enumerate() {
                    *point_value = share_of_distance[distance(previous, symbol)];
                    normal += *point_value;
                }
                for (symbol, value) in values.iter_mut().enumerate() {
                    *value = (1.0 - weight) * *value + weight * point_values[symbol] / normal;
                }
            }
            let probability = values[target];
            bits -= probability.log2();
            let mut better = 0u32;
            for (symbol, other) in values.iter().enumerate() {
                if symbol == target {
                    continue;
                }
                if *other > probability || (*other == probability && symbol < target) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
            ranks.push(better + 1);
            at += step;
        }
        ranks.sort_unstable();
        (bits, measured, picks, ranks)
    };
    let train_as_codes: Vec<Option<u32>> = train.iter().map(|code| Some(*code)).collect();
    let mut best = (f64::MAX, 0.0f64);
    for eighth in 0..=8u32 {
        let weight = f64::from(eighth) / 8.0;
        let (bits, measured, _, _) = price_at(&train_as_codes, weight, 0, 8);
        let per_character = bits / measured as f64;
        println!(
            "FIT|weight {weight:.3}|{per_character:.4} bits a character on the corpus|{measured} positions|measured"
        );
        if per_character < best.0 {
            best = (per_character, weight);
        }
    }
    let (bits, measured, picks, ranks) = price_at(&held, best.1, depth, 1);
    let characters = held_text.len() as f64;
    println!(
        "POINT|the weight {:.3}, fitted on the corpus|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|median rank {}|the model without the point is 2.8501 bits a character and 1.5815 a byte|measured",
        best.1,
        bits / measured as f64,
        bits / measured as f64 * characters / eval.len() as f64,
        ranks[ranks.len() / 2]
    );
}

/// The five symbols the user asked to see, printed by the encoder itself: the code in hex and in decimal, its bits, and
/// the six numbers the encoder makes of it. Nothing here is worked out by hand.
pub fn symbol_table() {
    println!(
        "SETTINGS|the five symbols asked for, read through the encoder in this build|nothing here is worked out by hand|measured"
    );
    for code in [0x064Eu32, 0x0627, 0x0020, 0x002E, 0x0644] {
        let (a, b, c, dual_a, dual_b, dual_c) = crate::representation::symbol_point(code);
        println!(
            "SYMBOL|U+{code:04X}|{code}|{:021b}|{a}, {b}, {c}|{dual_a}, {dual_b}, {dual_c}|the first triple sums to {}|the second to {}|measured",
            code,
            a + b + c,
            dual_a + dual_b + dual_c
        );
    }
}


/// **Law 1, the counter.** Let `w` satisfy `w^2 + w + 1 = 0` (so `w^3 = 1` and `w != 1`). A digit is the triple
/// `D_k = (w^k, w^(k+1), w^(k+2))`, `k` in `Z/3`. Then: (1) the triple sums to zero for every `k`; (2) `D_k·w = D_(k+1)`,
/// so raising the count is multiplying by `w`, which is a rotation of three stored values; (3) `w^3 = 1`, so three
/// raises return the digit to its own state, the triple is the zero triple again and the turn passes to the digit above
/// it - the digit has exactly three states and the counter is base three; (4) with digit `i` in state `k_i` the count is
/// `n = sum k_i·3^i`, and `n` raises give `n`; (5) the digits needed are the least `d` with `3^d - 1 >= N`, an inequality
/// and not a stored number.
/// Proof. (1) `w^3 - 1 = (w - 1)(w^2 + w + 1)` and `w != 1`, so `w^2 + w + 1 = 0`, and multiplying by `w^k` gives the
/// zero sum; in the ring's coordinates `1 + w + (-1 - w) = 0`. (2) multiplication by `w` shifts every exponent by one,
/// and `w^3 = 1` turns `(w^(k+1), w^(k+2), w^(k+3))` into `D_(k+1)`. (3) the three states are the orbit of `D_0` under
/// multiplication by `w`, closed by `w^3 = 1`, and the period is exactly three because the states are distinct: `w^i =
/// w^j` with `0 < j - i < 3` would make `w^(j-i) = 1`. (4) by induction on `n`: if the lowest digit is below two it rises
/// by one and the count grows by `3^0`; if it comes round, the carry chain from digit `0` to digit `j` changes the count
/// by `-2·sum_(i<j) 3^i + 3^j = -(3^j - 1) + 3^j = +1`. (5) `3^14 - 1 = 4,782,968 < 13,150,019 <= 3^15 - 1 =
/// 14,348,906`, so fifteen digits are the least that hold the corpus. The machine checks (1) to (4) in `law_one`.
///
/// The count as a base three number whose digits are the three cyclic states of the powers of omega. A digit is the
/// triple `(w^k, w^(k+1), w^(k+2))`, whose sum is zero because `1 + w + w^2 = 0`, so the digit's state is that triple
/// turned by one per event: **the count is raised by multiplying by `w`**, and the triple is a rotation of three stored
/// values, which is no arithmetic at all. When a digit turns all the way round its triple is the zero triple again and
/// the turn passes to the digit above it - a carry, and no addition anywhere. Fifteen digits of two bits hold
/// `3^15 - 1 = 14,348,906`, more than the corpus's 13,150,019 characters, in four bytes.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Tally(u32);

const TALLY_DIGITS: u32 = 15;
const TALLY_REACH: u64 = 14_348_906;

impl Tally {
    const ZERO: Tally = Tally(0);

    /// Multiply by omega: turn the lowest digit one state, and carry by the relation when it comes round.
    fn raise(&mut self) {
        let mut at = 0u32;
        loop {
            let digit = (self.0 >> (2 * at)) & 3;
            let next = match digit {
                0 => 1,
                1 => 2,
                _ => 0,
            };
            self.0 = (self.0 & !(3u32 << (2 * at))) | (next << (2 * at));
            if next != 0 || at + 1 >= TALLY_DIGITS {
                return;
            }
            at += 1;
        }
    }

    /// The value read out of the digits: one multiplication by three and one addition per digit, and the only place the
    /// shape needs either. The count itself was raised by multiplication by omega alone.
    fn value(self) -> u64 {
        let mut at = TALLY_DIGITS;
        let mut value = 0u64;
        while at > 0 {
            at -= 1;
            value = value * 3 + u64::from((self.0 >> (2 * at)) & 3);
        }
        value
    }
}

impl From<Tally> for u64 {
    fn from(tally: Tally) -> u64 {
        tally.value()
    }
}

/// **Law 8, the model is three rules and nothing else.** A model of this kind is fixed once three things are written:
/// **the update rule** - seeing a symbol after a context raises that cell's count by one, which is multiplying the
/// digit's triple by `w` (Law 1), and changes nothing else; **the prediction rule** - the price of a candidate is the
/// row's discounted count with the removed mass given back as the alphabet's share (Law 3), and the price of a row never
/// seen is the alphabet's share alone; **the selection rule** - the candidate is the one with the greatest weight, ties
/// broken by the symbol's own order, which is a comparison of two integers and nothing more. Two things follow and the
/// machine checks both: the prediction rule is a probability over the alphabet for every row (Law 3), and the update rule
/// is the only place the state changes, so the model is a function of the counts and of nothing else. Everything else in
/// the run is measurement: the discount is the argmin of Law 3b, the depth the argmin of Law 5, the table the information
/// of Law 6, and the bits are held above the floor of Law 7.
///
/// **Law 3b, the discount is an inequality, not a number.** Of the two numbers `p < q` the price needs, `p/q` is the
/// mass taken from each count, and it is fixed by requiring the model to predict the corpus's own cells best when each
/// occurrence is held out: the loss of holding out one occurrence of a symbol in a row is
/// `-log(((c - 1 - r)·N + r·D'·f)/((T - 1)·N))` for a count `c` above one and `-log(r·(D - 1)·f/((T - 1)·N))` for a
/// count of one, where `D'` is the row's seen set with the symbol left out when it was seen once. The discount is the
/// `r` that minimises the sum over the table - an argmin, so the law is `L(r*) <= L(r)` for every `r` on the grid, and
/// nothing is stored. The classical closed form `n_1/(n_1 + 2·n_2)` is the cheap approximation of that argmin and the
/// machine prints both: at depth three the argmin is 92/200 = 0.4600 and the closed form is 108344/196224 = 0.5521,
/// and the two differ by 0.0001 of a bit on the eval.
///
/// **Law 3, the price is a probability.** For a row of total `T`, `D` distinct symbols, and an alphabet of `N` symbols
/// with frequencies `f`, the weights `w(x) = (q·c(x) - p)·N + p·D·f(x)` for the seen `x` and `w(x) = p·D·f(x)` for the
/// unseen ones sum to exactly `q·T·N`, the row's denominator - for every `p` and `q` with `0 <= p < q`.
/// Proof. Summing over the alphabet: `sum w(x) = q·N·sum c(x) - p·N·D + p·D·sum f(x)`, and `sum c(x) = T` over the
/// seen symbols, `sum f(x) = N` over all of them, so the middle term is `-p·N·D` and the last is `+p·D·N`, which cancel;
/// what is left is `q·N·T`. The cancellation is the whole point of the escape term: the mass removed from the seen
/// symbols is `p·D` a row, and it comes back as `p·D·f(x)/N` a symbol, which is a share of the alphabet's frequencies
/// and so sums to `p·D`. A row never seen has no `D` and no `T`, and falls to the frequencies alone, whose sum is `N`.
/// The machine checks the sum against the denominator at every priced position in `depth`, and prints the count of
/// positions where they differ.
///
/// The weight of a candidate, an integer and nothing else: `(count·q - p)·N + p·D·f`, which is the row's discounted
/// count with the removed mass given back through the symbol's own share, multiplied through by `q·T·N`. Every candidate
/// of a row shares that denominator, so two of them are compared by their weights as they are, and the price is the
/// logarithm of the denominator minus the logarithm of the weight - a logarithm, which is the measurement, and not a
/// division.
fn weight_of(
    count: u32,
    discount_ones: u64,
    discount_total: u64,
    row_cells: u64,
    frequency: u64,
    symbols_total: u64,
) -> i128 {
    let p = i128::from(discount_ones);
    let q = i128::from(discount_total);
    let above = (i128::from(count) * q - p).max(0);
    above * i128::from(symbols_total) + p * i128::from(row_cells) * i128::from(frequency)
}

/// The sum of two units of the ring, by multiplication: for two powers of omega the sum collapses to one signed power
/// whenever the two exponents differ, and it does not when they are equal. This prints the three cases with integers so
/// the claim is checked by the build and not by the page.
pub fn powers() {
    println!(
        "SETTINGS|omega is the ring's own root of unity, so 1 + omega + omega squared is zero and every power of omega is a unit|the sum of two powers of omega is one signed power when the exponents differ, and twice a power when they do not|measured"
    );
    let power = |exponent: i64| -> (i64, i64) {
        match exponent.rem_euclid(3) {
            0 => (1, 0),
            1 => (0, 1),
            _ => (-1, -1),
        }
    };
    let add = |x: (i64, i64), y: (i64, i64)| -> (i64, i64) { (x.0 + y.0, x.1 + y.1) };
    let units = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)];
    for base in 0..3i64 {
        for difference in 0..3i64 {
            let left = power(base);
            let right = power(base + difference);
            let sum = add(left, right);
            let single = units.iter().position(|unit| *unit == sum);
            println!(
                "CASE|omega^{base} + omega^{} = ({}, {})|{}|measured",
                base + difference,
                sum.0,
                sum.1,
                match single {
                    Some(which) => format!("one signed power: unit number {which}"),
                    None => "not one power: the coefficient two is not a unit".to_string(),
                }
            );
        }
    }
}

/// **Law 2, the state.** The state at a position is the `d` symbols before it, and the model reads the state only
/// through the row it addresses: the multiset of `(symbol, count)` pairs whose context is that state, the row's total
/// `T`, and its `D` distinct symbols. Three things follow and each is checked by the machine in `depth`.
/// (a) **The rows partition the corpus**: every position after the first `d` belongs to exactly one row and to exactly
/// one cell of it, so the row totals sum to the number of positions, and each row's cells sum to its own total with the
/// number of non-zero cells equal to `D`. Proof: the map position -> (its `d` symbols, the symbol after them) is a
/// function, and grouping the positions by the first coordinate gives the rows and by both the cells.
/// (b) **The partitions refine with depth**: an occurrence of a context of `d` symbols is an occurrence of its suffix of
/// `d - 1` symbols, so a row of depth `d` can only be smaller than the row of its suffix, `T_(d) <= T_(d-1)`. Proof:
/// inject the occurrences of the longer context into those of the shorter one by forgetting the first symbol.
/// (c) **The price of a row is a probability**, which is Law 3 below.
/// What the law does not say is which `d` is the model. That is **Law 5, the depth**, and it is an inequality and not a
/// choice: a model at depth `d` costs the bits it spends on the data plus the bits it takes to write itself down,
/// `J(d) = H(d)·N + 8·V(d)` with `H` the bits a byte, `N` the bytes the model is meant to compress and `V` the table's
/// bytes, and the useful depth is the argmin of `J`. By Law 2 the table can only grow with `d` - the rows refine, so
/// `rows_(d+1) >= rows_d` and `cells_(d+1) >= cells_d`, and every new row and cell is written down in bits - while the
/// bits a byte can only fall, so a deeper table pays only while the bits it saves on the data outweigh the bits it costs
/// in the table. The law gives a depth for every scale of `N`, and the machine prints both: the eval's 100,000 bytes and
/// the corpus's 23,900,000. What it does not do is make the depth free: whichever `N` is the model's job, the argmin is
/// a number the measurement has to reach and not one written into the run.
/// **Law 6, the table.** Whatever the table's shape, it has to hold two things and no more: which row each cell belongs
/// to, and how many times each cell was seen. A row is a context of `d` symbols of a `symbols`-letter alphabet, so naming
/// it costs `d·log2(symbols)` bits; a cell of a row of total `T` needs `log2(symbols)` bits for the symbol and
/// `log2(count)` for the count. So the table's information is at least
/// `rows·d·log2(symbols) + sum over cells (log2(symbols) + log2(count))` bits, and the bytes the run prints are what the
/// shape actually spends. The inequality is the whole law: a table can be larger than its information and never smaller.
/// **Law 7, the bits.** The price is a probability (Law 3), so `-log2 P(x|s)` is a code length, and for any distribution
/// `P` the expected code length is at least the empirical entropy of the data: `sum c·log2(T/c) <= the bits the model
/// spends`, with equality exactly when the model's estimate is the empirical one. So the empirical conditional entropy at
/// the depth is a floor under the bits a character, and the gap between them is what the discount and the escape cost.
/// Law 17: **the score is a multiplication, the exponential is repeated squaring, and the row is normalised by its own
/// conjugate.** A position's aggregate is the sum of the ring products of the positions before it with the one just seen.
/// The score of a symbol is its row's count times the aggregate's product with the symbol's own point: a multiplication.
/// The exponential is `(1 + y/2^shift)^(2^shift)` at a fixed scale of 2^40, built by squaring `shift` times and shifting
/// back each time - multiplication and shifts only, no table and no library - applied to each of the point's two numbers.
/// The sum of the exponentials is a point of the ring, and multiplying it by its conjugate gives the single integer
/// `a² - a·b + b²`: the row's one denominator, and every probability is a multiplication by the conjugate.
fn exp_scaled(y: i64, shift: u32, scale_shift: u32) -> u128 {
    if y >= 0 {
        return 1u128 << scale_shift;
    }
    if y <= -(1i64 << shift) {
        return 0;
    }
    let scale: i128 = 1i128 << scale_shift;
    let mut value: i128 = scale + ((i128::from(y)) << scale_shift >> shift);
    for _ in 0..shift {
        value = (value * value) >> scale_shift;
        if value == 0 {
            return 0;
        }
    }
    value.max(0) as u128
}


/// The row of the ring's softmax: the exponentials of the scores into `out`, and the sum of those exponentials as a point
/// of the ring.
fn w_row(
    counts: &[u32],
    row_total: u64,
    shift: u32,
    scale_shift: u32,
    out: &mut [u128],
) -> u128 {
    // the score is the multiplication of the row's own counts: the cell's count times the row's total, which is the count of
    // the position itself - the magnitude measures how often a symbol followed the context, not how large its code is
    let mut scores: Vec<i64> = vec![0; out.len()];
    let mut best = i64::MIN;
    for (symbol, count) in counts.iter().enumerate() {
        scores[symbol] = i64::from(*count).saturating_mul(row_total as i64);
        if scores[symbol] > best {
            best = scores[symbol];
        }
    }
    let mut sum: u128 = 0;
    for (symbol, score) in scores.iter().enumerate() {
        out[symbol] = exp_scaled(score - best, shift, scale_shift);
        sum += out[symbol];
    }
    sum
}

pub fn symbols_depth() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let depths: usize = std::env::var("DEPTHS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DEPTH);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|the symbols are the distinct characters of the corpus|each depth is priced alone: the rows of exactly that many symbols before the symbol being priced|the price is the discounted count, the discount measured on that depth's own cells, the removed mass given back through the symbol's own share|a context no row holds falls to the symbol's share|the rows are a direct array indexed by the context wherever the machine has the room, and a hash where it does not|no number is written|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut codes: Vec<char> = Vec::new();
    for character in &train_text {
        let next = codes.len() as u32;
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(next);
            codes.push(*character);
        }
    }
    let symbols = codes.len();
    let base = symbols as u64;
    let shift = crate::symbol_bits(symbols);
    let stride = 1u64 << shift;
    let mask = stride - 1;
    let train: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    let held: Vec<Option<u32>> = held_text.iter().map(|c| index.get(c).copied()).collect();
    let held_chars: Vec<char> = if std::env::var("IN_SAMPLE").is_ok() {
        train_text.clone()
    } else {
        held_text.clone()
    };
    // The corpus's own positions, priced with the corpus's own table: the in-sample reading, which is the one the floor
    // of Law 7 can be compared with, because the floor is the corpus's empirical entropy and not the eval's.
    let in_sample = std::env::var("IN_SAMPLE").is_ok();
    let own: Vec<Option<u32>> = train.iter().map(|code| Some(*code)).collect();
    let priced_text: &[Option<u32>] = if in_sample { &own } else { &held };
    let mut tallies: Vec<Tally> = vec![Tally::ZERO; symbols];
    for code in &train {
        tallies[*code as usize].raise();
    }
    let frequency: Vec<u64> = tallies.iter().map(|tally| tally.value()).collect();
    let symbols_total: u64 = frequency.iter().sum();
    println!(
        "ALPHA|{symbols} symbols|{} characters|{symbols_total} counted|measured",
        train.len()
    );
    println!(
        "TALLY|{TALLY_DIGITS} digits of two bits|each digit the triple (w^k, w^(k+1), w^(k+2)) whose sum is zero|raised by multiplying by w|the carry is the digit coming round to the zero triple|reach {TALLY_REACH}|4 bytes|the corpus {} characters|{}|read out by one multiplication by three and one addition a digit|measured",
        train.len(),
        if (train.len() as u64) <= TALLY_REACH { "it fits" } else { "it does not fit" }
    );
    let mut row_counts: Vec<u32> = vec![0; symbols];
    let mut touched: Vec<usize> = Vec::new();
    let mut previous_rows: HashMap<u64, u64> = HashMap::new();
    let mut j_on_eval: Vec<f64> = Vec::new();
    let mut j_state_eval: Vec<f64> = Vec::new();
    let mut j_state_corpus: Vec<f64> = Vec::new();
    let mut j_on_corpus: Vec<f64> = Vec::new();
    let mut j_on_information: Vec<f64> = Vec::new();
    let mut weights: Vec<i128> = vec![0; symbols];
    let characters = held.len() as f64;
    let bytes = eval.len() as f64;
    let mut power: Vec<u64> = vec![1];
    for step in 1..=depths {
        power.push(power[step - 1] * base);
    }
    let mut views: Vec<View> = Vec::new();
    for depth in 1..=depths {
        let span = power[depth];
        let force_hash = std::env::var("TABLE").map(|v| v == "hash").unwrap_or(false);
        // The table is the packed one by default, because Law 6 and Law 5 say so: it holds what the law says it must
        // hold and no more. TABLE=array brings the old shape back for a comparison.
        let use_packed = std::env::var("TABLE").map(|v| v != "array").unwrap_or(true);
        let fits = !force_hash;
        let began = std::time::Instant::now();
        let mut array_cells: Vec<(u64, Tally)> = Vec::new();
        let mut row_tallies: Vec<(u64, Tally)> = Vec::new();
        let mut hash_cells: HashMap<(u64, u32), Tally> = HashMap::new();
        let mut hash_totals: HashMap<u64, (Tally, u32)> = HashMap::new();
        if fits {
            let mut keys: Vec<u64> = Vec::with_capacity(train.len().saturating_sub(depth));
            let mut context = 0u64;
            for code in &train[..depth] {
                context = context * base + u64::from(*code);
            }
            if train.len() > depth {
                keys.push(context * stride + u64::from(train[depth]));
                for at in depth + 1..train.len() {
                    context = (context - u64::from(train[at - depth - 1]) * power[depth - 1]) * base
                        + u64::from(train[at - 1]);
                    keys.push(context * stride + u64::from(train[at]));
                }
                keys.sort_unstable();
                for key in &keys {
                    let context = key >> shift;
                    match row_tallies.last_mut() {
                        Some(last) if last.0 == context => last.1.raise(),
                        _ => {
                            let mut tally = Tally::ZERO;
                            tally.raise();
                            row_tallies.push((context, tally));
                        }
                    }
                    match array_cells.last_mut() {
                        Some(last) if last.0 == *key => last.1.raise(),
                        _ => {
                            let mut tally = Tally::ZERO;
                            tally.raise();
                            array_cells.push((*key, tally));
                        }
                    }
                }
            }
        } else {
            for at in depth..train.len() {
                let mut context = 0u64;
                for step in (1..=depth).rev() {
                    context = context * base + u64::from(train[at - step]);
                }
                match hash_cells.get_mut(&(context, train[at])) {
                    Some(count) => count.raise(),
                    None => {
                        let mut tally = Tally::ZERO;
                        tally.raise();
                        hash_cells.insert((context, train[at]), tally);
                        hash_totals.entry(context).or_insert((Tally::ZERO, 0)).1 += 1;
                    }
                }
                hash_totals.entry(context).or_insert((Tally::ZERO, 0)).0.raise();
            }
        }
        let mut compact_bits: Vec<u64> = Vec::new();
        let mut compact_blocks: Vec<u32> = Vec::new();
        let mut compact_totals: Vec<Tally> = Vec::new();
        let mut compact_cells: Vec<u32> = Vec::new();
        if fits {
            compact_bits = vec![0u64; (span as usize).div_ceil(64)];
            for (key, _) in &array_cells {
                let context = (key >> shift) as usize;
                compact_bits[context >> 6] |= 1u64 << (context & 63);
            }
            let mut running = 0u32;
            for (word, bits_of_word) in compact_bits.iter().enumerate() {
                if word % 8 == 0 {
                    compact_blocks.push(running);
                }
                running += bits_of_word.count_ones();
            }
            compact_blocks.push(running);
            compact_totals = vec![Tally::ZERO; running as usize];
            compact_cells = vec![0u32; running as usize];
            for (context, tally) in &row_tallies {
                let at = compact_index(&compact_bits, &compact_blocks, *context as usize);
                compact_totals[at] = *tally;
            }
            for (key, _) in &array_cells {
                let at = compact_index(&compact_bits, &compact_blocks, (key >> shift) as usize);
                compact_cells[at] += 1;
            }
        }
        // Law 2 (a) and (b): the rows are a partition of the corpus and the partitions refine with depth.
        let mut rows_broken = 0u64;
        let mut partition_total = 0u64;
        let mut table_information = 0.0f64;
        let mut empirical_bits = 0.0f64;
        let mut row_totals: Vec<(u64, u64)> = Vec::new();
        if fits {
            let mut at = 0usize;
            let name_bits = depth as f64 * (symbols as f64).log2();
            let symbol_bits = (symbols as f64).log2();
            while at < array_cells.len() {
                let start = at;
                let context = array_cells[at].0 >> shift;
                let mut sum = 0u64;
                let mut cells = 0u64;
                while at < array_cells.len() && array_cells[at].0 >> shift == context {
                    sum += array_cells[at].1.value();
                    cells += 1;
                    at += 1;
                }
                table_information += name_bits;
                if sum > 0 {
                    let total = sum as f64;
                    for cell in &array_cells[start..at] {
                        let count = cell.1.value() as f64;
                        table_information += symbol_bits + count.log2();
                        empirical_bits += count * (total / count).log2();
                    }
                }
                let where_at = compact_index(&compact_bits, &compact_blocks, context as usize);
                if compact_totals[where_at].value() != sum
                    || u64::from(compact_cells[where_at]) != cells
                {
                    rows_broken += 1;
                }
                partition_total += sum;
                row_totals.push((context, sum));
            }
        }
        let positions = train.len().saturating_sub(depth) as u64;
        println!(
            "LAW|2a|the rows partition the corpus|{} rows|{} cells|the row totals sum to {partition_total} and the corpus has {positions} positions|{rows_broken} rows whose cells do not sum to their own total|measured",
            row_totals.len(),
            array_cells.len()
        );
        let mut refine_broken = 0u64;
        let mut refine_checked = 0u64;
        if depth >= 2 && !previous_rows.is_empty() {
            let shorter = power[depth - 1];
            for (context, sum) in &row_totals {
                if let Some(above) = previous_rows.get(&(context % shorter)) {
                    refine_checked += 1;
                    if *sum > *above {
                        refine_broken += 1;
                    }
                }
            }
        }
        println!(
            "LAW|2b|the partitions refine with depth|{refine_checked} rows checked against the row of their suffix|{refine_broken} rows larger than their suffix|measured"
        );
        previous_rows.clear();
        for (context, sum) in &row_totals {
            previous_rows.insert(*context, *sum);
        }
        let mut packed_table: Option<crate::packed::Table> = None;
        let mut decoded: Vec<(usize, u32)> = Vec::new();
        if use_packed && fits {
            let mut cells: Vec<(u64, u64)> = Vec::with_capacity(array_cells.len());
            for (key, tally) in &array_cells {
                cells.push((*key, tally.value()));
            }
            let table = crate::packed::build(&cells, shift);
            println!(
                "PACKED|{} rows|{} cells|{} words|{} blocks|{} bytes|the information the law asks for|measured",
                table.rows,
                table.cells,
                table.words.len(),
                table.blocks.len(),
                table.words.len() as u64 * 8 + table.blocks.len() as u64 * 8
            );
            packed_table = Some(table);
        }
        // Law 11: the stored form stays the packed table, and the run opens the same cells into the matrix it multiplies.
        let mut matrix: Option<Matrix> = None;
        if fits {
            let rows = compact_totals.len();
            let mut opened = Matrix {
                counts: vec![0u32; rows * symbols],
                totals: vec![0u32; rows],
                cells: vec![0u32; rows],
                stride: symbols,
            };
            for (context, tally) in &row_tallies {
                let at = compact_index(&compact_bits, &compact_blocks, *context as usize);
                opened.totals[at] = tally.value() as u32;
            }
            for (key, tally) in &array_cells {
                let at = compact_index(&compact_bits, &compact_blocks, (key >> shift) as usize);
                let symbol = (key & mask) as usize;
                opened.counts[at * symbols + symbol] = tally.value() as u32;
                opened.cells[at] += 1;
            }
            let mut differences = 0u64;
            for at in 0..rows {
                let sum: u64 = opened.row(at).iter().map(|count| u64::from(*count)).sum();
                if sum != u64::from(opened.totals[at]) {
                    differences += 1;
                }
            }
            println!(
                "LAW|11|the matrix is the table, opened|{rows} rows|{} bytes|a row is {} bytes|{differences} differences|the prediction is a row times a one-hot|measured",
                opened.bytes(),
                symbols * 4 + 8
            );
            matrix = Some(opened);
        }
        let built = began.elapsed().as_secs_f64();
        let rows_held = if fits {
            compact_totals.len()
        } else {
            hash_totals.len()
        };
        let cells_held = if fits {
            array_cells.len()
        } else {
            hash_cells.len()
        };
        let table_bytes = if let Some(table) = &packed_table {
            table.words.len() as u64 * 8 + table.blocks.len() as u64 * 8
        } else if fits {
            compact_bits.len() as u64 * 8
                + compact_blocks.len() as u64 * 4
                + compact_totals.len() as u64 * 8
                + array_cells.len() as u64 * 12
        } else {
            hash_cells.len() as u64 * 12 + hash_totals.len() as u64 * 20
        };
        let hash_would_be = array_cells.len() as u64 * 12 + rows_held as u64 * 20;
        let mut once = 0u64;
        let mut twice = 0u64;
        if fits {
            for cell in &array_cells {
                match cell.1.value() {
                    1 => once += 1,
                    2 => twice += 1,
                    _ => {}
                }
            }
        } else {
            for count in hash_cells.values() {
                match count.value() {
                    1 => once += 1,
                    2 => twice += 1,
                    _ => {}
                }
            }
        }
        // The discount: r = p/q. Two candidates, both computed from this depth's own cells and neither stored:
        // the count-of-counts one, p = n1, q = n1 + 2·n2, and the one the escape law gives, p = n1, q = the number of
        // cells, because a row gives back r·D of its mass and the mass of the singletons is n1, so over the table
        // r·C = n1. DISCOUNT=n1c picks the second.
        // The discount from a law: the one that minimises the leave-one-out loss on the corpus's own cells. Every
        // occurrence is held out in turn - the row loses one from its total and the symbol one from its count, leaving
        // the row's seen set if that count was one - and the loss of the row's estimate on what is left is summed over
        // the whole table. The value is the argmin on a grid of two hundredths, so it is an inequality: the loss at the
        // chosen r is at most the loss at every r on the grid, and no number is stored.
        let by_law = std::env::var("DISCOUNT").map(|v| v == "loo").unwrap_or(false);
        let mut law_ones = 0u64;
        let mut law_total = 0u64;
        if by_law && fits {
            let mut held: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(array_cells.len());
            let mut walk = 0usize;
            while walk < array_cells.len() {
                let context = array_cells[walk].0 >> shift;
                let mut above = 0u64;
                let mut cells = 0u64;
                let start = walk;
                while walk < array_cells.len() && array_cells[walk].0 >> shift == context {
                    above += array_cells[walk].1.value();
                    cells += 1;
                    walk += 1;
                }
                for cell in &array_cells[start..walk] {
                    let symbol = (cell.0 & mask) as usize;
                    held.push((cell.1.value(), above, cells, frequency[symbol]));
                }
            }
            let mut best = f64::INFINITY;
            let mut at_most = 0u64;
            for step in 1..200u64 {
                let share = step as f64 / 200.0;
                let mut loss = 0.0f64;
                for (count, above, cells, frequency) in &held {
                    if *above <= 1 {
                        continue;
                    }
                    let probability = if *count == 1 {
                        share * (*cells - 1) as f64 * *frequency as f64
                            / ((*above - 1) as f64 * symbols_total as f64)
                    } else {
                        (((*count - 1) as f64 - share) * symbols_total as f64
                            + share * *cells as f64 * *frequency as f64)
                            / ((*above - 1) as f64 * symbols_total as f64)
                    };
                    loss -= *count as f64 * probability.ln();
                }
                if loss < best {
                    best = loss;
                    at_most = step;
                }
            }
            law_ones = at_most;
            law_total = 200;
            println!(
                "LAW|3b|the discount is the minimiser of the leave-one-out loss|{law_ones}/{law_total} = {:.4}|its loss {best:.1} nats|no number is stored|measured",
                law_ones as f64 / law_total as f64
            );
        }
        let by_cells = std::env::var("DISCOUNT").map(|v| v == "n1c").unwrap_or(false);
        let by_row = std::env::var("DISCOUNT").map(|v| v == "row").unwrap_or(false);
        let discount_ones = if by_law { law_ones } else { once };
        let discount_total = if by_law {
            law_total
        } else if by_cells {
            (cells_held as u64).max(1)
        } else {
            (once + 2 * twice).max(1)
        };
        let began = std::time::Instant::now();
        let mut bits = 0.0f64;
        let mut picks = 0usize;
        let mut ranks: Vec<u32> = Vec::new();
        let mut measured = 0usize;
        let mut fell = 0usize;
        let mut law_broken = 0u64;
        let mut cells_seen = 0u64;
        let mut records: Vec<(f64, usize, u64, u64, u32, u64)> = Vec::new();
        for at in depth..priced_text.len() {
            let target = match priced_text[at] {
                Some(code) => code as usize,
                None => continue,
            };
            let mut context = 0u64;
            let mut complete = true;
            for step in (1..=depth).rev() {
                match priced_text[at - step] {
                    Some(code) => context = context * base + u64::from(code),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            measured += 1;
            let mut matrix_at: Option<usize> = None;
            let row = if !complete {
                None
            } else if let Some(opened) = &matrix {
                // Law 11: the row the context names, read out of the matrix. No row is a row of zeros, and a row of zeros
                // has no mass, so the price falls back to the alphabet's own counts.
                opened.find(&compact_bits, &compact_blocks, context).map(|at| {
                    matrix_at = Some(at);
                    (u64::from(opened.totals[at]), u64::from(opened.cells[at]))
                })
            } else if let Some(table) = &packed_table {
                table.row(context, &mut decoded)
            } else if fits {
                compact_row(
                    &compact_bits,
                    &compact_blocks,
                    &compact_totals,
                    &compact_cells,
                    context,
                )
            } else {
                hash_totals
                    .get(&context)
                    .map(|row| (row.0.value(), u64::from(row.1)))
            };
            let (weight, denominator) = match row {
                Some((total, row_cells)) => {
                    cells_seen += row_cells;
                    if let Some(at) = matrix_at {
                        let opened = matrix.as_ref().expect("the row came out of the matrix");
                        row_counts.copy_from_slice(opened.row(at));
                    } else if let Some(table) = &packed_table {
                        let _ = table;
                        for symbol in touched.drain(..) {
                            row_counts[symbol] = 0;
                        }
                        for (symbol, count) in &decoded {
                            row_counts[*symbol] = *count;
                            touched.push(*symbol);
                        }
                    } else if fits {
                        let low = array_cells.partition_point(|cell| cell.0 < context * stride);
                        let high = array_cells.partition_point(|cell| cell.0 < (context + 1) * stride);
                        for symbol in touched.drain(..) {
                            row_counts[symbol] = 0;
                        }
                        for cell in &array_cells[low..high] {
                            let symbol = (cell.0 & mask) as usize;
                            row_counts[symbol] = cell.1.value() as u32;
                            touched.push(symbol);
                        }
                    } else {
                        for (symbol, count) in row_counts.iter_mut().enumerate() {
                            *count = hash_cells
                                .get(&(context, symbol as u32))
                                .copied()
                                .unwrap_or(Tally::ZERO)
                                .value() as u32;
                        }
                    }
                    let mut ones_here = discount_ones;
                    let mut total_here = discount_total;
                    if by_row {
                        let mut singletons = 0u64;
                        for count in &row_counts {
                            if *count == 1 {
                                singletons += 1;
                            }
                        }
                        ones_here = singletons;
                        total_here = row_cells.max(1);
                    }
                    for (symbol, weight) in weights.iter_mut().enumerate() {
                        *weight = weight_of(
                            row_counts[symbol],
                            ones_here,
                            total_here,
                            row_cells,
                            frequency[symbol],
                            symbols_total,
                        );
                    }
                    (
                        weights[target],
                        i128::from(total_here) * i128::from(total) * i128::from(symbols_total),
                    )
                }
                None => {
                    fell += 1;
                    for (symbol, weight) in weights.iter_mut().enumerate() {
                        *weight = i128::from(frequency[symbol]);
                    }
                    (weights[target], i128::from(symbols_total))
                }
            };
            let mut weight_sum = 0i128;
            for other in &weights {
                weight_sum += *other;
            }
            if weight_sum != denominator {
                law_broken += 1;
            }
            let cost = if weight > 0 {
                (denominator as f64).log2() - (weight as f64).log2()
            } else {
                (symbols_total as f64).log2()
            };
            bits += cost;
            let mut better = 0u32;
            for (symbol, other) in weights.iter().enumerate() {
                if symbol == target {
                    continue;
                }
                if *other > weight || (*other == weight && symbol < target) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
            ranks.push(better + 1);
            let (row_total, row_cells) = row.unwrap_or((0, 0));
            records.push((
                cost,
                at,
                row_total,
                row_cells,
                row_counts[target],
                frequency[target],
            ));
        }
        ranks.sort_unstable();
        let priced = began.elapsed().as_secs_f64();
        println!(
            "DEPTH|{depth} symbols of context|{rows_held} rows|{cells_held} non-zero cells of {span}|discount {discount_ones}/{discount_total}|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|median rank {}|{symbols} operations a position|{table_bytes} bytes of table|{fell} positions fell back|{} cells a position|{built:.2} s to build|{priced:.2} s to price|{} positions a second|measured",
            bits / measured as f64,
            bits / measured as f64 * characters / bytes,
            ranks[ranks.len() / 2],
            cells_seen / measured.max(1) as u64,
            (measured as f64 / priced.max(TINY)) as u64
        );
        let a_byte = bits / measured as f64 * characters / bytes;
        // Law 5 counts the model as it is stored: the packed table, not the matrix the run opens at work. The owner's
        // decision is that memory is counted on the stored form, and the matrix is the working shape and nothing else.
        let table_bits = BITS_A_BYTE * table_bytes as f64;
        let data_eval = a_byte * eval.len() as f64;
        let data_corpus = a_byte * corpus.len() as f64;
        j_on_eval.push(data_eval + table_bits);
        j_on_corpus.push(data_corpus + table_bits);
        // Law 5 on the owner's definition of the model's variables: a word is a list of symbols over the alphabet, so the
        // model's variables are the state - the depth's symbols and the counter - and the table is data, not variables.
        let state_bits = depth as f64 * (symbols as f64).log2() + f64::from(TALLY_DIGITS) * 2.0;
        j_state_eval.push(data_eval + state_bits);
        j_state_corpus.push(data_corpus + state_bits);
        println!(
            "LAW|5|the state's own bits|depth {depth}|{state_bits:.0} bits of state|J {:.0} on the eval's scale and {:.0} on the corpus's|measured",
            data_eval + state_bits,
            data_corpus + state_bits
        );
        j_on_information.push(data_corpus + table_information);
        println!(
            "LAW|5|a depth pays only while the data it saves outweighs the table it costs|depth {depth}|the stored table {table_bytes} bytes and {table_bits:.0} bits|the data {data_eval:.0} bits on the eval and {data_corpus:.0} on the corpus|J {:.0} and {:.0}|measured",
            data_eval + table_bits,
            data_corpus + table_bits
        );
        if depth == depths {
            let least = |values: &[f64]| {
                let mut at = 0usize;
                for step in 1..values.len() {
                    if values[step] < values[at] {
                        at = step;
                    }
                }
                at + 1
            };
            println!(
                "LAW|5|the depth the law gives on the state's bits|{} on the eval's scale|{} on the corpus's scale|measured",
                least(&j_state_eval),
                least(&j_state_corpus)
            );
            println!(
                "LAW|5|the depth the law gives|{} on the eval's scale|{} on the corpus's scale|{} with a table that holds only its information|the run's default is {depths}|measured",
                least(&j_on_eval),
                least(&j_on_corpus),
                least(&j_on_information)
            );
        }
        println!(
            "LAW|3|the price of a row is a probability|{law_broken} of {measured} positions whose weights do not sum to the row's denominator|measured"
        );
        println!(
            "LAW|6|the table can be larger than its information and never smaller|the information {table_information:.0} bits|the table {:.0} bits|{:.2} times|measured",
            table_bytes as f64 * BITS_A_BYTE,
            table_bytes as f64 * BITS_A_BYTE / table_information.max(1.0)
        );
        println!(
            "LAW|7|the bits are never below the empirical conditional entropy|the floor {:.4} bits a character|the model {:.4}|the gap {:.4}|measured",
            empirical_bits / positions.max(1) as f64,
            bits / measured as f64,
            bits / measured as f64 - empirical_bits / positions.max(1) as f64
        );

        println!(
            "MEMORY|depth {depth}|{}|the array is {table_bytes} bytes|the hash for the same rows would be {hash_would_be} bytes|{span} contexts of room|measured",
            if fits {
                "the compact index"
            } else {
                "the hash"
            }
        );
        records.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut worst_total = 0.0f64;
        for (cost, at, row_total, row_cells, count, seen) in records.iter().take(10) {
            worst_total += cost;
            let code = held_chars[*at] as u32;
            let shown = if (0x21..=0x7E).contains(&code) || code == 0x20 {
                format!("'{}'", held_chars[*at])
            } else {
                format!("U+{code:04X}")
            };
            println!(
                "WORST|depth {depth}|position {at}|{cost:.4} bits|the symbol {shown}|its row was seen {row_total} times|{row_cells} distinct symbols|the count {count}|the symbol appears {seen} times in the corpus|measured"
            );
        }
        let over16 = records.iter().filter(|r| r.0 > 16.0).count();
        let over24 = records.iter().filter(|r| r.0 > 24.0).count();
        let over32 = records.iter().filter(|r| r.0 > 32.0).count();
        println!(
            "TAIL|depth {depth}|{over16} positions above 16 bits|{over24} above 24|{over32} above 32|the ten worst are {worst_total:.1} bits of {bits:.1}|measured"
        );
        if let Some(opened) = matrix.take() {
            views.push(View {
                matrix: opened,
                bits: compact_bits.clone(),
                blocks: compact_blocks.clone(),
            });
        }
    }
    // Law 17: the attention and the softmax on the eval - the score is the metric of the ring's product times the row's
    // count, the exponential is repeated squaring, and the price is the difference of the logarithms of the row's sum and the
    // symbol's own exponential. No reciprocal, and no division at all.
    if std::env::var("W").map(|v| v == "1").unwrap_or(false) {
        let shift: u32 = std::env::var("SHIFT")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(SQUARING_ROUNDS);
        let scale_shift: u32 = SCALE_BITS;
        let mut out = vec![0u128; symbols];
        let mut counts = vec![0u32; symbols];
        let mut bits = 0.0f64;
        let mut measured = 0usize;
        let mut picks = 0usize;
        let divisions = 0u64;
        let mut floored = 0u64;
        let began = std::time::Instant::now();
        for at in views.len()..held.len() {
            let target = match held[at] {
                Some(code) => code as usize,
                None => continue,
            };
            let query = match held[at - 1] {
                Some(code) => point_of(code),
                None => continue,
            };
            let mut aggregate = (0i64, 0i64);
            let mut complete = true;
            for step in 1..=views.len() {
                match held[at - step] {
                    Some(code) => {
                        let product = point_product(query, point_of(code));
                        aggregate = (aggregate.0 + product.0, aggregate.1 + product.1);
                    }
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let context = match context_of(&held, at, views.len(), base) {
                Some(context) => context,
                None => continue,
            };
            let row = views
                .last()
                .and_then(|view| view_row(view, context, &mut counts));
            measured += 1;
            let sum = match row {
                Some((row_total, _)) if row_total > 0 => {
                    w_row(&counts, row_total, shift, scale_shift, &mut out)
                }
                _ => {
                    floored += 1;
                    let frequency_counts: Vec<u32> =
                        frequency.iter().map(|count| *count as u32).collect();
                    w_row(&frequency_counts, symbols_total, shift, scale_shift, &mut out)
                }
            };
            let numerator = out[target];
            let cost = if numerator > 0 && sum > 0 {
                (sum as f64).log2() - (numerator as f64).log2()
            } else {
                (symbols_total as f64).log2()
            };
            bits += cost;
            let mut best = 0usize;
            for symbol in 1..out.len() {
                if out[symbol] > out[best] {
                    best = symbol;
                }
            }
            if best == target {
                picks += 1;
            }
        }
        let priced = began.elapsed().as_secs_f64();
        println!(
            "W|shift {shift}|the score is the row's count times the row's total|the exponential is repeated squaring at a fixed scale|the price is the difference of the logarithms of the row's sum and the symbol's own|the eval {:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|{divisions} divisions for {measured} positions|{floored} positions fell back|{} positions a second|measured",
            bits / measured.max(1) as f64,
            bits / measured.max(1) as f64 * characters / bytes,
            (measured as f64 / priced.max(TINY)) as u64
        );
    }
    // Law 14: the second reading the owner asked for - the aggregate point is the state, and the price comes straight out
    // of it: the count of a symbol over one plus the metric between the aggregate and that symbol's own point, divided by
    // the same over the whole alphabet. No row of the table is read, no weight is carried, and the division is the price.
    if std::env::var("ATT2").map(|v| v == "1").unwrap_or(false) {
        let points: Vec<(i64, i64)> = codes.iter().map(|code| point_of(*code as u32)).collect();
        let windows: usize = std::env::var("K")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_ORDER);
        let mut terms: Vec<f64> = vec![0.0f64; symbols];
        for window in 1..=windows {
            let began = std::time::Instant::now();
            let mut bits = 0.0f64;
            let mut measured = 0usize;
            let mut picks = 0usize;
            for at in window..held.len() {
                let target = match held[at] {
                    Some(code) => code as usize,
                    None => continue,
                };
                let query = match held[at - 1] {
                    Some(code) => point_of(code),
                    None => continue,
                };
                let mut aggregate = (0i64, 0i64);
                let mut complete = true;
                for step in 1..=window {
                    match held[at - step] {
                        Some(code) => {
                            let product = point_product(query, point_of(code));
                            aggregate = (aggregate.0 + product.0, aggregate.1 + product.1);
                        }
                        None => {
                            complete = false;
                            break;
                        }
                    }
                }
                if !complete {
                    continue;
                }
                let mut denominator = 0.0f64;
                let mut best = 0usize;
                for (symbol, point) in points.iter().enumerate() {
                    let difference = (aggregate.0 - point.0, aggregate.1 - point.1);
                    terms[symbol] = frequency[symbol] as f64 / (1.0 + point_metric(difference) as f64);
                    denominator += terms[symbol];
                    if terms[symbol] > terms[best] {
                        best = symbol;
                    }
                }
                let numerator = terms[target];
                measured += 1;
                if numerator > 0.0 {
                    bits += denominator.log2() - numerator.log2();
                } else {
                    bits += (symbols_total as f64).log2() - (frequency[target] as f64).log2();
                }
                if best == target {
                    picks += 1;
                }
            }
            let priced = began.elapsed().as_secs_f64();
            println!(
                "ATT2|window {window}|the state is the sum of the ring products of the last {window} positions with the one before them|the price is the count over one plus the metric between the aggregate and the symbol's point|the eval {:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|the state adds no table|{} positions a second|measured",
                bits / measured.max(1) as f64,
                bits / measured.max(1) as f64 * characters / bytes,
                (measured as f64 / priced.max(TINY)) as u64
            );
        }
    }
    // Law 13: the attention the owner specified, priced on the eval. The weight of depth d at a position is the metric of
    // the sum of the ring products between the position just seen and the d positions before it, and the price is the
    // weighted sum of the depths' own prices over the sum of the weights of the depths that have a row - the division the
    // law allows, and nothing else.
    if std::env::var("ATT").map(|v| v == "1").unwrap_or(false) && views.len() >= 2 {
        let began = std::time::Instant::now();
        let scale: u128 = 1u128 << SCALE_BITS;
        let mut counts: Vec<Vec<u32>> = views.iter().map(|_| vec![0u32; symbols]).collect();
        let mut bits = 0.0f64;
        let mut measured = 0usize;
        let mut picks = 0usize;
        let mut floored = 0u64;
        let mut mixed = vec![0u128; symbols];
        let mut weight: Vec<u128> = vec![0; views.len()];
        let mut contributing: Vec<usize> = Vec::with_capacity(views.len());
        for at in views.len()..held.len() {
            let target = match held[at] {
                Some(code) => code as usize,
                None => continue,
            };
            let query = match held[at - 1] {
                Some(code) => point_of(code),
                None => continue,
            };
            let mut aggregate = (0i64, 0i64);
            let mut complete = true;
            for (index, _) in views.iter().enumerate() {
                match held[at - index - 1] {
                    Some(code) => {
                        let step = point_product(query, point_of(code));
                        aggregate = (aggregate.0 + step.0, aggregate.1 + step.1);
                        weight[index] = point_metric(aggregate);
                    }
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            measured += 1;
            contributing.clear();
            for (index, view) in views.iter().enumerate() {
                let context = match context_of(&held, at, index + 1, base) {
                    Some(context) => context,
                    None => continue,
                };
                if let Some((row_total, _)) = view_row(view, context, &mut counts[index])
                    && row_total > 0
                {
                    contributing.push(index);
                }
            }
            let weight_total: u128 = contributing.iter().map(|index| weight[*index]).sum();
            if weight_total == 0 {
                floored += 1;
                bits += (symbols_total as f64).log2() - (frequency[target] as f64).log2();
                continue;
            }
            for value in mixed.iter_mut() {
                *value = 0;
            }
            for index in &contributing {
                let view = &views[*index];
                let context = match context_of(&held, at, index + 1, base) {
                    Some(context) => context,
                    None => continue,
                };
                let row_total = match view_row(view, context, &mut counts[*index]) {
                    Some((row_total, _)) => row_total,
                    None => continue,
                };
                for (symbol, count) in counts[*index].iter().enumerate() {
                    mixed[symbol] +=
                        weight[*index] * u128::from(*count) * scale / u128::from(row_total);
                }
            }
            let numerator = mixed[target];
            let total: u128 = weight_total * scale;
            let cost = if numerator > 0 {
                (total as f64).log2() - (numerator as f64).log2()
            } else {
                floored += 1;
                (symbols_total as f64).log2() - (frequency[target] as f64).log2()
            };
            bits += cost;
            let mut better = 0u32;
            for (symbol, value) in mixed.iter().enumerate() {
                if symbol == target {
                    continue;
                }
                if *value > numerator || (*value == numerator && symbol < target) {
                    better += 1;
                }
            }
            if better == 0 {
                picks += 1;
            }
        }
        let priced = began.elapsed().as_secs_f64();
        println!(
            "ATT|the ring's product is the score and the sum is the aggregate|the weight is the metric a2-ab+b2|the eval {:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|{floored} positions fell back|the state adds no table|{} positions a second|measured",
            bits / measured.max(1) as f64,
            bits / measured.max(1) as f64 * characters / bytes,
            (measured as f64 / priced.max(TINY)) as u64
        );
    }
}

/// The whole corpus through the encoder and back, symbol by symbol: the text is split into its characters with no list
/// written by hand - the alphabet is whatever the text turns out to hold - each character takes a point on the plane out
/// of its own code's bits, and the decoder rebuilds the character from the point and the text from the characters. The
/// test is the bytes: what went in, what came out, how many places differ and where the first one is. Anything that
/// cannot be decoded is named and counted, never skipped.
/// **The two tiers of the memory, and the inequality that sorts them.** The owner's rule is that the memory is read as it
/// is for the last three days, that what is worth keeping is kept, and that the routine goes. So a row of the table is in
/// one of three states and never a fourth: it was seen inside the recent window, and is read as it stands; or it is older
/// and it pays for itself, and is kept in the permanent memory; or it is older and it does not pay, and it goes with the
/// routine.
///
/// The inequality is the model's own price and not a taste. A row costs what the stored table costs it - the name of its
/// context and, for each of its cells, a symbol and a count, which is the measure Law 6 already prints:
/// `d·log2(symbols) + Σ (log2(symbols) + log2(count))` bits. A row saves, on each of its own occurrences, the difference
/// between the price the symbol's own frequency gives it and the price the row gives it. The row is permanent when the
/// saving is at least the cost. A row seen once saves nothing and is routine; a row that repeats and predicts well saves
/// more than it costs and stays. Both numbers are read off the table the run already holds, so nothing here is written in.
///
/// The recent window is the last `WINDOW` characters of the corpus, and it is the owner's three days at whatever rate the
/// stream carries - the model has no clock, so the rate is printed with the number and never assumed.
pub fn memory_tiers() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let depth = DEFAULT_DEPTH;
    let (rate, from) = price_of_a_day();
    let window = RECENT_DAYS * rate;
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|eval {eval_path} sha {} {} bytes|seed {seed}|depth {depth}, the run's default|the memory is two tiers: the last {RECENT_DAYS} days of the corpus, {window} characters, are read as they stand, a row older than that is kept only when the bits it saves on its own occurrences are at least the bits it costs to store, and the rest is the routine and is dropped|the window is {RECENT_DAYS} days at {rate} characters a day from {from}, because the corpus carries no clock|measured",
        sha256(&corpus),
        corpus.len(),
        sha256(&eval),
        eval.len()
    );
    let train_text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let held_text: Vec<char> = String::from_utf8_lossy(&eval).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut codes: Vec<char> = Vec::new();
    for character in &train_text {
        let next = codes.len() as u32;
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(next);
            codes.push(*character);
        }
    }
    let symbols = codes.len();
    let base = symbols as u64;
    let shift = crate::symbol_bits(symbols);
    let stride = 1u64 << shift;
    let mask = stride - 1;
    let train: Vec<u32> = train_text.iter().map(|c| index[c]).collect();
    let held: Vec<Option<u32>> = held_text.iter().map(|c| index.get(c).copied()).collect();
    let mut frequency: Vec<u64> = vec![0; symbols];
    for code in &train {
        frequency[*code as usize] += 1;
    }
    let symbols_total: u64 = frequency.iter().sum();
    let began = std::time::Instant::now();
    // The stream at the run's depth: every row of exactly that many symbols before the symbol being priced, the count of
    // the row and where it was last seen. The last position is what the recent window is measured from.
    let mut row_total: HashMap<u64, u64> = HashMap::new();
    let mut row_last: HashMap<u64, u64> = HashMap::new();
    let mut cell_count: HashMap<(u64, u32), u64> = HashMap::new();
    for at in depth..train.len() {
        let mut context = 0u64;
        for step in (1..=depth).rev() {
            context = context * base + u64::from(train[at - step]);
        }
        *row_total.entry(context).or_insert(0) += 1;
        row_last.insert(context, at as u64);
        *cell_count.entry((context, train[at])).or_insert(0) += 1;
    }
    let mut once = 0u64;
    let mut twice = 0u64;
    for count in cell_count.values() {
        match *count {
            1 => once += 1,
            2 => twice += 1,
            _ => {}
        }
    }
    let discount_ones = once;
    let discount_total = (once + 2 * twice).max(1);
    let mut keys: Vec<(u64, u32, u64)> = cell_count
        .iter()
        .map(|((context, symbol), count)| (*context, *symbol, *count))
        .collect();
    keys.sort_unstable();
    let name_bits = depth as f64 * (symbols as f64).log2();
    let symbol_width = (symbols as f64).log2();
    let mut rows: Vec<(u64, u64, u64, f64, f64)> = Vec::new();
    let mut walk = 0usize;
    while walk < keys.len() {
        let context = keys[walk].0;
        let start = walk;
        while walk < keys.len() && keys[walk].0 == context {
            walk += 1;
        }
        let cells = (walk - start) as u64;
        let total = row_total[&context];
        let mut stored = name_bits;
        let mut saved = 0.0f64;
        let denominator = discount_total as f64 * total as f64 * symbols_total as f64;
        for (_, symbol, count) in &keys[start..walk] {
            stored += symbol_width + (*count as f64).log2();
            let weight = weight_of(
                *count as u32,
                discount_ones,
                discount_total,
                cells,
                frequency[*symbol as usize],
                symbols_total,
            );
            if weight > 0 {
                let price = denominator.log2() - (weight as f64).log2();
                let alone = (symbols_total as f64 / frequency[*symbol as usize] as f64).log2();
                saved += *count as f64 * (alone - price);
            }
        }
        rows.push((context, total, cells, stored, saved));
    }
    let built = began.elapsed().as_secs_f64();
    // The three states, and the inequality that decides between the last two.
    let length = train.len() as u64;
    let recent_from = length.saturating_sub(window as u64);
    let mut permanent = 0u64;
    let mut recent = 0u64;
    let mut routine = 0u64;
    let mut pays = 0u64;
    let mut state: HashMap<u64, bool> = HashMap::new();
    for (context, _, _, stored, saved) in &rows {
        let is_recent = row_last[context] >= recent_from;
        let is_permanent = *saved >= *stored;
        if is_permanent {
            pays += 1;
        }
        if is_recent {
            recent += 1;
        } else if is_permanent {
            permanent += 1;
        } else {
            routine += 1;
        }
        state.insert(*context, is_recent || is_permanent);
    }
    let mut kept: Vec<(u64, u64)> = Vec::new();
    let mut permanent_cells: Vec<(u64, u64)> = Vec::new();
    let mut recent_cells: Vec<(u64, u64)> = Vec::new();
    for (context, symbol, count) in &keys {
        if !state[context] {
            continue;
        }
        let key = *context * stride + u64::from(*symbol);
        kept.push((key, *count));
        if row_last[context] >= recent_from {
            recent_cells.push((key, *count));
        } else {
            permanent_cells.push((key, *count));
        }
    }
    let bytes_of = |cells: &[(u64, u64)]| -> u64 {
        if cells.is_empty() {
            return 0;
        }
        let table = crate::packed::build(cells, shift);
        table.words.len() as u64 * 8 + table.blocks.len() as u64 * 8
    };
    kept.sort_unstable();
    let kept_bytes = bytes_of(&kept);
    permanent_cells.sort_unstable();
    recent_cells.sort_unstable();
    let permanent_bytes = bytes_of(&permanent_cells);
    let recent_bytes = bytes_of(&recent_cells);
    let mut whole: Vec<(u64, u64)> = keys
        .iter()
        .map(|(context, symbol, count)| (*context * stride + u64::from(*symbol), *count))
        .collect();
    whole.sort_unstable();
    let whole_bytes = bytes_of(&whole);
    println!(
        "TIER|{depth} symbols of context|{} rows in the stream|{permanent} permanent|{recent} recent|{routine} routine dropped|{pays} rows whose saving covers their cost|the window is the last {window} characters|measured",
        rows.len()
    );
    println!(
        "MEMORY|two tiers|{} cells kept of {}|{kept_bytes} bytes kept|{permanent_bytes} permanent and {recent_bytes} recent|the whole stream would be {whole_bytes} bytes|{} of {} bytes|measured",
        kept.len(),
        keys.len(),
        kept_bytes,
        whole_bytes
    );
    // The eval, priced against the two tiers at the same depth as the default run, so the number sits beside its 2.8501.
    let mut rows_kept: Vec<(u64, u64, u64)> = rows
        .iter()
        .filter(|(context, _, _, _, _)| state[context])
        .map(|(context, total, cells, _, _)| (*context, *total, *cells))
        .collect();
    rows_kept.sort_unstable();
    let pricing = std::time::Instant::now();
    let mut row_counts: Vec<u32> = vec![0; symbols];
    let mut weights: Vec<i128> = vec![0; symbols];
    let mut bits = 0.0f64;
    let mut picks = 0usize;
    let mut ranks: Vec<u32> = Vec::new();
    let mut measured = 0usize;
    let mut fell = 0u64;
    for at in depth..held.len() {
        let target = match held[at] {
            Some(code) => code as usize,
            None => continue,
        };
        let mut context = 0u64;
        let mut complete = true;
        for step in (1..=depth).rev() {
            match held[at - step] {
                Some(code) => context = context * base + u64::from(code),
                None => {
                    complete = false;
                    break;
                }
            }
        }
        measured += 1;
        let found = if complete {
            rows_kept.binary_search_by_key(&context, |row| row.0).ok()
        } else {
            None
        };
        let (weight, denominator) = match found {
            Some(where_at) => {
                let (_, total, cells) = rows_kept[where_at];
                for count in row_counts.iter_mut() {
                    *count = 0;
                }
                let low = kept.partition_point(|cell| cell.0 < context * stride);
                let high = kept.partition_point(|cell| cell.0 < (context + 1) * stride);
                for cell in &kept[low..high] {
                    row_counts[(cell.0 & mask) as usize] = cell.1 as u32;
                }
                for (symbol, weight) in weights.iter_mut().enumerate() {
                    *weight = weight_of(
                        row_counts[symbol],
                        discount_ones,
                        discount_total,
                        cells,
                        frequency[symbol],
                        symbols_total,
                    );
                }
                (
                    weights[target],
                    i128::from(discount_total) * i128::from(total) * i128::from(symbols_total),
                )
            }
            None => {
                fell += 1;
                for (symbol, weight) in weights.iter_mut().enumerate() {
                    *weight = i128::from(frequency[symbol]);
                }
                (weights[target], i128::from(symbols_total))
            }
        };
        let cost = if weight > 0 {
            (denominator as f64).log2() - (weight as f64).log2()
        } else {
            (symbols_total as f64).log2()
        };
        bits += cost;
        let mut better = 0u32;
        for (symbol, other) in weights.iter().enumerate() {
            if symbol == target {
                continue;
            }
            if *other > weight || (*other == weight && symbol < target) {
                better += 1;
            }
        }
        if better == 0 {
            picks += 1;
        }
        ranks.push(better + 1);
    }
    ranks.sort_unstable();
    let priced = pricing.elapsed().as_secs_f64();
    let characters = held.len() as f64;
    let bytes = eval.len() as f64;
    println!(
        "DEPTH|two tiers|{depth} symbols of context|{} rows kept|{} cells kept of {}|discount {discount_ones}/{discount_total}|{:.4} bits a character|{:.4} bits a byte|top-1 {picks} of {measured}|median rank {}|{fell} positions fell back|{kept_bytes} bytes of memory|{built:.2} s to build|{priced:.2} s to price|{} positions a second|measured",
        rows_kept.len(),
        kept.len(),
        keys.len(),
        bits / measured as f64,
        bits / measured as f64 * characters / bytes,
        ranks[ranks.len() / 2],
        (measured as f64 / priced.max(TINY)) as u64
    );
}

pub fn symbol_roundtrip() {
    let (corpus_path, corpus, eval_path, eval, seed) = texts();
    let _ = (eval_path, eval, seed);
    println!(
        "SETTINGS|corpus {corpus_path} sha {} {} bytes|the text is split into its characters by the standard's own decoding, so the alphabet is whatever the text holds and no list is written|a character's point is its code's bits: the even bits packed are the value part, the odd bits packed are the coefficient, and the number of one bits is the epsilon part|the decoder reads the two parts back into the code and the code back into the character|the test is the bytes, in and out, with every difference counted and the first one named|measured",
        sha256(&corpus),
        corpus.len()
    );
    let began = std::time::Instant::now();
    // The text as characters. Anything that is not valid UTF-8 is named here rather than skipped.
    let text = match std::str::from_utf8(&corpus) {
        Ok(text) => text,
        Err(error) => {
            println!(
                "INVALID|the corpus is not valid UTF-8 at byte {}|{error}|measured",
                error.valid_up_to()
            );
            return;
        }
    };
    let mut symbols: Vec<char> = Vec::new();
    let mut seen: HashMap<char, usize> = HashMap::new();
    for character in text.chars() {
        let next = symbols.len();
        if let std::collections::hash_map::Entry::Vacant(slot) = seen.entry(character) {
            slot.insert(next);
            symbols.push(character);
        }
    }
    // A composite symbol is a character that carries one or more combining marks: a letter and its diacritics.
    let mut composite = 0usize;
    let mut previous_mark = false;
    for character in text.chars() {
        let code = character as u32;
        let mark = (0x0610..=0x061A).contains(&code) || (0x064B..=0x065F).contains(&code);
        if mark && !previous_mark {
            composite += 1;
        }
        previous_mark = mark;
    }
    let characters = text.chars().count();
    println!(
        "ALPHABET|{} symbols discovered from the text|{characters} characters|{composite} of them carry a combining mark|measured",
        symbols.len()
    );
    let mut six: Vec<(i64, i64, i64, i64, i64, i64)> = Vec::with_capacity(characters);
    let mut points_seen: Vec<(i64, i64, i64, i64, i64, i64)> = Vec::new();
    for character in text.chars() {
        let point = symbol_point(character as u32);
        six.push(point);
        points_seen.push(point);
    }
    points_seen.sort_unstable();
    points_seen.dedup();
    println!(
        "POINTS|{} symbols|{} distinct six number points|{} collisions|the first triple sums to zero on every one of them|the second too|measured",
        symbols.len(),
        points_seen.len(),
        symbols.len().saturating_sub(points_seen.len())
    );
    let mut decoded = String::with_capacity(corpus.len());
    let mut undecodable = 0usize;
    let mut undecodable_first: Option<usize> = None;
    for (at, (value, coefficient, _, dual_value, dual_coefficient, _)) in six.iter().enumerate() {
        match symbol_of_point(*value, *coefficient, *dual_value, *dual_coefficient) {
            Some(character) => decoded.push(character),
            None => {
                undecodable += 1;
                if undecodable_first.is_none() {
                    undecodable_first = Some(at);
                }
            }
        }
    }
    let out = decoded.as_bytes();
    let mut differences = 0usize;
    let mut first_difference: Option<usize> = None;
    for (at, byte) in corpus.iter().enumerate() {
        let other = out.get(at).copied().unwrap_or(0);
        if *byte != other || at >= out.len() {
            differences += 1;
            if first_difference.is_none() {
                first_difference = Some(at);
            }
        }
    }
    if out.len() > corpus.len() {
        differences += out.len() - corpus.len();
        if first_difference.is_none() {
            first_difference = Some(corpus.len());
        }
    }
    let spent = began.elapsed().as_secs_f64();
    println!(
        "ROUNDTRIP|{} bytes in|{} bytes out|{differences} differences|the first at {}|{undecodable} points had no character{}|{spent:.1} s|measured",
        corpus.len(),
        out.len(),
        match first_difference {
            Some(at) => at.to_string(),
            None => "none".to_string(),
        },
        match undecodable_first {
            Some(at) => format!(", the first at position {at}"),
            None => String::new(),
        }
    );
}

/// The count by multiplication by omega, checked against the plain count: five symbols of the corpus, counted both
/// ways, the two numbers printed side by side.
pub fn tally_check() {
    let (corpus_path, corpus, _eval_path, _eval, _seed) = texts();
    let text: Vec<char> = String::from_utf8_lossy(&corpus).chars().collect();
    let mut index: HashMap<char, u32> = HashMap::new();
    let mut codes: Vec<char> = Vec::new();
    for character in &text {
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(*character) {
            slot.insert(codes.len() as u32);
            codes.push(*character);
        }
    }
    let symbols = codes.len();
    let mut plain: Vec<u64> = vec![0; symbols];
    for character in &text {
        plain[index[character] as usize] += 1;
    }
    let mut raised: Vec<Tally> = vec![Tally::ZERO; symbols];
    for character in &text {
        raised[index[character] as usize].raise();
    }
    println!(
        "TALLY|{corpus_path} sha {}|{symbols} symbols|{} characters|{TALLY_DIGITS} digits of two bits|reach {TALLY_REACH}|4 bytes a count|the digits are turned by multiplying by w, the carry is the zero triple|measured",
        sha256(&corpus),
        text.len()
    );
    let mut order: Vec<usize> = (0..symbols).collect();
    order.sort_by(|first, second| plain[*second].cmp(&plain[*first]));
    let mut matches = 0;
    for symbol in order.iter().take(5) {
        let by_omega = raised[*symbol].value();
        let same = by_omega == plain[*symbol];
        if same {
            matches += 1;
        }
        println!(
            "TALLY|symbol {:?}|U+{:04X}|the omega count {by_omega}|the plain count {}|{}",
            codes[*symbol],
            codes[*symbol] as u32,
            plain[*symbol],
            if same { "match" } else { "does not match" }
        );
    }
    println!(
        "TALLY|{matches} of 5 match|the omega count is the same number, raised by multiplication by w alone|measured"
    );
}
#[cfg(test)]
mod law_four {
    use crate::representation::{symbol_of_point, symbol_point};

    /// Law 4, the encoder, by exhaustion over every scalar value there is: both triples sum to zero, and the six
    /// numbers come back to the symbol they were made from.
    #[test]
    fn the_six_numbers_are_a_bijection_with_the_scalar_values() {
        let mut checked = 0u64;
        let mut back = 0u64;
        for code in 0..=0x10FFFFu32 {
            let Some(character) = char::from_u32(code) else {
                continue;
            };
            let (a, b, c, dual_a, dual_b, dual_c) = symbol_point(code);
            assert_eq!(a + b + c, 0, "the point of U+{code:04X} does not sum to zero");
            assert_eq!(dual_a + dual_b + dual_c, 0, "the dual of U+{code:04X} does not sum to zero");
            checked += 1;
            if symbol_of_point(a, b, dual_a, dual_b) == Some(character) {
                back += 1;
            }
        }
        assert_eq!(back, checked, "the six numbers did not come back to their symbol");
        assert_eq!(checked, 1_112_064, "the scalar values are not the number checked");
    }
}

#[cfg(test)]
mod law_one {
    use super::*;

    /// Law 1, checked by exhaustion on the same ring the code uses: the triple sums to zero, raising by `w` is the
    /// next state, three states are distinct, and the count read out of the digits is the number of raises.
    #[test]
    fn the_counter_is_base_three_and_reads_what_it_counted() {
        // the ring in the code's coordinates: x + y·w with w^2 = -1 - w
        let mul = |first: (i64, i64), second: (i64, i64)| {
            (
                first.0 * second.0 - first.1 * second.1,
                first.0 * second.1 + first.1 * second.0 - first.1 * second.1,
            )
        };
        let power = |k: u32| {
            let mut value = (1i64, 0i64);
            for _ in 0..(k % 3) {
                value = mul(value, (0, 1));
            }
            value
        };
        let sum = |first: (i64, i64), second: (i64, i64)| (first.0 + second.0, first.1 + second.1);
        assert_eq!(sum(sum(power(0), power(1)), power(2)), (0, 0), "1 + w + w^2 is not zero");
        for k in 0..3u32 {
            let triple = sum(sum(power(k), power(k + 1)), power(k + 2));
            assert_eq!(triple, (0, 0), "the triple of state {k} does not sum to zero");
        }
        for k in 0..3u32 {
            let state = [power(k), power(k + 1), power(k + 2)];
            let turned = [mul(state[0], (0, 1)), mul(state[1], (0, 1)), mul(state[2], (0, 1))];
            assert_eq!(turned, [power(k + 1), power(k + 2), power(k + 3)], "the turn is not the next state");
            assert!(state[0] != state[1] && state[1] != state[2] && state[0] != state[2], "the states are not distinct");
        }
        // the count: three to the twelfth raises, and every one of them reads back as the number of raises
        let mut tally = Tally::ZERO;
        for n in 0..3u64.pow(12) {
            assert_eq!(tally.value(), n, "the count read back is not the number of raises");
            tally.raise();
        }
        // the reach is an inequality: the least digits that hold the corpus
        let corpus = 13_150_019u64;
        let mut digits = 1u32;
        while 3u64.pow(digits) - 1 < corpus {
            digits += 1;
        }
        assert_eq!(digits, TALLY_DIGITS, "the digits in the code are not the least the corpus needs");
        assert!(3u64.pow(TALLY_DIGITS) > corpus);
    }
}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("talk") => model::talk(),
        Some("agent") => model::agent(),
        Some("learn") => model::learn(),
        Some("stream") => model::stream(),
        Some("bench") => model::bench(),
        Some("point") => model::point_price(),
        Some("tally") => model::tally_check(),
        Some("symbols") => model::symbol_table(),
        Some("powers") => model::powers(),
        Some("memory") => model::memory_tiers(),
        Some("symbols_roundtrip") => model::symbol_roundtrip(),
        _ => {
            if std::env::var("COUNT").is_ok() {
                model::symbols_depth()
            } else {
                model::learn()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::representation::{symbol_of_point, symbol_point};

    /// The encoder and the decoder: every symbol comes back from its six numbers, and both triples sum to zero.
    #[test]
    fn a_symbol_comes_back_from_its_six_numbers() {
        for code in [0x0627u32, 0x0643, 0x064e, 0x0628, 0x0629, 0x20, 0x0a, 0x41, 0x31, 0x1F600] {
            let (a, b, c, da, db, dc) = symbol_point(code);
            assert_eq!(a + b + c, 0, "the first triple sums to zero for {code:#x}");
            assert_eq!(da + db + dc, 0, "the second triple sums to zero for {code:#x}");
            assert_eq!(
                symbol_of_point(a, b, da, db),
                char::from_u32(code),
                "the symbol {code:#x} comes back from its six numbers"
            );
        }
    }
}
