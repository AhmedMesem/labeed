// The model in one file: the counter that keys on a window of bytes and the transformer that
// reads a window of symbols, the reference the numbers are quoted against, and the runs that
// print them.
//
// The hex flower that was described here is gone, measured and found to add nothing: the
// distance and the floor are a function of the bytes the key already holds, so folding them in
// relabels rows that were already distinct, and a row of their own costs 0.0226 bits a byte
// instead of saving any. The numbers are in f43707a.

pub const BUCKETS: usize = 32;


use std::cell::Cell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The hasher the tables use: one multiply on a key that is already a polynomial of its window.
#[derive(Default)]
struct Multiply(u64);

impl Hasher for Multiply {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// One length's table: a window key to the symbols that followed it and how often.
type Table = HashMap<u64, Vec<(u8, u32)>, BuildHasherDefault<Multiply>>;


/// The smoothing the reference applies to a row: the unigram at weight one, and a denominator
/// grown by the same one.
pub const SMOOTHING: f64 = 1.0;


/// The multiplier of the window key, the same polynomial the rest of the tree folds with.
const POLY: u64 = 257;

/// A window's key: a polynomial in `257` over its symbols.
pub fn poly_key(bytes: &[u8]) -> u64 {
    let mut key = 0u64;
    for byte in bytes {
        key = key.wrapping_mul(POLY).wrapping_add(u64::from(*byte));
    }
    key
}

/// A fingerprint of a corpus, so a printed number says which bytes it was
/// measured on: FNV-1a over the bytes, in 64 bits.
///
/// The whole of the hash is the offset basis, the xor and the multiply by the
/// prime, and this crate wrote it out three times before - as `fold` here, as
/// `fold` again in `letters`, and as `pack` in `inverse`. A fingerprint that
/// differs between two of them is two numbers about the same bytes, which is the
/// one thing a fingerprint may not be, so the hash itself is stated once in
/// `sigha-hash` beside the digests and this is the name this crate calls it.
pub fn fold_bytes(bytes: &[u8]) -> u64 {
    sigha_hash::fnv::fnv1a64(bytes)
}

/// The reference ladder: one table a length, longest first.
pub struct ReferenceLadder {
    lengths: Vec<usize>,
    tables: Vec<Level>,
}

/// What one read answered: the symbol, which length answered, and what it cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    /// The symbol the row names most often.
    pub symbol: u8,
    /// Which length answered, as an index into the ladder's lengths.
    pub level: usize,
    /// The bits the true symbol cost under that row.
    pub cost: f64,
}

/// What a prediction answers: the symbol the row names most, and which length named it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prediction {
    /// The symbol the row counts most.
    pub symbol: u8,
    /// Which length answered, as an index into the ladder's lengths.
    pub level: usize,
}

/// One level's rows: a window key to the symbols that followed it and how often.
///
/// A window of three or more symbols is hashed, because its key space is far too sparse to index:
/// 14,293 keys in 153^3 places. A window of two is not hashed at all - `first * radix + second`
/// is the index, one multiply and one array read - and that measured 1.2 ns a lookup against 8.7
/// for the hash, with the build 35.9% shorter.
enum Level {
    /// The key is hashed, the shape a window of three or more symbols takes.
    Hashed(Table),
    /// The key is two symbols, so it is its own index: `first * radix + second`.
    Indexed {
        radix: usize,
        start: Vec<u32>,
        len: Vec<u16>,
        rows: Vec<(u8, u32)>,
    },
}

impl Level {
    /// The row a window answers from, or `None` when no length has one.
    fn row(&self, window: &[u8], length: usize) -> Option<&[(u8, u32)]> {
        match self {
            Level::Hashed(table) => table.get(&poly_key(&window[window.len() - length..])).map(Vec::as_slice),
            Level::Indexed { radix, start, len, rows } => {
                let cell = usize::from(window[window.len() - 2]) * radix + usize::from(window[window.len() - 1]);
                let at = *start.get(cell)?;
                if at == u32::MAX {
                    return None;
                }
                let at = at as usize;
                let count = usize::from(*len.get(cell)?);
                rows.get(at..at + count)
            }
        }
    }
}

/// The two-symbol table as an index, or `None` when the alphabet is too wide to index.
///
/// `radix` is the widest symbol in the text plus one, so nothing about a corpus is assumed: the
/// table is `radix * radix` cells and grows with the square of the alphabet, which is why a text
/// with more than a thousand symbols falls back to the hash instead. The rows are laid out in the
/// order the text first showed each symbol - a cell opens when it is first seen and its symbols
/// are appended as they first appear - so the tie-break in `score` and `predict` does not move.
fn two_symbols(train: &[u8]) -> Option<Level> {
    let radix = usize::from(*train.iter().max()?) + 1;
    // A symbol is a byte, so the radix is at most 256 and the table at most 65,536 cells: there is
    // no width to guard against here, and the fallback that used to stand below could not be reached.
    let cells = radix * radix;
    let mut slot = vec![u32::MAX; cells];
    let mut laid: Vec<Vec<(u8, u32)>> = Vec::new();
    for position in 2..train.len() {
        let cell = usize::from(train[position - 2]) * radix + usize::from(train[position - 1]);
        if slot[cell] == u32::MAX {
            slot[cell] = laid.len() as u32;
            laid.push(Vec::new());
        }
        let row = &mut laid[slot[cell] as usize];
        match row.iter_mut().find(|(seen, _)| *seen == train[position]) {
            Some((_, count)) => *count += 1,
            None => row.push((train[position], 1)),
        }
    }
    let mut start = vec![u32::MAX; cells];
    let mut len = vec![0u16; cells];
    let mut rows: Vec<(u8, u32)> = Vec::new();
    for (cell, at) in slot.iter().enumerate() {
        if *at == u32::MAX {
            continue;
        }
        let row = &laid[*at as usize];
        if row.len() > usize::from(u16::MAX) {
            return None;
        }
        start[cell] = u32::try_from(rows.len()).ok()?;
        len[cell] = row.len() as u16;
        rows.extend_from_slice(row);
    }
    Some(Level::Indexed { radix, start, len, rows })
}

/// The one-symbol table, counted flat and then laid into rows.
///
/// A single symbol's row is a distribution over the whole alphabet - 14.5 distinct symbols on
/// average here - so the incremental build's linear search through the row is the work this
/// removes: the count goes to `counts[b * 256 + t]` and nothing is searched. The rows are then
/// laid out in the order the text first showed each symbol, which is the order the incremental
/// build would have produced, so the tie-break in `score` and `predict` does not move.
fn one_symbol(train: &[u8]) -> Table {
    const CELLS: usize = 256 * 256;
    let mut counts = vec![0u32; CELLS];
    let mut first = vec![u32::MAX; CELLS];
    for position in 1..train.len() {
        let cell = usize::from(train[position - 1]) * 256 + usize::from(train[position]);
        counts[cell] += 1;
        if first[cell] == u32::MAX {
            first[cell] = position as u32;
        }
    }
    let mut table = Table::with_capacity_and_hasher(256, BuildHasherDefault::default());
    let mut row: Vec<(u8, u32, u32)> = Vec::new();
    for symbol in 0..256usize {
        row.clear();
        for next in 0..256usize {
            let cell = symbol * 256 + next;
            if counts[cell] > 0 {
                row.push((next as u8, counts[cell], first[cell]));
            }
        }
        if row.is_empty() {
            continue;
        }
        row.sort_by_key(|(_, _, at)| *at);
        let laid: Vec<(u8, u32)> = row.iter().map(|(next, count, _)| (*next, *count)).collect();
        table.insert(poly_key(&[symbol as u8]), laid);
    }
    table
}

impl ReferenceLadder {
    /// Count a row a length, from a text already encoded as symbols.
    pub fn build(train: &[u8], lengths: &[usize]) -> Self {
        let mut tables = Vec::with_capacity(lengths.len());
        for length in lengths {
            if *length == 1 {
                tables.push(Level::Hashed(one_symbol(train)));
                continue;
            }
            let indexed = if *length == 2 { two_symbols(train) } else { None };
            if let Some(indexed) = indexed {
                tables.push(indexed);
                continue;
            }
            let mut table: Table = Table::default();
            for position in *length..train.len() {
                let row = table.entry(poly_key(&train[position - length..position])).or_default();
                let symbol = train[position];
                match row.iter_mut().find(|(seen, _)| *seen == symbol) {
                    Some((_, count)) => *count += 1,
                    None => row.push((symbol, 1)),
                }
            }
            tables.push(Level::Hashed(table));
        }
        Self { lengths: lengths.to_vec(), tables }
    }

    /// The lengths, longest first.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Predict one position: the row's most counted symbol, and no cost.
    ///
    /// This is the path a generator takes. It reads the row, compares counts, and stops: no
    /// unigram, no target, no logarithm. `None` when no length has a row.
    pub fn predict(&self, window: &[u8]) -> Option<Prediction> {
        for (level, length) in self.lengths.iter().enumerate() {
            if *length > window.len() {
                continue;
            }
            let Some(row) = self.tables[level].row(window, *length) else { continue };
            let mut best = 0u32;
            let mut best_symbol = row.first().map(|(symbol, _)| *symbol).unwrap_or(0);
            for (symbol, seen) in row.iter() {
                if *seen > best {
                    best = *seen;
                    best_symbol = *symbol;
                }
            }
            return Some(Prediction { symbol: best_symbol, level });
        }
        None
    }

    /// Score one position: what the true symbol cost under the row that answered.
    ///
    /// This is the path a measurement takes, and the only one that pays for the logarithm.
    /// `None` when no length has a row, which the benchmark answered with the model. The
    /// reference itself has nothing to say there, so the caller counts it and moves on.
    pub fn score(&self, window: &[u8], target: u8, unigram: &[f64]) -> Option<Read> {
        for (level, length) in self.lengths.iter().enumerate() {
            if *length > window.len() {
                continue;
            }
            let Some(row) = self.tables[level].row(window, *length) else { continue };
            // One pass: the row's total, its most counted symbol, and the target's count, in
            // the same walk. The total is a sum of integers, so adding it here and adding it in
            // a second walk are the same number, in the same order, with nothing rounded.
            let mut best = 0u32;
            let mut best_symbol = row.first().map(|(symbol, _)| *symbol).unwrap_or(0);
            let mut count = 0u32;
            let mut sum = 0u32;
            for (symbol, seen) in row.iter() {
                sum += *seen;
                if *seen > best {
                    best = *seen;
                    best_symbol = *symbol;
                }
                if *symbol == target {
                    count = *seen;
                }
            }
            let wanted = (f64::from(count) + SMOOTHING * unigram[usize::from(target)])
                / (f64::from(sum) + SMOOTHING);
            return Some(Read { symbol: best_symbol, level, cost: -wanted.max(1e-12).log2() });
        }
        None
    }
}

/// The unigram a text implies: each symbol's count over the symbols in it.
pub fn unigram(train: &[u8], symbols: usize) -> Vec<f64> {
    let mut counts = vec![0u32; symbols.max(256)];
    for symbol in train {
        counts[usize::from(*symbol)] += 1;
    }
    let total = train.len().max(1) as f64;
    counts.iter().map(|count| f64::from(*count) / total).collect()
}

/// One measurement of the reference, with everything needed to compare it to another.
#[derive(Clone, Debug)]
pub struct Line {
    /// The name of the split, as it should be quoted.
    pub split: String,
    /// The training bytes, and their fingerprint.
    pub train_bytes: usize,
    pub train_fold: u64,
    /// The test bytes, and their fingerprint.
    pub test_bytes: usize,
    pub test_fold: u64,
    /// How many positions were read, and where the read started and how it stepped.
    pub positions: usize,
    pub start: usize,
    pub stride: usize,
    /// The ladder's lengths, the smoothing, the bits a character and the accuracy.
    pub lengths: Vec<usize>,
    pub smoothing: f64,
    pub bits: f64,
    pub accuracy: f64,
    /// Positions no length answered.
    pub fell_through: usize,
}

impl Line {
    /// The line a number has to carry to be comparable.
    pub fn text(&self) -> String {
        format!(
            "REFERENCE|split {}|train {} bytes fold {:016x}|test {} bytes fold {:016x}|positions {} from {} step {}|lengths {:?}|smoothing {}|{:.4} bits|accuracy {:.2}%|no length answered {}",
            self.split,
            self.train_bytes,
            self.train_fold,
            self.test_bytes,
            self.test_fold,
            self.positions,
            self.start,
            self.stride,
            self.lengths,
            self.smoothing,
            self.bits,
            self.accuracy,
            self.fell_through
        )
    }
}

/// Measure the reference on a held-out text.
pub fn measure(train: &[u8], test: &[u8], lengths: &[usize], start: usize, stride: usize, split: &str) -> Line {
    let ladder = ReferenceLadder::build(train, lengths);
    let unigram = unigram(train, 256);
    let mut sum = 0f64;
    let mut right = 0usize;
    let mut positions = 0usize;
    let mut fell_through = 0usize;
    let mut position = start;
    while position < test.len() {
        let target = test[position];
        match ladder.score(&test[..position], target, &unigram) {
            Some(read) => {
                sum += read.cost;
                if read.symbol == target {
                    right += 1;
                }
            }
            None => fell_through += 1,
        }
        positions += 1;
        position += stride;
    }
    Line {
        split: split.to_string(),
        train_bytes: train.len(),
        train_fold: fold_bytes(train),
        test_bytes: test.len(),
        test_fold: fold_bytes(test),
        positions,
        start,
        stride,
        lengths: lengths.to_vec(),
        smoothing: SMOOTHING,
        bits: sum / positions.max(1) as f64,
        accuracy: 100.0 * right as f64 / positions.max(1) as f64,
        fell_through,
    }
}


// ------------------------------------------------ folded from letters.rs
// The alphabet as letters: a code point a symbol, and a ladder of windows over them.


// ------------------------------------------------ folded from inverse.rs
// The table turned around: a byte, and every window that produces it.
//
// The forward table answers "which bytes may follow this window". This one is asked the other
// way: the window we hold is put into every byte's set of windows, and the bytes whose set holds
// it are the candidates. Every view of the window is one constraint, and the answer is what is
// left after all of them.


// ------------------------------------------------ folded from algebra.rs
// The algebra the model is built on: an Eisenstein integer with a value and an epsilon.
//
// ```text
// Dual { v: Eis, e: Eis }        a + b * eps,   eps * eps = 0
// ```
//
// Nothing is split: `v` keeps its whole width and `e` sits beside it as the increment, so no
// coordinate is ever cut to make room for another. Every operation is whole-numbered - no
// float, no division, no rounding - and every one answers `None` rather than wrap.
//
// The ring is [`crate::eis`]: `a + b*w` with `w*w = -1 - w`, and a point's third coordinate is
// `-a - b`. A weight's coordinate is six bits, `-31 ..= 31`.
//
// The four laws this file proves are the four the model rests on.


/// How many points of the lattice the box holds.
///
/// The box is the hexagonal region `|a|, |b|, |a + b| <= qmax`, which is the cell the lattice
/// is covered by: every state that can be stored has a covering, and no corner is outside the
/// shape. At six bits it is 2977 points, `3 qmax (qmax + 1) + 1`. A coordinate outside it is
/// not a state and is not stored.
pub fn capacity(qmax: i64) -> usize {
    let mut n = 0usize;
    for a in -qmax..=qmax {
        for b in -qmax..=qmax {
            if (a + b).abs() <= qmax {
                n += 1;
            }
        }
    }
    n
}

/// `lambda1^2` and `rho^2` for a lattice, both scaled by `steps^2` so the ratio is read in
/// whole numbers: `lambda1^2` is the shortest non-zero vector and `rho^2` is the farthest point
/// of the fundamental cell from the lattice, found by walking the cell in `1/steps` steps.
///
/// The Eisenstein lattice answers `3` and the square lattice `2`.
pub fn covering(steps: i64, eisenstein: bool) -> Option<(i64, i64)> {
    let scale = steps.checked_mul(steps)?;
    let mut rho = 0i64;
    for i in 0..=steps {
        for j in 0..=steps {
            let mut best = i64::MAX;
            for a in -2i64..=2 {
                for b in -2i64..=2 {
                    let u = i.checked_sub(a.checked_mul(steps)?)?;
                    let v = j.checked_sub(b.checked_mul(steps)?)?;
                    let n = if eisenstein {
                        u.checked_mul(u)?.checked_sub(u.checked_mul(v)?)?.checked_add(v.checked_mul(v)?)?
                    } else {
                        u.checked_mul(u)?.checked_add(v.checked_mul(v)?)?
                    };
                    best = best.min(n);
                }
            }
            rho = rho.max(best);
        }
    }
    Some((scale, rho))
}


// ------------------------------------------------ folded from eis.rs
// The Eisenstein integers: `a + b*w` with `w*w = -1 - w`, and `a`, `b` whole numbers.
//
// Why this ring: it is the smallest one that closes under the multiplication the model
// needs without a division, so a product of two elements is an element and no rounding
// enters anywhere. `w` is a primitive cube root of unity, `w^3 = 1`, and the two
// relations this file uses are `w*w = -1 - w` and `conj(w) = -1 - w`.
//
// Overflow is decided here and not left to the compiler: every operation answers
// `Option`, a product is computed in `i128` and converted back with `i64::try_from`,
// and a result that does not fit is `None` and never a wrapped number. In release the
// compiler does not check overflow, and a wrapped coefficient in this ring is a wrong
// answer that looks like a right one.
//
// The turn and the division: `1 + w` is a unit of order six - its square is `w` - so
// multiplying by `(1 + w)^k` is a rotation by `k*60` degrees that lands on another
// lattice point, and the norm `a^2 - a*b + b^2` is a positive definite size that the
// division with remainder is measured by. Those are [`Eis::unit_pow`], [`Eis::divmod`]
// and [`Eis::gcd`] below; the arithmetic before them does not need them.

/// An element `a + b*w` of the Eisenstein integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct Eis {
    pub a: i64,
    pub b: i64,
}


impl Eis {
    pub const ZERO: Eis = Eis { a: 0, b: 0 };
    pub const ONE: Eis = Eis { a: 1, b: 0 };
    /// `w` itself.
    pub const W: Eis = Eis { a: 0, b: 1 };
    /// `1 + w`, the turn: a unit of order six, whose powers are the six rotations.
    pub const ROTOR: Eis = Eis { a: 1, b: 1 };
    /// The largest magnitude [`Eis::mul_small`] and [`Eis::norm_small`] are exact at, and
    /// the bound a caller checks before taking that path.
    ///
    /// Two coefficients of `SMALL` multiply to at most `2^24`, a product's coefficients are
    /// at most `3 * 2^24`, four of those add to at most `2^26`, and the norm of that is at
    /// most `3 * 2^52` - five hundred times under `i64::MAX`.
    pub const SMALL: i64 = 1 << 12;

    pub const fn new(a: i64, b: i64) -> Self {
        Eis { a, b }
    }

    /// `self + other`, or `None` when a coefficient does not fit.
    ///
    /// The same rule and the same name as [`Eis::checked_mul`]: plain `+` in a `const
    /// fn` would panic in a debug build and wrap in a release one, and a wrapped
    /// coefficient is a wrong element that looks like a right one.
    pub fn checked_add(self, other: Eis) -> Option<Eis> {
        Some(Eis { a: self.a.checked_add(other.a)?, b: self.b.checked_add(other.b)? })
    }

    /// `self - other`, or `None` when a coefficient does not fit.
    pub fn checked_sub(self, other: Eis) -> Option<Eis> {
        Some(Eis { a: self.a.checked_sub(other.a)?, b: self.b.checked_sub(other.b)? })
    }

    /// `(a1 + a2 w)(b1 + b2 w) = (a1 b1 - a2 b2) + (a1 b2 + a2 b1 - a2 b2) w`.
    ///
    /// `None` when a coefficient does not fit in `i64`, checked in `i128`.
    pub fn checked_mul(self, other: Eis) -> Option<Eis> {
        let (a1, a2) = (i128::from(self.a), i128::from(self.b));
        let (b1, b2) = (i128::from(other.a), i128::from(other.b));
        // Every step checked, and not only the conversion: two coefficients at the edge of
        // `i64` make `a1 b1 - a2 b2` overflow `i128` when the two products have opposite
        // signs, and a wrapped intermediate is the wrong answer this type exists to
        // refuse. The edge test below walks `i64::MAX`, `i64::MIN` and their halves.
        let p = a1.checked_mul(b1)?;
        let q = a2.checked_mul(b2)?;
        let real = p.checked_sub(q)?;
        let imag = a1.checked_mul(b2)?.checked_add(a2.checked_mul(b1)?)?.checked_sub(q)?;
        Some(Eis { a: i64::try_from(real).ok()?, b: i64::try_from(imag).ok()? })
    }

    /// The product without the widening to `i128`, exact when every coefficient of both
    /// factors is at most [`Eis::SMALL`] in magnitude.
    ///
    /// [`Eis::checked_mul`] is the general answer: it answers for a coefficient at the edge
    /// of `i64`, and it pays for that answer with four `i128` multiplies and two conversions
    /// back. A pass's projections are nowhere near that edge - the widest one this tree
    /// measures is under two hundred - and the mixer runs four of these at every pair of
    /// every head, so the widening is the whole cost of its inner loop.
    ///
    /// The caller checks the bound with [`Eis::SMALL`] over the stream it is about to read,
    /// and takes this path only when the check passed. It is a check and not a
    /// `debug_assert`, because a `debug_assert` is gone in the build where a wrap would
    /// happen.
    #[inline]
    pub fn mul_small(self, other: Eis) -> Eis {
        let (a1, a2) = (self.a, self.b);
        let (b1, b2) = (other.a, other.b);
        let q = a2 * b2;
        Eis { a: a1 * b1 - q, b: a1 * b2 + a2 * b1 - q }
    }

    /// The norm `a^2 - a b + b^2` in `i64`, exact when every coefficient is at most `2^26`.
    ///
    /// That is the size a score reaches when its factors were at most [`Eis::SMALL`]: four
    /// products of at most `3 * 2^24` are at most `2^26`, and a norm of that is at most
    /// `3 * 2^52`, five hundred times under `i64::MAX`.
    #[inline]
    pub fn norm_small(self) -> i64 {
        self.a * self.a - self.a * self.b + self.b * self.b
    }

    /// The conjugate `a + b w -> a + b w^2`, which is `(a - b) - b w`.
    ///
    /// `None` when a coefficient does not fit: `-i64::MIN` and `a - b` at the ends of
    /// the type are both past it.
    pub fn conj(self) -> Option<Eis> {
        Some(Eis { a: self.a.checked_sub(self.b)?, b: self.b.checked_neg()? })
    }

    /// The norm `a^2 - a b + b^2`, the product with the conjugate.
    ///
    /// A norm is a whole number and it is multiplicative, which is what the determinant
    /// test in `matmul` leans on. The arithmetic is the wide form's: at
    /// `(i64::MAX, i64::MIN)` the three terms are past `i128`, and a norm that does not
    /// fit is `None` rather than a wrapped number - the same rule the product follows.
    pub fn norm(self) -> Option<i64> {
        i64::try_from(self.norm_wide()?).ok()
    }

    /// `-self`, or `None` when a coefficient does not fit.
    pub fn checked_neg(self) -> Option<Eis> {
        Some(Eis { a: self.a.checked_neg()?, b: self.b.checked_neg()? })
    }

    /// Whether this element is one of the six units: `norm == 1`.
    ///
    /// A unit is an element with an inverse in the ring, and there are exactly six -
    /// `1`, `1 + w`, `w`, `-1`, `-1 - w`, `-w`. A norm that does not fit is not a unit:
    /// every unit is one of those six and their coefficients are small.
    pub fn is_unit(self) -> bool {
        self.norm() == Some(1)
    }

    /// `(1 + w)^k`: the rotation by `k*60` degrees.
    ///
    /// `(1 + w)^2` is `w`, so the powers run `1`, `1 + w`, `w`, `-1`, `-1 - w`, `-w`
    /// and then repeat: `k = 6` is `1`. The exponent is taken modulo six because the
    /// group has six elements, and every answer is exact, so this returns an element
    /// and not an `Option`.
    pub fn unit_pow(k: u32) -> Eis {
        match k % 6 {
            0 => Eis::ONE,
            1 => Eis::ROTOR,
            2 => Eis::W,
            3 => Eis::new(-1, 0),
            4 => Eis::new(-1, -1),
            _ => Eis::new(0, -1),
        }
    }

    /// `self * (1 + w)^k`: this element turned by `k*60` degrees about the origin.
    pub fn mul_by_unit(self, k: u32) -> Option<Eis> {
        self.checked_mul(Eis::unit_pow(k))
    }

    /// Turn every point of a stream in place, one coordinate pair at a time.
    ///
    /// The stream is read two coordinates to a point and each point is multiplied by
    /// `1 + w`, so every point keeps its norm: that is why the map is applied to pairs and
    /// not to each coordinate on its own, because a coordinate turned by itself is not a
    /// point of the ring and its size can grow without a bound.
    ///
    /// `None` at the first point whose product leaves `i64`. A stream of odd length leaves
    /// its last coordinate alone: a coordinate with no partner is not a point.
    pub fn turn_pairs(v: &mut [i64]) -> Option<()> {
        let mut c = 0;
        while c + 1 < v.len() {
            let z = Eis::new(v[c], v[c + 1]).mul_by_unit(1)?;
            v[c] = z.a;
            v[c + 1] = z.b;
            c += 2;
        }
        Some(())
    }

    /// Division with remainder: `self = q*d + r` with `norm(r) < norm(d)`.
    ///
    /// `None` when `d` is zero - there is no quotient - and when a quotient, a
    /// remainder or a norm does not fit the types, which is this file's rule for every
    /// operation rather than a wrap.
    ///
    /// The quotient is the nearest lattice point to `self/d`, rounded coefficient by
    /// coefficient. In the basis `1, w` that leaves the remainder inside the
    /// parallelogram spanned by half of each basis vector, whose farthest point is
    /// `sqrt(3)/2` away; less than one, so the remainder is strictly smaller than the
    /// divisor under the norm and the Euclidean step terminates.
    pub fn divmod(self, d: Eis) -> Option<(Eis, Eis)> {
        if d.a == 0 && d.b == 0 {
            return None;
        }
        // A divisor on the real axis, which is what the mixer always divides by: the sum of
        // weights is a norm and a norm is real. The general path then does work that
        // collapses - `self * conj(d)` is `(a c, b c)`, `norm(d)` is `c c`, and the two
        // quotients `u/n` are `a/c` and `b/c` - so it widens seven products to `i128` and
        // divides twice in that width for an answer two whole divisions give. The rounding
        // rule is the general one's and not an approximation of it: `round_div` asks
        // `2r >= d` of the remainder, and scaling both sides by `c` leaves that unchanged.
        if d.b == 0 && d.a > 0 {
            let c = d.a;
            let q = Eis { a: round_whole(self.a, c)?, b: round_whole(self.b, c)? };
            let product = Eis { a: q.a.checked_mul(c)?, b: q.b.checked_mul(c)? };
            let r = Eis {
                a: self.a.checked_sub(product.a)?,
                b: self.b.checked_sub(product.b)?,
            };
            return Some((q, r));
        }
        let n = d.norm_wide()?;
        let (a, b) = (i128::from(self.a), i128::from(self.b));
        let (c, e) = (i128::from(d.a), i128::from(d.b));
        // `self * conj(d)` is `u + v*w` and `norm(d)` is real, so the coefficients of
        // `self/d` in the basis `1, w` are `u/n` and `v/n`.
        let u = a
            .checked_mul(c)?
            .checked_sub(a.checked_mul(e)?)?
            .checked_add(b.checked_mul(e)?)?;
        let v = b.checked_mul(c)?.checked_sub(a.checked_mul(e)?)?;
        let q = Eis {
            a: i64::try_from(round_div(u, n)?).ok()?,
            b: i64::try_from(round_div(v, n)?).ok()?,
        };
        let product = q.checked_mul(d)?;
        let r = Eis {
            a: self.a.checked_sub(product.a)?,
            b: self.b.checked_sub(product.b)?,
        };
        Some((q, r))
    }

    /// The greatest common divisor, by the Euclidean step above.
    ///
    /// The result divides both arguments and every common divisor divides it, up to the
    /// six units: `d`, `d*w` and `d*(1 + w)` all divide the same elements and are all as
    /// great, so no equation picks one of them and this does not try. `gcd(0, 0)` is
    /// zero, which divides only itself and is what the loop returns without a step.
    pub fn gcd(self, other: Eis) -> Option<Eis> {
        let (mut a, mut b) = (self, other);
        while b.a != 0 || b.b != 0 {
            let (_, r) = a.divmod(b)?;
            a = b;
            b = r;
        }
        Some(a)
    }

    /// `a^2 - a b + b^2` in the wide type, which is where the norm is compared.
    ///
    /// [`Eis::norm`] narrows this to `i64`; the division needs the comparison and not
    /// the narrowed number, because a norm past `i64` is still a size and a divisor
    /// whose norm does not fit is still a divisor.
    fn norm_wide(self) -> Option<i128> {
        let (a, b) = (i128::from(self.a), i128::from(self.b));
        a.checked_mul(a)?
            .checked_sub(a.checked_mul(b)?)?
            .checked_add(b.checked_mul(b)?)
    }
    /// `(1 + w)^p`: the turn `p` sixtieths of a circle makes.
    ///
    /// `1 + w` is a sixth root of unity, `(1 + w)^6 = 1`, so `p` and `p + 6` are one turn
    /// and the answer is [`Eis::unit_pow`]'s table with the exponent taken modulo six.
    ///
    /// The turn was also written out here a second time, as square and multiply over that
    /// same six-element group: it read the exponent's bits to arrive at one of six answers
    /// the table already holds.
    ///
    /// It answers `Option` for the callers that read a turn as something that can fail, and
    /// it never is one: six elements, every one of them inside `i64`.
    pub fn pow_omega(p: u32) -> Option<Eis> {
        Some(Eis::unit_pow(p))
    }

}

/// `n / d` rounded to the nearest whole number, with `d` positive.
///
/// `div_euclid`/`rem_euclid` give a quotient and a remainder in `[0, d)` whatever the
/// sign of `n`, so the rounding is one comparison and no sign case: half or more rounds
/// up. The comparison is `r >= d - r` and not `2*r >= d` because `2*r` can leave the
/// type while `d - r` cannot.
/// The nearest whole number to `n/d` for a positive `d`, a remainder of exactly half
/// rounding up: [`round_div`]'s rule, in the width a real divisor needs.
fn round_whole(n: i64, d: i64) -> Option<i64> {
    let q = n.div_euclid(d);
    let r = n.checked_sub(q.checked_mul(d)?)?;
    if r >= d - r {
        q.checked_add(1)
    } else {
        Some(q)
    }
}

fn round_div(n: i128, d: i128) -> Option<i128> {
    let q = n.div_euclid(d);
    let r = n.rem_euclid(d);
    if r >= d - r {
        q.checked_add(1)
    } else {
        Some(q)
    }
}

#[cfg(test)]
mod tests_eis {
    use crate::hex::*;

    #[test]
    fn w_squared_is_minus_one_minus_w() {
        let w2 = Eis::W.checked_mul(Eis::W);
        assert_eq!(w2, Some(Eis::new(-1, -1)));
    }

    #[test]
    fn one_is_the_identity() {
        let x = Eis::new(-9, 4);
        assert_eq!(x.checked_mul(Eis::ONE), Some(x));
    }

    #[test]
    fn the_norm_is_multiplicative() {
        let x = Eis::new(3, -5);
        let y = Eis::new(-2, 7);
        let (nx, ny) = (x.norm(), y.norm());
        let nxy = x.checked_mul(y).and_then(Eis::norm);
        assert_eq!(nx.zip(ny).map(|(a, b)| a * b), nxy);
    }

    #[test]
    fn a_product_that_does_not_fit_is_none_and_not_a_wrapped_number() {
        let big = Eis::new(i64::MAX, i64::MAX);
        assert_eq!(big.checked_mul(big), None);
    }

    #[test]
    fn the_turn_has_order_six() {
        assert_eq!(
            Eis::W.checked_mul(Eis::W).and_then(|w2| w2.checked_mul(Eis::W)),
            Some(Eis::ONE),
            "w^3 is 1: the root itself has order three"
        );
        assert_eq!(Eis::ROTOR.checked_mul(Eis::ROTOR), Some(Eis::W), "(1 + w)^2 is w");
        let power = |k: u32| {
            let mut step = Some(Eis::ONE);
            for _ in 0..k {
                step = step.and_then(|t| t.checked_mul(Eis::ROTOR));
            }
            step
        };
        assert_eq!(power(3), Some(Eis::new(-1, 0)), "(1 + w)^3 is -1");
        assert_eq!(power(6), Some(Eis::ONE), "(1 + w)^6 is 1");
        assert_eq!(power(6), Some(Eis::unit_pow(6)));
    }

    #[test]
    fn the_units_are_the_six_and_nothing_else() {
        for a in -4i64..=4 {
            for b in -4i64..=4 {
                let z = Eis::new(a, b);
                let expected = matches!(
                    (a, b),
                    (1, 0) | (1, 1) | (0, 1) | (-1, 0) | (-1, -1) | (0, -1)
                );
                assert_eq!(z.is_unit(), expected, "{z:?}");
            }
        }
        assert!(Eis::ROTOR.is_unit());
        assert!(Eis::W.is_unit());
        assert!(!Eis::ZERO.is_unit());
        assert!(!Eis::new(2, 0).is_unit());
    }

    #[test]
    fn a_turn_keeps_the_norm_and_six_turns_are_one_turn_of_360() {
        let z = Eis::new(5, -3);
        assert_eq!(z.mul_by_unit(0), Some(z), "the identity is no turn");
        assert_eq!(
            z.mul_by_unit(1),
            z.checked_mul(Eis::ROTOR),
            "a turn is a multiplication by the rotor"
        );
        let mut turned = Some(z);
        for _ in 0..6 {
            turned = turned.and_then(|t| t.mul_by_unit(1));
        }
        assert_eq!(turned, Some(z), "six turns of 60 degrees are one turn of 360");
        assert_eq!(
            z.mul_by_unit(2).and_then(|t| t.mul_by_unit(4)),
            Some(z),
            "four turns undo two"
        );
        for k in 0..6u32 {
            assert_eq!(z.mul_by_unit(k).and_then(Eis::norm), z.norm(), "a turn keeps the norm, at k = {k}");
        }
    }

    #[test]
    fn a_gcd_divides_both_arguments() {
        for a in -6i64..=6 {
            for b in -6i64..=6 {
                for c in -6i64..=6 {
                    for d in -6i64..=6 {
                        let (z, w) = (Eis::new(a, b), Eis::new(c, d));
                        let found = z.gcd(w);
                        assert!(found.is_some(), "gcd({z:?}, {w:?}) was refused");
                        let g = found.unwrap_or(Eis::ZERO);
                        if g.a == 0 && g.b == 0 {
                            assert!(
                                z.a == 0 && z.b == 0 && w.a == 0 && w.b == 0,
                                "only gcd(0, 0) is zero"
                            );
                            continue;
                        }
                        for argument in [z, w] {
                            let quotient = argument.divmod(g);
                            assert!(quotient.is_some(), "{g:?} divides {argument:?}");
                            assert!(
                                quotient.is_some_and(|(_, r)| r.a == 0 && r.b == 0),
                                "{g:?} divides {argument:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn addition_subtraction_and_conjugation_refuse_what_does_not_fit() {
        assert_eq!(Eis::new(3, -4).checked_add(Eis::new(-1, 4)), Some(Eis::new(2, 0)));
        assert_eq!(Eis::new(3, -4).checked_sub(Eis::new(3, -4)), Some(Eis::ZERO));
        assert_eq!(Eis::new(3, -4).conj(), Some(Eis::new(7, 4)));
        assert_eq!(
            Eis::new(3, -4).conj().and_then(|c| c.conj()),
            Some(Eis::new(3, -4)),
            "conj twice is the element"
        );
        assert_eq!(Eis::new(i64::MAX, 0).checked_add(Eis::ONE), None, "a sum that does not fit");
        assert_eq!(Eis::new(i64::MIN, 0).checked_sub(Eis::ONE), None, "a difference that does not fit");
        assert_eq!(Eis::new(0, i64::MIN).conj(), None, "negating i64::MIN does not fit");
        assert_eq!(Eis::new(i64::MIN, 0).conj(), Some(Eis::new(i64::MIN, 0)), "b = 0 negates to itself");
        assert_eq!(Eis::new(i64::MAX, i64::MIN).conj(), None, "a - b does not fit");
    }

    /// The norm's own overflow: three squares of `i64::MAX` are past `i128`, so the
    /// wide form refuses and the narrowed one follows it instead of wrapping.
    #[test]
    fn a_norm_that_does_not_fit_is_none() {
        assert_eq!(Eis::new(i64::MAX, i64::MIN).norm(), None);
        assert_eq!(Eis::new(i64::MAX, i64::MIN).norm_wide(), None);
        assert_eq!(
            Eis::new(i64::MAX, 0).norm(),
            None,
            "one square of i64::MAX is past i64, so the narrowed norm is None"
        );
        assert_eq!(
            Eis::new(i64::MAX, 0).norm_wide(),
            Some(85070591730234615847396907784232501249),
            "and it does fit the wide type, which is why the division compares there"
        );
        assert!(!Eis::new(i64::MAX, i64::MIN).is_unit());
        assert_eq!(Eis::new(i64::MAX, 0).divmod(Eis::new(2, 0)), None);
        assert_eq!(Eis::new(i64::MIN, 0).checked_neg(), None);
    }


}



// ------------------------------------------------ folded from cell.rs
// A cell that computes: the points it saw, the polynomial through them, and the average.


// ------------------------------------------------ folded from cell_contract.rs
// The cell's contract, and the harness that tests one against it.
//
// A cell is a pure function of a fixed width, and every cell carries what it can promise.
// The contract is three things and no more: the input has a fixed number of bits, the output
// has a fixed number of bits, and the same input always gives the same output. That is enough
// to compose two cells and enough to test one, and it says nothing about what is inside.
//
// WHAT IS INSIDE IS A RULE, NOT A TYPE. A cell's identity is its `CellRow`: a kind, a table, a
// rule and a range of edges. The rule's arithmetic and the rule's promise live in
// `sigha_base::cell_rule`, one table both this crate and any other can read, so a crate that
// holds rows runs them through the same code instead of keeping a second copy of the
// arithmetic behind a trait. `Cell`, `Adder8`, `Multiplier8` and `Quantised8` were that second
// copy; what is left here is the harness that tests a rule and the composition that joins two.
//
// What is inside changes what a test can mean. A rule built from gates can be tested to the
// end of its input space, and then its test is a proof. A rule built from something learned
// can only be sampled, and then its test is evidence with a rate attached. The harness keeps
// the two apart on purpose: a proof and a rate are not the same kind of claim, and a
// composition that contains one measured rule cannot promise more than the rate.

pub use sigha_base::cell_rule::{run, spec, Guarantee, Measurement, RuleSpec, ADD8, MUL8, QUANTISED8};

/// What a run of tests found.
pub struct Report {
    pub name: &'static str,
    pub tested: u64,
    pub space: u64,
    pub mismatches: u64,
    pub outputs: Vec<bool>,
}

impl Report {
    /// The share of the input space the tests actually walked.
    pub fn coverage(&self) -> f64 {
        self.tested as f64 / self.space as f64
    }

    /// The share of the answers that matched the specification.
    pub fn accuracy(&self) -> f64 {
        if self.tested == 0 { 0.0 } else { 1.0 - self.mismatches as f64 / self.tested as f64 }
    }
}

/// Test a rule against a specification, over the whole input space when it is small enough and
/// over a sample when it is not.
///
/// A rule number no rule answers to is refused rather than tested: a row that names nothing is
/// a row that cannot be run, and a report about it would be a report about nothing.
pub fn check(rule: u8, specification: &dyn Fn(u64) -> u64, sample: Option<u64>) -> Report {
    let stated = spec(rule).expect("a rule number with no specification");
    let space = 1u64 << stated.input_bits;
    let tested = sample.unwrap_or(space).min(space);
    let outputs = vec![false; 1usize << stated.output_bits];
    let mut report = Report { name: stated.name, tested, space, mismatches: 0, outputs };
    let mut state = 0x243f_6a88_85a3_08d3u64;
    for at in 0..tested {
        let input = if tested == space {
            at
        } else {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % space
        };
        let answer = run(rule, input).expect("the rule ran when it was tested");
        if answer != specification(input) {
            report.mismatches += 1;
        }
        let last = report.outputs.len() - 1;
        report.outputs[(answer as usize) & last] = true;
    }
    report
}


#[cfg(test)]
mod tests_cell_contract {
    use crate::hex::*;

    #[test]
    fn the_adder_is_exact_over_its_whole_space() {
        let report = check(ADD8, &|input| (input & 0xff) + ((input >> 8) & 0xff), None);
        assert_eq!(report.tested, 65_536);
        assert_eq!(report.mismatches, 0);
        assert_eq!(report.coverage(), 1.0);
        assert_eq!(report.accuracy(), 1.0);
        assert!(spec(ADD8).expect("stated").guarantee.is_exact());
    }

    #[test]
    fn the_multiplier_is_exact_over_its_whole_space() {
        let report = check(MUL8, &|input| (input & 0xff) * ((input >> 8) & 0xff), None);
        assert_eq!(report.tested, 65_536);
        assert_eq!(report.mismatches, 0);
        assert_eq!(report.coverage(), 1.0);
    }

    #[test]
    fn the_quantised_rule_is_wrong_and_the_harness_says_how_wrong() {
        let report = check(QUANTISED8, &|input| (input & 0xff) * ((input >> 8) & 0xff), None);
        assert_eq!(report.tested, 65_536);
        assert!(report.mismatches > 0);
        assert!(report.accuracy() < 1.0);
        assert!(!spec(QUANTISED8).expect("stated").guarantee.is_exact());
        println!(
            "quantised rule: {} of {} right = {:.4}%",
            report.tested - report.mismatches,
            report.tested,
            100.0 * report.accuracy()
        );
    }

    #[test]
    fn a_sampled_test_covers_only_what_it_walked() {
        let report = check(MUL8, &|input| (input & 0xff) * ((input >> 8) & 0xff), Some(1024));
        assert_eq!(report.tested, 1_024);
        assert_eq!(report.coverage(), 1_024.0 / 65_536.0);
    }


    /// A rule nobody measured says so, and a pair with an unmeasured side has no rate either.
    #[test]
    fn an_unmeasured_rule_does_not_report_zero() {
        let stated = spec(sigha_base::cell_rule::LAGRANGE).expect("stated").guarantee;
        assert_eq!(stated.accuracy(), None, "not measured is None, not a rate of zero");
        assert_eq!(stated.cases(), None);
        let exact = spec(ADD8).expect("stated").guarantee;
        for pair in [(stated, exact), (exact, stated)] {
            let guarantee = Guarantee::composed(&pair.0, &pair.1);
            assert_eq!(guarantee.accuracy(), None, "one unmeasured side, no rate for the pair");
            assert_eq!(guarantee.cases(), None);
        }
    }

    #[test]
    fn a_rule_gives_the_same_answer_twice() {
        for input in [0u64, 1, 255, 256, 4_096, 65_535] {
            assert_eq!(run(ADD8, input), run(ADD8, input));
            assert_eq!(run(MUL8, input), run(MUL8, input));
        }
    }
}


// ------------------------------------------------ folded from ratio.rs
// The ratio a policy update reads, as a pair, with a band that is checked and not assumed.
//
// `pi_theta(z) / pi_ref(z)` is `(w_z / W) / (r_z / R)`, and the engine has no division. So it is
// kept as a pair `num/den` - `num = w_z * R`, `den = W * r_z` - and every question asked of it
// (which of two is larger, is it inside a band) is answered by comparing products. Nothing here
// divides and nothing here is negative: a count is a count.
//
// # There is no reduction
//
// `num/den` is not put in lowest terms. Reducing needs a remainder, a remainder is a division,
// and the forward path's rule is that every operation is one the algebra has. Two pairs that are
// equal as numbers are not equal as pairs, so [`crate::ratio::Share::same`] compares by product and never by
// field.
//
// # The band is the leash, and it is rational because a bit is too coarse
//
// `|log2(pi/pi_ref)| <= L` for every symbol bounds the divergence outright:
// `KL = sum pi log2(pi/pi_ref) <= L * sum pi = L`. A clamp enforces it exactly, where a sum of
// squares cannot be formed at all.
//
// `L` has to be fractional. A whole bit is `0.69` nats, and a per-update budget is
// `0.01` to `0.1` nats, so an integer band's first usable step is thirty times too loose. The
// band is therefore a pair `Band { num, den }` with `num >= den`, standing for `R = num/den`,
// and the band is `1/R ..= R`. The table below is the one a policy step usually wants, and
// `the_budget_table` checks every row of it:
//
// ```text
// budget (nats)  bits     R         pair            a symbol moves at most
// 0.005          0.0072   1.005013  (65865, 65536)  0.5%
// 0.01           0.0144   1.010050  (66195, 65536)  1.0%
// 0.02           0.0289   1.020201  (66860, 65536)  2.0%
// 0.05           0.0721   1.051271  (68896, 65536)  5.1%
// 0.10           0.1443   1.105171  (72428, 65536)  10.5%
// ```
//
// # The width, counted
//
// With `B` bits in a weight (`w_z, r_z < 2^B`) and `N` symbols in the support
// (`W, R < N * 2^B`), a side of the pair is under `2^(2B + log2 N)`, and the band test forms
// `den * band.den` on top of that. So it fits `u128` while
//
// ```text
// 2B + ceil(log2 N) + bits(band.den) + L <= 127
// ```
//
// With `B = 48`, `N = 256` and a band held at `2^16`, that leaves `L <= 7` bits: a factor of 128
// a symbol, which is forty times the widest budget in the table. `the_width_at_the_boundary`
// walks it rather than arguing it.


// ------------------------------------------------ folded from pattern.rs
// The model: a state in the Eisenstein ring, a pattern in bits, and a readout that is a match
// or a fallback.
//
// [`crate::pattern::Pass`] folds a window into a pattern, [`crate::pattern::PatternTable`] counts the
// byte that followed it, and [`crate::pattern::pattern_measure`] says how often the table is right on a
// held-out text.
//
// The state is three Eisenstein coordinates - six numbers - each folded on its own, and the
// pattern is all six: twelve bits a coordinate, thirty-six bits.
//
// The six ops the state used to run are an identity and not a stack. `s + s·w2·w3` is
// `s·(1 + w2·w3)`, and the same again with `w4·w5`, so a coordinate closes with two factors
// and one product instead of six steps.


const WIDTH: usize = 16;
/// The most coordinates the state can hold: twelve bits a coordinate, and a `u64` key.
const COORDINATES: usize = 5;
/// How many windows the lane pass takes at once.
pub const PATTERN_LANES: usize = 4;
/// How many buckets the index spreads the keys over: the key's top twelve bits.
pub const PATTERN_BUCKETS: usize = 1 << 12;
/// The odd constant the mixed bucket multiplies a key by before it takes the top bits.
const MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// Which bucket a key lands in: its top twelve bits, or the top twelve of a mixed key.
fn bucket_of(key: u64, mix: bool) -> usize {
    // the key is thirty-six bits, so its own top twelve are a shift of twenty-four; a mixed key
    // is a full word, and its top twelve are a shift of fifty-two
    // a key wider than the thirty-six bits of the pass is a state a layer wrote, and its own
    // bits are not the pass's, so it is mixed into a bucket like a full word
    let word = if mix || key >> 36 != 0 { key.wrapping_mul(MIX) >> 52 } else { key >> 24 };
    usize::try_from(word).expect("fits")
}

/// The pattern_fold: the state back into the box, modulo sixty-one.
///
/// Sixty-one is prime, so the ring it leaves has no zero divisors and a multiplication cannot
/// collapse two states onto one the way sixty-three's did. The remainder comes back centred, in
/// `-30 ..= 30`, which the six-bit box holds without clipping.
pub(crate) fn settle(p: Eis) -> Eis {
    p.divmod(Eis::new(61, 0)).map(|(_, r)| r).unwrap_or(p)
}

/// Six bits a number, two numbers a coordinate: the coordinate's own pattern.
pub(crate) fn pattern(st: &Eis) -> u64 {
    let bits = |x: i64| ((x + 32).clamp(0, 63) as u64) & 0x3f;
    bits(st.a) | bits(st.b) << 6
}

/// What the identity leaves of the six ops: two factors, and a state that is their product.
///
/// `s + s·(w2·w3)` is `s·(1 + w2·w3)`, and then `s + s·(w4·w5)` is `s·(1 + w4·w5)`. So the six
/// ops are one product, and the state never climbs a stack to get there.
#[derive(Clone, Copy, Debug)]
struct Closure {
    first: Eis,
    second: Eis,
}

impl Closure {
    /// The closure of one coordinate's weights, with the one degenerate pair refused.
    ///
    /// `1 + w4·w5` is zero exactly when `w4·w5` is minus one, and then the closure sends every
    /// state to zero: the coordinate would have nothing to say. The identity is what makes that
    /// case visible, so it is refused here instead of showing up as a dead coordinate later.
    fn new(weights: &[Eis; 6], one: Eis) -> Self {
        let first = weights[2].checked_mul(weights[3]).expect("fits");
        let second = weights[4].checked_mul(weights[5]).expect("fits");
        Self {
            first: settle(first.checked_add(one).expect("fits")),
            second: settle(second.checked_add(one).expect("fits")),
        }
    }

    /// Whether the closure sends every state to zero, which is a coordinate with nothing to say.
    fn collapses(&self) -> bool {
        self.first == Eis::ZERO || self.second == Eis::ZERO
    }

    /// The state the closure leaves: one product, and one pattern_fold back into the box at the end.
    fn close(&self, s: Eis) -> Eis {
        let first = s.checked_mul(self.first).expect("fits");
        settle(first.checked_mul(self.second).expect("fits"))
    }
}

/// `value` times a signed power of two: a shift, and a sign, and no multiply.
fn shift(value: i64, weight: i64) -> i64 {
    let magnitude = value << weight.unsigned_abs().trailing_zeros();
    if weight < 0 { -magnitude } else { magnitude }
}

/// `a` times a weight whose two coefficients are signed powers of two: shifts and sums.
fn mul_shift(a: Eis, weight: Eis) -> Eis {
    Eis {
        a: shift(a.a, weight.a).wrapping_sub(shift(a.b, weight.b)),
        b: shift(a.a, weight.b).wrapping_add(shift(a.b, weight.a)).wrapping_sub(shift(a.b, weight.b)),
    }
}

/// One coordinate's pattern_fold: the window's addresses times its own positions, summed raw.
///
/// The modulus is a homomorphism of both the sum and the product, so settling after every token
/// and settling once at the end answer the same number. The raw sum is kept here and settled
/// once by the closure.
fn fold(tokens: &[u32], addr: &[Eis], pos: &[Eis]) -> Eis {
    let mut s = Eis::ZERO;
    for (i, &t) in tokens.iter().enumerate() {
        let term = addr[usize::try_from(t).expect("byte")].checked_mul(pos[i]).expect("fits");
        s = s.checked_add(term).expect("fits");
    }
    s
}

/// The tables and the two closure weights of each coordinate, as a measurement takes them.
pub type Parts = (Vec<Vec<Eis>>, Vec<Vec<Eis>>, Vec<(Eis, Eis)>);

/// The pass: an address table, a position table and a closure a coordinate. The same seed every
/// time, so two runs of the same text give the same patterns.
pub struct Pass {
    addr: Vec<Vec<Eis>>,
    pos: Vec<Vec<Eis>>,
    closures: Vec<Closure>,
    shifts: bool,
    clipped_numbers: Cell<usize>,
    clipped_windows: Cell<usize>,
}

impl Pass {
    /// The pass with `coordinates` coordinates in its state.
    pub fn new(coordinates: usize) -> Self {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % 63) as i64 - 31
        };
        let mut draw = || Eis::new(next(), next());
        let grid: Vec<Eis> =
            (0..256i64).map(|i| Eis::new((i / 16 - 8) * 4, (i % 16 - 8) * 4)).collect();
        let mut addr: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut pos: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut closures: Vec<Closure> = Vec::with_capacity(coordinates);
        for j in 0..coordinates {
            addr.push(if j == 0 { grid.clone() } else { (0..256).map(|_| draw()).collect() });
            pos.push((0..WIDTH * 2).map(|_| draw()).collect());
            let mut weights = [draw(), draw(), draw(), draw(), draw(), draw()];
            let mut closure = Closure::new(&weights, Eis::ONE);
            while closure.collapses() {
                weights[5] = draw();
                closure = Closure::new(&weights, Eis::ONE);
            }
            closures.push(closure);
        }
        Self {
            addr,
            pos,
            closures,
            shifts: false,
            clipped_numbers: Cell::new(0),
            clipped_windows: Cell::new(0),
        }
    }

    /// One coordinate's state, computed from both ends of the window and met in the middle.
    ///
    /// The fold is a sum, so it splits: the first half and the second half are folded on their
    /// own and added front to back and back to front. The two answers must be the same state -
    /// a debug assert says so, and it is a check on this file rather than on the text, because
    /// the arithmetic is exact and the two directions cannot part.
    fn meet(&self, tokens: &[u32], coordinate: usize) -> Eis {
        let mid = tokens.len() / 2;
        let front = self.fold(&tokens[..mid], coordinate, 0);
        let back = self.fold(&tokens[mid..], coordinate, mid);
        let closure = self.closures[coordinate];
        let there = self.close(closure, front.checked_add(back).expect("fits"));
        let and_back = self.close(closure, back.checked_add(front).expect("fits"));
        debug_assert_eq!(there, and_back, "the two directions of a window must meet");
        there
    }

    /// The pass with room for a window of `window` bytes, so a ladder may read longer than the
    /// sixteen the pass was drawn for. The seed and the order of the draws are the same, but a
    /// longer position table takes more of them, so this pass is its own pass.
    pub fn wide(coordinates: usize, window: usize) -> Self {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as i64
        };
        let mut signed_power = || {
            let bits = next();
            let sign = if bits & 1 == 0 { 1 } else { -1 };
            let exponent = u32::try_from((bits >> 1) % 6).expect("six exponents");
            sign * (1i64 << exponent)
        };
        let mut draw = || Eis::new(signed_power(), signed_power());
        let grid: Vec<Eis> = (0..256i64)
            .map(|i| {
                let a = (1i64 << ((i / 16) % 6)) * if (i / 16) % 2 == 0 { 1 } else { -1 };
                let b = (1i64 << ((i % 16) % 6)) * if (i % 16) % 2 == 0 { 1 } else { -1 };
                Eis::new(a, b)
            })
            .collect();
        let mut addr: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut pos: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut closures: Vec<Closure> = Vec::with_capacity(coordinates);
        for j in 0..coordinates {
            addr.push(if j == 0 { grid.clone() } else { (0..256).map(|_| draw()).collect() });
            pos.push((0..window).map(|_| draw()).collect());
            let mut closure = Closure { first: draw(), second: draw() };
            while closure.collapses() {
                closure = Closure { first: draw(), second: draw() };
            }
            closures.push(closure);
        }
        Self { addr, pos, closures, shifts: true, clipped_numbers: Cell::new(0), clipped_windows: Cell::new(0) }
    }

    /// The pass with every weight a signed power of two, so its arithmetic is shifts and sums.
    ///
    /// A weight that is a power of two multiplies by a shift, and a sum of shifted numbers is a
    /// sum: the pass keeps no product of two arbitrary numbers anywhere. The address grid and the
    /// closure are drawn the same way, so the whole pass is a shift and an add a token.
    pub fn binary(coordinates: usize) -> Self {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as i64
        };
        let mut signed_power = || {
            let bits = next();
            let sign = if bits & 1 == 0 { 1 } else { -1 };
            let exponent = u32::try_from((bits >> 1) % 6).expect("six exponents");
            sign * (1i64 << exponent)
        };
        let mut draw = || Eis::new(signed_power(), signed_power());
        let grid: Vec<Eis> = (0..256i64)
            .map(|i| {
                let a = (1i64 << ((i / 16) % 6)) * if (i / 16) % 2 == 0 { 1 } else { -1 };
                let b = (1i64 << ((i % 16) % 6)) * if (i % 16) % 2 == 0 { 1 } else { -1 };
                Eis::new(a, b)
            })
            .collect();
        let mut addr: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut pos: Vec<Vec<Eis>> = Vec::with_capacity(coordinates);
        let mut closures: Vec<Closure> = Vec::with_capacity(coordinates);
        for j in 0..coordinates {
            addr.push(if j == 0 { grid.clone() } else { (0..256).map(|_| draw()).collect() });
            pos.push((0..WIDTH * 2).map(|_| draw()).collect());
            let mut closure = Closure { first: draw(), second: draw() };
            while closure.collapses() {
                closure = Closure { first: draw(), second: draw() };
            }
            closures.push(closure);
        }
        Self {
            addr,
            pos,
            closures,
            shifts: true,
            clipped_numbers: Cell::new(0),
            clipped_windows: Cell::new(0),
        }
    }

    /// The same power-of-two weights, multiplied rather than shifted: the measurement that says
    /// what the shift is worth.
    pub fn binary_multiply(coordinates: usize) -> Self {
        Self { shifts: false, ..Self::binary(coordinates) }
    }

    /// Whether every weight in the pass is a signed power of two, which is what makes its
    /// arithmetic shifts and sums instead of products.
    pub fn weights_are_powers_of_two(&self) -> bool {
        let power = |value: i64| value != 0 && value.unsigned_abs().is_power_of_two();
        self.addr.iter().flatten().chain(self.pos.iter().flatten()).all(|e| power(e.a) && power(e.b))
            && self.closures.iter().all(|c| power(c.first.a) && power(c.first.b) && power(c.second.a) && power(c.second.b))
    }

    /// The tables and closures, so a measurement can rebuild this pass as a circuit.
    pub fn parts(&self) -> Parts {
        (self.addr.clone(), self.pos.clone(), self.closures.iter().map(|c| (c.first, c.second)).collect())
    }

    /// The pattern of a state a caller has already summed.
    pub fn pattern_from_states(&self, states: &[Eis]) -> u64 {
        let mut out = 0u64;
        for (coordinate, sum) in states.iter().enumerate().take(self.closures.len().min(COORDINATES)) {
            let st = self.close(self.closures[coordinate], *sum);
            out |= pattern(&st) << (12 * coordinate as u32);
        }
        out
    }

    /// The pattern of a window whose positions start at `offset`, so a long window carries the
    /// shorter ones at its end.
    pub fn pattern_at(&self, tokens: &[u32], offset: usize) -> u64 {
        let mut out = 0u64;
        for coordinate in 0..self.closures.len().min(COORDINATES) {
            let mut sum = Eis::ZERO;
            for (i, &t) in tokens.iter().enumerate() {
                let term = self.term(coordinate, usize::try_from(t).expect("byte"), offset + i);
                sum = sum.checked_add(term).expect("fits");
            }
            let st = self.close(self.closures[coordinate], sum);
            out |= pattern(&st) << (12 * coordinate as u32);
        }
        out
    }

    /// The running pattern_fold of a window, one entry a prefix: `sums[i]` is the pattern_fold of `tokens[..i]`.
    ///
    /// The fold is a sum, so a suffix's pattern_fold is the whole minus the prefix before it, and every
    /// length of a window comes out of one pass.
    pub fn prefix_folds(&self, tokens: &[u32], coordinate: usize) -> Vec<Eis> {
        let mut sums = Vec::with_capacity(tokens.len() + 1);
        let mut running = Eis::ZERO;
        sums.push(running);
        for (i, &t) in tokens.iter().enumerate() {
            let term = self.term(coordinate, usize::try_from(t).expect("byte"), i);
            running = running.checked_add(term).expect("fits");
            sums.push(running);
        }
        sums
    }

    /// The running folds of every coordinate, at the offsets the ladder asks for, in one pass.
    pub fn prefix_all(&self, tokens: &[u32], lengths: &[usize]) -> Prefix {
        let whole = tokens.len().min(MAX_WINDOW);
        let mut prefix = Prefix { sums: [[Eis::ZERO; MAX_LEVELS + 1]; COORDINATES], at: [0; MAX_LEVELS + 1], count: 1 };
        prefix.at[0] = whole;
        for length in lengths.iter().take(MAX_LEVELS) {
            prefix.at[prefix.count] = whole - (*length).min(whole);
            prefix.count += 1;
        }
        for coordinate in 0..self.closures.len().min(COORDINATES) {
            let mut running = Eis::ZERO;
            for (i, &t) in tokens.iter().take(whole).enumerate() {
                let term = self.term(coordinate, usize::try_from(t).expect("byte"), i);
                running = running.checked_add(term).expect("fits");
                for slot in 0..prefix.count {
                    if prefix.at[slot] == i + 1 {
                        prefix.sums[coordinate][slot] = running;
                    }
                }
            }
        }
        prefix
    }

    /// The pattern of the level whose start the prefix holds at `slot`.
    pub fn pattern_of_level(&self, prefix: &Prefix, slot: usize) -> u64 {
        let mut out = 0u64;
        for coordinate in 0..self.closures.len().min(COORDINATES) {
            let whole = prefix.sums[coordinate][0];
            let before = prefix.sums[coordinate][slot + 1];
            let sum = whole.checked_sub(before).expect("fits");
            let st = self.close(self.closures[coordinate], sum);
            out |= pattern(&st) << (12 * coordinate as u32);
        }
        out
    }

    /// The pattern of a suffix of a window from its running folds: the whole less the prefix.
    pub fn pattern_suffix(&self, sums: &[Vec<Eis>], length: usize) -> u64 {
        let whole = sums.first().map_or(0, Vec::len).saturating_sub(1);
        let mut out = 0u64;
        for (coordinate, running) in sums.iter().enumerate().take(self.closures.len().min(COORDINATES)) {
            let total = running[whole];
            let before = running[whole - length];
            let sum = total.checked_sub(before).expect("fits");
            let st = self.close(self.closures[coordinate], sum);
            out |= pattern(&st) << (12 * coordinate as u32);
        }
        out
    }

    /// One token's term: the address times the position, shifted when the weights are powers of
    /// two and multiplied when they are not.
    fn term(&self, coordinate: usize, token: usize, i: usize) -> Eis {
        let address = self.addr[coordinate][token];
        let position = self.pos[coordinate][i];
        if self.shifts {
            mul_shift(address, position)
        } else {
            address.checked_mul(position).expect("fits")
        }
    }

    /// One coordinate's pattern_fold over a run of tokens, starting at `offset`.
    fn fold(&self, tokens: &[u32], coordinate: usize, offset: usize) -> Eis {
        let mut sum = Eis::ZERO;
        for (i, &t) in tokens.iter().enumerate() {
            let term = self.term(coordinate, usize::try_from(t).expect("byte"), offset + i);
            sum = sum.checked_add(term).expect("fits");
        }
        sum
    }

    /// The closure, shifted or multiplied.
    fn close(&self, closure: Closure, state: Eis) -> Eis {
        if self.shifts {
            settle(mul_shift(mul_shift(state, closure.first), closure.second))
        } else {
            closure.close(state)
        }
    }

    /// Each coordinate's state, settled, for a measurement that wants the numbers themselves.
    pub fn states(&self, tokens: &[u32]) -> Vec<(i64, i64)> {
        (0..self.closures.len().min(COORDINATES))
            .map(|coordinate| {
                let st = self.meet(tokens, coordinate);
                (st.a, st.b)
            })
            .collect()
    }

    /// The raw state a coordinate carries before the modulus, for a measurement of the bound.
    pub fn raw(&self, tokens: &[u32], coordinate: usize) -> (i64, i64) {
        let mid = tokens.len() / 2;
        let addr = &self.addr[coordinate];
        let pos = &self.pos[coordinate];
        let front = fold(&tokens[..mid], addr, &pos[..mid]);
        let back = fold(&tokens[mid..], addr, &pos[mid..]);
        let sum = front.checked_add(back).expect("fits");
        let first = sum.checked_mul(self.closures[coordinate].first).expect("fits");
        let raw = first.checked_mul(self.closures[coordinate].second).expect("fits");
        (raw.a, raw.b)
    }

    /// The pattern a window folds to: every coordinate's twelve bits, side by side.
    pub fn pattern(&self, tokens: &[u32]) -> u64 {
        let mut out = 0u64;
        let mut clipped = false;
        for coordinate in 0..self.closures.len().min(COORDINATES) {
            let st = self.meet(tokens, coordinate);
            for x in [st.a, st.b] {
                if !(-31..=31).contains(&x) {
                    self.clipped_numbers.set(self.clipped_numbers.get() + 1);
                    clipped = true;
                }
            }
            out |= pattern(&st) << (12 * coordinate as u32);
        }
        if clipped {
            self.clipped_windows.set(self.clipped_windows.get() + 1);
        }
        out
    }

    /// Four windows at once: the lanes sit side by side, so one instruction can take four.
    pub fn pattern_lanes(&self, windows: &[[u32; WIDTH]; PATTERN_LANES]) -> [u64; PATTERN_LANES] {
        let mut out = [0u64; PATTERN_LANES];
        for coordinate in 0..self.closures.len().min(COORDINATES) {
            let mut state = [Eis::ZERO; PATTERN_LANES];
            for i in 0..WIDTH {
                for (lane, window) in windows.iter().enumerate() {
                    let t = usize::try_from(window[i]).expect("byte");
                    let term = self.term(coordinate, t, i);
                    state[lane] = state[lane].checked_add(term).expect("fits");
                }
            }
            for (lane, st) in state.iter().enumerate() {
                out[lane] |= pattern(&self.close(self.closures[coordinate], *st)) << (12 * coordinate as u32);
            }
        }
        out
    }

    /// Each coordinate's twelve bits on its own, for a measurement that mixes them itself.
    pub fn lanes(&self, tokens: &[u32]) -> Vec<u64> {
        (0..self.closures.len().min(COORDINATES))
            .map(|coordinate| pattern(&self.meet(tokens, coordinate)))
            .collect()
    }

    /// The numbers the six-bit box clipped.
    pub fn counts(&self) -> (usize, usize) {
        (self.clipped_numbers.get(), self.clipped_windows.get())
    }
}


/// The longest window the pass folds, and the room a prefix of one takes.
pub const MAX_WINDOW: usize = 128;

/// The running folds of a window at the points a ladder needs, a coordinate a row.
pub struct Prefix {
    sums: [[Eis; MAX_LEVELS + 1]; COORDINATES],
    at: [usize; MAX_LEVELS + 1],
    count: usize,
}

/// The most lengths a ladder may hold.
pub const MAX_LEVELS: usize = 8;

/// Where an answer came from: the window length that gave it, or zero for the general majority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatternLevel {
    /// The window length whose table answered, and zero when none did.
    pub length: usize,
    /// The key that answered, and zero for the majority.
    pub key: u64,
    /// The cell's observations, and zero for the majority.
    pub cell: u16,
    /// The count behind the byte.
    pub top: u16,
}


/// The table: the keys sorted, the counters flat, and a bucket a twelfth of the key.
///
/// A counter is one `u16`: the byte in the low eight bits, the count in the high eight. A cell
/// is a run of counters, and its run is `offsets[i] .. offsets[i + 1]`. The buckets are the
/// key's top twelve bits, so a read lands in one bucket and binary-searches inside it.
#[derive(Default)]
pub struct PatternTable {
    buckets: Vec<u32>,
    keys: Vec<u64>,
    offsets: Vec<u32>,
    slots: Vec<u16>,
    saturated: usize,
    mix: bool,
}

impl PatternTable {
    /// Build the table from the pairs a text gives: one pair a window, bucketed by the key.
    pub fn build(pairs: Vec<(u64, u8)>) -> Self {
        Self::build_with(pairs, false)
    }

    /// The same table, bucketed by a mixed key: the top twelve bits of the key times an odd
    /// constant, so a key whose own top bits repeat lands somewhere else.
    pub fn build_mixed(pairs: Vec<(u64, u8)>) -> Self {
        Self::build_with(pairs, true)
    }

    fn build_with(mut pairs: Vec<(u64, u8)>, mix: bool) -> Self {
        pairs.sort_by_key(|p| (bucket_of(p.0, mix), p.0));
        let mut keys: Vec<u64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::new();
        let mut slots: Vec<u16> = Vec::new();
        let mut saturated = 0usize;
        let mut i = 0;
        while i < pairs.len() {
            let key = pairs[i].0;
            let mut run: Vec<(u8, u16)> = Vec::new();
            let mut j = i;
            while j < pairs.len() && pairs[j].0 == key {
                let byte = pairs[j].1;
                match run.iter_mut().find(|e| e.0 == byte) {
                    Some(e) => {
                        if e.1 == 255 {
                            saturated += 1;
                        } else {
                            e.1 += 1;
                        }
                    }
                    None => run.push((byte, 1)),
                }
                j += 1;
            }
            keys.push(key);
            offsets.push(slots.len() as u32);
            for (byte, count) in run {
                slots.push(count << 8 | u16::from(byte));
            }
            i = j;
        }
        offsets.push(slots.len() as u32);

        let mut buckets = vec![0u32; PATTERN_BUCKETS + 1];
        for key in &keys {
            buckets[bucket_of(*key, mix) + 1] += 1;
        }
        for b in 1..=PATTERN_BUCKETS {
            buckets[b] += buckets[b - 1];
        }

        buckets.shrink_to_fit();
        keys.shrink_to_fit();
        offsets.shrink_to_fit();
        slots.shrink_to_fit();

        Self { buckets, keys, offsets, slots, saturated, mix }
    }

    /// The byte the cell's counters favour, or `None` for a key the table never saw.
    pub fn read(&self, key: u64) -> Option<u8> {
        self.read_evidence(key).map(|(byte, _, _)| byte)
    }

    /// The byte and the witness it rests on, built on request and never on the read path.
    pub fn read_with_witness(&self, key: u64) -> Option<(u8, Witness)> {
        let bucket = bucket_of(key, self.mix);
        let start = self.buckets[bucket] as usize;
        let end = self.buckets[bucket + 1] as usize;
        let at = self.keys[start..end].binary_search(&key).ok()? + start;
        let from = self.offsets[at] as usize;
        let mut counters: Vec<(u8, u16)> = Vec::new();
        let mut total = 0u16;
        for slot in &self.slots[from..self.offsets[at + 1] as usize] {
            let count = *slot >> 8;
            counters.push(((*slot & 0xff) as u8, count));
            total = total.saturating_add(count);
        }
        let mut order: Vec<u16> = (0..counters.len() as u16).collect();
        order.sort_by_key(|i| std::cmp::Reverse(counters[usize::from(*i)].1));
        let value = counters[usize::from(order[0])].0;
        Some((value, Witness { key, counters, order, total }))
    }

    /// The byte, the count that won, and the count the cell holds: what the answer rests on.
    pub fn read_evidence(&self, key: u64) -> Option<(u8, u16, u16)> {
        let bucket = bucket_of(key, self.mix);
        let start = self.buckets[bucket] as usize;
        let end = self.buckets[bucket + 1] as usize;
        let at = self.keys[start..end].binary_search(&key).ok()? + start;
        let from = self.offsets[at] as usize;
        let mut best = (0u16, 0u8);
        let mut total = 0u16;
        for slot in &self.slots[from..self.offsets[at + 1] as usize] {
            let count = *slot >> 8;
            total = total.saturating_add(count);
            if count > best.0 {
                best = (count, (*slot & 0xff) as u8);
            }
        }
        Some((best.1, best.0, total))
    }

    /// The `k` cells whose keys are nearest this one, with the share of the thirty-six bits
    /// they agree on, scaled to a thousand.
    ///
    /// The search looks in the key's own bucket, which is the key's top twelve bits: a key that
    /// differs in those bits is not near it, and the bucket holds about a hundred keys.
    pub fn nearest(&self, key: u64, k: usize) -> Vec<(usize, u32)> {
        let bucket = bucket_of(key, self.mix);
        let start = self.buckets[bucket] as usize;
        let end = self.buckets[bucket + 1] as usize;
        let mut found: Vec<(u32, usize)> = Vec::with_capacity(end - start);
        for (at, other) in self.keys[start..end].iter().enumerate() {
            let agree = (key ^ other).count_ones();
            let share = (36 - agree.min(36)) * 1000 / 36;
            found.push((share, start + at));
        }
        found.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        found.truncate(k);
        found.into_iter().map(|(share, at)| (at, share)).collect()
    }

    /// One cell's counters, by index.
    pub fn counters_at(&self, at: usize) -> &[u16] {
        &self.slots[self.offsets[at] as usize..self.offsets[at + 1] as usize]
    }

    /// Where the cell for `key` sits, or nothing when the table never saw it.
    pub fn cell_index(&self, key: u64) -> Option<usize> {
        let bucket = bucket_of(key, self.mix);
        let start = self.buckets[bucket] as usize;
        let end = self.buckets[bucket + 1] as usize;
        Some(self.keys[start..end].binary_search(&key).ok()? + start)
    }

    /// The cell's counters, or nothing when the key is not in the table.
    pub fn cell(&self, key: u64) -> Option<&[u16]> {
        let bucket = bucket_of(key, self.mix);
        let start = self.buckets[bucket] as usize;
        let end = self.buckets[bucket + 1] as usize;
        let at = self.keys[start..end].binary_search(&key).ok()? + start;
        Some(&self.slots[self.offsets[at] as usize..self.offsets[at + 1] as usize])
    }

    /// The keys, sorted, a key a cell.
    pub fn keys(&self) -> &[u64] {
        &self.keys
    }

    /// The bucket starts: `PATTERN_BUCKETS + 1` of them, so a bucket is a slice of the keys.
    pub fn buckets(&self) -> &[u32] {
        &self.buckets
    }

    /// How many cells the table holds.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether the table holds nothing.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// How many (cell, byte) counters the table holds.
    pub fn entries(&self) -> usize {
        self.slots.len()
    }

    /// The observations the table holds: every counter, all added up.
    pub fn observations(&self) -> usize {
        let mut total = 0usize;
        for (at, _) in self.keys.iter().enumerate() {
            let from = self.offsets[at] as usize;
            for slot in &self.slots[from..self.offsets[at + 1] as usize] {
                total += usize::from(*slot >> 8);
            }
        }
        total
    }

    /// Cells whose counters add up to exactly one: a cell that has been seen once.
    pub fn singles(&self) -> usize {
        let mut singles = 0usize;
        for (at, _) in self.keys.iter().enumerate() {
            let from = self.offsets[at] as usize;
            let mut total = 0u16;
            for slot in &self.slots[from..self.offsets[at + 1] as usize] {
                total = total.saturating_add(*slot >> 8);
            }
            if total == 1 {
                singles += 1;
            }
        }
        singles
    }

    /// How many increments the 255 ceiling turned away.
    pub fn saturated(&self) -> usize {
        self.saturated
    }

    /// The bytes the table occupies: the buckets, the keys, the offsets, and the counters.
    pub fn bytes(&self) -> usize {
        self.buckets.capacity() * 4
            + self.keys.capacity() * 8
            + self.offsets.capacity() * 4
            + self.slots.capacity() * 2
    }
}

/// What a read rested on: the key, the cell's counters, and the order they were read in.
///
/// The order is the triangulation: every counter once, and never an increase, so its head is
/// the largest and the walk over it says the maximum was found rather than guessed. The total
/// is the cell's own sum, so a witness carries its own check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    /// The key the cell belongs to.
    pub key: u64,
    /// The byte and the count, one pair a counter.
    pub counters: Vec<(u8, u16)>,
    /// The counters by count, largest first: the order the answer was taken from.
    pub order: Vec<u16>,
    /// The sum of the counters.
    pub total: u16,
}

impl Witness {
    /// The bytes this witness occupies: the key, the pairs, the order, and the total.
    pub fn bytes(&self) -> usize {
        8 + self.counters.len() * 3 + self.order.len() * 2 + 2
    }
}


/// What a measurement on a held-out text says.
#[derive(Clone, Copy, Debug, Default)]
pub struct PatternReport {
    /// Windows that found their pattern exactly.
    pub exact: usize,
    /// Of those, the ones the counters answered right.
    pub exact_right: usize,
    /// Windows that fell back to the most common byte.
    pub fallback: usize,
    /// Windows the evidence was too weak to answer, so the model said so.
    pub unknown: usize,
    /// Of those, the ones the fallback answered right.
    pub fallback_right: usize,
    /// Increments the 255 ceiling turned away while the table was built.
    pub saturated: usize,
    /// State numbers the six-bit box clipped while the test windows were folded.
    pub clipped_numbers: usize,
    /// Test windows with at least one clipped number.
    pub clipped_windows: usize,
    /// The bytes the table occupies.
    pub bytes: usize,
}

impl PatternReport {
    /// Windows right.
    pub fn right(&self) -> usize {
        self.exact_right + self.fallback_right
    }
    /// Windows seen.
    pub fn total(&self) -> usize {
        self.exact + self.fallback + self.unknown
    }
    /// Windows the model answered at all.
    pub fn answered(&self) -> usize {
        self.exact + self.fallback
    }
}

/// Measure the model on a held-out text: build the table from `train`, then answer every
/// window of `test` - the pattern's own counters where the pattern is known, and the most
/// common byte where it is not.
pub fn pattern_measure(train: &[u8], test: &[u8], coordinates: usize) -> PatternReport {
    let pass = Pass::binary(coordinates);
    let windows = |data: &[u8]| -> Vec<(Vec<u32>, u8)> {
        (0..data.len().saturating_sub(WIDTH))
            .map(|start| {
                let tokens = data[start..start + WIDTH].iter().map(|b| u32::from(*b)).collect();
                (tokens, data[start + WIDTH])
            })
            .collect()
    };

    let seen = windows(train);
    let mut pairs: Vec<(u64, u8)> = Vec::with_capacity(seen.len());
    for (tokens, target) in &seen {
        pairs.push((pass.pattern(tokens), *target));
    }
    let table = PatternTable::build(pairs);

    let mut tally = [0usize; 256];
    for (tokens, _) in &seen {
        tally[*tokens.last().expect("tokens") as usize] += 1;
    }
    let common = tally
        .iter()
        .enumerate()
        .fold((0usize, 0usize), |acc, (i, &n)| if n > acc.1 { (i, n) } else { acc })
        .0;

    let mut report = PatternReport { saturated: table.saturated(), bytes: table.bytes(), ..PatternReport::default() };
    for (tokens, target) in &windows(test) {
        let key = pass.pattern(tokens);
        match table.read(key) {
            Some(byte) => {
                report.exact += 1;
                if usize::from(byte) == usize::from(*target) {
                    report.exact_right += 1;
                }
            }
            None => {
                report.fallback += 1;
                if usize::from(*target) == common {
                    report.fallback_right += 1;
                }
            }
        }
    }
    let (clipped_numbers, clipped_windows) = pass.counts();
    report.clipped_numbers = clipped_numbers;
    report.clipped_windows = clipped_windows;
    println!(
        "{} cells, {} counters, {} bytes, {} saturated, {} clipped numbers in {} windows; {} windows, {} right",
        table.len(),
        table.entries(),
        table.bytes(),
        table.saturated(),
        report.clipped_numbers,
        report.clipped_windows,
        report.total(),
        report.right()
    );
    report
}

#[cfg(test)]
mod tests_pattern {
    use crate::hex::*;

    /// A text the test builds itself: no fixture, no file, and the same bytes every run.
    fn corpus() -> (Vec<u8>, Vec<u8>) {
        let mut train = Vec::new();
        for _ in 0..40 {
            train.extend_from_slice(b"the pattern is the same every time. ");
        }
        let mut test = Vec::new();
        for _ in 0..3 {
            test.extend_from_slice(b"the pattern is the same every time. ");
        }
        // bytes the training text never carries, so the fallback is exercised and not only
        // the exact path
        test.extend_from_slice(&[
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D,
            0x1E, 0x0F, 0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87,
        ]);
        (train, test)
    }

    #[test]
    fn the_reading_is_the_number_it_was_measured_to_be() {
        let (train, test) = corpus();
        let r = pattern_measure(&train, &test, 1);
        assert_eq!(r.exact, 94, "windows whose pattern the table knows");
        assert_eq!(r.exact_right, 92, "of those, the ones answered right");
        assert_eq!(r.fallback, 22, "windows that fell back");
        assert_eq!(r.fallback_right, 0, "of those, the ones answered right");
        assert_eq!(r.right(), 92, "windows right");
        assert_eq!(r.total(), 116, "windows seen");
    }

    /// Every byte packs into a counter and comes back: the low eight bits carry the byte and
    /// nothing else does.
    #[test]
    fn every_byte_packs_and_unpacks() {
        for byte in 0u16..=255 {
            let t = PatternTable::build(vec![(42, byte as u8)]);
            assert_eq!(t.read(42), Some(byte as u8), "byte {byte} round trips");
            assert_eq!(t.saturated(), 0, "one count is under the ceiling");
        }
    }

    /// A count stops at 255 and the increments it turned away are counted, not lost.
    #[test]
    fn the_ceiling_is_255_and_the_rest_is_counted() {
        let t = PatternTable::build(vec![(7, 9); 300]);
        assert_eq!(t.read(7), Some(9), "the byte survives the ceiling");
        assert_eq!(t.entries(), 1, "one key, one byte, one counter");
        assert_eq!(t.saturated(), 45, "300 increments, 255 kept, 45 turned away");
    }

    /// Two bytes under one pattern are two counters, and the table reads the one that leads.
    #[test]
    fn the_counter_that_leads_is_the_byte_the_cell_reads() {
        let mut pairs = vec![(11u64, 200u8); 3];
        pairs.extend(std::iter::repeat_n((11u64, 100u8), 5));
        let t = PatternTable::build(pairs);
        assert_eq!(t.read(11), Some(100), "five beats three");
        assert_eq!(t.read(12), None, "a pattern the table never saw reads nothing");
    }

    /// The binary pass is shifts and sums only when every weight it draws is a power of two.
    #[test]
    fn the_binary_pass_keeps_every_weight_a_power_of_two() {
        for coordinates in 1..=3 {
            assert!(
                Pass::binary(coordinates).weights_are_powers_of_two(),
                "a weight that is not a power of two at {coordinates}"
            );
        }
        assert!(!Pass::new(3).weights_are_powers_of_two(), "the pass as it stands draws freely");
    }


    #[test]
    fn a_text_shorter_than_the_width_reads_nothing() {
        let r = pattern_measure(b"short", b"short", 1);
        assert_eq!(r.total(), 0, "no window fits");
        assert_eq!(r.right(), 0);
    }


}

// ------------------------------------------------ folded from store.rs
// The store: one file, mapped, read and written a row at a time. The row is a record of a place
// in the flower and the value kept there; a cell is the forty eight bit unit and not a record.
//
// The model's persistent memory is `memory.bin`. It is not loaded at start: the file is mapped and
// a cell is a row in that mapping, so a lookup is a read from the mapping and a change is a write
// into it. The resident set stays bounded because the kernel decides which pages are in memory and
// which are still on the disk - that is the point of the design and not an optimisation of it.
//
// There is no crate for the mapping. The four calls it needs - `mmap`, `msync`, `munmap` and the
// file's own descriptor - are declared here and called through the platform's C library, which the
// standard library already links. A row is 64 bytes on a cache line boundary.

#[cfg(unix)]
mod memory {
    use std::fs::{File, OpenOptions};
    use std::os::unix::io::AsRawFd;

    /// The file the model maps. One file, and this is its name.
    pub const MEMORY: &str = "memory.bin";

    /// What the file starts with, so a store that is not a store is refused rather than read.
    const MAGIC: &[u8; 8] = b"RUTRXMEM";

    /// How many bytes one cell owns. Sixty four divides a four kilobyte sector exactly, so a row never
    /// straddles two sectors and a write of one row lands whole or not at all.
    pub const ROW: usize = 64;

    /// The reserved length: the file is created this long and sparse, so the mapping never has to move.
    /// A remap would move the base address under every reader holding a slice of it.
    pub const RESERVE: u64 = 1 << 40;

    /// Three days, in seconds: the short tier holds exactly what is younger than this.
    pub const SHORT_SECONDS: u64 = 3 * 24 * 60 * 60;

    /// A cell is promoted to the long tier when it has been read this many times, or when it changed a
    /// result. Routine is what neither of those happened to, and it is decided by the same two numbers
    /// and not by a classifier.
    pub const PROMOTE_READS: u32 = 3;

    /// Where a row's fields sit inside its sixty four bytes.
    const T_STAMP: usize = 0;
    const T_READS: usize = 8;
    const T_CHANGED: usize = 12;
    const T_CELL: usize = 16;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 1;
    const MS_ASYNC: i32 = 1;
    /// `MADV_DONTNEED`: give the pages back. Without it a mapping is not bounded memory - the pages a
    /// sweep faulted in stay resident until the kernel evicts them, and the resident set follows the
    /// store after all. Measured: a 4 GiB store read at random grew the process to 1.7 GiB.
    const MADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, length: usize) -> i32;
        fn msync(addr: *mut u8, length: usize, flags: i32) -> i32;
        fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
    }

    pub struct Store {
        file: File,
        map: *mut u8,
        len: usize,
        /// How many cells the file holds, header included.
        pub cells: usize,
        /// Where the short tier starts and how far it has been used.
        pub short_at: usize,
        pub short_used: usize,
        /// Where the long tier starts and how far it has been used.
        pub long_at: usize,
        pub long_used: usize,
    }

    impl Store {
        /// Open `path` with room for `cells` cells, creating it when it is not there. An existing file
        /// is taken as it was left - the store survives across runs and is not a checkpoint.
        pub fn open(path: &str, cells: usize) -> std::io::Result<Store> {
            let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
            let short_at = 64usize;
            let len = (RESERVE as usize).max(short_at + cells * ROW);
            let size = file.metadata()?.len() as usize;
            if size < len {
                // sparse: the length is set once and never again, so the mapping never has to move
                file.set_len(len as u64)?;
            }
            let fd = file.as_raw_fd();
            // SAFETY: the descriptor is open for read and write and the length is the file's own; the
            // mapping is never used after the store drops it in Drop.
            let map = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
            if map as isize == -1 {
                return Err(std::io::Error::other("memory.bin could not be mapped"));
            }
            // the long tier starts after the short one, which is bounded by time and not by bytes
            let long_at = short_at + cells * ROW;
            let store = Store { file, map, len, cells, short_at, short_used: 0, long_at, long_used: 0 };
            let fresh = size < len;
            if fresh {
                store.write_header();
            }
            Ok(store)
        }

        fn write_header(&self) {
            // SAFETY: the mapping covers the first sixty four bytes and the store owns it
            unsafe {
                std::ptr::copy_nonoverlapping(MAGIC.as_ptr(), self.map, 8);
                let cells = (self.cells as u64).to_le_bytes();
                std::ptr::copy_nonoverlapping(cells.as_ptr(), self.map.add(8), 8);
                let long_at = (self.long_at as u64).to_le_bytes();
                std::ptr::copy_nonoverlapping(long_at.as_ptr(), self.map.add(16), 8);
            }
        }

        /// Whether the file says it is a store of this many cells.
        pub fn is_store(&self) -> bool {
            // SAFETY: the mapping covers the header
            let magic = unsafe { std::slice::from_raw_parts(self.map, 8) };
            magic == MAGIC && self.len >= self.long_at
        }

        /// One cell, read out of the mapping. The page it lives on is faulted in on the read and not
        /// before, which is what keeps the resident set bounded as the store grows.
        pub fn cell(&self, index: usize) -> &[u8] {
            let at = self.short_at + index * ROW + T_CELL;
            // SAFETY: the index is inside the mapping, which is `16 + cells * ROW` bytes and outlives
            // the borrow through the store's own lifetime
            unsafe { std::slice::from_raw_parts(self.map.add(at), ROW) }
        }

        /// Write one cell in place: a write into the mapping, and the kernel decides when it lands.
        pub fn put(&mut self, index: usize, row: &[u8]) {
            let at = self.short_at + index * ROW + T_CELL;
            let count = row.len().min(ROW - T_CELL);
            // SAFETY: the index is inside the mapping and the source is a live slice of `count` bytes
            unsafe {
                std::ptr::copy_nonoverlapping(row.as_ptr(), self.map.add(at), count);
            }
        }

        /// Record a write of one cell: its stamp, one more read, and whether it changed a result. The
        /// three fields and the cell live in one sixty four byte row, so an edit is one aligned write.
        pub fn note(&mut self, index: usize, now: u64, changed: bool) {
            let at = self.short_at + index * ROW;
            // SAFETY: the row is inside the mapping and the fields sit at fixed offsets within it
            unsafe {
                let stamp = now.to_le_bytes();
                std::ptr::copy_nonoverlapping(stamp.as_ptr(), self.map.add(at + T_STAMP), 8);
                let reads = self.reads(index).saturating_add(1).to_le_bytes();
                std::ptr::copy_nonoverlapping(reads.as_ptr(), self.map.add(at + T_READS), 4);
                if changed {
                    *self.map.add(at + T_CHANGED) = 1;
                }
            }
            if index + 1 > self.short_used {
                self.short_used = index + 1;
            }
        }

        /// How many times a cell has been read.
        pub fn reads(&self, index: usize) -> u32 {
            let at = self.short_at + index * ROW + T_READS;
            // SAFETY: the field is four bytes inside the row
            let mut word = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(self.map.add(at), word.as_mut_ptr(), 4) };
            u32::from_le_bytes(word)
        }

        /// When the cell was written.
        pub fn stamp(&self, index: usize) -> u64 {
            let at = self.short_at + index * ROW + T_STAMP;
            // SAFETY: the field is eight bytes inside the row
            let mut word = [0u8; 8];
            unsafe { std::ptr::copy_nonoverlapping(self.map.add(at), word.as_mut_ptr(), 8) };
            u64::from_le_bytes(word)
        }

        /// Whether the cell changed a result.
        pub fn changed(&self, index: usize) -> bool {
            // SAFETY: the field is one byte inside the row
            unsafe { *self.map.add(self.short_at + index * ROW + T_CHANGED) != 0 }
        }

        /// The expiry sweep: every cell older than the short tier is either promoted to the long tier -
        /// read often, or it changed a result - or dropped. It runs when the store is opened, which is
        /// what stops a run that resumes after a gap from silently losing everything that aged out
        /// while nothing was running: the sweep is a function of the stamps in the file and not of
        /// anything the process remembers.
        pub fn expire(&mut self, now: u64) -> (usize, usize) {
            let mut promoted = 0usize;
            let mut dropped = 0usize;
            for index in 0..self.short_used {
                let stamp = self.stamp(index);
                if stamp == 0 || now.saturating_sub(stamp) < SHORT_SECONDS {
                    continue;
                }
                if self.reads(index) >= PROMOTE_READS || self.changed(index) {
                    let at = self.long_at + self.long_used * ROW;
                    let from = self.short_at + index * ROW;
                    // SAFETY: both rows are inside the mapping and the long tier has room
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.map.add(from), self.map.add(at), ROW);
                    }
                    self.long_used += 1;
                    promoted += 1;
                } else {
                    dropped += 1;
                }
            }
            (promoted, dropped)
        }

        /// How many rows the long tier holds.
        pub fn long_rows(&self) -> usize {
            self.long_used
        }

        /// Push the mapping out. Not needed for correctness - the mapping is shared and the kernel
        /// writes it back - but a run that ends wants the disk to have it now.
        pub fn flush(&self) {
            // SAFETY: the whole mapping is the store's
            unsafe {
                msync(self.map, self.len, MS_ASYNC);
            }
        }

        /// The resident set in kilobytes, read from the process's own table.
        pub fn resident_kb() -> u64 {
            let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
            let resident: u64 = statm.split_whitespace().nth(1).and_then(|pages| pages.parse().ok()).unwrap_or(0);
            resident * 4
        }

        /// Give the pages back to the kernel. The store stays mapped and a cell is still a read from
        /// the mapping; the next touch faults the page in again from the disk.
        pub fn release(&self) {
            // SAFETY: the whole mapping is the store's
            unsafe {
                madvise(self.map, self.len, MADV_DONTNEED);
            }
        }

        /// How much of the file the store uses, and not how much it reserved: the reservation is one
        /// number for every store and says nothing about how big this one is.
        pub fn len(&self) -> usize {
            self.long_at + self.long_used * ROW
        }

        /// How much the file was reserved at, which is the same for every store.
        pub fn reserved(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn path(&self) -> String {
            self.file.metadata().ok().map(|meta| meta.len().to_string()).unwrap_or_default()
        }
    }

    impl Drop for Store {
        fn drop(&mut self) {
            // SAFETY: the mapping was made by `mmap` in `open` and is unmapped once
            unsafe {
                msync(self.map, self.len, MS_ASYNC);
                munmap(self.map, self.len);
            }
        }
    }
}

#[cfg(unix)]
pub use memory::*;
// ------------------------------------------------ the counter shape, measured on the corpus
//
// Two responsibilities, kept apart in the code. A cell is arithmetic: it accumulates its six values
// and answers with a residue in the ring mod 65521 - no probabilities anywhere inside it. The counter
// is the prediction: it takes the cell's key and returns what comes next. `enter` is the cell, `nearest`
// turns a window into a key, and the counts keyed on that key are the counter.
//
// The key is the nearest cell by the norm of Z[omega], and the distance is on the value alone: the
// derivatives belong in the arithmetic, not in the distance. Measured at 512 characters on the
// reference corpus this reads 3.8325 bits a byte and 7.0213 a character, against 8.00 for a uniform
// byte. The stack it is meant to replace reads 4.5881 bits a character.

const C_MOD: u32 = 7;
// the covering number: 120 floors of 7 cells, from the BCC covering density in three dimensions
// one hypothesis for both numbers: the window is a volume of 63 unit cells, and the BCC covering
// number in three dimensions is 119.77, so the flower is 120 cells. A floor holds seven of them, so
// the stack is 17 floors of 7 - the cells and the floors come from the same covering, not from two.
// the hexagonal numbers are 1, 7, 19, 37 (1 + 3k(k+1)); 19 is the largest under 24, so a floor holds
// nineteen cells, seven floors carry a hundred and thirty three, and that covers the hundred and
// twenty the covering asks for with thirteen to spare
// BCC has fourteen neighbours - eight at sqrt(3)/2 a and six at a - so a floor holds fourteen cells,
// and nine floors carry 126, which covers the hundred and twenty the covering asks for with six to
// spare
const C_CELLS: usize = 126;
// a triangulation of the hexagonal lattice: two triangles a rhombus, so 252 triangles over 126
// vertices, and a triangle has three vertices - three neighbours, not fourteen
const PER_FLOOR: usize = 14;
const C_FLOORS: usize = C_CELLS / PER_FLOOR;

const C_WINDOW: usize = 35;
const ALPHA: f64 = 0.5;

pub fn counter_run() {
    let train_path =
        std::env::var("TRAIN").unwrap_or_else(|_| "/downloads/arabic_train-98ded7d1.txt".to_string());
    let test_path =
        std::env::var("TEST").unwrap_or_else(|_| "/downloads/arabic_test-7c1e1cf0.txt".to_string());
    let positions: usize = std::env::var("EVAL_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let mix: f64 = std::env::var("MIX").ok().and_then(|v| v.parse().ok()).unwrap_or(4.0);
    let key_bits: u32 = std::env::var("C_KEY_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(26);
    let neighbours: usize = std::env::var("C_K").ok().and_then(|v| v.parse().ok()).unwrap_or(126);
    let levels: usize = std::env::var("C_LEVELS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let slots: usize = 1usize << key_bits;

    let train = std::fs::read(&train_path).expect("the training bytes");
    let test = std::fs::read(&test_path).expect("the test bytes");

    // the state: forty nine cells of three coordinates, and nothing else
    let mut cells: [[u32; 6]; C_CELLS];
    let mut entered: [u32; C_CELLS];

    // the inverse in the ring: the division that makes a ratio, and a ratio does not change with the
    // scale, which is what makes a context seen at one size answer for the same shape at another
    let inverse = |value: u32| -> u32 {
        let mut result = 1u64;
        let mut base = u64::from(value % C_MOD);
        let mut power = u64::from(C_MOD - 2);
        while power > 0 {
            if power & 1 == 1 {
                result = result * base % u64::from(C_MOD);
            }
            base = base * base % u64::from(C_MOD);
            power >>= 1;
        }
        result as u32
    };

    // one bit position a table: the key is the fold of the cells, and the bits of this byte already
    // known ride in the low eight bits of the key
    let mut counts = vec![[0u32; 2]; 8 * slots];
    // the coarse level: the cell and the nearest byte only, so a fine key with a handful of
    // observations behind it borrows from one with thousands
    let coarse_bits: u32 = 24;
    let coarse_slots: usize = 1usize << coarse_bits;
    let mut coarse_counts = vec![[0u32; 2]; 8 * coarse_slots];
    let backoff: f64 = 6.0;
    // the key is the nearest cell, not a fold: covering means every context lies within rho of a
    // cell, and that needs a distance. The norm of Z[omega] is a2 - ab + b2, and it is a distance.
    let _ = 0;
    // the key: two folds over halves of the flower, so it spans more than one modulus
    let _fold = |cells: &[[u32; 6]; C_CELLS], entered: &[u32; C_CELLS]| -> usize {
        let mut first = 0u32;
        let mut second = 0u32;
        for (index, cell) in cells.iter().enumerate() {
            // the mean, not the sum: the coordinate divided by how many entered, so the key is a
            // ratio and a context of any size folds to the same place
            let scale = if entered[index] > 0 { inverse(entered[index]) } else { 0 };
            let term = (cell[0] + 7 * cell[1] + 49 * cell[2] + 343 * cell[3] + 2401 * cell[4]
                + 16807 * cell[5])
                % C_MOD
                * scale
                % C_MOD
                + (index as u32 + 1) * 131;
            if index < C_CELLS / 2 {
                first = (first + term) % C_MOD;
            } else {
                second = (second + term) % C_MOD;
            }
        }
        (first as usize) ^ ((second as usize) << 8)
    };
    // the product in Z[omega]: (a0 + b0 w)(a1 + b1 w) = (a0a1 - b0b1) + (a0b1 + b0a1 - b0b1) w,
    // and the eps levels truncate at three. Subtraction is the ring's own: it is addition of the
    // modulus minus the value, so nothing here needs a minus sign of its own.
    let times = |left: (u32, u32), right: (u32, u32)| -> (u32, u32) {
        let (a0, b0) = (u64::from(left.0), u64::from(left.1));
        let (a1, b1) = (u64::from(right.0), u64::from(right.1));
        let modulus = u64::from(C_MOD);
        let a = (a0 * a1 + modulus * modulus - b0 * b1) % modulus;
        let b = (a0 * b1 + b0 * a1 + modulus * modulus - b0 * b1) % modulus;
        (a as u32, b as u32)
    };
    let enter = |cells: &mut [[u32; 6]; C_CELLS], entered: &mut [u32; C_CELLS], window: &[u8]| {
        for (position, byte) in window.iter().enumerate() {
            // a position enters its own cell and the six around it in the flower, so the flower
            // covers the window and the window does not leave most of it empty
            let floor = position % C_FLOORS;
            let slot = position / C_FLOORS;
            let cell = floor * PER_FLOOR + slot % PER_FLOOR;
            let offset = (slot + 1) as u32;
            for around in 0..PER_FLOOR {
                let target = (floor * PER_FLOOR + around) % C_CELLS;
                entered[target] += 1;
                // the byte enters as the ring element (byte, byte*offset), and each eps level takes
                // it times the level: value, first, second
                let point = (u32::from(*byte), u32::from(*byte) * offset % C_MOD);
                let first = times(point, (offset, 1));
                let second = times(first, (offset, 1));
                cells[target][0] = (cells[target][0] + point.0) % C_MOD;
                cells[target][1] = (cells[target][1] + point.1) % C_MOD;
                cells[target][2] = (cells[target][2] + first.0) % C_MOD;
                cells[target][3] = (cells[target][3] + first.1) % C_MOD;
                cells[target][4] = (cells[target][4] + second.0) % C_MOD;
                cells[target][5] = (cells[target][5] + second.1) % C_MOD;
            }
            let _ = cell;
        }
    };

    // the codebook: every cell's own summary over the whole training text, so the cells are the
    // centres a context is measured against
    let mut codebook = [[0f64; 6]; C_CELLS];
    {
        let mut whole: [[u32; 6]; C_CELLS];
        let mut seen: [u32; C_CELLS];
        for at in 0..train.len().saturating_sub(C_WINDOW) {
            whole = [[0u32; 6]; C_CELLS];
            seen = [0u32; C_CELLS];
            enter(&mut whole, &mut seen, &train[at..at + C_WINDOW]);
            for (cell, row) in whole.iter().enumerate() {
                for (value, at) in row.iter().enumerate() {
                    codebook[cell][value] += f64::from(*at);
                }
            }
        }
        for row in codebook.iter_mut() {
            for at in row.iter_mut() {
                *at /= train.len() as f64;
            }
        }
    }
    // the nearest cell by the norm of the difference, one norm a pair
    let nearest = |cells: &[[u32; 6]; C_CELLS], entered: &[u32; C_CELLS], book: &[[f64; 6]; C_CELLS]| -> usize {
        // the k nearest cells, and the key is their indices in order: a context on the edge between
        // two cells is not the same as one at a centre
        let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(C_CELLS);
        for cell in 0..C_CELLS {
            let scale = if entered[cell] > 0 { 1.0 / f64::from(entered[cell]) } else { 0.0 };
            let mut distance = 0f64;
            for level in 0..levels {
                let da = f64::from(cells[cell][level * 2]) * scale - book[cell][level * 2];
                let db = f64::from(cells[cell][level * 2 + 1]) * scale - book[cell][level * 2 + 1];
                distance += (da * da - da * db + db * db).abs();
            }
            ranked.push((distance, cell));
        }
        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut key = 0usize;
        for (_, cell) in ranked.iter().take(neighbours.min(C_CELLS)) {
            key = key * C_CELLS + cell;
        }
        key
    };

    // the pass: the state moves along the text, and every position teaches the counts
    let mut trained = 0usize;
    for at in 0..train.len().saturating_sub(C_WINDOW + 1) {
        // the state is built from this window alone: the same distribution in training and in the
        // measurement, and no drift from the text before it
        cells = [[0u32; 6]; C_CELLS];
        entered = [0u32; C_CELLS];
        enter(&mut cells, &mut entered, &train[at..at + C_WINDOW]);
        let target = train[at + C_WINDOW];
        let shape = nearest(&cells, &entered, &codebook);
        let last = usize::from(train[at + C_WINDOW - 1]);
        let before = usize::from(train[at + C_WINDOW - 2]);
        let third = usize::from(train[at + C_WINDOW - 3]);
        let fourth = usize::from(train[at + C_WINDOW - 4]);
        let base = (shape * 16777216 + last * 65536 + before * 256 + third) as u64;
        let key = ((base.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize ^ fourth) % slots;
        let mut partial = 0usize;
        for position in 0..8 {
            let bit = usize::from((target >> (7 - position)) & 1);
            counts[position * slots + (key * 256 + partial) % slots][bit] += 1;
            let coarse = (shape * 65536 + last * 256 + before) % coarse_slots;
            coarse_counts[position * coarse_slots + (coarse * 256 + partial) % coarse_slots][bit] += 1;
            partial = (partial << 1) | bit;
        }
        trained += 1;
    }

    // the evaluation: the first `positions` characters of the test text and every byte of them
    let mut cost = 0f64;
    let mut bytes = 0usize;
    let mut characters = 0usize;
    let mut cells = [[0u32; 6]; C_CELLS];
    let mut entered = [0u32; C_CELLS];
    let start = C_WINDOW.min(test.len());
    enter(&mut cells, &mut entered, &test[..start]);
    for at in start..test.len() {
        if characters >= positions {
            break;
        }
        let target = test[at];
        if target & 0xC0 != 0x80 {
            characters += 1;
        }
        let shape = nearest(&cells, &entered, &codebook);
        let last = usize::from(test[at - 1]);
        let before = usize::from(test[at - 2]);
        let third = usize::from(test[at - 3]);
        let fourth = usize::from(test[at - 4]);
        let base = (shape * 16777216 + last * 65536 + before * 256 + third) as u64;
        let key = ((base.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize ^ fourth) % slots;
        let mut partial = 0usize;
        for position in 0..8 {
            let bit = usize::from((target >> (7 - position)) & 1);
            let slot = &counts[position * slots + (key * 256 + partial) % slots];
            let coarse = (shape * 65536 + last * 256 + before) % coarse_slots;
            let below = &coarse_counts[position * coarse_slots + (coarse * 256 + partial) % coarse_slots];
            let below_total = f64::from(below[0] + below[1]);
            let below_p = (f64::from(below[bit]) + ALPHA * 0.5) / (below_total + ALPHA);
            let total = f64::from(slot[0] + slot[1]);
            let p = (f64::from(slot[bit]) + backoff * below_p) / (total + backoff);
            cost -= p.max(1e-12).log2();
            partial = (partial << 1) | bit;
        }
        bytes += 1;
        if at + 1 < test.len() {
            enter(&mut cells, &mut entered, &test[at + 1 - C_WINDOW..at + 1]);
        }
    }
    // the state in bytes as it would be stored: six values a cell, each as many bits as the modulus
    // needs - three for seven, sixteen for the ring
    let value_bits = (32 - (C_MOD - 1).leading_zeros()) as usize;
    let state_bytes = (C_CELLS * 6 * value_bits).div_ceil(8);
    println!(
        "COUNTER|C_K {neighbours} levels {levels}|{C_CELLS} cells x 48 bits|state {state_bytes} bytes|key {key_bits} bits|{} keys|{trained} positions trained|{:.4} bits a byte|{:.4} bits a character|{characters} characters|measured",
        counts.iter().filter(|slot| slot[0] + slot[1] > 0).count(),
        cost / bytes as f64,
        cost / characters as f64
    );
    let _ = mix;
}
/// The characters of a text, decoded from UTF-8, with the replacement character for anything broken.
/// A combining mark: the Arabic diacritics, the Quranic annotation marks and the superscript alef.
/// The counter has to predict each one as a symbol of its own, and a reader does not see them as
/// letters at all.
pub fn is_mark(character: u32) -> bool {
    matches!(
        character,
        0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED
    )
}


pub fn characters(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut at = 0usize;
    while at < bytes.len() {
        let byte = bytes[at];
        let width = if byte < 0x80 {
            1
        } else if byte >> 5 == 0b110 {
            2
        } else if byte >> 4 == 0b1110 {
            3
        } else if byte >> 3 == 0b11110 {
            4
        } else {
            1
        };
        let end = (at + width).min(bytes.len());
        match std::str::from_utf8(&bytes[at..end]) {
            Ok(text) => out.extend(text.chars().map(|c| c as u32)),
            Err(_) => out.push(0xFFFD),
        }
        at = end;
    }
    out
}


// ---------------------------------------------------------------------------
// The online counter: the counter `char_cell_run` measures, read one byte at a
// time off a connection, with no text kept anywhere and no pass over a corpus
// before the first number.
//
// What is different from `char_cell_run` is only where the text comes from and
// when the tables are built. There the training text is read into a vector, the
// fine table is counted over it, and the measurement runs afterwards on a second
// vector. Here a byte arrives, the model says what it cost before seeing it, and
// then it counts it: one pass, in arrival order, and the same tables.
//
// The cell is not in this key, and the reason is measured rather than argued.
// `char_cell_run` builds the window's state, finds the nearest of C_CELLS
// centres, and uses that as part of the fine key; its own comment records what
// that is worth: with the shape set to zero in both the training and the
// measurement the run reads 2.1757, which is exactly what the shape reads. A
// key that needs a codebook counted over the whole training text before it can
// be computed cannot be built one byte at a time, and it would add nothing to
// the number, so the key here is the letters and the backoff behind them.
// ---------------------------------------------------------------------------

/// The discount the fine row gives up, handed to the coarse row: the textbook
/// three quarters, the same value `char_cell_run` measures with.
///
/// WHAT THIS DOES TO A ROW THAT DOES NOT HOLD THE SYMBOL. The fine level prices a byte as
/// `(hit - D + D * distinct * coarse) / total`, so a row that has never seen the symbol still
/// divides the level below it by the row's own total. A row with one observation multiplies the
/// coarse price by 0.75 and a row with ten divides it by ten: the row is treated as evidence
/// against a symbol it simply has no evidence about. On the clean Arabic split that costs 5.4823
/// bits a byte on the 4.6% of positions where the context is held and the symbol is not in its
/// row, against 3.3851 for the level below them alone - 2.1 bits of damage on one position in
/// twenty, and 16% of the whole run's bits. A row that lacks the symbol is not evidence against
/// it, and this constant is why that line of work exists.
pub const DISCOUNT: f64 = 0.75;

// THE DISCOUNT IS HALF OF WHAT THE HELD-OUT TEXT WANTS, AND THE DIAL IS HOW THAT IS CORRECTED.
// The dial multiplies the escape mass in the row price, with the denominator following it so the
// 256 prices still sum to one; a dial of one is the form above, exactly. That equivalence is not
// taken on a test's word: at dial one the counter's three costs were hashed over every byte of the
// 709,942-byte training text and matched the parent commit's stream, 75e3845c62048e63. Measured on
// the clean Arabic split at order 6, adapting, with the dial held at 1.8: 1.5407 to
// 1.5316 bits a byte within register and 1.7879 to 1.7821 across, for 8 bytes of model, J from
// 1,812,686 to 1,812,464 and from 3,822,257 to 3,819,657. The optimum is flat: every value from 1.5
// to 2.2 lands within 0.002 bits of the others in both registers, so the number 1.8 is a round one
// inside a plateau and not a point fitted to a corpus. Fitted on a 70,000-byte tail of the training
// text by the gradient rather than chosen, it lands at 1.904 and reads the same.
//
// WHAT THIS REFRAMES. The counter's six refinements - class key, learned equivalence, geometry,
// additive prior, inheritance chain, escape estimator - and the ladder all lowered the weight a row
// gives its own counts. The reading was that they cost across register and gained within. Measured
// here, B is too low in both registers: raising the escape mass gains within as well as across, so
// every one of those seven was moving away from the optimum rather than trading one register for
// the other. The thin-evidence story was wrong, and this is the measurement that says so.
pub const DIAL: f64 = 1.8;

/// The order the stream keys on, in bytes: the letters, not the characters.
pub const STREAM_ORDER: usize = 6;

// A LADDER OF LEVELS WAS MEASURED HERE AND IS NOT IN THE TREE. Every level from two bytes up
// to the order, each interpolated into the one below it with the Dirichlet form
// `p = (hit + lambda * lower) / (row_total + lambda)`, was built and swept over lambda and the
// order on the clean Arabic split, and every row of the sweep passed the noise gate that
// `nothing_in_the_text_is_not_learned` now enforces. The best sound setting was lambda 50 at
// order 10, chosen on a validation slice of the training text and then read once on the held-out
// document: 1.4941 bits a byte against this counter's 1.5704, at 217,640 contexts and 9,343,792
// bytes of table against 35,885 and 912,675.
//
// It is refused for two reasons and both are numbers. The gain is 0.0763 bits a byte for 10.2x
// the memory, and the marginal step from order 8 to order 10 is 0.027 bits for 2.4x more memory.
// And most of the gain is the document: the same setting reads 1.3438 on a held-out slice of the
// same text and 1.4941 on a different document, so what the tenth level buys is the training
// document's own long contexts, which is memorising a document and not reading Arabic.
//
// It is also the reason the noise test is a gate with a five hundredths tolerance. An earlier
// mixing rule, `own = (hit + 0.5) / (row_total + 0.5 * distinct)` interpolated with a weight of
// `row_total / (row_total + 0.05)`, read 1.2418 on Arabic and 2.70 bits a byte on uniform random
// letters whose floor is 4.70: a row holding one observation was certain, so no byte could cost
// more than 1.66 bits, and the number was that ceiling. It beat chance on noise, which is how it
// was caught.

/// How many fine contexts a stream keeps before it stops opening new ones.
///
/// A counter over an endless text has no natural size, so this is the bound: past
/// it a context that is already held still counts, and a context the table has
/// never seen is answered by the coarse row alone. What that costs in bits is
/// what the run reports, so the cap is a measured trade and not a guess.
pub const STREAM_CAP: usize = 4 << 20;

/// A row: the symbols that followed a key, and how many times each did.
type Row = Vec<(u8, u32)>;

/// What one byte cost under each level, in bits.
///
/// Three prices for the same byte, from the same tables: the unigram (no context),
/// the coarse row (the last two bytes), and the fine row with the coarse one behind
/// it. A run that prints only the last one has no scale to put it on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub unigram: f64,
    pub coarse: f64,
    pub fine: f64,
}

/// The objective every change here is judged by, stated in the README under "The objective":
///
/// ```text
/// J = H·N + 8·V
/// ```
///
/// H is bits a byte on the data, N the bytes of data, V the bytes of model. A change lands when J
/// falls, and a change that trades H for V, or V for H, has to show which way J moved.
///
/// The counter, counting as the bytes arrive.
///
/// THE FOUR NUMBERS, ALWAYS QUOTED TOGETHER. Trained on /downloads/arabic_train_clean-34f5ee3d.txt,
/// read on /downloads/arabic_test_clean-1e7336f0.txt (the same register as the training text) and on
/// 245,945 characters of Arabic Wikipedia from articles it never held (a different register):
/// 216,452 bytes of table, 1.7454 bits a byte within register, 3.3744 across registers, and 1.7879
/// for a counter that keeps counting on the document it reads |measured. A compressor reads that same
/// Wikipedia document at 1.529 (bzip2) and 1.486 (ppmd), so the cross-register gap is adaptation and
/// not the model: adapting closes 2.03 of the 2.29 bits between the static number and bzip2, and
/// holding the base fixed while the rows adapt gives 0.33 of that back. Any comparison against
/// published work has to say which of the four it is quoting.
pub struct Counter {
    order: usize,
    cap: usize,
    /// The last `order` bytes, in arrival order starting at `at`.
    ring: Vec<u8>,
    at: usize,
    fine: HashMap<u64, Row, BuildHasherDefault<Multiply>>,
    coarse: HashMap<u32, Row, BuildHasherDefault<Multiply>>,
    unigram: Vec<u64>,
    total: u64,
    /// Whether the level below the rows - the coarse rows and the counts with no context - stops
    /// counting. A counter that reads a new document with its base held learns the new document's
    /// contexts without moving the distribution it falls back to, which is the language it already
    /// had.
    freeze_base: bool,
    /// Contexts refused because the table was at its cap, so a run can say how
    /// much of the text met a table that had stopped growing.
    refused: u64,
    /// The dial on the weight a row gives its own counts. One is the discount as it stands.
    dial: f64,
    /// How far the dial moves per bit of the position just priced, or zero to leave it fixed.
    dial_rate: f64,
    /// Whether a row's weight on the level below takes the Dirichlet shape instead of the discount's.
    /// Zero is the discount as it stands; one is `c * k/(N+k)`, which is what the held-out text
    /// wants and what the six refinements before it did not have.
    shape: u8,
    /// The one constant that shape is scaled by, fitted on a training tail and then held.
    shape_constant: f64,
    /// How far that constant moves per bit of the position just priced, or zero to leave it fixed.
    shape_rate: f64,
}

impl Counter {
    pub fn new(order: usize, cap: usize) -> Counter {
        Counter {
            order,
            cap,
            ring: vec![0u8; order],
            at: 0,
            fine: HashMap::default(),
            coarse: HashMap::default(),
            unigram: vec![0u64; 256],
            total: 0,
            freeze_base: false,
            refused: 0,
            dial: 1.0,
            dial_rate: 0.0,
            shape: 0,
            shape_constant: 1.0,
            shape_rate: 0.0,
        }
    }

    /// The same counter with a row's weight on the level below taken from a shape rather than from
    /// the discount, scaled by one constant that can be fitted per position. Shape zero leaves the
    /// discount alone, and when a shape is set the dial does not apply: the dial corrects a constant
    /// inside the discount's arithmetic, and the shape replaces that arithmetic.
    pub fn with_shape(mut self, shape: u8, constant: f64, rate: f64) -> Counter {
        self.shape = shape;
        self.shape_constant = constant;
        self.shape_rate = rate;
        self
    }

    /// Where the shape's constant ended up: one number, 8 bytes, and the whole cost of the change.
    pub fn shape_constant(&self) -> f64 {
        self.shape_constant
    }

    /// The same counter with the dial set, and moved by this much per bit of the position just priced.
    /// A rate of zero leaves the dial where it is put.
    pub fn with_dial(mut self, dial: f64, dial_rate: f64) -> Counter {
        self.dial = dial;
        self.dial_rate = dial_rate;
        self
    }

    /// Where the dial ended up: the one number the run reports beside the bits.
    pub fn dial(&self) -> f64 {
        self.dial
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// How many fine contexts the table holds.
    pub fn contexts(&self) -> usize {
        self.fine.len()
    }

    /// How many bytes met a context the table had no room to open.
    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    /// The fine rows, as the packed table reads them: the key and the symbols that followed it.
    pub fn fine_rows(&self) -> impl Iterator<Item = (u64, &[(u8, u32)])> {
        self.fine.iter().map(|(key, row)| (*key, row.as_slice()))
    }

    /// The coarse rows, keyed by the last two bytes.
    pub fn coarse_rows(&self) -> impl Iterator<Item = (u32, &[(u8, u32)])> {
        self.coarse.iter().map(|(key, row)| (*key, row.as_slice()))
    }

    /// Hold the base: the rows keep counting and the coarse level and the counts with no context do
    /// not. Nothing else about the chain changes.
    pub fn freeze_base(&mut self, freeze: bool) {
        self.freeze_base = freeze;
    }

    /// The window the counter is holding, oldest first: the last `order` bytes it saw. A reader
    /// that starts from a zero window and one that starts from the end of the training text are
    /// two different measurements, and the difference is visible in the fourth decimal.
    pub fn window(&self) -> Vec<u8> {
        (0..self.order).map(|back| self.ring[(self.at + back) % self.order.max(1)]).collect()
    }

    /// The counts with no context at all, which the packed table keeps as they are.
    pub fn unigram_counts(&self) -> &[u64] {
        &self.unigram
    }

    /// A rough count of what the tables hold, for a run that has to say where its
    /// memory went: the keys and the rows, not the hasher's slack.
    pub fn held(&self) -> usize {
        let rows: usize = self.fine.values().map(Row::len).sum::<usize>() * (1 + 4);
        let coarse: usize = self.coarse.values().map(Row::len).sum::<usize>() * (1 + 4);
        self.fine.len() * 16 + rows + self.coarse.len() * 8 + coarse
    }

    /// The key of the last `order` bytes, folded the way the rest of the tree folds
    /// a window: the polynomial `poly_key` uses, over the ring in arrival order.
    fn key(&self) -> u64 {
        let mut key = 0u64;
        for back in 0..self.order {
            let at = (self.at + back) % self.order.max(1);
            key = key.wrapping_mul(POLY).wrapping_add(u64::from(self.ring[at]));
        }
        key
    }

    /// The key of the last two bytes, which is the backoff level.
    fn coarse_key(&self) -> u32 {
        if self.order == 0 {
            return 0;
        }
        let last = (self.at + self.order - 1) % self.order.max(1);
        let first = if self.order >= 2 {
            let before = (self.at + self.order - 2) % self.order.max(1);
            self.ring[before]
        } else {
            0
        };
        (u32::from(first) << 8) | u32::from(self.ring[last])
    }

    /// The price a row gives one symbol: its own count for the symbol, discounted, with the mass
    /// the discount takes away handed to the level below, over the counts the row holds.
    ///
    /// It is written once here because three places read it - the price of a byte on the read
    /// side, the price of a byte on the count side, and the sum-to-one check - and a row that is
    /// priced two ways is a row that sums to one in one place and not in the other.
    /// The same price with the dial on the row's own weight: the escape mass is multiplied by the dial
    /// and the denominator follows it, so the 256 prices still sum to one. A dial of one is the
    /// discount exactly.
    fn price_dial(row: &Row, target: u8, lower: f64, dial: f64) -> f64 {
        let (hit, total, distinct) = Self::hit(Some(row), target);
        if total <= 0.0 {
            return lower;
        }
        let escape = DISCOUNT * distinct;
        let denominator = total + (dial - 1.0) * escape;
        if denominator <= 0.0 {
            return lower;
        }
        (((hit - DISCOUNT).max(0.0) + dial * escape * lower) / denominator).max(1e-12)
    }

    /// The weight a row of `total` counts over `distinct` symbols puts on the level below it.
    ///
    /// The discount's weight is `D * k / N`, which trusts a row linearly in its total. A bound on the
    /// error of an estimate from N observations falls as the square root of N and grows with the
    /// number of outcomes, and the coding-side shape for that is the Dirichlet one, `k / (N + k)`:
    /// it still falls with the total, but it falls faster on the rows that have hardly any counts,
    /// which are the rows that decide an across-register number. Clamped, because a weight above one
    /// would price the level below as more likely than the row itself.
    fn shape_weight(shape: u8, distinct: f64, total: f64, constant: f64) -> f64 {
        if total <= 0.0 {
            return 1.0;
        }
        match shape {
            1 => (constant * distinct / (total + distinct)).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// The mixture a shape prices with: the row's own distribution and the level below it, in the
    /// weight the shape gives. It sums to one over the 256 symbols for any weight at all, because
    /// the row's counts sum to its total and the level below sums to one.
    fn price_shaped(row: &Row, target: u8, lower: f64, shape: u8, constant: f64) -> f64 {
        let (hit, total, distinct) = Self::hit(Some(row), target);
        if total <= 0.0 {
            return lower;
        }
        let weight = Self::shape_weight(shape, distinct, total, constant);
        ((1.0 - weight) * hit / total + weight * lower).max(1e-12)
    }

    /// The one place a row is priced: the discount with its dial, or a shape with its constant.
    fn price_of(row: &Row, target: u8, lower: f64, dial: f64, shape: u8, constant: f64) -> f64 {
        if shape == 0 {
            Self::price_dial(row, target, lower, dial)
        } else {
            Self::price_shaped(row, target, lower, shape, constant)
        }
    }

    fn hit(row: Option<&Row>, target: u8) -> (f64, f64, f64) {
        let Some(row) = row else {
            return (0.0, 0.0, 0.0);
        };
        let mut count = 0f64;
        let mut total = 0f64;
        for (symbol, seen) in row.iter() {
            total += f64::from(*seen);
            if *symbol == target {
                count = f64::from(*seen);
            }
        }
        (count, total, row.len() as f64)
    }

    /// The probability the chain gives one symbol, which is the price a byte costs.
    ///
    /// It is here as a probability and not only as a cost so the one thing a model has to do can
    /// be checked: the 256 numbers sum to one. `the_distribution_sums_to_one` adds them on 2,000
    /// contexts of real text, over rows holding one symbol, rows holding many, and rows the table
    /// does not hold at all.
    pub fn probability(&self, target: u8) -> f64 {
        let unigram = ((self.unigram[usize::from(target)] as f64 + 0.5)
            / (self.total as f64 + 0.5 * 256.0))
            .max(1e-12);
        let coarse = if self.order >= 2 {
            match self.coarse.get(&self.coarse_key()) {
                Some(row) => {
                    Self::price_of(row, target, unigram, self.dial, self.shape, self.shape_constant)
                }
                None => unigram,
            }
        } else {
            unigram
        };
        if self.order < 3 {
            return coarse;
        }
        match self.fine.get(&self.key()) {
            Some(row) => {
                Self::price_of(row, target, coarse, self.dial, self.shape, self.shape_constant)
            }
            None => coarse,
        }
    }

    /// How many fine contexts the table holds, for a run that reports what pruning kept.
    pub fn fine_len(&self) -> usize {
        self.fine.len()
    }

    /// What each context earns: over this text, the bits the row saves against pricing the byte from
    /// the level below alone. A row that saves less than it costs to store is a row that should not
    /// be stored, and this is the number that decides it.
    pub fn contributions(&mut self, text: &[u8]) -> HashMap<u64, f64> {
        let mut out: HashMap<u64, f64> = HashMap::default();
        for byte in text.iter() {
            let key = self.key();
            let costs = self.read(*byte);
            *out.entry(key).or_insert(0.0) += costs.coarse - costs.fine;
        }
        out
    }

    /// Drop every context that earns less than `bits` over the text it was counted on, and say how
    /// many went. The table prices exactly as before for the contexts that stay.
    pub fn prune(&mut self, text: &[u8], bits: f64) -> usize {
        let earnings = self.contributions(text);
        let before = self.fine.len();
        self.fine.retain(|key, _| earnings.get(key).copied().unwrap_or(0.0) >= bits);
        before - self.fine.len()
    }

    /// Prune at the threshold the encoding itself gives: a context that earns less than the bits it
    /// occupies in the packed table costs more to store than it saves. The number comes from the
    /// table's own size and not from the bits a document then reads, so a run cannot choose it after
    /// seeing the answer.
    pub fn prune_to_pay(&mut self, text: &[u8]) -> (usize, f64) {
        let contexts = self.fine.len().max(1);
        let packed = Packed::build(self, Pack::safe()).size();
        let bits = 8.0 * packed as f64 / contexts as f64;
        (self.prune(text, bits), bits)
    }

    /// Whether the fine table holds the context the reader is standing in. A run that asks this is
    /// asking how much of what it is reading it has already counted.
    pub fn holds(&self) -> bool {
        self.order >= 3 && self.fine.contains_key(&self.key())
    }

    /// What the byte after the current context costs, before it is counted.
    pub fn cost(&self, target: u8) -> Costs {
        let fine = if self.order >= 3 { Some(self.key()) } else { None };
        self.cost_at(fine, self.coarse_key(), target)
    }

    /// The same price, with the two keys the caller already computed.
    ///
    /// A byte costs a lookup at each level and then a count at each level, and the keys
    /// are the same for both: the first version folded the window four times for one
    /// byte, twice to price it and twice to count it. This is that fold done once.
    fn cost_at(&self, fine_key: Option<u64>, coarse_key: u32, target: u8) -> Costs {
        // Three levels, each interpolated into the one below it, and the bottom one
        // smoothed over the alphabet. The chain is the point: a row that discounts
        // has to hand what it gives up to a distribution that already knows the
        // language, not to a flat one over 256 symbols, because a flat one is the
        // same as no model and a row that has never seen this symbol would then
        // cost more than the unigram it was supposed to improve on.
        let unigram = ((self.unigram[usize::from(target)] as f64 + 0.5) / (self.total as f64 + 0.5 * 256.0)).max(1e-12);
        let coarse = if self.order >= 2 {
            match self.coarse.get(&coarse_key) {
                Some(row) => {
                    Self::price_of(row, target, unigram, self.dial, self.shape, self.shape_constant)
                }
                None => unigram,
            }
        } else {
            unigram
        };
        let fine = if self.order >= 3 {
            match fine_key.and_then(|key| self.fine.get(&key)) {
                Some(row) => {
                    Self::price_of(row, target, coarse, self.dial, self.shape, self.shape_constant)
                }
                None => coarse,
            }
        } else {
            coarse
        };
        Costs { unigram: -unigram.log2(), coarse: -coarse.log2(), fine: -fine.log2() }
    }

    /// Move the window onto the byte without counting it: the read side of a
    /// measurement, where the text is scored and must not change the tables.
    fn advance(&mut self, byte: u8) {
        if self.order > 0 {
            self.ring[self.at] = byte;
            self.at = (self.at + 1) % self.order;
        }
    }

    /// Count the byte, then move the window onto it.
    pub fn learn(&mut self, byte: u8) {
        let fine = if self.order >= 3 { Some(self.key()) } else { None };
        self.learn_at(fine, self.coarse_key(), byte);
    }

    /// The same count, with the two keys the caller already computed.
    fn learn_at(&mut self, fine_key: Option<u64>, coarse_key: u32, byte: u8) {
        if self.order >= 3 {
            let key = fine_key.unwrap_or_else(|| self.key());
            match self.fine.get_mut(&key) {
                Some(row) => bump(row, byte),
                None => {
                    if self.fine.len() < self.cap {
                        self.fine.insert(key, vec![(byte, 1)]);
                    } else {
                        self.refused += 1;
                    }
                }
            }
        }
        if self.order > 0 && !self.freeze_base {
            match self.coarse.get_mut(&coarse_key) {
                Some(row) => bump(row, byte),
                None => {
                    self.coarse.insert(coarse_key, vec![(byte, 1)]);
                }
            }
        }
        if !self.freeze_base {
            self.unigram[usize::from(byte)] += 1;
            self.total += 1;
        }
        self.advance(byte);
    }

    /// The price of the byte, and then the byte is counted: the training side.
    ///
    /// The price is read off each row as it stands and the count is added after it, which is the
    /// order the two separate passes ran in. What changes is that the row is found once instead of
    /// twice: the fine table was looked up to price the byte and looked up again to count it, and a
    /// lookup in that table is a walk out to memory the size of the text's contexts, so the second
    /// one was a walk that did not have to happen.
    pub fn observe(&mut self, byte: u8) -> Costs {
        let fine_key = if self.order >= 3 { Some(self.key()) } else { None };
        let coarse_key = self.coarse_key();
        let unigram = ((self.unigram[usize::from(byte)] as f64 + 0.5)
            / (self.total as f64 + 0.5 * 256.0))
            .max(1e-12);
        let coarse = if self.order >= 2 {
            match self.coarse.get_mut(&coarse_key) {
                Some(row) => {
                    let price =
                        Self::price_of(row, byte, unigram, self.dial, self.shape, self.shape_constant);
                    if !self.freeze_base {
                        bump(row, byte);
                    }
                    price
                }
                None => {
                    if !self.freeze_base {
                        self.coarse.insert(coarse_key, vec![(byte, 1)]);
                    }
                    unigram
                }
            }
        } else {
            unigram
        };
        let fine = match fine_key {
            Some(key) => match self.fine.get_mut(&key) {
                Some(row) => {
                    let price =
                        Self::price_of(row, byte, coarse, self.dial, self.shape, self.shape_constant);
                    bump(row, byte);
                    price
                }
                None => {
                    if self.fine.len() < self.cap {
                        self.fine.insert(key, vec![(byte, 1)]);
                    } else {
                        self.refused += 1;
                    }
                    coarse
                }
            },
            None => coarse,
        };
        // The dial moves on the position just priced: the gradient of its own cost with respect to the
        // dial, which needs only the row it was priced from and the level below it.
        if self.dial_rate > 0.0
            && let Some(row) = fine_key.and_then(|key| self.fine.get(&key))
        {
            let (_, total, distinct) = Self::hit(Some(row), byte);
            let escape = DISCOUNT * distinct;
            let denominator = total + (self.dial - 1.0) * escape;
            if total > 0.0 && escape > 0.0 && denominator > 0.0 {
                let probability = fine.max(1e-12);
                let slope = escape * (coarse - probability) / denominator;
                let cost_slope = -slope / (probability * std::f64::consts::LN_2);
                self.dial = (self.dial - self.dial_rate * cost_slope).clamp(0.05, 20.0);
            }
        }
        if !self.freeze_base {
            self.unigram[usize::from(byte)] += 1;
            self.total += 1;
        }
        self.advance(byte);
        Costs { unigram: -unigram.log2(), coarse: -coarse.log2(), fine: -fine.log2() }
    }

    /// The same table, built by sorting the contexts instead of hashing every window as it arrives.
    ///
    /// The incremental build opens a row the first time a context is seen and bumps it after that,
    /// so the table is a function of the text and not of the order the rows were met in, with one
    /// exception: the symbols inside a row are in the order they first followed that context, and
    /// that is the order the walk below reproduces. A radix sort over the `order` bytes of every
    /// position, the oldest byte sorted last, brings equal contexts together and leaves them in the
    /// order they arrived; a run-length walk then counts each run's symbols. The result is the table
    /// the walk builds, row for row: same contexts, same symbols in the same order, same counts.
    ///
    /// Returns false and leaves the counter untouched when the text holds more contexts than the cap.
    /// Which contexts a full table refuses is the order they were first seen, and that is the one
    /// thing a sorted walk cannot say, so the caller falls back to the incremental build there.
    /// The same answer for a counter whose dial moves per priced position (there is nothing to price
    /// here) and for one holding its base (there is nothing to hold).
    pub fn fill(&mut self, text: &[u8]) -> bool {
        let order = self.order;
        if order < 3 || self.freeze_base || self.dial_rate > 0.0 || text.len() > u32::MAX as usize {
            return false;
        }
        // The counts with no context: every byte of the text, the first `order` of them included.
        let mut unigram = vec![0u64; 256];
        for byte in text.iter() {
            unigram[usize::from(*byte)] += 1;
        }
        // The positions, sorted by their context. Least significant byte first: the newest byte of
        // the context is the last one, so the oldest is sorted last and is the one the runs end up
        // ordered by.
        let mut positions: Vec<u32> = (0..text.len() as u32).collect();
        let mut scratch: Vec<u32> = vec![0; text.len()];
        for level in (0..order).rev() {
            // The byte this pass sorts on is `shift` places before the position, and only the first
            // `shift` positions of the text reach past its start, so the padding is a branch on the
            // position and not index arithmetic in the inner loop.
            let shift = order - level;
            let mut counts = [0usize; 256];
            for position in positions.iter() {
                let at = *position as usize;
                counts[usize::from(if at >= shift { text[at - shift] } else { 0 })] += 1;
            }
            let mut starts = [0usize; 256];
            let mut sum = 0usize;
            for value in 0..256 {
                starts[value] = sum;
                sum += counts[value];
            }
            for position in positions.iter() {
                let at = *position as usize;
                let byte = usize::from(if at >= shift { text[at - shift] } else { 0 });
                scratch[starts[byte]] = *position;
                starts[byte] += 1;
            }
            std::mem::swap(&mut positions, &mut scratch);
        }
        // How many runs there are, before anything is written: a text past the cap is refused whole.
        let mut runs = 0usize;
        let mut start = 0usize;
        while start < positions.len() {
            let mut end = start + 1;
            while end < positions.len() && same_context(text, positions[end - 1], positions[end], order) {
                end += 1;
            }
            runs += 1;
            start = end;
        }
        if runs > self.cap {
            return false;
        }
        let mut fine: HashMap<u64, Row, BuildHasherDefault<Multiply>> = HashMap::default();
        fine.reserve(runs);
        let mut start = 0usize;
        while start < positions.len() {
            let mut end = start + 1;
            while end < positions.len() && same_context(text, positions[end - 1], positions[end], order) {
                end += 1;
            }
            let at = positions[start] as isize;
            let mut key = 0u64;
            for level in 0..order {
                key = key.wrapping_mul(POLY).wrapping_add(u64::from(context_byte(text, at + level as isize - order as isize)));
            }
            let mut row: Row = Vec::new();
            for position in positions[start..end].iter() {
                bump(&mut row, text[*position as usize]);
            }
            fine.insert(key, row);
            start = end;
        }
        // The backoff level: the two bytes before the position, in the order they arrived.
        let mut coarse: HashMap<u32, Row, BuildHasherDefault<Multiply>> = HashMap::default();
        for position in 0..text.len() {
            let first = context_byte(text, position as isize - 2);
            let last = context_byte(text, position as isize - 1);
            let key = (u32::from(first) << 8) | u32::from(last);
            match coarse.get_mut(&key) {
                Some(row) => bump(row, text[position]),
                None => {
                    coarse.insert(key, vec![(text[position], 1)]);
                }
            }
        }
        // The window the walk would be holding when the last byte had been counted.
        let held = text.len() % order;
        let mut ring = vec![0u8; order];
        for (back, byte) in text[text.len().saturating_sub(order)..].iter().enumerate() {
            ring[(held + back) % order] = *byte;
        }
        self.fine = fine;
        self.coarse = coarse;
        self.unigram = unigram;
        self.total = text.len() as u64;
        self.ring = ring;
        self.at = held;
        true
    }

    /// The price of the byte, and then the window moves onto it without counting
    /// it: the measurement side, where the text has never been trained on and
    /// must not be.
    pub fn read(&mut self, byte: u8) -> Costs {
        let fine = if self.order >= 3 { Some(self.key()) } else { None };
        let costs = self.cost_at(fine, self.coarse_key(), byte);
        self.advance(byte);
        costs
    }

    /// The tables, written where a stopped run can find them again.
    ///
    /// Nothing here is text: a row is a symbol and a count. The file is written
    /// beside its name and renamed onto it, so a run stopped while writing leaves
    /// the last whole checkpoint in place rather than half of a new one.
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let temp = format!("{path}.writing");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&temp)?);
        out.write_all(b"RUTRIXON")?;
        out.write_all(&2u32.to_le_bytes())?;
        out.write_all(&(self.order as u32).to_le_bytes())?;
        out.write_all(&self.total.to_le_bytes())?;
        out.write_all(&self.refused.to_le_bytes())?;
        // The cap and whether the base is held are part of the state, and neither was in the first
        // version of this file: a resumed run then grew a table the stopped run had closed, and
        // counted a base the stopped run was holding. Both change what the next byte costs, so a
        // checkpoint that dropped them gave a different run the same name.
        out.write_all(&(self.cap as u64).to_le_bytes())?;
        out.write_all(&[u8::from(self.freeze_base)])?;
        // The window is part of the state: the next byte's key is built from it, so a
        // checkpoint that brought the tables back without it would answer a different
        // price for the first byte after the restart.
        out.write_all(&(self.at as u32).to_le_bytes())?;
        for byte in self.ring.iter() {
            out.write_all(&[*byte])?;
        }
        for count in self.unigram.iter() {
            out.write_all(&count.to_le_bytes())?;
        }
        out.write_all(&(self.coarse.len() as u64).to_le_bytes())?;
        for (key, row) in self.coarse.iter() {
            out.write_all(&key.to_le_bytes())?;
            write_row(&mut out, row)?;
        }
        out.write_all(&(self.fine.len() as u64).to_le_bytes())?;
        for (key, row) in self.fine.iter() {
            out.write_all(&key.to_le_bytes())?;
            write_row(&mut out, row)?;
        }
        out.flush()?;
        drop(out);
        std::fs::rename(&temp, path)
    }

    /// The tables back, and the same prices they gave before the stop: a run that stops and
    /// resumes prices every byte exactly as the run that never stopped, cap and held base
    /// included.
    pub fn load(path: &str) -> std::io::Result<Counter> {
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        {
            let total = bytes.len();
            let mut word = |n: usize, at: &mut usize| -> std::io::Result<u64> {
                let end = at.checked_add(n).ok_or_else(|| bad("a length that overflows"))?;
                if end > total {
                    return Err(bad("the file ends before it should"));
                }
                let mut value = 0u64;
                for (shift, byte) in bytes.get(*at..end).unwrap_or(&[]).iter().enumerate() {
                    value |= u64::from(*byte) << (8 * shift);
                }
                *at = end;
                Ok(value)
            };
            let head = bytes.get(..8).unwrap_or(&[]);
            if head != b"RUTRIXON".as_slice() {
                return Err(bad("not a counter checkpoint"));
            }
            let mut at = 8usize;
            let version = word(4, &mut at)?;
            if version != 1 && version != 2 {
                return Err(bad("a checkpoint from another version"));
            }
            let order = word(4, &mut at)? as usize;
            let counted = word(8, &mut at)?;
            let refused = word(8, &mut at)?;
            // Version 1 has neither of these, and its files are still read: the cap falls back to
            // the rule this function used to apply to every file, and the base is not held. A
            // version 1 file written under a cap of its own cannot give that cap back - it was
            // never written down - and that is the one thing this fix does not repair.
            let (cap, frozen) = if version >= 2 {
                (word(8, &mut at)? as usize, word(1, &mut at)? != 0)
            } else {
                (usize::MAX, false)
            };
            let mut counter = Counter::new(order, usize::MAX);
            counter.total = counted;
            counter.refused = refused;
            counter.freeze_base = frozen;
            let at_byte = word(4, &mut at)? as usize;
            counter.at = at_byte % counter.order.max(1);
            for slot in counter.ring.iter_mut().take(order) {
                *slot = word(1, &mut at)? as u8;
            }
            for slot in counter.unigram.iter_mut().take(256) {
                *slot = word(8, &mut at)?;
            }
            let coarse = word(8, &mut at)?;
            for _ in 0..coarse {
                let key = word(4, &mut at)? as u32;
                counter.coarse.insert(key, read_row(&mut word, &mut at)?);
            }
            let fine = word(8, &mut at)?;
            for _ in 0..fine {
                let key = word(8, &mut at)?;
                counter.fine.insert(key, read_row(&mut word, &mut at)?);
            }
            counter.cap = if version >= 2 { cap } else { counter.fine.len().max(STREAM_CAP) };
            Ok(counter)
        }
    }
}

// ---------------------------------------------------------------------------
// The counter, packed: the same chain read off a table that is encoded rather than hashed, and
// pruned to a budget. The hashed counter is the model; this is that model with a size, so that
// the two numbers a run reports are always a pair: the bits a byte and the bytes the table holds.
//
// Nothing here changes the chain. A row still prices a symbol as
// `(hit - D + D * distinct * lower) / total`, and `total` is the sum of the counts the row
// actually stores, so every pruned table sums to one over 256 symbols exactly as the hashed one
// does: what pruning changes is which rows and which symbols are there to be read, never the
// arithmetic that reads them. That is what makes the frontier a frontier and not a different model
// at every point.
// ---------------------------------------------------------------------------

/// What a packed table keeps and what it throws away. Every field is a budget decision, and every
/// combination of them is measured the same way, so the frontier is a set of pairs and not a claim.
///
/// THE CHEAP NUMBER IS THE FIRST SIGN OF A BROKEN CHAIN. The first version of `total_bits` stored a
/// row's total clipped to the field, which let a row's counts sum to more than its total. That table
/// read 1.4000 bits a byte on the held-out document, better than the counter it came from, and it
/// read that because its 256 probabilities summed to eleven: a distribution that sums to eleven can
/// price a byte below what the truth costs, and every cheap number after it is arithmetic on a lie.
/// The sum-to-one check caught it, and the next person to add a field here should assume it is the
/// check that will catch them too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pack {
    /// How many low bits of a context key survive. Fewer bits means keys collide and share a row:
    /// the counts are added together, which is a merge of two contexts and not a loss of a row.
    pub key_bits: u32,
    /// How wide a stored count is. A count wider than this saturates, and a row's total is the sum
    /// of the counts it stores, so a saturated row still sums to one.
    pub count_bits: u32,
    /// How many symbols a row keeps, most frequent first. Zero keeps every symbol it saw.
    pub tail: usize,
    /// A row whose observations total less than this is not stored at all.
    pub min_total: u32,
    /// How many fractional bits the excess scale has, or zero for a table that stores counts.
    ///
    /// In excess mode a row stores the deviation of its own price from what the level below would
    /// have priced, quantised to `1 / 2^excess_bits`, and a deviation that rounds to zero is not
    /// stored at all. A row that looks like its base then costs its key and its offset and nothing
    /// else, and the largest deviation any row can claim is 127 steps, which is what stops a row
    /// with one observation from being certain.
    pub excess_bits: u32,
    /// How many bits of the row's observed total are stored. Zero derives the total from the
    /// counts the row keeps, which is what the hashed counter does. Anything else stores the total
    /// as it was observed, so that a row which dropped a symbol or saturated a count still knows
    /// how much of its mass it is not showing, and hands that mass to the level below instead of
    /// spreading it over the symbols it kept. That is the difference between a row that is
    /// confident and a row that is certain: the first is a model, the second is a ceiling.
    pub total_bits: u32,
}

impl Pack {
    pub const fn new(key_bits: u32, count_bits: u32, tail: usize, min_total: u32) -> Pack {
        Pack { key_bits, count_bits, tail, min_total, total_bits: 0, excess_bits: 0 }
    }

    /// The same pack, storing each row as the deviation from the level below instead of counts.
    pub const fn with_excess(self, excess_bits: u32) -> Pack {
        Pack { excess_bits, ..self }
    }

    /// The same pack, storing the row's observed total at this width.
    ///
    /// This is what makes the quantised distribution possible, and it is measured as an option and
    /// not as the default: 32 key bits, 8-bit counts and an 8-bit total read 460,680 bytes at
    /// 1.5615 bits a byte on the clean held-out document |measured and 3.6144 on the Arabic
    /// Wikipedia document the training text never held |measured, against this pack's 1.5704 and
    /// 3.6198. The gain is real on both documents and it is 0.0054 on the one that was not used to
    /// build anything, for 160,933 more bytes than `safe()` - more than half the safe table's whole
    /// size. It stays a documented option: a gain that small does not buy that much memory.
    pub const fn with_total(self, total_bits: u32) -> Pack {
        Pack { total_bits, ..self }
    }

    fn total_cap(&self) -> u32 {
        if self.total_bits == 0 || self.total_bits >= 32 {
            u32::MAX
        } else {
            (1u32 << self.total_bits) - 1
        }
    }

    fn key_mask(&self) -> u64 {
        if self.key_bits >= 64 { u64::MAX } else { (1u64 << self.key_bits) - 1 }
    }

    fn count_cap(&self) -> u32 {
        if self.count_bits >= 32 { u32::MAX } else { (1u32 << self.count_bits) - 1 }
    }
}

impl Pack {
    /// The configuration that lands: thirty-two key bits, eight-bit counts, a row seen once not
    /// stored at all, and every row stored as its tilt of the level below rather than as counts.
    ///
    /// THE TILT IS THE MODEL. A model that only works on the register it was trained on is a lookup
    /// table. On the clean held-out document the count encoding is better - 1.5704 against 1.7454 -
    /// and on 245,945 characters of Arabic Wikipedia the training text never held the tilt is better
    /// by 0.2454: 3.3744 against 3.6198 |measured. Across registers is worth more than within one.
    ///
    /// The rows seen once are not neutral, they are damage. They are 27.6% of the rows on the clean
    /// Arabic split, 9,907 of 35,885, and on the document they were counted on they cost nothing to
    /// drop. On a register the table has not met they are worse than no row at all: dropping them
    /// takes the count encoding from 3.8162 to 3.6198 bits a byte |measured. A row that has seen a
    /// symbol once and nothing else is certain, and certainty from one observation is what the noise
    /// gate exists to catch; here it is caught by the document instead.
    ///
    /// The memory is the smaller half of the argument. This table is 268,608 bytes.
    pub const fn safe() -> Pack {
        Pack { key_bits: 32, count_bits: 8, tail: 0, min_total: 2, total_bits: 0, excess_bits: 3 }
    }

    /// The count encoding: the same table with each row stored as its counts, which reads better on
    /// a document from the register the table was built on and worse on one from another.
    ///
    /// Clean held-out document /downloads/arabic_test_clean-1e7336f0.txt: 299,747 bytes, 1.5704
    /// bits a byte. Arabic Wikipedia, different articles, 245,945 characters: 299,747 bytes, 3.6198
    /// |measured. `safe()` reads 1.7454 and 3.3744 at 268,608 bytes on the same two documents, so
    /// this is the option to reach for when the text being read is known to be from the register
    /// the table was built on, and it is named for that and nothing else.
    pub const fn known_register() -> Pack {
        Pack { key_bits: 32, count_bits: 8, tail: 0, min_total: 2, total_bits: 8, excess_bits: 0 }
    }
}

impl Default for Pack {
    fn default() -> Pack {
        Pack::new(64, 32, 0, 1)
    }
}

/// One level of the packed table: the keys in order, and the rows flat behind them.
#[derive(Clone, Default)]
struct PackedLevel {
    keys: Vec<u64>,
    /// The body each row uses. Two contexts that are the same state of the automaton - everything
    /// that can follow them is the same - point at the same body, which is what makes the table a
    /// DAG and what takes three quarters of its rows out of it.
    pointers: Vec<u32>,
    /// Where each body starts, with one past the end of the last.
    starts: Vec<u32>,
    symbols: Vec<u8>,
    counts: Vec<u32>,
    /// The deviation codes, in excess mode: one per stored symbol, in the same order as `symbols`.
    codes: Vec<i8>,
    /// The observed total of each row, at the pack's width. Equal to the sum of the counts when the
    /// pack derives it, which is when nothing was dropped and nothing saturated.
    totals: Vec<u32>,
}

impl PackedLevel {
    fn build<'a, I: Iterator<Item = (u64, &'a [(u8, u32)])>>(rows: I, pack: Pack) -> PackedLevel {
        let mask = pack.key_mask();
        let cap = pack.count_cap();
        let mut merged: std::collections::BTreeMap<u64, std::collections::BTreeMap<u8, u32>> =
            std::collections::BTreeMap::new();
        for (key, row) in rows {
            let slot = merged.entry(key & mask).or_default();
            for (symbol, seen) in row.iter() {
                let cell = slot.entry(*symbol).or_insert(0);
                *cell = cell.saturating_add(*seen);
            }
        }
        let mut level = PackedLevel::default();
        for (key, row) in merged.iter() {
            let observed = row.values().copied().fold(0u32, u32::saturating_add);
            if observed < pack.min_total {
                continue;
            }
            let mut kept: Vec<(u8, u32)> = row.iter().map(|(symbol, seen)| (*symbol, *seen)).collect();
            // Most frequent first, so the tail that goes is the least evidenced part of the row and
            // so that two runs of the same pack encode the same bytes.
            kept.sort_by(|one, other| other.1.cmp(&one.1).then(one.0.cmp(&other.0)));
            let total = if pack.total_bits == 0 {
                // Nothing stored: the total is the sum of the counts, each as wide as the pack
                // allows. This is the hashed counter's own arithmetic, and it has to stay exactly
                // that or the first point of the frontier is not the baseline.
                for (_, count) in kept.iter_mut() {
                    *count = (*count).min(cap);
                }
                kept.iter().map(|(_, count)| *count).fold(0u32, u32::saturating_add)
            } else {
                // The distribution stored rather than the counts: the row is scaled into the units
                // its total can hold, so its shape survives a narrow count and its mass is exact.
                let mut target = observed.min(pack.total_cap());
                if (kept.len() as u32) > target {
                    // More symbols than the stored total has units: only the most evidenced fit.
                    kept.truncate(target as usize);
                    target = kept.len() as u32;
                }
                quantise(&mut kept, observed, target);
                target
            };
            if pack.tail > 0 && kept.len() > pack.tail {
                kept.truncate(pack.tail);
            }
            level.keys.push(*key);
            level.starts.push(level.symbols.len() as u32);
            for (symbol, count) in kept {
                level.symbols.push(symbol);
                level.counts.push(count);
            }
            level.totals.push(total);
        }
        level.starts.push(level.symbols.len() as u32);
        level
    }

    /// The rows stored as what they add to the level below, not as counts.
    ///
    /// Each row keeps, for each symbol it saw, the deviation of its own price from the price the
    /// level below gives that symbol, quantised to `1 / 2^excess_bits`. A deviation that rounds to
    /// zero is not stored, so a row that says what its base already says costs its key and its
    /// offset and nothing else. The floor on a code stops a row taking away more than half of what
    /// the base gives a symbol, which is what keeps every price positive, and the ceiling of 127
    /// steps is what stops a row with one observation from being certain.
    fn build_excess<'a, I: Iterator<Item = (u64, &'a [(u8, u32)])>>(
        rows: I,
        pack: Pack,
        base: &dyn Fn(u64, u8) -> f64,
    ) -> PackedLevel {
        let mask = pack.key_mask();
        let scale = 1.0 / f64::from(1u32 << pack.excess_bits.min(24));
        let mut merged: std::collections::BTreeMap<u64, (u64, std::collections::BTreeMap<u8, u32>)> =
            std::collections::BTreeMap::new();
        for (key, row) in rows {
            // The last two bytes come back out of the polynomial key exactly: the fold is
            // `key = key * 257 + byte`, so the last byte is the key modulo 257 and the one before
            // it is the next digit. That is the coarse key the row's context already has.
            let last = key % POLY;
            let before = (key / POLY) % POLY;
            let coarse_key = (before << 8) | last;
            let slot = merged
                .entry(key & mask)
                .or_insert_with(|| (coarse_key, std::collections::BTreeMap::new()));
            for (symbol, seen) in row.iter() {
                let cell = slot.1.entry(*symbol).or_insert(0);
                *cell = cell.saturating_add(*seen);
            }
        }
        let mut level = PackedLevel::default();
        for (key, (coarse_key, row)) in merged.iter() {
            let observed = row.values().copied().fold(0u32, u32::saturating_add);
            if observed < pack.min_total {
                continue;
            }
            let total = f64::from(observed);
            let mut ordered: Vec<(&u8, &u32)> = row.iter().collect();
            ordered.sort_by(|one, other| other.1.cmp(one.1).then(one.0.cmp(other.0)));
            // The excess is a tilt of the base, not an addition to it: the row stores how many
            // steps of `2^scale` to multiply the base by on each symbol it holds, and the level
            // below multiplies every price by that weight and renormalises. A row that agrees with
            // its base stores no code at all; a row that disagrees by less than half a step stores
            // no code either, which is the whole point of quantising the deviation and not the row.
            let mut kept: Vec<(u8, i8)> = Vec::new();
            for (symbol, seen) in ordered {
                let own = f64::from(*seen) / total;
                let below = base(*coarse_key, *symbol);
                let ratio = (own / below).max(1e-30);
                let code = (ratio.log2() / scale).round().clamp(-127.0, 127.0) as i8;
                if code != 0 {
                    kept.push((*symbol, code));
                }
            }
            if pack.tail > 0 && kept.len() > pack.tail {
                kept.truncate(pack.tail);
            }
            level.keys.push(*key);
            level.starts.push(level.symbols.len() as u32);
            // The tilt does not price from a total, so nothing is stored for it and two rows with the
            // same codes are the same body whatever they were observed at.
            level.totals.push(if pack.total_bits > 0 { observed.min(pack.total_cap()) } else { 0 });
            for (symbol, code) in kept {
                level.symbols.push(symbol);
                level.codes.push(code);
            }
        }
        level.starts.push(level.symbols.len() as u32);
        level
    }

    /// Store every distinct body once and point the keys at it.
    ///
    /// The signature of a body is everything the price reads from it: the total it was observed at
    /// and the symbols with their counts or codes. Two rows with the same signature price every
    /// symbol identically, so sharing them cannot move a bit; `sharing_a_body_changes_no_price`
    /// walks the 256 prices of a sample of contexts through both forms and says so.
    fn share_bodies(&mut self) {
        let rows = self.keys.len();
        let mut pointers = Vec::with_capacity(rows);
        let mut starts = vec![0u32];
        let mut symbols: Vec<u8> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let mut codes: Vec<i8> = Vec::new();
        let mut totals: Vec<u32> = Vec::new();
        let mut index: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
        let shared = !self.codes.is_empty();
        for at in 0..rows {
            let start = self.starts[at] as usize;
            let end = self.starts[at + 1] as usize;
            let mut signature: Vec<u8> = Vec::with_capacity(4 + (end - start) * 5);
            signature.extend_from_slice(&self.totals[at].to_le_bytes());
            for item in start..end {
                signature.push(self.symbols[item]);
                if shared {
                    signature.push(self.codes[item] as u8);
                } else {
                    signature.extend_from_slice(&self.counts[item].to_le_bytes());
                }
            }
            let body = match index.get(&signature) {
                Some(body) => *body,
                None => {
                    let body = totals.len() as u32;
                    for item in start..end {
                        symbols.push(self.symbols[item]);
                        if shared {
                            codes.push(self.codes[item]);
                        } else {
                            counts.push(self.counts[item]);
                        }
                    }
                    starts.push(symbols.len() as u32);
                    totals.push(self.totals[at]);
                    index.insert(signature, body);
                    body
                }
            };
            pointers.push(body);
        }
        self.pointers = pointers;
        self.starts = starts;
        self.symbols = symbols;
        self.counts = counts;
        self.codes = codes;
        self.totals = totals;
    }

    /// The encoded size: a key and the offset that finds its row, then a symbol and its count.
    fn size(&self, key_bits: usize, count_bits: usize, total_bits: usize) -> usize {
        // The pointer that finds a body is as wide as the arena it points into, not as wide as a u32.
        let pointer_bits: usize = if self.totals.len() <= usize::from(u16::MAX) { 16 } else { 32 };
        let per_row = key_bits.div_ceil(8) + pointer_bits.div_ceil(8);
        let per_body = total_bits.div_ceil(8);
        if !self.codes.is_empty() {
            // A code is a signed byte beside the symbol, and there is no total to store: the row's
            // mass is what the level below gives it plus the codes it holds.
            return self.keys.len() * per_row + self.symbols.len() * 2 + self.totals.len() * per_body;
        }
        self.keys.len() * per_row + self.symbols.len() * (8 + count_bits) / 8 + self.totals.len() * per_body
    }

    /// What this level prices one symbol at, given the level below it as a function.
    fn price(&self, key: u64, symbol: u8, below: &dyn Fn(u8) -> f64, stored_total: bool) -> f64 {
        let (hit, total, distinct, missing) = self.hit(key, symbol, stored_total);
        if total > 0.0 {
            (((hit - DISCOUNT).max(0.0) + (DISCOUNT * distinct + missing) * below(symbol)) / total)
                .max(1e-12)
        } else {
            below(symbol)
        }
    }

    /// The price of a symbol in this level: what the row says about it, the row's total, how many
    /// symbols it holds, and how much of its mass it is not showing.
    fn hit(&self, key: u64, target: u8, stored_total: bool) -> (f64, f64, f64, f64) {
        let Ok(at) = self.keys.binary_search(&key) else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        // An unshared table has no pointers: its rows are its bodies, in order.
        let body = if self.pointers.is_empty() { at } else { self.pointers[at] as usize };
        let start = self.starts[body] as usize;
        let end = self.starts[body + 1] as usize;
        let mut count = 0f64;
        let mut kept = 0f64;
        for (symbol, seen) in self.symbols[start..end].iter().zip(self.counts[start..end].iter()) {
            kept += f64::from(*seen);
            if *symbol == target {
                count = f64::from(*seen);
            }
        }
        let total = if stored_total { f64::from(self.totals[body]) } else { kept };
        (count, total, (end - start) as f64, (total - kept).max(0.0))
    }
}

/// Scale a row's counts into `target` units so that they sum to exactly `target`, every symbol keeps
/// at least one unit, and the units the floor division leaves unspent land on the symbols with the
/// most evidence. A row quantised this way keeps its shape, which is the whole point: the price of a
/// symbol is its share of the row, and a share that is off by a unit out of two hundred and fifty is
/// a rounding error, while a share that is off because the row's total was clipped is a wrong model.
fn quantise(row: &mut [(u8, u32)], observed: u32, target: u32) {
    let symbols = row.len() as u64;
    let target64 = u64::from(target);
    if observed == target || target64 < symbols {
        return;
    }
    let observed64 = u64::from(observed);
    // One unit each first, then the rest in proportion, then the remainders by size.
    let remaining = target64 - symbols;
    let mut assigned = 0u64;
    let mut remainders: Vec<(u64, usize)> = Vec::with_capacity(row.len());
    for (at, (_, count)) in row.iter_mut().enumerate() {
        let ideal = u64::from(*count) * remaining;
        let share = ideal / observed64;
        *count = 1 + share as u32;
        assigned += share;
        remainders.push((ideal % observed64, at));
    }
    remainders.sort_by(|one, other| other.0.cmp(&one.0).then(one.1.cmp(&other.1)));
    let mut left = remaining - assigned;
    for (_, at) in remainders.iter() {
        if left == 0 {
            break;
        }
        row[*at].1 += 1;
        left -= 1;
    }
}

/// The hashed counter's tables, encoded and pruned to a `Pack`, read by the same chain.
pub struct Packed {
    order: usize,
    pack: Pack,
    fine: PackedLevel,
    coarse: PackedLevel,
    unigram: Vec<u64>,
    total: u64,
    ring: Vec<u8>,
    at: usize,
}

impl Packed {
    pub fn build(counter: &Counter, pack: Pack) -> Packed {
        Self::build_with(counter, pack, true)
    }

    /// The same table with every row holding its own body. Only the test that says sharing changes no
    /// price builds this; it is here so that the claim is checked against the form it came from.
    pub fn build_unshared(counter: &Counter, pack: Pack) -> Packed {
        Self::build_with(counter, pack, false)
    }

    fn build_with(counter: &Counter, pack: Pack, share: bool) -> Packed {
        // The coarse level is one hundred and forty-five rows on the clean split: there is nothing
        // there to prune, and it is the distribution every unheld context falls back to, so the
        // only thing the pack changes about it is how wide a count is.
        let coarse_pack = Pack::new(16, pack.count_bits, 0, 1);
        let mut coarse =
            PackedLevel::build(counter.coarse_rows().map(|(key, row)| (u64::from(key), row)), coarse_pack);
        // Shared before the fine level is built, because the excess encoding reads the level below
        // it and a level that has not been shared yet has no bodies to read.
        if share {
            coarse.share_bodies();
        }
        let unigram = counter.unigram_counts().to_vec();
        let total = counter.total();
        let fine = if pack.excess_bits > 0 {
            // The row is stored as its deviation from what the level below would have priced, so
            // the level below has to be built first: this is the only order that works.
            let unigram_of = |symbol: u8| {
                ((unigram[usize::from(symbol)] as f64 + 0.5) / (total as f64 + 0.5 * 256.0)).max(1e-12)
            };
            let stored_total = pack.total_bits > 0;
            let base = |coarse_key: u64, symbol: u8| {
                coarse.price(coarse_key, symbol, &unigram_of, stored_total)
            };
            PackedLevel::build_excess(counter.fine_rows(), pack, &base)
        } else {
            PackedLevel::build(counter.fine_rows(), pack)
        };
        let mut packed =
            Packed { order: counter.order(), pack, fine, coarse, unigram, total, ring: counter.window(), at: 0 };
        if share {
            packed.fine.share_bodies();
        }
        packed
    }

    pub fn pack(&self) -> Pack {
        self.pack
    }

    pub fn contexts(&self) -> usize {
        self.fine.keys.len()
    }

    pub fn entries(&self) -> usize {
        self.fine.symbols.len()
    }

    /// How many distinct bodies the rows share.
    pub fn bodies(&self) -> usize {
        self.fine.totals.len()
    }

    pub fn coarse_rows(&self) -> usize {
        self.coarse.keys.len()
    }

    pub fn coarse_entries(&self) -> usize {
        self.coarse.symbols.len()
    }

    pub fn fine_bytes(&self) -> usize {
        self.fine.size(
            self.pack.key_bits as usize,
            self.pack.count_bits as usize,
            self.pack.total_bits as usize,
        )
    }

    pub fn coarse_bytes(&self) -> usize {
        self.coarse.size(16, self.pack.count_bits as usize, self.pack.total_bits as usize)
    }

    /// How much of the table is the same row written twice.
    ///
    /// Two contexts are the same state of a suffix automaton exactly when everything that can follow
    /// them is the same, and this table stores that as a row. So the number of distinct row bodies is
    /// the number of states a DAG would hold, and the difference from the row count is what a DAG
    /// would save: the keys still have to be there, and each one points at a body instead of holding
    /// it. Returns (rows, distinct bodies, the bytes the fine level would take if every body were
    /// stored once).
    pub fn deduplicated(&self) -> (usize, usize, usize) {
        (self.fine.keys.len(), self.fine.totals.len(), self.size())
    }

    /// The bytes the table holds: both levels and the 256 counts with no context at all.
    pub fn size(&self) -> usize {
        self.fine_bytes() + self.coarse_bytes() + self.unigram.len() * 8
    }

    fn key(&self) -> u64 {
        let mut key = 0u64;
        for back in 0..self.order {
            let at = (self.at + back) % self.order.max(1);
            key = key.wrapping_mul(POLY).wrapping_add(u64::from(self.ring[at]));
        }
        key & self.pack.key_mask()
    }

    fn coarse_key(&self) -> u64 {
        if self.order == 0 {
            return 0;
        }
        let last = (self.at + self.order - 1) % self.order.max(1);
        let first = if self.order >= 2 {
            let before = (self.at + self.order - 2) % self.order.max(1);
            self.ring[before]
        } else {
            0
        };
        u64::from((u32::from(first) << 8) | u32::from(self.ring[last]))
    }

    /// The price of a symbol in excess mode: the base the level below gives it, tilted by the
    /// deviations the row stores.
    ///
    /// On a symbol the row stores, the price is `base + code * scale`. On every other symbol it is
    /// `base * (1 - stored) / (1 - base_on_row)`, where `stored` is the mass the codes give the
    /// symbols they name: the part of the distribution the row says nothing about takes up exactly
    /// what the part it does say leaves, so the 256 prices sum to one whatever the codes are. That
    /// is why this encoding cannot break the invariant, and it is the reason it is worth trying:
    /// the row is a correction to a distribution that is already a distribution.
    fn excess_price(&self, key: u64, target: u8, below: &dyn Fn(u8) -> f64) -> f64 {
        let Ok(at) = self.fine.keys.binary_search(&key) else {
            return below(target);
        };
        let body = if self.fine.pointers.is_empty() { at } else { self.fine.pointers[at] as usize };
        let start = self.fine.starts[body] as usize;
        let end = self.fine.starts[body + 1] as usize;
        let scale = 1.0 / f64::from(1u32 << self.pack.excess_bits.min(6));
        // The normaliser costs one multiplication a stored symbol and no more: the level below sums
        // to one over 256 symbols, so its mass plus the change the row's weights make to it is the
        // whole of `Z`, and the symbols the row says nothing about keep the weight of one.
        let mut normaliser = 1.0f64;
        let mut here = 1.0f64;
        for (symbol, code) in self.fine.symbols[start..end].iter().zip(self.fine.codes[start..end].iter()) {
            let weight = (f64::from(*code) * scale).exp2();
            normaliser += below(*symbol) * (weight - 1.0);
            if *symbol == target {
                here = weight;
            }
        }
        if normaliser <= 0.0 {
            return below(target);
        }
        (below(target) * here / normaliser).max(1e-12)
    }

    /// The three prices for one symbol, as probabilities, before any of them is a cost in bits.
    fn probabilities(&self, fine_key: Option<u64>, coarse_key: u64, target: u8) -> (f64, f64, f64) {
        let unigram_of = |symbol: u8| {
            ((self.unigram[usize::from(symbol)] as f64 + 0.5) / (self.total as f64 + 0.5 * 256.0))
                .max(1e-12)
        };
        let stored_total = self.pack.total_bits > 0;
        let coarse_of = |symbol: u8| {
            if self.order < 2 {
                return unigram_of(symbol);
            }
            self.coarse.price(coarse_key, symbol, &unigram_of, stored_total)
        };
        let unigram = unigram_of(target);
        let coarse = coarse_of(target);
        let fine = if self.order < 3 {
            coarse
        } else if let Some(key) = fine_key {
            if self.pack.excess_bits > 0 {
                self.excess_price(key, target, &coarse_of)
            } else {
                self.fine.price(key, target, &coarse_of, stored_total)
            }
        } else {
            coarse
        };
        (unigram, coarse, fine)
    }

    fn cost_at(&self, fine_key: Option<u64>, coarse_key: u64, target: u8) -> Costs {
        let (unigram, coarse, fine) = self.probabilities(fine_key, coarse_key, target);
        Costs { unigram: -unigram.log2(), coarse: -coarse.log2(), fine: -fine.log2() }
    }

    /// The probability the packed chain gives one symbol, so the sum-to-one check runs on a pruned
    /// table exactly as it runs on the hashed one.
    pub fn probability(&self, target: u8) -> f64 {
        let fine = if self.order >= 3 { Some(self.key()) } else { None };
        self.probabilities(fine, self.coarse_key(), target).2
    }

    fn advance(&mut self, byte: u8) {
        if self.order > 0 {
            self.ring[self.at] = byte;
            self.at = (self.at + 1) % self.order;
        }
    }

    /// Whether the fine table holds the context the reader is standing in. A run that asks this is
    /// asking how much of its cost is the rows it does not store, which is the ceiling on what any
    /// model that predicts a row could be worth.
    pub fn holds(&self) -> bool {
        self.order >= 3 && self.fine.keys.binary_search(&self.key()).is_ok()
    }

    /// The price of a byte the table never counted, then the window moves onto it.
    pub fn read(&mut self, byte: u8) -> Costs {
        let fine = if self.order >= 3 { Some(self.key()) } else { None };
        let costs = self.cost_at(fine, self.coarse_key(), byte);
        self.advance(byte);
        costs
    }

    /// A text the table never counted: bits a byte, the worst sum-to-one error on the way, and how
    /// many contexts that was checked on. The three come back together because a bits figure
    /// without the sum-to-one figure beside it is a number nobody can trust.
    /// The same walk, split by whether the row was there: bits and positions on the contexts the
    /// table holds, and bits and positions on the ones it does not. Returns
    /// (held bits, held count, missing bits, missing count).
    pub fn held_out_split(&mut self, test: &[u8]) -> (f64, usize, f64, usize) {
        let mut held = 0f64;
        let mut held_count = 0usize;
        let mut missing = 0f64;
        let mut missing_count = 0usize;
        for byte in test.iter() {
            let there = self.holds();
            let cost = self.read(*byte).fine;
            if there {
                held += cost;
                held_count += 1;
            } else {
                missing += cost;
                missing_count += 1;
            }
        }
        (held, held_count, missing, missing_count)
    }

    pub fn held_out(&mut self, test: &[u8]) -> (f64, f64, usize) {
        let mut bits = 0f64;
        let mut worst = 0f64;
        let mut checked = 0usize;
        for (index, byte) in test.iter().enumerate() {
            if index % 128 == 0 {
                let total: f64 = (0..256).map(|symbol| self.probability(symbol as u8)).sum();
                let off = (total - 1.0).abs();
                if off > worst {
                    worst = off;
                }
                checked += 1;
            }
            bits += self.read(*byte).fine;
        }
        (bits / test.len().max(1) as f64, worst, checked)
    }
}

/// The gate every counter change goes through, as a function so a packed table is held to the same
/// standard as the hashed one: a text with nothing in it must cost what nothing costs. Returns the
/// bits a byte the table reads on structureless bytes and the unigram it has to not beat.
pub fn noise_gate(pack: Pack) -> (f64, f64) {
    let train = crate::train::generated(7, 40_000);
    let test = crate::train::generated(13, 20_000);
    let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
    for byte in train.iter() {
        counter.learn(*byte);
    }
    let mut packed = Packed::build(&counter, pack);
    let mut fine = 0f64;
    let mut unigram = 0f64;
    for byte in test.iter() {
        let costs = packed.read(*byte);
        fine += costs.fine;
        unigram += costs.unigram;
    }
    (fine / test.len() as f64, unigram / test.len() as f64)
}

fn bad(why: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("counter checkpoint: {why}"))
}

/// The byte at `index` of the text, or zero when the index is before it. The window a walk starts
/// with is zeroes, so a context that reaches past the start of the text is padded with them, and
/// those padded contexts are rows of the table like any other.
fn context_byte(text: &[u8], index: isize) -> u8 {
    if index < 0 || index as usize >= text.len() { 0 } else { text[index as usize] }
}

/// Whether two positions carry the same `order` bytes of context.
fn same_context(text: &[u8], one: u32, other: u32, order: usize) -> bool {
    let (one, other) = (one as usize, other as usize);
    if one >= order && other >= order {
        return text[one - order..one] == text[other - order..other];
    }
    for level in 0..order {
        let back = level as isize - order as isize;
        if context_byte(text, one as isize + back) != context_byte(text, other as isize + back) {
            return false;
        }
    }
    true
}

fn bump(row: &mut Row, symbol: u8) {
    for (seen, count) in row.iter_mut() {
        if *seen == symbol {
            *count = count.saturating_add(1);
            return;
        }
    }
    row.push((symbol, 1));
}

fn write_row(out: &mut impl std::io::Write, row: &Row) -> std::io::Result<()> {
    out.write_all(&(row.len() as u32).to_le_bytes())?;
    for (symbol, count) in row.iter() {
        out.write_all(&[*symbol])?;
        out.write_all(&count.to_le_bytes())?;
    }
    Ok(())
}

fn read_row(
    word: &mut impl FnMut(usize, &mut usize) -> std::io::Result<u64>,
    at: &mut usize,
) -> std::io::Result<Row> {
    let len = word(4, at)? as usize;
    let mut row = Vec::with_capacity(len.min(64));
    for _ in 0..len {
        let symbol = word(1, at)? as u8;
        let count = word(4, at)? as u32;
        row.push((symbol, count));
    }
    Ok(row)
}

#[cfg(test)]
mod tests_stream {
    use crate::hex::{Counter, STREAM_ORDER};

    /// The rule the counter is built on: a context that always ended the same way
    /// costs almost nothing after it has been seen, and the same byte under the
    /// unigram costs what its frequency says.
    #[test]
    fn a_repeating_text_costs_less_than_the_unigram() {
        let mut counter = Counter::new(STREAM_ORDER, 1 << 12);
        for byte in b"abcabcabcabcabcabcabcabcabcabc".iter() {
            counter.learn(*byte);
        }
        let costs = counter.cost(b'a');
        assert!(costs.fine < 0.2, "after five times, the row knows: {}", costs.fine);
        assert!(costs.unigram > 1.0, "the unigram does not: {}", costs.unigram);
        assert!(costs.coarse > costs.fine, "the backoff is behind the row: {}", costs.coarse);
    }

    /// A counter fed a language reads it cheaper than the unigram does, on text it
    /// has never seen. The corpus is the crate's own: two seeds of the same words.
    #[test]
    fn a_language_is_read_below_the_unigram() {
        let train = crate::train::prose(11, 40_000);
        let test = crate::train::prose(29, 20_000);
        // Four bytes and not six: this corpus is fifty words, so a six byte context
        // is mostly seen once and the test would be a statement about its own sparsity
        // rather than about the counter. The run on a real text is where the order is
        // chosen; here the rule is only that a context is worth something.
        let mut counter = Counter::new(4, 1 << 16);
        for byte in train.iter() {
            counter.learn(*byte);
        }
        let mut fine = 0f64;
        let mut unigram = 0f64;
        for byte in test.iter() {
            let costs = counter.read(*byte);
            fine += costs.fine;
            unigram += costs.unigram;
        }
        let positions = test.len() as f64;
        assert!(
            fine / positions + 0.3 < unigram / positions,
            "the context has to be worth something: {:.4} against {:.4}",
            fine / positions,
            unigram / positions
        );
    }

    /// The bytes of a corpus that has nothing in it are not learned: the counter
    /// cannot read a generator below its unigram, because there is no context that
    /// says what comes next. This is the control the language test needs.
    #[test]
    fn nothing_in_the_text_is_not_learned() {
        // The gate every change to the counter goes through: a text with nothing in it must
        // cost what nothing costs. `generated` is uniform symbols with no relation between
        // them, so the best any model can do is the unigram, and a counter that reads it
        // better than that is not predicting - it is certain where it has no right to be.
        //
        // This is the test that stopped a five-level ladder with an interpolated mixing rule
        // from landing. That model read 2.70 bits a byte here against a 4.70 floor: it beat
        // chance on noise, and its 1.2418 on Arabic was a ceiling on the cost of a byte and
        // not a measurement of Arabic. The tolerance is five hundredths of a bit, which is
        // the width of the noise in the estimate and far below what a broken estimator shows.
        let train = crate::train::generated(7, 40_000);
        let test = crate::train::generated(13, 20_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.learn(*byte);
        }
        let mut fine = 0f64;
        let mut unigram = 0f64;
        for byte in test.iter() {
            let costs = counter.read(*byte);
            fine += costs.fine;
            unigram += costs.unigram;
        }
        let positions = test.len() as f64;
        assert!(
            fine / positions > unigram / positions - 0.05,
            "a text with nothing in it must cost what nothing costs: {:.4} against {:.4}",
            fine / positions,
            unigram / positions
        );
    }

    /// The distribution sums to one, on every kind of row there is.
    ///
    /// A counter that does not sum to one is not a model: a price can be negative and a run can
    /// read better than the truth. This walks 2,000 contexts of real text - rows with one symbol,
    /// rows with many, rows the table does not hold at all - and adds all 256 probabilities.
    #[test]
    fn the_distribution_sums_to_one() {
        let train = crate::train::prose(7, 40_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let mut checked = 0usize;
        for byte in crate::train::prose(13, 2_000).iter() {
            let total: f64 = (0..256).map(|symbol| counter.probability(symbol as u8)).sum();
            assert!(
                (total - 1.0).abs() < 1e-9,
                "the 256 probabilities summed to {total} on context {checked}"
            );
            counter.read(*byte);
            checked += 1;
        }
        assert_eq!(checked, 2_000);
    }

    /// A stopped run is the run that continues: the tables come back and the same
    /// byte costs the same.
    #[test]
    fn a_checkpoint_round_trips() {
        let mut counter = Counter::new(STREAM_ORDER, 1 << 12);
        for byte in b"the quick brown fox jumps over the lazy dog, the quick brown fox".iter() {
            counter.learn(*byte);
        }
        let before = counter.cost(b' ');
        let path = std::env::temp_dir().join("rutrix-counter-round-trip.bin");
        let name = path.to_string_lossy().to_string();
        counter.save(&name).expect("the checkpoint is written");
        let mut back = Counter::load(&name).expect("the checkpoint is read");
        let after = back.cost(b' ');
        assert_eq!(before, after, "the same tables answer the same price");
        assert_eq!(back.order(), counter.order());
        assert_eq!(back.contexts(), counter.contexts());
        assert_eq!(back.total(), counter.total());
        // And it goes on counting from there.
        back.learn(b'x');
        assert_eq!(back.total(), counter.total() + 1);
        let _ = std::fs::remove_file(&name);
    }

    /// The cap is a bound, not a suggestion: past it the table stops opening
    /// contexts and says how often it refused.
    #[test]
    fn the_cap_stops_new_contexts() {
        let mut counter = Counter::new(4, 3);
        for byte in b"abcdefghijklmnopqrstuvwxyz".iter() {
            counter.learn(*byte);
        }
        assert!(counter.contexts() <= 3, "{} contexts past a cap of 3", counter.contexts());
        assert!(counter.refused() > 0, "a refusal has to be counted");
    }
}
/// A transformer, small enough to train here: learned Q, K and V projections, scores that are
/// learned dot products over the square root of the width, softmax over the scores, a weighted sum,
/// a feed-forward layer with a rectifier, and a readout to the next letter. Every parameter is
/// learned by backpropagation; no score is a distance.
pub fn attention_run() {
    let train_path =
        std::env::var("TRAIN").unwrap_or_else(|_| "/downloads/arabic_train_clean.txt".to_string());
    let test_path =
        std::env::var("TEST").unwrap_or_else(|_| "/downloads/arabic_test_clean.txt".to_string());
    let other_path = std::env::var("OTHER").ok();
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let width: usize = std::env::var("DIM").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let span: usize = std::env::var("CWINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hidden: usize = std::env::var("HIDDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);

    let positions: usize = std::env::var("POSITIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    // The corpus: the file when there is one, and the crate's own generator when there is
    // not. The generator is in this crate on purpose (`train::prose`), so a run that answers a
    // number can be repeated on a machine with no downloads directory; a path that was named
    // on purpose is still an error when it is missing, because that is a run that meant
    // something else.
    let corpus = |path: &str, seed: u64, named: bool| -> Vec<u32> {
        match std::fs::read(path) {
            Ok(bytes) => characters(&bytes),
            Err(e) if named => panic!("{path}: {e}"),
            Err(_) => {
                let text = crate::train::prose(seed, positions);
                eprintln!(
                    "CORPUS|{path} is not here|{} characters from the crate's own generator",
                    text.len()
                );
                text.iter().map(|byte| u32::from(*byte)).collect()
            }
        }
    };
    let train_chars = corpus(&train_path, 7, std::env::var("TRAIN").is_ok());
    let test_chars = corpus(&test_path, 29, std::env::var("TEST").is_ok());
    let mut alphabet: Vec<u32> = Vec::new();
    for character in train_chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let index = |character: u32| -> usize {
        alphabet.iter().position(|item| *item == character).unwrap_or(0)
    };
    let letters = alphabet.len();
    let unknown = letters;
    let symbols = letters + 1;
    let train: Vec<usize> = train_chars.iter().map(|c| index(*c)).collect();
    let encode = |chars: &[u32]| -> Vec<usize> {
        chars
            .iter()
            .map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown))
            .collect()
    };
    let test = encode(&test_chars);

    let mut seed: u64 = 20261226;
    let mut next = || -> u64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 11
    };
    let noise = |next: &mut dyn FnMut() -> u64| -> f64 { ((next() % 2001) as f64 / 1000.0 - 1.0) * 0.1 };

    let mut embed = vec![vec![0f64; width]; symbols];
    let mut wq = vec![vec![0f64; width]; width];
    let mut wk = vec![vec![0f64; width]; width];
    let mut wv = vec![vec![0f64; width]; width];
    let mut w1 = vec![vec![0f64; width]; hidden];
    let mut b1 = vec![0f64; hidden];
    let mut w2 = vec![vec![0f64; hidden]; width];
    let mut b2 = vec![0f64; width];
    let mut wr = vec![vec![0f64; width]; symbols];
    let mut br = vec![0f64; symbols];
    for symbol in 0..symbols {
        for value in embed[symbol].iter_mut() {
            *value = noise(&mut next);
        }
        for value in wr[symbol].iter_mut() {
            *value = noise(&mut next);
        }
    }
    for row in [&mut wq, &mut wk, &mut wv] {
        for vector in row.iter_mut() {
            for value in vector.iter_mut() {
                *value = 3.0 * noise(&mut next);
            }
        }
    }
    for vector in w1.iter_mut() {
        for value in vector.iter_mut() {
            *value = noise(&mut next);
        }
    }
    for vector in w2.iter_mut() {
        for value in vector.iter_mut() {
            *value = noise(&mut next);
        }
    }

    let mut x = vec![vec![0f64; width]; span];
    let mut q = vec![0f64; width];
    let mut k = vec![vec![0f64; width]; span];
    let mut v = vec![vec![0f64; width]; span];
    let mut scores = vec![0f64; span];
    // The lengths q and k had before they were divided by them. The backward pass needs
    // them: the division is part of the function the forward pass computes, and a gradient
    // that leaves it out is the gradient of a different function.
    let mut q_norm = 1.0f64;
    let mut k_norm = vec![1.0f64; span];
    let mut attention = vec![0f64; span];
    let mut context = vec![0f64; width];
    let mut f = vec![0f64; hidden];
    let mut o = vec![0f64; width];
    let mut logits = vec![0f64; symbols];
    let mut probabilities = vec![0f64; symbols];
    let mut dx = vec![vec![0f64; width]; span];
    let mut dq = vec![0f64; width];
    let mut dk = vec![vec![0f64; width]; span];
    let mut dv = vec![vec![0f64; width]; span];
    let mut dc = vec![0f64; width];
    let mut df = vec![0f64; hidden];
    let mut dout = vec![0f64; width];
    let mut dlogits = vec![0f64; symbols];
    let mut gain = 4.0f64;
    let total_span = train.len().saturating_sub(span).max(1);

    let forward = |codes: &Vec<usize>, at: usize, x: &mut Vec<Vec<f64>>, q: &mut Vec<f64>,
                       k: &mut Vec<Vec<f64>>, v: &mut Vec<Vec<f64>>, scores: &mut Vec<f64>,
                       q_norm: &mut f64, k_norm: &mut Vec<f64>,
                       attention: &mut Vec<f64>, context: &mut Vec<f64>, f: &mut Vec<f64>,
                       o: &mut Vec<f64>, logits: &mut Vec<f64>, embed: &Vec<Vec<f64>>,
                       wq: &Vec<Vec<f64>>, wk: &Vec<Vec<f64>>, wv: &Vec<Vec<f64>>,
                       w1: &Vec<Vec<f64>>, b1: &Vec<f64>, w2: &Vec<Vec<f64>>, b2: &Vec<f64>,
                       wr: &Vec<Vec<f64>>, br: &Vec<f64>, gain: f64| {
        for (position, slot) in x.iter_mut().enumerate() {
            slot.copy_from_slice(&embed[codes[at - span + position]]);
        }
        for value in q.iter_mut() {
            *value = 0.0;
        }
        for slot in 0..width {
            let mut sum = 0f64;
            for (source, value) in x[span - 1].iter().enumerate() {
                sum += value * wq[slot][source];
            }
            q[slot] = sum;
        }
        for position in 0..span {
            for slot in 0..width {
                let mut sum_k = 0f64;
                let mut sum_v = 0f64;
                for (source, value) in x[position].iter().enumerate() {
                    sum_k += value * wk[slot][source];
                    sum_v += value * wv[slot][source];
                }
                k[position][slot] = sum_k;
                v[position][slot] = sum_v;
            }
        }
        let q_size = (0..width).map(|slot| q[slot] * q[slot]).sum::<f64>().sqrt() + 1e-9;
        *q_norm = q_size;
        for value in q.iter_mut() {
            *value /= q_size;
        }
        for position in 0..span {
            let size = (0..width).map(|slot| k[position][slot] * k[position][slot]).sum::<f64>().sqrt() + 1e-9;
            k_norm[position] = size;
            for cell in &mut k[position][..width] {
                *cell /= size;
            }
            scores[position] =
                gain * (0..width).map(|slot| q[slot] * k[position][slot]).sum::<f64>();
        }
        let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0f64;
        for position in 0..span {
            attention[position] = (scores[position] - peak).exp();
            total += attention[position];
        }
        for value in attention.iter_mut() {
            *value /= total.max(1e-12);
        }
        for slot in 0..width {
            context[slot] = (0..span).map(|position| attention[position] * v[position][slot]).sum();
        }
        for unit in 0..hidden {
            let mut sum = b1[unit];
            for (slot, value) in context.iter().enumerate() {
                sum += value * w1[unit][slot];
            }
            f[unit] = sum.max(0.0);
        }
        for slot in 0..width {
            let mut sum = b2[slot];
            for (unit, value) in f.iter().enumerate() {
                sum += value * w2[slot][unit];
            }
            o[slot] = sum;
        }
        for symbol in 0..symbols {
            let mut sum = br[symbol];
            for (slot, value) in o.iter().enumerate() {
                sum += value * wr[symbol][slot];
            }
            logits[symbol] = sum;
        }
    };

    for step in 0..steps {
        let at = span + (next() as usize) % total_span;
        let target = train[at];
        forward(&train, at, &mut x, &mut q, &mut k, &mut v, &mut scores, &mut q_norm, &mut k_norm, &mut attention, &mut context, &mut f, &mut o, &mut logits, &embed, &wq, &wk, &wv, &w1, &b1, &w2, &b2, &wr, &br, gain);
        let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0f64;
        for symbol in 0..symbols {
            probabilities[symbol] = (logits[symbol] - peak).exp();
            total += probabilities[symbol];
        }
        for value in probabilities.iter_mut() {
            *value /= total.max(1e-12);
        }
        for symbol in 0..symbols {
            dlogits[symbol] = probabilities[symbol] - if symbol == target { 1.0 } else { 0.0 };
        }
        dout.iter_mut().for_each(|value| *value = 0.0);
        for symbol in 0..symbols {
            br[symbol] -= rate * dlogits[symbol];
            for slot in 0..width {
                dout[slot] += dlogits[symbol] * wr[symbol][slot];
                wr[symbol][slot] -= rate * dlogits[symbol] * o[slot];
            }
        }
        df.iter_mut().for_each(|value| *value = 0.0);
        for slot in 0..width {
            b2[slot] -= rate * dout[slot];
            for unit in 0..hidden {
                df[unit] += dout[slot] * w2[slot][unit];
                w2[slot][unit] -= rate * dout[slot] * f[unit];
            }
        }
        dc.iter_mut().for_each(|value| *value = 0.0);
        for unit in 0..hidden {
            let live = if f[unit] > 0.0 { df[unit] } else { 0.0 };
            b1[unit] -= rate * live;
            for slot in 0..width {
                dc[slot] += live * w1[unit][slot];
                w1[unit][slot] -= rate * live * context[slot];
            }
        }
        // back through the attention
        let mut weighted = 0f64;
        let mut dgain = 0f64;
        for position in 0..span {
            let dot: f64 = (0..width).map(|slot| dc[slot] * v[position][slot]).sum();
            scores[position] = dot;
            weighted += attention[position] * dot;
        }
        dq.iter_mut().for_each(|value| *value = 0.0);
        for position in 0..span {
            let da = attention[position] * (scores[position] - weighted);
            let mut pair = 0f64;
            for slot in 0..width {
                pair += q[slot] * k[position][slot];
            }
            dgain += da * pair;
            for slot in 0..width {
                dv[position][slot] = attention[position] * dc[slot];
                // d/dk of (q/|q| . k/|k|) is (q/|q| - (q.k) k/|k|^2) / |k|, and with k already
                // divided by its length that is (qn - pair * kn) / |k|. The same shape for q,
                // with the roles of q and k swapped. Without these two lines the run follows the
                // gradient of a model that never divides, which is not the model it trains.
                dk[position][slot] = da * gain * (q[slot] - pair * k[position][slot]) / k_norm[position];
                dq[slot] += da * gain * (k[position][slot] - pair * q[slot]) / q_norm;
            }
        }
        gain = (gain - rate * 0.01 * dgain).clamp(0.05, 50.0);
        dx.iter_mut().for_each(|row| row.iter_mut().for_each(|value| *value = 0.0));
        for source in 0..width {
            for slot in 0..width {
                wq[slot][source] -= rate * dq[slot] * x[span - 1][source];
            }
        }
        for slot in 0..width {
            dx[span - 1][slot] += (0..width).map(|source| dq[source] * wq[source][slot]).sum::<f64>();
        }
        for position in 0..span {
            for source in 0..width {
                for slot in 0..width {
                    wk[slot][source] -= rate * dk[position][slot] * x[position][source];
                    wv[slot][source] -= rate * dv[position][slot] * x[position][source];
                }
            }
            for slot in 0..width {
                dx[position][slot] += (0..width).map(|source| dk[position][source] * wk[source][slot]).sum::<f64>();
                dx[position][slot] += (0..width).map(|source| dv[position][source] * wv[source][slot]).sum::<f64>();
            }
        }
        for position in 0..span {
            let letter = train[at - span + position];
            for slot in 0..width {
                embed[letter][slot] -= rate * dx[position][slot];
            }
        }
        if step % 100000 == 0 && step > 0 {
            eprintln!("ATTENTION|step {step}|measured");
        }
    }

    // step one: every learned weight becomes a + b*omega with a and b residues mod 7, and the
    // weight acts by the real part of that element, a - b/2
    let mut quantised = 0usize;
    if std::env::var("Q7").is_ok() {
        let nearest = |value: f64| -> f64 {
            let mut best = (f64::INFINITY, 0f64);
            for a in 0..7i64 {
                for b in 0..7i64 {
                    let real = a as f64 - b as f64 / 2.0;
                    let distance = (real - value).abs();
                    if distance < best.0 {
                        best = (distance, real);
                    }
                }
            }
            best.1
        };
        for symbol in 0..symbols {
            for value in embed[symbol].iter_mut() {
                *value = nearest(*value);
                quantised += 1;
            }
            for value in wr[symbol].iter_mut() {
                *value = nearest(*value);
                quantised += 1;
            }
            br[symbol] = nearest(br[symbol]);
            quantised += 1;
        }
        for row in [&mut wq, &mut wk, &mut wv, &mut w2] {
            for vector in row.iter_mut() {
                for value in vector.iter_mut() {
                    *value = nearest(*value);
                    quantised += 1;
                }
            }
        }
        for vector in w1.iter_mut() {
            for value in vector.iter_mut() {
                *value = nearest(*value);
                quantised += 1;
            }
        }
        for value in b1.iter_mut() {
            *value = nearest(*value);
            quantised += 1;
        }
        for value in b2.iter_mut() {
            *value = nearest(*value);
            quantised += 1;
        }
        println!("QUANTISED|{quantised} weights into Z[omega]/7|{:.1} MB of pairs|measured", quantised as f64 * 2.0 * 8.0 / 1e6);
    }

    let mut measure = |codes: &Vec<usize>, name: &str| -> f64 {
        let mut cost = 0f64;
        let mut counted = 0usize;
        let mut sharpest = 0f64;
        let mut spread = 0f64;
        for at in span..codes.len() {
            forward(codes, at, &mut x, &mut q, &mut k, &mut v, &mut scores, &mut q_norm, &mut k_norm, &mut attention, &mut context, &mut f, &mut o, &mut logits, &embed, &wq, &wk, &wv, &w1, &b1, &w2, &b2, &wr, &br, gain);
            let peak = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0f64;
            for symbol in 0..symbols {
                probabilities[symbol] = (logits[symbol] - peak).exp();
                total += probabilities[symbol];
            }
            cost -= (probabilities[codes[at]] / total.max(1e-12)).max(1e-12).log2();
            sharpest = sharpest.max(attention.iter().cloned().fold(0f64, f64::max));
            let low = scores.iter().cloned().fold(f64::INFINITY, f64::min);
            let high = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            spread = spread.max(high - low);
            counted += 1;
        }
        let bits = cost / counted.max(1) as f64;
        println!(
            "ATTENTION|{name}|{counted} positions|{bits:.4} bits a character|sharpest weight {sharpest:.3}|score spread {spread:.5}|measured"
        );
        bits
    };
    // The memorisation measurement, and the reason it is here: a loss that will not come
    // down on the very positions the run trained on is a gradient that is not learning, and
    // the held-out number alone cannot tell that apart from a model that generalises badly.
    measure(&train, "the text it trained on");
    measure(&test, "the held-out text");
    if let Some(path) = other_path {
        let other_chars = characters(&std::fs::read(&path).expect("other"));
        measure(&encode(&other_chars), "the other corpus, same weights");
    }
}


/// The clean split, built from the Tanzil files the measurements read. Two fixes on the way: the
/// marks come out, every whitespace character becomes a space so a line break ends a word like a
/// space does, and the licence block at the end of the test file is cut. The text itself is not in
/// the repository; this is the recipe, and it writes into `/downloads`.
pub fn build_clean_split() {
    let source_train = std::env::var("SOURCE_TRAIN")
        .unwrap_or_else(|_| "/downloads/arabic_train.txt".to_string());
    let source_test =
        std::env::var("SOURCE_TEST").unwrap_or_else(|_| "/downloads/arabic_test.txt".to_string());
    let clean_train = std::env::var("CLEAN_TRAIN")
        .unwrap_or_else(|_| "/downloads/arabic_train_clean.txt".to_string());
    let clean_test =
        std::env::var("CLEAN_TEST").unwrap_or_else(|_| "/downloads/arabic_test_clean.txt".to_string());

    let clean = |bytes: &[u8], cut_licence: bool| -> String {
        let mut text: String = characters(bytes)
            .iter()
            .filter(|character| !is_mark(**character))
            .filter_map(|character| char::from_u32(*character))
            .collect();
        if cut_licence {
            // the Tanzil footer starts at the first line that begins with a hash
            if let Some(at) = text.find("\n#") {
                text.truncate(at);
            }
        }
        for character in ['\n', '\r', '\t'] {
            text = text.replace(character, " ");
        }
        text.split_whitespace().collect::<Vec<&str>>().join(" ")
    };

    let train = clean(&std::fs::read(&source_train).expect("the training text"), false);
    let test = clean(&std::fs::read(&source_test).expect("the test text"), true);
    std::fs::write(&clean_train, format!("{train} ")).expect("write the clean training text");
    std::fs::write(&clean_test, format!("{test} ")).expect("write the clean test text");
    let _words = train.split(' ').count();
    let held = test.split(' ').count();
    let known: std::collections::HashSet<&str> = train.split(' ').collect();
    let unknown = test.split(' ').filter(|word| !known.contains(word)).count();
    println!(
        "CLEAN|{clean_train}|{} characters|{} words|{clean_test}|{} characters|{held} words|{unknown} unknown|{:.1}%|measured",
        train.chars().count(),
        train.split(' ').count(),
        test.chars().count(),
        100.0 * unknown as f64 / held.max(1) as f64
    );
}


// ---------------------------------------------------------------------------
// The binary transformer: the attention port that was measured at 3.3842.
//
// The shape is the one the deleted `model.rs` ran, written again here because the
// file it lived in is gone: an int8-free embedding and head, and blocks whose
// queries and keys are one bit a weight. A score is the popcount of an xnor of two
// packed projections - `(2 * matches - D) * scale` - plus a learned bias a distance,
// a real softmax over the keys behind the query, a mix of the window, and a real
// gain on that mix. The bias is what makes the window an order and not a bag: the
// popcount of two tokens is a function of the two tokens, so without it the model
// can only be a bigram with a long window.
//
// Two things the old file did that are kept because they are the measurement: the
// position attends to `0..at` and not to itself (a self-attention spends its weight
// on the symbol its own residual already carries), and the scale is `1/sqrt(D)`,
// which is what a binomial match count's spread asks for.
//
// The gradient moves the real weights under the bits; the bits themselves are read
// through a sign, and the derivative of a sign is taken as one inside the pass. That
// is the straight-through estimate the old file trained with, and it is checked here
// against a finite difference before any number is believed.
// ---------------------------------------------------------------------------

/// The window and the width the binary attention is measured at.
pub const BINARY_WINDOW: usize = 32;
pub const BINARY_WIDTH: usize = 16;

/// One block: the two projections, the bits they are read as, the scale, the gain and
/// the bias a distance.
#[derive(Clone)]
pub struct BinaryBlock {
    pub latent_q: Vec<f64>,
    pub latent_k: Vec<f64>,
    pub packed_q: Vec<u64>,
    pub packed_k: Vec<u64>,
    pub scale: f64,
    pub gain: f64,
    pub bias: Vec<f64>,
}

impl BinaryBlock {
    pub fn new(width: usize, window: usize, seed: u64) -> BinaryBlock {
        let mut state = seed | 1;
        let mut noise = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 2001) as f64 / 1000.0 - 1.0
        };
        let mut block = BinaryBlock {
            latent_q: (0..width * width).map(|_| 0.02 * noise()).collect(),
            latent_k: (0..width * width).map(|_| 0.02 * noise()).collect(),
            packed_q: vec![0u64; width * width.div_ceil(64)],
            packed_k: vec![0u64; width * width.div_ceil(64)],
            scale: 1.0 / (width as f64).sqrt(),
            gain: 0.1,
            bias: vec![0.0; window],
        };
        block.repack(width);
        block
    }

    /// The bits the projections are read as: one a weight, set when the weight is not
    /// negative.
    pub fn repack(&mut self, width: usize) {
        let words = width.div_ceil(64);
        for at in 0..self.packed_q.len() / words {
            for word in 0..words {
                let mut q = 0u64;
                let mut k = 0u64;
                for bit in 0..64 {
                    let row = word * 64 + bit;
                    if row >= width {
                        break;
                    }
                    if self.latent_q[at * width + row] >= 0.0 {
                        q |= 1u64 << bit;
                    }
                    if self.latent_k[at * width + row] >= 0.0 {
                        k |= 1u64 << bit;
                    }
                }
                self.packed_q[at * words + word] = q;
                self.packed_k[at * words + word] = k;
            }
        }
    }
}

/// The whole model: the embedding, the head, and the blocks.
pub struct BinaryAttention {
    /// The rank the head and the embedding are stored at, or zero for the full table.
    pub head_rank: usize,
    pub embed_rank: usize,
    /// The rank the projections are stored at, or zero for the full matrix. A rank-one projection
    /// is two vectors, so it costs `4 * width` numbers for both of them instead of `2 * width * width`.
    pub rank: usize,
    pub width: usize,
    pub window: usize,
    pub symbols: usize,
    pub embed: Vec<f64>,
    pub head: Vec<f64>,
    pub blocks: Vec<BinaryBlock>,
}

/// The gradients, shaped like the parameters they belong to.
#[derive(Clone, Default)]
pub struct BinaryGrads {
    pub embed: Vec<f64>,
    pub head: Vec<f64>,
    pub blocks: Vec<BinaryBlockGrads>,
}

#[derive(Clone, Default)]
pub struct BinaryBlockGrads {
    pub latent_q: Vec<f64>,
    pub latent_k: Vec<f64>,
    pub gain: f64,
    pub bias: Vec<f64>,
}


/// Everything a forward and a backward need to write in, allocated once and reused.
///
/// The first version of this pass allocated a vector per position per block, inside the
/// loop, and recomputed the whole forward a second time to get the state the backward
/// needed. That is what made a step cost a millisecond; the numbers here are the same
/// numbers, and what changed is where they are kept.
#[derive(Default)]
pub struct Scratch {
    /// Per block: the state the block read, its packed queries and keys, the attention
    /// weights, and the mix it made.
    snapshot: Vec<Vec<f64>>,
    q: Vec<Vec<u64>>,
    k: Vec<Vec<u64>>,
    att: Vec<Vec<f64>>,
    mixed: Vec<Vec<f64>>,
    /// The running state, flat: position `at`, slot `col` is `at * width + col`.
    h: Vec<f64>,
    /// The gradient of the running state, and of one block's input.
    dh: Vec<f64>,
    dsnapshot: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    probabilities: Vec<f64>,
    scores: Vec<f64>,
}

impl Scratch {
    fn prepare(&mut self, blocks: usize, n: usize, width: usize) {
        let words = width.div_ceil(64);
        while self.snapshot.len() < blocks {
            self.snapshot.push(Vec::new());
            self.q.push(Vec::new());
            self.k.push(Vec::new());
            self.att.push(Vec::new());
            self.mixed.push(Vec::new());
        }
        for block in 0..blocks {
            resize(&mut self.snapshot[block], n * width);
            resize_bits(&mut self.q[block], n * words);
            resize_bits(&mut self.k[block], n * words);
            resize(&mut self.att[block], n * n);
            resize(&mut self.mixed[block], n * width);
        }
        resize(&mut self.h, n * width);
        resize(&mut self.dh, n * width);
        resize(&mut self.dsnapshot, n * width);
        resize(&mut self.dq, n * width);
        resize(&mut self.dk, n * width);
        resize(&mut self.probabilities, 256);
        resize(&mut self.scores, n);
    }
}

fn resize(buffer: &mut Vec<f64>, len: usize) {
    buffer.clear();
    buffer.resize(len, 0.0);
}

fn resize_bits(buffer: &mut Vec<u64>, len: usize) {
    buffer.clear();
    buffer.resize(len, 0);
}

impl BinaryAttention {
    pub fn new(width: usize, window: usize, symbols: usize, blocks: usize, seed: u64) -> BinaryAttention {
        let mut state = seed | 1;
        let mut noise = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 2001) as f64 / 1000.0 - 1.0
        };
        BinaryAttention {
            rank: 0,
            head_rank: 0,
            embed_rank: 0,
            width,
            window,
            symbols,
            embed: (0..symbols * width).map(|_| 0.02 * noise()).collect(),
            head: (0..symbols * width).map(|_| 0.02 * noise()).collect(),
            blocks: (0..blocks)
                .map(|block| BinaryBlock::new(width, window, seed.wrapping_add(block as u64 * 7919)))
                .collect(),
        }
    }

    /// Replace every projection with its best rank-one approximation: the largest singular triple,
    /// which is the fewest numbers that carry the direction the projection mostly has. The model is
    /// not retrained, so what this measures is what the truncation costs the number the run already
    /// had, which is the question a parameter count asks.
    pub fn rank_one(&mut self) {
        let width = self.width;
        for block in self.blocks.iter_mut() {
            block.latent_q = rank_one_matrix(&block.latent_q, width, width);
            block.latent_k = rank_one_matrix(&block.latent_k, width, width);
            block.repack(width);
        }
        self.rank = 1;
    }

    /// The same truncation for the head, which turns a hidden state into a price for every symbol.
    /// A rank-one head is one direction in the hidden space read out through one vector over the
    /// symbols: `symbols + width` numbers instead of `symbols * width`.
    ///
    /// THE HEAD CANNOT BE CUT THIS WAY, and the number that says so is 10.4 against 5.3. With a
    /// rank-one head the logits are `sigma * u[symbol] * (v . hidden)`, so every symbol's logit is a
    /// fixed number times one scalar: the distribution over the next symbol stops depending on the
    /// input at all, and the cost goes to 10.4249 bits a character at width 32, worse than the 5.3 a
    /// flat model over the alphabet costs |measured. The projections are rank one and the tables are
    /// not: the head and the embedding are where the discrimination lives.
    pub fn rank_one_head(&mut self) {
        self.head = rank_one_matrix(&self.head, self.symbols, self.width);
        self.head_rank = 1;
    }

    /// And for the embedding, which is the same kind of table read the other way round.
    pub fn rank_one_embed(&mut self) {
        self.embed = rank_one_matrix(&self.embed, self.symbols, self.width);
        self.embed_rank = 1;
    }

    /// The numbers the model learns, counted the way a parameter count is counted everywhere else:
    /// every weight the forward pass reads, and nothing it derives from them.
    pub fn parameters(&self) -> usize {
        let table = |rank: usize, symbols: usize, width: usize| {
            if rank == 0 {
                symbols * width
            } else {
                rank * (symbols + width)
            }
        };
        table(self.embed_rank, self.symbols, self.width)
            + table(self.head_rank, self.symbols, self.width)
            + self
                .blocks
                .iter()
                .map(|block| {
                    let projections = if self.rank == 0 {
                        block.latent_q.len() + block.latent_k.len()
                    } else {
                        4 * self.rank * self.width
                    };
                    projections + block.bias.len() + 1
                })
                .sum::<usize>()
    }

    /// The projections of one position, packed: one bit a row, set when the weight is not
    /// negative. Written into `out`, which is the block's key or query buffer.
    fn pack(&self, block: &BinaryBlock, state: &[f64], at: usize, width: usize, query: bool, out: &mut [u64]) {
        let words = width.div_ceil(64);
        let latent = if query { &block.latent_q } else { &block.latent_k };
        for word in 0..words {
            let mut bits = 0u64;
            for bit in 0..64 {
                let row = word * 64 + bit;
                if row >= width {
                    break;
                }
                let sum = dot(&latent[row * width..row * width + width], &state[at * width..at * width + width]);
                if sum >= 0.0 {
                    bits |= 1u64 << bit;
                }
            }
            out[at * words + word] = bits;
        }
    }

    /// The forward pass, written into the scratch: the state at every position, and for
    /// each block the state it read, its bits, its attention and its mix.
    fn forward_into(&self, tokens: &[usize], scratch: &mut Scratch) {
        let width = self.width;
        let words = width.div_ceil(64);
        let n = tokens.len().min(self.window);
        scratch.prepare(self.blocks.len(), n, width);
        for at in 0..n {
            let base = tokens[at] * width;
            scratch.h[at * width..at * width + width].copy_from_slice(&self.embed[base..base + width]);
        }
        for (index, block) in self.blocks.iter().enumerate() {
            scratch.snapshot[index].copy_from_slice(&scratch.h);
            for at in 0..n {
                let snapshot = &scratch.snapshot[index];
                self.pack(block, snapshot, at, width, true, &mut scratch.q[index]);
            }
            for at in 0..n {
                let snapshot = &scratch.snapshot[index];
                self.pack(block, snapshot, at, width, false, &mut scratch.k[index]);
            }
            let q = &scratch.q[index];
            let k = &scratch.k[index];
            let att = &mut scratch.att[index];
            for at in 1..n {
                let mut best = f64::NEG_INFINITY;
                for from in 0..at {
                    let mut matches = 0u32;
                    for word in 0..words {
                        matches += (q[at * words + word] ^ k[from * words + word]).count_zeros();
                    }
                    let score = (2.0 * f64::from(matches) - width as f64) * block.scale + block.bias[at - from];
                    att[at * n + from] = score;
                    if score > best {
                        best = score;
                    }
                }
                let mut total = 0f64;
                for from in 0..at {
                    let weight = (att[at * n + from] - best).exp();
                    att[at * n + from] = weight;
                    total += weight;
                }
                let total = total.max(1e-12);
                for from in 0..at {
                    att[at * n + from] /= total;
                }
            }
            let snapshot = &scratch.snapshot[index];
            let mixed = &mut scratch.mixed[index];
            for at in 1..n {
                for col in 0..width {
                    let mut sum = 0f64;
                    for from in 0..at {
                        sum += att[at * n + from] * snapshot[from * width + col];
                    }
                    mixed[at * width + col] = sum;
                }
            }
            for at in 0..n * width {
                scratch.h[at] += block.gain * scratch.mixed[index][at];
            }
        }
    }

    /// The hidden state at every position of a window, as the forward pass builds it.
    pub fn hidden(&self, tokens: &[usize]) -> Vec<Vec<f64>> {
        let mut scratch = Scratch::default();
        self.forward_into(tokens, &mut scratch);
        let n = tokens.len().min(self.window);
        (0..n).map(|at| scratch.h[at * self.width..at * self.width + self.width].to_vec()).collect()
    }

    /// The logits of every position, from the hidden state at that position.
    pub fn logits(&self, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let width = self.width;
        h.iter()
            .map(|row| {
                (0..self.symbols)
                    .map(|symbol| {
                        let mut sum = 0f64;
                        for col in 0..width {
                            sum += self.head[symbol * width + col] * row[col];
                        }
                        sum
                    })
                    .collect()
            })
            .collect()
    }

    /// The cost of a window in bits a position, and the gradients of it.
    ///
    /// The loss is the mean of the negative log probability of the symbol after each
    /// position, given that position and the ones before it. It used to be the position's
    /// own symbol, which is not a prediction: the residual a row is built from carries that
    /// symbol, so the head can learn to copy its input and read 0.0000 bits on any text,
    /// held out or not. The target is one place to the right. One
    /// forward pass fills the scratch, and the backward reads it: the state each block
    /// saw, its bits and its weights are computed once, not three times.
    pub fn loss_and_grads(&self, tokens: &[usize], grads: &mut BinaryGrads, scratch: &mut Scratch) -> f64 {
        let width = self.width;
        let words = width.div_ceil(64);
        let n = tokens.len().min(self.window);
        self.forward_into(tokens, scratch);
        let counted = n.saturating_sub(1).max(1) as f64;
        let per_position = 1.0 / (counted * std::f64::consts::LN_2);
        let mut cost = 0f64;
        for value in scratch.dh.iter_mut() {
            *value = 0.0;
        }
        for at in 0..n.saturating_sub(1) {
            // the logits of this position, computed once and reused for the peak and the
            // softmax: the first version walked the head twice for every position
            let row = &scratch.h[at * width..at * width + width];
            let mut peak = f64::NEG_INFINITY;
            for symbol in 0..self.symbols {
                let sum = dot(&self.head[symbol * width..symbol * width + width], row);
                scratch.probabilities[symbol] = sum;
                if sum > peak {
                    peak = sum;
                }
            }
            let mut total = 0f64;
            for probability in scratch.probabilities.iter_mut().take(self.symbols) {
                let weight = (*probability - peak).exp();
                *probability = weight;
                total += weight;
            }
            let total = total.max(1e-12);
            for probability in scratch.probabilities.iter_mut().take(self.symbols) {
                *probability /= total;
            }
            let target = tokens[at + 1];
            cost -= scratch.probabilities[target].max(1e-12).log2();
            for symbol in 0..self.symbols {
                let dlogit = (scratch.probabilities[symbol] - if symbol == target { 1.0 } else { 0.0 }) * per_position;
                if dlogit == 0.0 {
                    continue;
                }
                for col in 0..width {
                    grads.head[symbol * width + col] += dlogit * scratch.h[at * width + col];
                    scratch.dh[at * width + col] += dlogit * self.head[symbol * width + col];
                }
            }
        }
        // back through the blocks, last first
        for (index, block) in self.blocks.iter().enumerate().rev() {
            let block_grads = &mut grads.blocks[index];
            // the residual passes straight through
            scratch.dsnapshot.copy_from_slice(&scratch.dh);
            for value in scratch.dq.iter_mut() {
                *value = 0.0;
            }
            for value in scratch.dk.iter_mut() {
                *value = 0.0;
            }
            let q = &scratch.q[index];
            let k = &scratch.k[index];
            let att = &scratch.att[index];
            let snapshot = &scratch.snapshot[index];
            for at in 1..n {
                // d/d mixed, and the gain's share of it
                let mut weighted = 0f64;
                let mut datt = vec![0f64; at];
                for from in 0..at {
                    let mut sum = 0f64;
                    for col in 0..width {
                        sum += scratch.dh[at * width + col] * block.gain * snapshot[from * width + col];
                    }
                    datt[from] = sum;
                    weighted += att[at * n + from] * sum;
                }
                for col in 0..width {
                    let mut mixed = 0f64;
                    for from in 0..at {
                        mixed += att[at * n + from] * snapshot[from * width + col];
                    }
                    block_grads.gain += scratch.dh[at * width + col] * mixed;
                }
                for from in 0..at {
                    for col in 0..width {
                        scratch.dsnapshot[from * width + col] += att[at * n + from] * block.gain * scratch.dh[at * width + col];
                    }
                }
                for from in 0..at {
                    let dscore = att[at * n + from] * (datt[from] - weighted);
                    block_grads.bias[at - from] += dscore;
                    // the score is (2 * matches - D) * scale, and a match is a bit that
                    // agrees: the derivative is +scale or -scale a bit.
                    let scale = 2.0 * block.scale * dscore;
                    if scale == 0.0 {
                        continue;
                    }
                    for word in 0..words {
                        let different = q[at * words + word] ^ k[from * words + word];
                        for bit in 0..64 {
                            let row = word * 64 + bit;
                            if row >= width {
                                break;
                            }
                            let sign = if (different >> bit) & 1 == 0 { 1.0 } else { -1.0 };
                            scratch.dq[at * width + row] += scale * sign;
                            scratch.dk[from * width + row] += scale * sign;
                        }
                    }
                }
            }
            // the projections: d latent = d bit * input, and the input's gradient back
            for at in 0..n {
                for row in 0..width {
                    let dq_row = scratch.dq[at * width + row];
                    let dk_row = scratch.dk[at * width + row];
                    if dq_row == 0.0 && dk_row == 0.0 {
                        continue;
                    }
                    for col in 0..width {
                        block_grads.latent_q[row * width + col] += dq_row * snapshot[at * width + col];
                        block_grads.latent_k[row * width + col] += dk_row * snapshot[at * width + col];
                        scratch.dsnapshot[at * width + col] += dq_row * block.latent_q[row * width + col];
                        scratch.dsnapshot[at * width + col] += dk_row * block.latent_k[row * width + col];
                    }
                }
            }
            scratch.dh.copy_from_slice(&scratch.dsnapshot);
        }
        // the embedding
        for at in 0..n {
            let token = tokens[at];
            for col in 0..width {
                grads.embed[token * width + col] += scratch.dh[at * width + col];
            }
        }
        cost / counted
    }

    /// Adam over one parameter, with its own two moments.
    pub fn adam(param: &mut [f64], grad: &[f64], moments: &mut Adam, rate: f64, count: u32) {
        if moments.m.len() != param.len() {
            moments.m = vec![0f64; param.len()];
            moments.v = vec![0f64; param.len()];
        }
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let c1 = 1.0 - b1.powi(count as i32);
        let c2 = 1.0 - b2.powi(count as i32);
        for (index, value) in param.iter_mut().enumerate() {
            let g = grad[index];
            moments.m[index] = b1 * moments.m[index] + (1.0 - b1) * g;
            moments.v[index] = b2 * moments.v[index] + (1.0 - b2) * g * g;
            *value -= rate * (moments.m[index] / c1) / ((moments.v[index] / c2).sqrt() + eps);
        }
    }

    /// The bits a step moves: Adam over every parameter, with the bits repacked after.
    pub fn step(&mut self, grads: &BinaryGrads, rate: f64, moments: &mut BinaryMoments) {
        moments.count += 1;
        let count = moments.count;
        Self::adam(&mut self.embed, &grads.embed, &mut moments.embed, rate, count);
        Self::adam(&mut self.head, &grads.head, &mut moments.head, rate, count);
        if moments.blocks.len() != self.blocks.len() {
            moments.blocks = (0..self.blocks.len()).map(|_| BlockMoments::default()).collect();
        }
        for (index, block) in self.blocks.iter_mut().enumerate() {
            let block_moments = &mut moments.blocks[index];
            Self::adam(&mut block.latent_q, &grads.blocks[index].latent_q, &mut block_moments.latent_q, rate, count);
            Self::adam(&mut block.latent_k, &grads.blocks[index].latent_k, &mut block_moments.latent_k, rate, count);
            Self::adam(&mut block.bias, &grads.blocks[index].bias, &mut block_moments.bias, rate, count);
            let gain_grad = [grads.blocks[index].gain];
            let mut gain = [block.gain];
            Self::adam(&mut gain, &gain_grad, &mut block_moments.gain, rate, count);
            block.gain = gain[0];
            block.repack(self.width);
        }
    }
}

/// The two moments of one parameter, and the step count they are corrected by.
#[derive(Clone, Default)]
pub struct Adam {
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

#[derive(Clone, Default)]
pub struct BlockMoments {
    pub latent_q: Adam,
    pub latent_k: Adam,
    pub bias: Adam,
    pub gain: Adam,
}

#[derive(Clone, Default)]
pub struct BinaryMoments {
    pub embed: Adam,
    pub head: Adam,
    pub blocks: Vec<BlockMoments>,
    pub count: u32,
}

/// The port, on a command line: the binary attention trained on a text and measured on
/// the text it has not read.
///
/// ```text
/// TRAIN=... TEST=... STEPS=20000 DIM=64 CWINDOW=32 BLOCKS=1 cargo run --release --bin binary_attention
/// ```
///
/// The corpus is the clean split the earlier numbers were measured on, so a figure this
/// run prints is comparable to 4.0518 and 3.3842 and not only to itself. `CHECK=1` runs
/// the finite difference instead of training, and prints what the gradient said against
/// what the cost actually does.
///
/// EVERY CUT THIS RUN REPORTS IS A TRUNCATION OF A TRAINED MATRIX. The rank-one projections are the
/// singular triple of a matrix that was trained at full rank, not a model that was trained at rank
/// one, so the figure says what those parameters were worth and not what a smaller model would have
/// learned. 1,329 is not a trained result and must not be quoted as one; training at rank one is a
/// different experiment and has not been run.
pub fn binary_attention_run() {
    let train_path =
        std::env::var("TRAIN").unwrap_or_else(|_| "/downloads/arabic_train_clean.txt".to_string());
    let test_path =
        std::env::var("TEST").unwrap_or_else(|_| "/downloads/arabic_test_clean.txt".to_string());
    let width: usize = std::env::var("DIM").ok().and_then(|v| v.parse().ok()).unwrap_or(BINARY_WIDTH);
    let window: usize = std::env::var("CWINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(BINARY_WINDOW);
    let blocks: usize = std::env::var("BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let steps: usize = std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let rate: f64 = std::env::var("RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.01);
    let check = std::env::var("CHECK").is_ok();

    let train_chars = characters(&std::fs::read(&train_path).expect("train"));
    let test_chars = characters(&std::fs::read(&test_path).expect("test"));
    let mut alphabet: Vec<u32> = Vec::new();
    for character in train_chars.iter() {
        if !alphabet.contains(character) {
            alphabet.push(*character);
        }
    }
    let index = |character: u32| -> usize { alphabet.iter().position(|item| *item == character).unwrap_or(0) };
    let unknown = alphabet.len();
    let symbols = alphabet.len() + 1;
    let train: Vec<usize> = train_chars.iter().map(|c| index(*c)).collect();
    let encode = |chars: &[u32]| -> Vec<usize> {
        chars.iter().map(|c| alphabet.iter().position(|item| item == c).unwrap_or(unknown)).collect()
    };
    let test = encode(&test_chars);
    let mut model = BinaryAttention::new(width, window, symbols, blocks, 20261226);
    let mut grads = BinaryGrads {
        embed: vec![0f64; symbols * width],
        head: vec![0f64; symbols * width],
        blocks: (0..blocks)
            .map(|_| BinaryBlockGrads {
                latent_q: vec![0f64; width * width],
                latent_k: vec![0f64; width * width],
                gain: 0.0,
                bias: vec![0f64; window],
            })
            .collect(),
    };
    if check {
        gradient_check(&model, &train, window);
        return;
    }
    let mut moments = BinaryMoments::default();
    let mut scratch = Scratch::default();
    let mut state: u64 = 20261226;
    let mut next = || -> u64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 11
    };
    let span = train.len().saturating_sub(window).max(1);
    let mut running = 0f64;
    for step in 1..=steps {
        let at = (next() as usize) % span;
        let tokens = &train[at..at + window];
        for value in grads.embed.iter_mut() {
            *value = 0.0;
        }
        for value in grads.head.iter_mut() {
            *value = 0.0;
        }
        for block in grads.blocks.iter_mut() {
            block.latent_q.iter_mut().for_each(|value| *value = 0.0);
            block.latent_k.iter_mut().for_each(|value| *value = 0.0);
            block.bias.iter_mut().for_each(|value| *value = 0.0);
            block.gain = 0.0;
        }
        let cost = model.loss_and_grads(tokens, &mut grads, &mut scratch);
        running = if step == 1 { cost } else { 0.99 * running + 0.01 * cost };
        model.step(&grads, rate, &mut moments);
        if step % 2000 == 0 {
            eprintln!("BINARY|step {step}|running {running:.4} bits a position|measured");
        }
    }
    // Every position of the text, once. A sample of thirty-two windows is not a
    // measurement of anything a model has not seen: a trained model memorises the windows
    // it is shown, the sample reads 0.0000, and the number says nothing about the text.
    // The windows are laid end to end and do not overlap, so each position is priced once,
    // by the row that saw the symbols before it and not itself - the objective the pass
    // trains with. A window's first symbol has no context and is not priced.
    // The parameter question, asked after training and not before: the projections the run learned
    // are replaced by their best rank-one approximation, so what comes out is what those 2,048
    // numbers were worth, measured on the number they were part of.
    // The stored model is rank one, which is what the 1,329-parameter figure was measured as: the
    // projections are trained at full rank and truncated afterwards. `RANK=0` keeps them full.
    if std::env::var("RANK").map(|value| value != "0").unwrap_or(true) {
        model.rank_one();
    }
    if std::env::var("HEAD1").is_ok() {
        model.rank_one_head();
    }
    if std::env::var("EMBED1").is_ok() {
        model.rank_one_embed();
    }
    let measure = |model: &BinaryAttention, codes: &[usize], name: &str| -> f64 {
        let mut cost = 0f64;
        let mut counted = 0usize;
        let windows = codes.len() / window;
        for index in 0..windows {
            let at = index * window;
            let tokens = &codes[at..at + window];
            let h = model.hidden(tokens);
            let logits = model.logits(&h);
            for position in 0..window.saturating_sub(1) {
                let row = &logits[position];
                let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
                let p = (row[tokens[position + 1]] - peak).exp() / total.max(1e-12);
                cost -= p.max(1e-12).log2();
                counted += 1;
            }
        }
        let bits = cost / counted.max(1) as f64;
        println!(
            "BINARY|{name}|{counted} positions|{bits:.4} bits a character|{} parameters|width {width}|window {window}|blocks {blocks}|steps {steps}|rate {rate}|measured",
            model.parameters()
        );
        bits
    };
    measure(&model, &train, "the text it trained on");
    measure(&model, &test, "the held-out text");
    // A second document, in the same language and a different register: the counter's number had to
    // be read on one before it meant anything, and this model's number is no different.
    if let Ok(other_path) = std::env::var("OTHER") {
        let other_chars = characters(&std::fs::read(&other_path).expect("other"));
        let other = encode(&other_chars);
        measure(&model, &other, "the other document");
    }
}

/// The best rank-one approximation of a square matrix, by power iteration on `M^T M`: the top right
/// singular vector, then the left one and the singular value that go with it.
fn rank_one_matrix(matrix: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut v = vec![1.0 / (columns as f64).sqrt(); columns];
    let mut w = vec![0f64; rows];
    let mut next = vec![0f64; columns];
    for _ in 0..64 {
        for row in 0..rows {
            let mut sum = 0f64;
            for column in 0..columns {
                sum += matrix[row * columns + column] * v[column];
            }
            w[row] = sum;
        }
        for column in 0..columns {
            let mut sum = 0f64;
            for row in 0..rows {
                sum += matrix[row * columns + column] * w[row];
            }
            next[column] = sum;
        }
        let norm = next.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm <= 0.0 {
            break;
        }
        for column in 0..columns {
            v[column] = next[column] / norm;
        }
    }
    for row in 0..rows {
        let mut sum = 0f64;
        for column in 0..columns {
            sum += matrix[row * columns + column] * v[column];
        }
        w[row] = sum;
    }
    let sigma = w.iter().map(|value| value * value).sum::<f64>().sqrt();
    if sigma <= 0.0 {
        return vec![0f64; rows * columns];
    }
    let mut out = vec![0f64; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            out[row * columns + column] = sigma * (w[row] / sigma) * v[column];
        }
    }
    out
}

/// What the gradient says against what the cost does, for a handful of parameters.
///
/// A gradient that is wrong in sign or in size is invisible in a loss curve that still
/// falls: the curve says the direction was roughly right, and nothing says it was the
/// derivative of the function the forward pass computes. This is that check, on one
/// parameter of every kind: an embedding weight, a head weight, a latent projection, a
/// bias a distance, and a block's gain.
fn gradient_check(model: &BinaryAttention, train: &[usize], window: usize) {
    let mut grads = BinaryGrads {
        embed: vec![0f64; model.embed.len()],
        head: vec![0f64; model.head.len()],
        blocks: (0..model.blocks.len())
            .map(|_| BinaryBlockGrads {
                latent_q: vec![0f64; model.width * model.width],
                latent_k: vec![0f64; model.width * model.width],
                gain: 0.0,
                bias: vec![0f64; window],
            })
            .collect(),
    };
    let tokens = &train[..window];
    let mut scratch = Scratch::default();
    model.loss_and_grads(tokens, &mut grads, &mut scratch);
    let epsilon = 1e-5;
    let mut worst = 0f64;
    let mut checked = 0usize;
    let show = |name: &str, analytic: f64, numeric: f64, worst: &mut f64, checked: &mut usize| {
        let scale = analytic.abs().max(numeric.abs()).max(1e-6);
        let error = (analytic - numeric).abs() / scale;
        if error > *worst {
            *worst = error;
        }
        *checked += 1;
        println!("GRAD|{name}|analytic {analytic:.8}|numeric {numeric:.8}|error {error:.6}|measured");
    };
    for (name, index) in [("embed", 3usize), ("head", 5)] {
        let mut plus = model.clone_for_check();
        let mut minus = model.clone_for_check();
        if name == "embed" {
            plus.embed[index] += epsilon;
            minus.embed[index] -= epsilon;
        } else {
            plus.head[index] += epsilon;
            minus.head[index] -= epsilon;
        }
        let up = plus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let down = minus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let numeric = (up - down) / (2.0 * epsilon);
        let analytic = if name == "embed" { grads.embed[index] } else { grads.head[index] };
        show(name, analytic, numeric, &mut worst, &mut checked);
    }
    for (name, index) in [("latent_q", 11usize), ("latent_k", 29)] {
        let mut plus = model.clone_for_check();
        let mut minus = model.clone_for_check();
        if name == "latent_q" {
            plus.blocks[0].latent_q[index] += epsilon;
            minus.blocks[0].latent_q[index] -= epsilon;
        } else {
            plus.blocks[0].latent_k[index] += epsilon;
            minus.blocks[0].latent_k[index] -= epsilon;
        }
        let up = plus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let down = minus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let numeric = (up - down) / (2.0 * epsilon);
        let analytic =
            if name == "latent_q" { grads.blocks[0].latent_q[index] } else { grads.blocks[0].latent_k[index] };
        show(name, analytic, numeric, &mut worst, &mut checked);
    }
    for index in [1usize, 3] {
        let mut plus = model.clone_for_check();
        let mut minus = model.clone_for_check();
        plus.blocks[0].bias[index] += epsilon;
        minus.blocks[0].bias[index] -= epsilon;
        let up = plus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let down = minus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
        let numeric = (up - down) / (2.0 * epsilon);
        show(&format!("bias {index}"), grads.blocks[0].bias[index], numeric, &mut worst, &mut checked);
    }
    let mut plus = model.clone_for_check();
    let mut minus = model.clone_for_check();
    plus.blocks[0].gain += epsilon;
    minus.blocks[0].gain -= epsilon;
    let up = plus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
    let down = minus.loss_and_grads(tokens, &mut BinaryGrads { ..grads.clone() }, &mut scratch);
    show("gain", grads.blocks[0].gain, (up - down) / (2.0 * epsilon), &mut worst, &mut checked);
    println!("GRAD|{checked} parameters|worst relative error {worst:.6}|measured");
}

impl BinaryAttention {
    /// A copy for the finite difference, which has to move one weight at a time.
    pub fn clone_for_check(&self) -> BinaryAttention {
        BinaryAttention {
            rank: self.rank,
            head_rank: self.head_rank,
            embed_rank: self.embed_rank,
            width: self.width,
            window: self.window,
            symbols: self.symbols,
            embed: self.embed.clone(),
            head: self.head.clone(),
            blocks: self.blocks.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// The inner product, twice: once in the clear and once in vector instructions.
//
// A projection row and a state row are both `width` long and both f64, so the inner
// product is the whole of the hot path: every query, every key and every logit is one.
// The scalar version is what the crate computes with when the machine has no vector
// unit, and it is also the definition: the vector version is checked against it on
// random input, and the two agree to the last bit that a different summation order
// allows.
//
// The unsafe is one function and its invariant is one sentence: both slices have the
// same length, `chunks_exact(4)` only ever yields full four-element chunks that are in
// bounds, and the tail is added by the scalar path, so no load reads past the end.
// ---------------------------------------------------------------------------

/// Whether this machine may use the vector path, asked once.
fn vector_available() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static ASKED: AtomicU8 = AtomicU8::new(0);
    match ASKED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // NO_VECTOR=1 forces the scalar path, so the gain from the vector one is a
            // number anyone can take on the same machine instead of a claim.
            let yes = std::env::var_os("NO_VECTOR").is_none()
                && cfg!(target_arch = "x86_64")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            ASKED.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// The inner product of two rows, by the vector path when the machine has one.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    if vector_available() && a.len() == b.len() {
        // SAFETY: the check above is the feature test, the lengths are equal, and the
        // function itself reads only full four-element chunks plus a scalar tail.
        return unsafe { dot_avx2(a, b) };
    }
    dot_scalar(a, b)
}

/// The definition: four at a time in the compiler's own vectoriser's hands, and the
/// tail added in order.
pub fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0f64;
    for (left, right) in a.iter().zip(b.iter()) {
        sum += left * right;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    let n = a.len().min(b.len());
    let chunks = n / 4;
    let mut sum = _mm256_setzero_pd();
    // SAFETY: `chunks` is the number of whole four-element chunks, so `index + 4 <= n`
    // and both loads read inside their slices.
    unsafe {
        for chunk in 0..chunks {
            let at = chunk * 4;
            let left = _mm256_loadu_pd(a.as_ptr().add(at));
            let right = _mm256_loadu_pd(b.as_ptr().add(at));
            sum = _mm256_fmadd_pd(left, right, sum);
        }
    }
    let mut lanes = [0f64; 4];
    // SAFETY: `lanes` is four f64, which is what one 256-bit store writes.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), _mm256_add_pd(sum, _mm256_setzero_pd())) };
    let mut total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for at in chunks * 4..n {
        total += a[at] * b[at];
    }
    total
}

#[cfg(test)]
mod tests_frontier {
    use crate::hex::{noise_gate, Counter, Pack, Packed, STREAM_ORDER};

    /// The packed table with nothing pruned is the hashed table, to the last bit of every price.
    /// If this fails, every number on the frontier is a number about a different model.
    #[test]
    fn the_packed_table_is_the_hashed_table() {
        let train = crate::train::prose(7, 40_000);
        let test = crate::train::prose(13, 2_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let mut packed = Packed::build(&counter, Pack::default());
        let mut hashed = counter;
        let mut worst = 0f64;
        for byte in test.iter() {
            let one = hashed.read(*byte).fine;
            let other = packed.read(*byte).fine;
            worst = worst.max((one - other).abs());
        }
        assert!(worst < 1e-12, "the packed chain and the hashed chain disagree by {worst}");
    }

    /// Every configuration the frontier reports sums to one over 256 symbols. This is not a
    /// formality: the first attempt at storing a row's total stored one smaller than the counts it
    /// held, and that table read 1.4000 bits a byte on the held-out document because it summed to
    /// eleven. A chain that does not sum to one is not a model and its bits are not bits.
    #[test]
    fn every_packed_configuration_sums_to_one() {
        let train = crate::train::prose(7, 40_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let packs = [
            Pack::default(),
            Pack::safe(),
            Pack::new(32, 8, 0, 1).with_total(8),
            Pack::new(32, 8, 0, 2).with_total(8),
            Pack::new(24, 8, 4, 3).with_total(8),
            Pack::new(16, 4, 2, 1).with_total(4),
            Pack::new(32, 8, 0, 2).with_excess(3),
            Pack::new(24, 8, 2, 1).with_excess(6),
        ];
        for pack in packs {
            let mut packed = Packed::build(&counter, pack);
            for byte in crate::train::prose(17, 400).iter() {
                let total: f64 = (0..256).map(|symbol| packed.probability(symbol as u8)).sum();
                assert!(
                    (total - 1.0).abs() < 1e-9,
                    "the 256 probabilities summed to {total} under {pack:?}"
                );
                packed.read(*byte);
            }
        }
    }

    /// The count encoding drops exactly the rows the table saw once, and keeps every other row and
    /// every symbol: the memory it saves is the rows with one observation and nothing else.
    #[test]
    fn the_count_pack_drops_only_the_rows_seen_once() {
        let train = crate::train::prose(7, 40_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let once = counter
            .fine_rows()
            .filter(|(_, row)| row.iter().map(|(_, seen)| seen).sum::<u32>() == 1)
            .count();
        let entries: usize = counter.fine_rows().map(|(_, row)| row.len()).sum();
        let packed = Packed::build(&counter, Pack::known_register());
        assert_eq!(packed.contexts(), counter.contexts() - once);
        assert!(packed.bodies() <= packed.contexts(), "a body per row at most");
        let _ = entries;
        assert!(packed.size() < counter.held(), "the packed table is smaller than the hashed one");
    }

    /// The tilt keeps every row the count encoding keeps and stores fewer symbols than it, because a
    /// symbol whose deviation rounds to nothing is not a deviation at all.
    #[test]
    fn the_tilt_stores_fewer_symbols_than_the_counts() {
        let train = crate::train::prose(7, 40_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let counted = Packed::build(&counter, Pack::known_register());
        let tilted = Packed::build(&counter, Pack::safe());
        assert_eq!(tilted.contexts(), counted.contexts(), "the same rows survive both encodings");
        assert!(
            tilted.entries() < counted.entries(),
            "the tilt stores {} symbols against the counts' {}",
            tilted.entries(),
            counted.entries()
        );
        assert!(tilted.size() < counted.size());
    }

    /// Sharing cannot move a number, and this is the test that says so key by key: the same text is
    /// walked through a table that stores every body once and one that repeats them, and all 256
    /// prices of every position are compared.
    #[test]
    fn sharing_a_body_changes_no_price() {
        let train = crate::train::prose(7, 20_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        for pack in [Pack::safe(), Pack::known_register()] {
            let mut shared = Packed::build(&counter, pack);
            let mut unshared = Packed::build_unshared(&counter, pack);
            let mut worst = 0f64;
            for byte in crate::train::prose(13, 400).iter() {
                for symbol in 0..256u16 {
                    let one = shared.probability(symbol as u8);
                    let other = unshared.probability(symbol as u8);
                    worst = worst.max((one - other).abs());
                }
                shared.read(*byte);
                unshared.read(*byte);
            }
            assert!(worst < 1e-15, "sharing moved a price by {worst} under {pack:?}");
            assert!(shared.size() <= unshared.size(), "sharing has to be smaller, not the same");
        }
    }

    /// A body is what the price reads, so two contexts that hold the same body are the same state
    /// and a table that shares them reads exactly what the table that repeats them reads. This is
    /// the assumption the DAG column rests on, so it is checked rather than argued.
    #[test]
    fn a_shared_body_is_the_same_state() {
        let train = crate::train::prose(7, 20_000);
        let mut counter = Counter::new(STREAM_ORDER, 1 << 16);
        for byte in train.iter() {
            counter.observe(*byte);
        }
        let packed = Packed::build(&counter, Pack::safe());
        let (rows, distinct, shared) = packed.deduplicated();
        assert_eq!(rows, packed.contexts());
        assert!(distinct <= rows, "{distinct} bodies among {rows} rows");
        assert!(shared <= packed.size(), "{shared} bytes shared against {} stored", packed.size());
        // Two contexts that differ and are followed by the same symbol have the same body, which is
        // the case a DAG exists for: "xyz" and "pqr" both continue with Q.
        let mut pair = Counter::new(3, 1 << 12);
        for byte in b"xyzQpqrQ".iter() {
            pair.observe(*byte);
        }
        // A row seen once is still a row here: the floor is off, or there is nothing to share.
        let pair = Packed::build(&pair, Pack::new(32, 8, 0, 1).with_excess(3));
        let (rows, distinct, _) = pair.deduplicated();
        assert!(distinct < rows, "{distinct} bodies among {rows} rows of two contexts with one body");
    }

    /// And every configuration goes through the gate: a text with nothing in it must cost what
    /// nothing costs. Pruning is where a counter learns to be certain, so this is the test that
    /// catches a frontier point that is cheap because it is cheating.
    #[test]
    fn every_packed_configuration_passes_the_gate() {
        let packs = [
            Pack::default(),
            Pack::safe(),
            Pack::new(32, 8, 0, 1).with_total(8),
            Pack::new(32, 8, 0, 2).with_total(8),
            Pack::new(24, 8, 8, 3).with_total(8),
            Pack::new(16, 8, 4, 5).with_total(8),
            Pack::new(32, 8, 0, 2).with_excess(3),
        ];
        for pack in packs {
            let (fine, unigram) = noise_gate(pack);
            assert!(
                fine > unigram - 0.05,
                "a text with nothing in it must cost what nothing costs: {fine:.4} against {unigram:.4} under {pack:?}"
            );
        }
    }
}

#[cfg(test)]
mod tests_dial {
    use crate::hex::{Counter, Row};

    /// And any dial still prices one: the escape mass grows and the denominator follows it, so the
    /// 256 prices over a row are still a distribution. A dial that broke this would look cheap and be
    /// cheating.
    #[test]
    fn any_dial_still_sums_to_one() {
        let text = b"a row of counts to price against, with enough of it to open contexts.\n";
        for dial in [0.5f64, 1.0, crate::hex::DIAL, 2.2, 4.0] {
            let mut counter = Counter::new(6, 1 << 12).with_dial(dial, 0.0);
            for byte in text.iter() {
                counter.observe(*byte);
            }
            let total: f64 = (0..=255u8).map(|symbol| (-counter.cost(symbol).fine).exp2()).sum();
            assert!((total - 1.0).abs() < 1e-9, "dial {dial}: prices sum to {total}");
        }
    }

    /// Pruning keeps what pays and drops what does not: a context seen once in a long text is the
    /// one that goes, a context the text keeps returning to stays, and the table still prices one
    /// after either.
    #[test]
    fn pruning_keeps_what_pays() {
        let mut text = Vec::new();
        for _ in 0..400 {
            text.extend_from_slice(b"and the same words come back again. ");
        }
        text.extend_from_slice(b"once only: a single strange passage that never returns.\n");
        let mut counter = Counter::new(6, 1 << 16);
        for byte in text.iter() {
            counter.observe(*byte);
        }
        let before = counter.fine_len();
        let (gone, bits) = counter.prune_to_pay(&text);
        assert!(bits > 0.0, "the threshold is the table's own arithmetic: {bits}");
        assert!(gone > 0 && gone < before, "{gone} of {before} dropped at {bits:.1} bits");
        assert!(counter.fine_len() > 0, "everything went, including the contexts the text returns to");
        let total: f64 = (0..=255u8).map(|symbol| (-counter.cost(symbol).fine).exp2()).sum();
        assert!((total - 1.0).abs() < 1e-9, "prices sum to {total} after pruning");
    }

    /// A shape prices one too, and the clamp at one is exercised rather than assumed: the weight
    /// function reaches one on a wide row with one count, and a row priced with a weight of one is
    /// the level below it, bit for bit.
    #[test]
    fn a_shape_sums_to_one_and_clamps_at_one() {
        for constant in [0.3f64, 1.0, 3.0] {
            let mut counter = Counter::new(6, 1 << 12).with_shape(1, constant, 0.0);
            for byte in b"a row of counts to price against, long enough to open contexts.\n".iter() {
                counter.observe(*byte);
            }
            let total: f64 = (0..=255u8).map(|symbol| (-counter.cost(symbol).fine).exp2()).sum();
            assert!((total - 1.0).abs() < 1e-9, "constant {constant}: sums to {total}");
        }
        assert_eq!(Counter::shape_weight(1, 40.0, 1.0, 3.0), 1.0, "did not clamp");
        assert!(Counter::shape_weight(1, 1.0, 1_000_000.0, 1.0) < 0.001, "holds on a thick row");
        assert!(Counter::shape_weight(1, 1.0, 16.0, 1.5403) > 0.08, "the thin row is not thin enough");
        let row: Row = vec![(7, 1), (9, 2)];
        let lower = 0.004;
        assert_eq!(Counter::price_shaped(&row, 7, lower, 1, 1e9).to_bits(), lower.to_bits());
    }

    /// The dial moves only from what it has already been paid for: with a rate, the dial after a
    /// text is a function of that text, and reading the same text twice gives the same dial. It also
    /// does not move on a context it has never met, which is why the text here repeats.
    #[test]
    fn the_dial_moves_the_same_way_twice() {
        let text = "the same words again and again, so a context comes back to be priced.\n".repeat(20);
        let mut first = Counter::new(6, 1 << 12).with_dial(1.0, 0.01);
        let mut second = Counter::new(6, 1 << 12).with_dial(1.0, 0.01);
        for byte in text.as_bytes().iter() {
            first.observe(*byte);
            second.observe(*byte);
        }
        assert_eq!(first.dial().to_bits(), second.dial().to_bits());
        assert!((first.dial() - 1.0).abs() > 1e-6, "the dial did not move: {}", first.dial());
    }
}

#[cfg(test)]
mod tests_fast {
    use crate::hex::{dot, dot_scalar};

    /// The two paths are the same number, on input neither of them chose.
    #[test]
    fn the_vector_path_agrees_with_the_clear_one() {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 2001) as f64 / 1000.0 - 1.0
        };
        for width in [1usize, 3, 4, 5, 8, 16, 63, 64, 65, 127, 256] {
            let a: Vec<f64> = (0..width).map(|_| next()).collect();
            let b: Vec<f64> = (0..width).map(|_| next()).collect();
            let fast = dot(&a, &b);
            let clear = dot_scalar(&a, &b);
            let scale = clear.abs().max(1.0);
            assert!(
                (fast - clear).abs() / scale < 1e-12,
                "width {width}: {fast} against {clear}"
            );
        }
    }
}

// The model as one callable thing. Everything above is a part: the counter that keys on a window and
// prices a byte, the transformer that reads a window of symbols, the packed table that stores the
// counter, and the arithmetic the unit can do. None of them could be called as a model, which is the
// difference between a set of parts and an engine. This block joins them in one place and one call.
//
// ONE MODEL, ONE FILE. This is the owner's rule, stated on Dec 27, 2026: hex.rs is the single model
// file, and a type that joins the model's parts belongs in it rather than beside it. It was measured
// once in a module of its own (PR #20) and moved back here by his ruling, so the composition lives at
// the end of this file and a reader looking for the model finds all of it in one place.
//
// Two things it promises, and both are tested below. Every distribution it hands back sums to one. And
// with no transformer and no unit it is the counter and nothing else, digit for digit: 1.5407 bits a
// byte on the clean held-out document and 1.7879 on Arabic Wikipedia, which are the counter's own
// numbers |measured.
// The model as one callable thing. Everything above is a part: the counter that keys on a window and
// prices a byte, the transformer that reads a window of symbols, the packed table that stores the
// counter, and the arithmetic the unit can do. None of them could be called as a model, which is the
// difference between a set of parts and an engine.
//
// This type joins them in one place and one call: it takes the bytes as they arrive, and at every
// position it hands back a distribution over the 256 bytes that could come next. The counter adapts as
// it reads; the transformer, when there is one, is mixed in at the weight the caller set; and the unit,
// when there is one, answers through its gate where a question parses in the window.
//
// Two things it promises, and both are tested below. Every distribution it hands back sums to one. And
// with no transformer and no unit it is the counter and nothing else, digit for digit.

/// The transformer part of a model: the network, the alphabet it reads, and the window it reads.
pub struct Mixed {
    pub model: BinaryAttention,
    /// The characters the network knows, in the order its symbols are numbered.
    pub alphabet: Vec<u32>,
    pub window: usize,
}

impl Mixed {
    /// The network's distribution over the 256 bytes, from the window of bytes it is handed.
    ///
    /// The network predicts symbols, not bytes, so a symbol's mass is placed on the bytes it is
    /// written with: a one-byte character puts all of it on that byte, a multi-byte character splits it
    /// evenly, and the unknown symbol's mass is spread over every byte, because a byte the network has
    /// never seen has nothing better than uniform. The projection is renormalised, so the result is a
    /// distribution whatever the network said.
    pub fn distribution(&self, window: &[u8]) -> [f64; 256] {
        let mut out = [0f64; 256];
        if self.window == 0 || window.len() < self.window {
            out = [1.0 / 256.0; 256];
            return out;
        }
        let tail = &window[window.len() - self.window..];
        let tokens: Vec<usize> = tail
            .iter()
            .map(|byte| {
                self.alphabet
                    .iter()
                    .position(|character| char::from_u32(*character).map(|c| c as u32 == u32::from(*byte)).unwrap_or(false))
                    .unwrap_or(self.alphabet.len())
            })
            .collect();
        let hidden = self.model.hidden(&tokens);
        let logits = self.model.logits(&hidden);
        let Some(row) = logits.last() else {
            return [1.0 / 256.0; 256];
        };
        let peak = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
        if total <= 0.0 {
            return [1.0 / 256.0; 256];
        }
        for (symbol, value) in row.iter().enumerate() {
            let share = (value - peak).exp() / total;
            match self.alphabet.get(symbol) {
                Some(character) => {
                    let mut bytes = [0u8; 4];
                    let written = char::from_u32(*character).map(|c| c.encode_utf8(&mut bytes).len()).unwrap_or(0);
                    if written == 0 {
                        continue;
                    }
                    for byte in bytes[..written].iter() {
                        out[usize::from(*byte)] += share / written as f64;
                    }
                }
                None => {
                    for byte in out.iter_mut() {
                        *byte += share / 256.0;
                    }
                }
            }
        }
        normalise(&mut out);
        out
    }
}

/// The unit part of a model: the gate's weights. The unit itself is arithmetic and carries nothing.
pub struct Gated {
    pub weights: [f64; 6],
}

/// What one position cost, and which parts were in it.
pub struct Step {
    pub bits: f64,
    pub counter_bits: f64,
    pub transformer_bits: Option<f64>,
    pub gate: Option<f64>,
    pub unit: bool,
}

/// The model: the counter adapting, the transformer mixed in, and the unit answering through its gate.
pub struct Model {
    counter: Counter,
    order: usize,
    window: Vec<u8>,
    mixed: Option<Mixed>,
    /// How much of the mix is the counter. One is the counter alone.
    weight: f64,
    gated: Option<Gated>,
    /// The unit's answer to the question the window has just finished, and how far into it we are.
    answer: Option<Vec<u8>>,
    at: usize,
}

impl Model {
    /// A model that is the counter alone, adapting as it reads.
    pub fn new(order: usize, cells: usize) -> Model {
        Model {
            counter: Counter::new(order, cells),
            order,
            window: Vec::with_capacity(order),
            mixed: None,
            weight: 1.0,
            gated: None,
            answer: None,
            at: 0,
        }
    }

    /// The same model with a transformer mixed into it, at this weight on the counter.
    pub fn with_transformer(mut self, mixed: Mixed, weight: f64) -> Model {
        self.mixed = Some(mixed);
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    /// The same model with the unit answering through this gate where a question parses.
    pub fn with_unit(mut self, gated: Gated) -> Model {
        self.gated = Some(gated);
        self
    }

    /// How many bytes the model has read.
    pub fn read(&self) -> u64 {
        self.counter.total()
    }

    /// The table behind the counter, for a run that wants to say what it holds.
    pub fn counter(&self) -> &Counter {
        &self.counter
    }

    /// The distribution over the next byte, at the position the model is standing on.
    pub fn distribution(&self) -> [f64; 256] {
        let mut out = [0f64; 256];
        for symbol in 0..=255u8 {
            out[usize::from(symbol)] = (-self.counter.cost(symbol).fine).exp2();
        }
        normalise(&mut out);
        let counter = out;
        if let Some(mixed) = self.mixed.as_ref() {
            let other = mixed.distribution(&self.window);
            for at in 0..256 {
                out[at] = self.weight * counter[at] + (1.0 - self.weight) * other[at];
            }
            normalise(&mut out);
        }
        if let (Some(gated), Some(answer)) = (self.gated.as_ref(), self.answer.as_ref())
            && let Some(byte) = answer.get(self.at).copied()
        {
            let gate = gate_of(&gated.weights, &counter, &self.window, byte);
            for value in out.iter_mut() {
                *value *= 1.0 - gate;
            }
            out[usize::from(byte)] += gate;
            normalise(&mut out);
        }
        out
    }

    /// Price the next byte, then count it.
    pub fn step(&mut self, byte: u8) -> Step {
        let distribution = self.distribution();
        let bits = -distribution[usize::from(byte)].max(1e-12).log2();
        let counter_bits = -self.counter.cost(byte).fine.max(1e-12).exp2().log2();
        let transformer_bits = self.mixed.as_ref().map(|mixed| {
            let other = mixed.distribution(&self.window);
            -other[usize::from(byte)].max(1e-12).log2()
        });
        let gate = match (self.gated.as_ref(), self.answer.as_ref().and_then(|answer| answer.get(self.at).copied())) {
            (Some(gated), Some(byte)) => {
                let counter = {
                    let mut counter = [0f64; 256];
                    for symbol in 0..=255u8 {
                        counter[usize::from(symbol)] = (-self.counter.cost(symbol).fine).exp2();
                    }
                    normalise(&mut counter);
                    counter
                };
                Some(gate_of(&gated.weights, &counter, &self.window, byte))
            }
            _ => None,
        };
        let unit = gate.is_some();
        self.observe(byte);
        Step { bits, counter_bits, transformer_bits, gate, unit }
    }

    /// Count a byte without pricing it, which is how a table is built.
    pub fn observe(&mut self, byte: u8) {
        self.counter.observe(byte);
        if self.order > 0 {
            if self.window.len() == self.order {
                self.window.remove(0);
            }
            self.window.push(byte);
        }
        if self.answer.is_some() {
            self.at += 1;
            if let Some(answer) = self.answer.as_ref()
                && self.at >= answer.len()
            {
                self.answer = None;
                self.at = 0;
            }
        }
        if self.answer.is_none()
            && self.window.last() == Some(&b'=')
            && let Some(answer) = compute(&self.window)
        {
            self.answer = Some(answer);
            self.at = 0;
        }
    }

    /// The model's own next-byte answer, which is the most likely byte it would write.
    pub fn guess(&self) -> u8 {
        let distribution = self.distribution();
        let mut best = (0f64, 0u8);
        for symbol in 0..=255u8 {
            if distribution[usize::from(symbol)] > best.0 {
                best = (distribution[usize::from(symbol)], symbol);
            }
        }
        best.1
    }
}

/// Scale a vector of prices to sum to one, leaving an all-zero vector uniform.
fn normalise(values: &mut [f64; 256]) {
    let total: f64 = values.iter().sum();
    if total > 0.0 {
        for value in values.iter_mut() {
            *value /= total;
        }
    } else {
        *values = [1.0 / 256.0; 256];
    }
}

/// The gate, from the six features the design fixes: a bias, whether a question parses, whether the
/// table holds the context, the counter's top share, its entropy, and how surprising the unit's byte is
/// to the counter. Nothing here is the answer.
fn gate_of(weights: &[f64; 6], counter: &[f64; 256], window: &[u8], byte: u8) -> f64 {
    let holds = !window.is_empty();
    let top = counter.iter().cloned().fold(0f64, f64::max);
    let mut entropy = 0f64;
    for value in counter.iter() {
        let share = value.max(1e-12);
        entropy -= share * share.log2();
    }
    let surprise = (-counter[usize::from(byte)].max(1e-12).log2()).min(8.0) / 8.0;
    let features = [1.0, if compute(window).is_some() { 1.0 } else { 0.0 }, if holds { 1.0 } else { 0.0 }, top, entropy / 8.0, surprise];
    let value: f64 = weights.iter().zip(features.iter()).map(|(a, b)| a * b).sum();
    1.0 / (1.0 + (-value.clamp(-30.0, 30.0)).exp())
}

/// The unit: the question at the end of a window, answered exactly. Two operands, addition or
/// multiplication, an optional modulus, and the answer padded to the width the operator implies.
pub fn compute(window: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(window).ok()?;
    let (expression, _) = text.trim_start().split_once('=')?;
    let (operands, modulus) = match expression.split_once('%') {
        Some((operands, modulus)) => (operands, Some(modulus.trim().parse::<u32>().ok()?)),
        None => (expression, None),
    };
    if modulus == Some(0) {
        return None;
    }
    let (left, right, op) = if let Some((left, right)) = operands.split_once('*') {
        (left, right, '*')
    } else if let Some((left, right)) = operands.split_once('+') {
        (left, right, '+')
    } else {
        return None;
    };
    let a: u32 = left.trim().parse().ok()?;
    let b: u32 = right.trim().parse().ok()?;
    let value = if op == '*' { a * b } else { a + b };
    let value = match modulus {
        Some(modulus) => format!("{value:04}", value = value % modulus),
        None if op == '*' => format!("{value:04}"),
        None => format!("{value:03}"),
    };
    Some(value.into_bytes())
}

#[cfg(test)]
mod tests_model {
    use super::*;

    fn text() -> Vec<u8> {
        let mut out = Vec::new();
        for pair in [(12u32, 34u32), (56, 78), (23, 45), (67, 89), (34, 56)] {
            out.extend_from_slice(format!("      {}+{}={:03}\n", pair.0, pair.1, pair.0 + pair.1).as_bytes());
        }
        out
    }

    #[test]
    fn every_distribution_sums_to_one() {
        let mut model = Model::new(6, 1 << 16);
        let mut worst = 0f64;
        for byte in text().iter() {
            let distribution = model.distribution();
            worst = worst.max((distribution.iter().sum::<f64>() - 1.0).abs());
            assert!(distribution.iter().all(|value| *value >= 0.0), "a price below zero");
            model.observe(*byte);
        }
        assert!(worst < 1e-9, "the distributions do not sum to one: {worst:e}");
    }

    #[test]
    fn a_weight_of_one_is_the_counter_alone() {
        let mut plain = Model::new(6, 1 << 16);
        let mut mixed = Model::new(6, 1 << 16).with_transformer(
            Mixed { model: BinaryAttention::new(4, 4, 4, 1, 7), alphabet: vec![u32::from(b'0'), u32::from(b'1'), u32::from(b'+')], window: 4 },
            1.0,
        );
        let mut worst = 0f64;
        for byte in text().iter() {
            let one = plain.distribution();
            let other = mixed.distribution();
            for at in 0..256 {
                worst = worst.max((one[at] - other[at]).abs());
            }
            plain.observe(*byte);
            mixed.observe(*byte);
        }
        assert!(worst < 1e-12, "a weight of one is not the counter: {worst:e}");
    }

    #[test]
    fn the_unit_answers_and_the_gate_opens() {
        let mut model = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, 100.0, 0.0, 0.0, 0.0, 0.0] });
        for byte in b"      12+34=".iter() {
            model.observe(*byte);
        }
        let distribution = model.distribution();
        assert!(distribution[usize::from(b'0')] > 0.99, "the gate did not open on the answer");
        assert!((distribution.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_closed_gate_leaves_the_counter_alone() {
        let mut plain = Model::new(12, 1 << 16);
        let mut gated = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, -100.0, 0.0, 0.0, 0.0, 0.0] });
        let mut worst = 0f64;
        for byte in b"      12+34=046\n      56+78=134\n".iter() {
            let one = plain.distribution();
            let other = gated.distribution();
            for at in 0..256 {
                worst = worst.max((one[at] - other[at]).abs());
            }
            plain.observe(*byte);
            gated.observe(*byte);
        }
        assert!(worst < 1e-12, "a closed gate moved the counter: {worst:e}");
    }

    #[test]
    fn the_unit_computes_and_reduces() {
        assert_eq!(compute(b"      12+34="), Some(b"046".to_vec()));
        assert_eq!(compute(b"      12*34="), Some(b"0408".to_vec()));
        assert_eq!(compute(b"      12*34%007="), Some(b"0002".to_vec()));
        assert_eq!(compute(b"      99+99%097="), Some(b"0004".to_vec()));
        assert_eq!(compute(b"      no question here"), None);
    }

    #[test]
    fn the_unit_is_paid_for_and_the_step_says_so() {
        let mut model = Model::new(12, 1 << 16).with_unit(Gated { weights: [0.0, 100.0, 0.0, 0.0, 0.0, 0.0] });
        for byte in b"      12+34=".iter() {
            model.observe(*byte);
        }
        let step = model.step(b'0');
        assert!(step.unit, "the step did not report the unit");
        assert!(step.bits < 0.01, "the unit's answer was not cheap: {}", step.bits);
        assert!(step.gate.unwrap_or(0.0) > 0.99);
    }
}

#[cfg(test)]
mod tests_build {
    use crate::hex::{Counter, Pack, Packed, STREAM_ORDER};

    /// The sorted build is the table the hash map builds: the same contexts, the same rows with the
    /// same symbols in the same order, the same counts, the same coarse level, the same counts with
    /// no context, the same window, and the same packed size.
    #[test]
    fn the_sorted_build_is_the_hashed_table_row_for_row() {
        let train = crate::train::prose(7, 60_000);
        let mut hashed = Counter::new(STREAM_ORDER, 1 << 20);
        for byte in train.iter() {
            hashed.observe(*byte);
        }
        let mut sorted = Counter::new(STREAM_ORDER, 1 << 20);
        assert!(sorted.fill(&train), "the text fits the cap");

        assert_eq!(hashed.contexts(), sorted.contexts(), "different context counts");
        let mut one: Vec<(u64, Vec<(u8, u32)>)> =
            hashed.fine_rows().map(|(key, row)| (key, row.to_vec())).collect();
        one.sort();
        let mut other: Vec<(u64, Vec<(u8, u32)>)> =
            sorted.fine_rows().map(|(key, row)| (key, row.to_vec())).collect();
        other.sort();
        assert_eq!(one, other, "the rows are not the rows");

        let mut one: Vec<(u32, Vec<(u8, u32)>)> =
            hashed.coarse_rows().map(|(key, row)| (key, row.to_vec())).collect();
        one.sort();
        let mut other: Vec<(u32, Vec<(u8, u32)>)> =
            sorted.coarse_rows().map(|(key, row)| (key, row.to_vec())).collect();
        other.sort();
        assert_eq!(one, other, "the coarse rows are not the coarse rows");

        assert_eq!(hashed.unigram_counts(), sorted.unigram_counts());
        assert_eq!(hashed.total(), sorted.total());
        assert_eq!(hashed.window(), sorted.window());
        assert_eq!(hashed.held(), sorted.held());
        assert_eq!(
            Packed::build(&hashed, Pack::safe()).size(),
            Packed::build(&sorted, Pack::safe()).size(),
            "the two tables do not pack to the same size"
        );
    }

    /// And the two tables read the same: every level of every position of a text neither has seen,
    /// compared as the bits of the f64 the price is.
    #[test]
    fn the_sorted_build_reads_the_same_prices() {
        let train = crate::train::prose(7, 60_000);
        let mut hashed = Counter::new(STREAM_ORDER, 1 << 20);
        for byte in train.iter() {
            hashed.observe(*byte);
        }
        let mut sorted = Counter::new(STREAM_ORDER, 1 << 20);
        assert!(sorted.fill(&train));
        for byte in crate::train::prose(13, 4_000).iter() {
            let one = hashed.read(*byte);
            let other = sorted.read(*byte);
            assert_eq!(one.fine.to_bits(), other.fine.to_bits(), "the fine price moved");
            assert_eq!(one.coarse.to_bits(), other.coarse.to_bits(), "the coarse price moved");
            assert_eq!(one.unigram.to_bits(), other.unigram.to_bits(), "the unigram moved");
        }
    }

    /// A text with more contexts than the cap is refused rather than filled differently: which
    /// contexts a full table refuses is the order they were first seen.
    #[test]
    fn a_text_past_the_cap_is_refused() {
        let train = crate::train::prose(7, 20_000);
        let mut counter = Counter::new(STREAM_ORDER, 16);
        assert!(!counter.fill(&train));
        assert_eq!(counter.contexts(), 0, "a refused fill leaves the counter untouched");
        assert_eq!(counter.total(), 0);
    }
}
