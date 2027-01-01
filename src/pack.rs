/// **The packed span: `ceil(log2(alphabet))` bits a symbol, from the alphabet and not from a number.** A key carries the
/// symbols it returns in one `u64`, so the width of a symbol in that word is the width of the alphabet: the smallest
/// number of bits that names every symbol, `ceil(log2(n))`. The packing multiplied by `64`, which is six bits a symbol and
/// a ceiling of sixty-four symbols. A corpus whose alphabet is 150 symbols does not fit under that ceiling, and a span
/// written above it read back as a different span: the key fired on a position that was not its own. The width is a
/// function of the alphabet, so a wider alphabet widens the word instead of silently colliding.
/// **The bits one symbol takes.** `ceil(log2(alphabet))`, and one bit at least: a word of zero bits says nothing
/// about the one symbol it holds. `alphabet` is the count the tables are built in, the unknown class included.
pub fn width(alphabet: usize) -> usize {
    let symbols = alphabet.max(2);
    (usize::BITS - (symbols - 1).leading_zeros()) as usize
}
/// **The place value of one symbol**, `2^width`: the number the packing multiplies by.
pub fn base(alphabet: usize) -> u64 {
    1u64 << width(alphabet)
}
/// **How many symbols one `u64` holds at this alphabet.** The floor, because a word that ran past the last symbol
/// would be a word the type cannot carry: nine symbols at a 128-symbol alphabet (seven bits each), eight at 150
/// (eight bits each), and the tenth at 150 bits would need a wider word.
pub fn capacity(alphabet: usize) -> usize {
    64 / width(alphabet)
}
/// **A span, packed.** The first symbol goes in the highest place, so the key returns it by dividing and the walk
/// reads the rest by taking the remainder.
pub fn pack(symbols: &[usize], alphabet: usize) -> u64 {
    let base = base(alphabet);
    let mut packed = 0u64;
    for &symbol in symbols {
        packed = packed * base + symbol as u64;
    }
    packed
}
/// **The span a packed word holds, read back.** `length` symbols, the first first.
pub fn unpack(packed: u64, length: usize, alphabet: usize) -> Vec<usize> {
    let base = base(alphabet);
    let mut symbols = vec![0usize; length];
    let mut rest = packed;
    for at in (0..length).rev() {
        symbols[at] = (rest % base) as usize;
        rest /= base;
    }
    symbols
}
/// **The first symbol of a packed span**, which is the symbol the key returns.
pub fn head(packed: u64, length: usize, alphabet: usize) -> usize {
    (packed / base(alphabet).pow(length.saturating_sub(1) as u32)) as usize
}
/// **Whether a packed span is the span at this position.** The walk that applies a key checks the symbols before it
/// consumes them, and the check is the packing read back in the same order. It writes nothing, because it runs once a
/// position over the whole stream.
pub fn matches(packed: u64, length: usize, alphabet: usize, symbols: &[usize]) -> bool {
    if symbols.len() < length {
        return false;
    }
    let base = base(alphabet);
    let mut rest = packed;
    for at in (0..length).rev() {
        if (rest % base) as usize != symbols[at] {
            return false;
        }
        rest /= base;
    }
    true
}
#[cfg(test)]
mod tests {
    use super::*;
    /// **The width is the smallest number of bits that names the alphabet**, which is the only width at which a
    /// wider alphabet widens the word and a narrower one does not waste a bit. Checked at every count a corpus can
    /// carry up to 4096 and at the four the corpus actually takes: 95 symbols after the fold, 128 at the boundary,
    /// 129 just past it, and 150 before the fold.
    #[test]
    fn the_width_is_the_smallest_number_of_bits_that_names_the_alphabet() {
        assert_eq!((width(2), width(3), width(4), width(5)), (1, 2, 2, 3));
        assert_eq!((width(28), width(95), width(128)), (5, 7, 7));
        assert_eq!((width(129), width(150), width(161)), (8, 8, 8));
        for n in 2..=4096usize {
            let w = width(n);
            assert!((1usize << w) >= n, "{n} symbols do not fit in {w} bits");
            assert!(w == 1 || (1usize << (w - 1)) < n, "{n} symbols fit in fewer than {w} bits");
        }
    }
    /// **The capacity is what a `u64` holds at that width.** The old packing held ten symbols at six bits and
    /// stopped naming sixty-four; these are the counts the corpus's own alphabets give.
    #[test]
    fn the_capacity_is_the_floor_of_sixty_four_over_the_width() {
        assert_eq!((width(95), capacity(95)), (7, 9));
        assert_eq!((width(128), capacity(128)), (7, 9));
        assert_eq!((width(150), capacity(150)), (8, 8));
        assert_eq!((width(28), capacity(28)), (5, 12));
    }
    /// **A span reads back the symbols it was packed from**, at every alphabet and at the full capacity of the word:
    /// the last symbol of a full span is the one an off-by-one in the place value loses first.
    #[test]
    fn a_span_reads_back_the_symbols_it_was_packed_from() {
        for alphabet in [2usize, 3, 28, 95, 128, 129, 150, 161, 256, 257] {
            let capacity = capacity(alphabet);
            let span: Vec<usize> = (0..capacity).map(|at| (at * 7 + 3) % alphabet).collect();
            let packed = pack(&span, alphabet);
            assert_eq!(unpack(packed, span.len(), alphabet), span, "alphabet {alphabet}");
            assert_eq!(head(packed, span.len(), alphabet), span[0], "alphabet {alphabet}");
            assert!(matches(packed, span.len(), alphabet, &span), "alphabet {alphabet}");
        }
    }
    /// **The six bits the packing used to spend did not name a bigger alphabet.** Two spans a hundred and fifty
    /// symbols wide are two spans; under the old multiplier they are one number, and the walk that read it back took
    /// the wrong symbols for the right ones. The check is the one the key layer does, on the same two spans.
    #[test]
    fn the_old_multiplier_collides_where_the_alphabet_widens() {
        let (first, second) = (vec![0usize, 149], vec![2usize, 21]);
        let old = |span: &[usize]| span.iter().fold(0u64, |packed, &symbol| packed * 64 + symbol as u64);
        assert_eq!(old(&first), old(&second), "six bits a symbol is a ceiling of sixty-four");
        assert_ne!(pack(&first, 150), pack(&second, 150));
        assert!(matches(pack(&first, 150), 2, 150, &first));
        assert!(!matches(pack(&first, 150), 2, 150, &second));
    }
}
