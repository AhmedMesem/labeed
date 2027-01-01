//! The crate root. The model is one binary, `src/bin/hier.rs`: the two levels, the characters inside a word and the words
//! between each other, and the counter mixed into its logits. Nothing else lives here.

pub mod model {
    /// **A path the run needs, and no default.** A default under `/tmp` is a file that is gone the next day, so a run that
    /// names nothing is told which variable is missing and leaves instead of reading a corpus the tree does not carry.
    pub fn required(key: &str) -> String {
        match std::env::var(key) {
            Ok(value) if !value.is_empty() => value,
            _ => {
                eprintln!(
                    "{key} is not set: this binary carries no default path, because a file under /tmp is not a corpus the tree can reproduce. Set {key}=/path/to/text and run again."
                );
                std::process::exit(2);
            }
        }
    }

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
}

/// **The compute layer**, where every matrix product, softmax and layer norm in the tree lives. It is a module and not the
/// root because the transformer is compiled here too, and both crates reach it by the same path: `crate::compute`.
pub mod compute;

/// **The run's readers of the environment**, one copy for every binary that reads a knob.
pub mod knobs;
pub mod world;

/// **The floor a difference is read against, by the kind of arm that made it.** One number for every arm is how a spread
/// measured on a structural change came to be quoted for a change that does not touch the shape: the two are not the same
/// measurement, and a line that prices a change has to say which one it used. Both numbers were read on this ground -
/// three seeds of a structural arm spread `0.0281` and three of the base `0.0020` - and a kind with nothing behind it
/// would carry no floor rather than borrow the base's.
pub mod floors {
    /// **The two kinds of arm.** A change to the shape - a width, an alphabet, an activation, a layer - makes the run
    /// itself more variable than a change to a value inside the same shape.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Kind {
        Architectural,
        Value,
    }

    /// **The floor, in bits a position.** `None` is an arm nothing has measured, and it is not the base's number.
    pub fn of(kind: Kind) -> Option<f64> {
        match kind {
            Kind::Architectural => Some(0.0281),
            Kind::Value => Some(0.0020),
        }
    }
}

/// **The packed span: `ceil(log2(alphabet))` bits a symbol, from the alphabet and not from a number.** A key carries the
/// symbols it returns in one `u64`, so the width of a symbol in that word is the width of the alphabet: the smallest
/// number of bits that names every symbol, `ceil(log2(n))`. The packing multiplied by `64`, which is six bits a symbol and
/// a ceiling of sixty-four symbols. A corpus whose alphabet is 150 symbols does not fit under that ceiling, and a span
/// written above it read back as a different span: the key fired on a position that was not its own. The width is a
/// function of the alphabet, so a wider alphabet widens the word instead of silently colliding.
pub mod pack {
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
}
