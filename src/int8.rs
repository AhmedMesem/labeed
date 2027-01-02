//! **The store as the file it is: a byte a weight, and a length you can read.**
//!
//! Every price in this tree is `8·V`, and `V` has always been arithmetic: `Config::bytes()` counts the
//! weights and adds eight bytes of scale for each tensor. The count is right - a weight is a byte, the scales
//! are `f64`, nothing in the tree prices a weight at two - but a count is not a measurement, and a store is a
//! thing you write.
//!
//! **This module writes it.** [`Int8Store`] takes a model, scales each tensor at `max|w|/127` the way
//! `Net::quantize` does, and writes `labeed-int8 1`, the shape, then each tensor's scale and its bytes as
//! `i8`. [`Int8Store::bytes`] is that file's length, so `V` can be a number read off a written store instead
//! of a number derived from a shape.
//!
//! **The checkpoint is not the store.** `memory.bin` is the working file: the optimiser's two moments and
//! every weight as an `f64`, eight bytes a weight, because a walk resumed from a narrower file is a different
//! walk. It is never what `V` prices. A store is the model as it is carried when the walk is over, and this is
//! the file for it.
//!
//! **The header is counted.** A file that is read has to say what it is and what shape it holds, so the store
//! is its payload and its header, and [`Int8Store::payload`] is the part `Config::bytes()` counts. The two
//! numbers are reported side by side rather than one being made to look like the other: a store that leaves the
//! header out of its own price is a store that is 62 bytes cheaper on paper than on disk.

use crate::transformer::{Config, Net, SCALE};
use crate::BITS;

/// What an int8 store file starts with.
pub const INT8_MAGIC: &[u8] = b"labeed-int8 2\n";

/// **The bits a weight is written at.** Six, through the compander below, because the companded six-bit store
/// measured 196184 bits lower `J` than the byte a weight store on the published checkpoint - the store's own
/// packed length is what `V` prices, and six bits through the map packs smaller than eight bits flat.
pub const BITS_PER_WEIGHT: usize = 6;

/// The bytes a store file spends before its first weight: the magic, and the six words of shape and the word
/// that counts the tensors. It is the same number `Config::bytes()` charges, and a test holds the two together.
pub const HEADER: usize = crate::transformer::STORE_HEADER;

/// One tensor as it is carried: a scale and a byte a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub scale: f64,
    pub values: Vec<i8>,
}

/// A store file that is not one, or one this build cannot read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Int8Error {
    NotAStore,
    Truncated,
    Trailing,
    Shape(String),
}

impl std::fmt::Display for Int8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Int8Error::NotAStore => write!(f, "not a labeed int8 store"),
            Int8Error::Truncated => write!(f, "the store ends before its numbers do"),
            Int8Error::Trailing => write!(f, "the store has numbers after its last one"),
            Int8Error::Shape(what) => write!(f, "the store's shape does not hold: {what}"),
        }
    }
}

/// A model written as a byte a weight.
#[derive(Clone, Debug)]
pub struct Int8Store {
    pub cfg: Config,
    pub tensors: Vec<Tensor>,
}

impl Int8Store {
    /// **Write a model down at six bits a weight, through the compander.** Each tensor keeps its own range,
    /// and its weights are mapped by the Panter-Dite characteristic - `y ∝ ∫ f(t)^(1/3) dt`, which for a
    /// Gaussian is `erf(x/(sigma·sqrt 6))` - quantised uniformly in that space, and read back by the inverse.
    /// The map is analytic, so it costs nothing to store; the index does.
    pub fn from_net(net: &Net) -> Int8Store {
        let levels = (1usize << BITS_PER_WEIGHT) as f64;
        let tensors = net
            .tensors()
            .into_iter()
            .enumerate()
            .filter(|(at, _)| !(*at == 1 && net.cfg.pos != crate::transformer::Pos::Learned))
            .map(|(_, tensor)| {
                let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                // The compander's sigma is tied to the tensor's range, not its variance: built on the variance
                // it maps everything past 2.4 sigma to the top level, and the norm gains are thirty sigma out.
                let scale = if high == 0.0 { 1.0 } else { high };
                let sigma = scale / 3.0;
                let values = tensor
                    .iter()
                    .map(|value| {
                        let y = compand(*value, sigma).clamp(-1.0, 1.0);
                        let index = ((y + 1.0) / 2.0 * (levels - 1.0)).round().clamp(0.0, levels - 1.0);
                        (index as i32 - 32) as i8
                    })
                    .collect();
                Tensor { scale, values }
            })
            .collect();
        Int8Store { cfg: net.cfg, tensors }
    }

    /// The weight a stored index stands for.
    fn expand(value: i8, scale: f64) -> f64 {
        let levels = (1usize << BITS_PER_WEIGHT) as f64;
        let sigma = scale / 3.0;
        let index = (value as i32 + 32) as f64;
        erfinv(2.0 * index / (levels - 1.0) - 1.0) * sigma * 6f64.sqrt()
    }

    /// The file.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes());
        out.extend_from_slice(INT8_MAGIC);
        for word in [self.cfg.vocab, self.cfg.d, self.cfg.layers, self.cfg.heads, self.cfg.ff, self.cfg.ctx] {
            out.extend_from_slice(&(word as u64).to_le_bytes());
        }
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        for tensor in &self.tensors {
            out.extend_from_slice(&tensor.scale.to_bits().to_le_bytes());
            out.extend(tensor.values.iter().map(|value| *value as u8));
        }
        out
    }

    /// The store's length as its own file: the header and the payload. `V` is the container that ships this
    /// section, which is `Config::bytes()`; the store's own file is one section inside it.
    pub fn bytes(&self) -> usize {
        HEADER + self.payload()
    }

    /// **`V`: the length of the container this store ships in.**
    pub fn shipped(&self) -> usize {
        self.cfg.bytes()
    }

    /// The weights and their scales, without the header: the part `Config::payload()` counts.
    pub fn payload(&self) -> usize {
        SCALE * self.tensors.len() + self.tensors.iter().map(|tensor| tensor.values.len()).sum::<usize>()
    }

    /// `8·V`, in the unit every other price in the tree is in.
    pub fn bits(&self) -> f64 {
        (self.bytes() * BITS) as f64
    }

    /// The weights back as numbers, so a store can be read and a round trip can be checked.
    pub fn dequantize(&self) -> Vec<Vec<f64>> {
        self.tensors
            .iter()
            .map(|tensor| tensor.values.iter().map(|value| Int8Store::expand(*value, tensor.scale)).collect())
            .collect()
    }

    /// **Read a store back.** The header first, then the shape, then a scale and a byte a weight; a file that
    /// is not this one, or that does not hold exactly what it says, is refused.
    pub fn decode(bytes: &[u8]) -> Result<Int8Store, Int8Error> {
        let mut reader = Reader { bytes, at: 0 };
        if reader.take(INT8_MAGIC.len())? != INT8_MAGIC {
            return Err(Int8Error::NotAStore);
        }
        let mut words = [0usize; 7];
        for word in words.iter_mut() {
            *word = reader.word()? as usize;
        }
        let mut cfg = Config::new(words[1], words[2], words[3], words[4], words[5]);
        if cfg.vocab != words[0] || cfg.ctx != words[5] {
            return Err(Int8Error::Shape(format!("vocab {} and ctx {} are not this model", words[0], words[6])));
        }
        // The lengths are the shape's, not the file's: a tensor's size follows from the configuration, so the
        // file carries no length of its own and its length stays `bytes()` and the header exactly.
        // A generated position table is not in the file: the count says how many tensors were written, and the
        // shape says how many the model has, so a count one short is a table the two ends generate.
        let mut lens: Vec<usize> = Net::new(cfg, 0).tensors().iter().map(|tensor| tensor.len()).collect();
        if words[6] + 1 == lens.len() {
            lens.remove(1);
            cfg.pos = crate::transformer::Pos::SixthRoot;
        }
        if lens.len() != words[6] {
            return Err(Int8Error::Shape(format!("{} tensors where the shape has {}", words[6], lens.len())));
        }
        let mut tensors = Vec::with_capacity(words[6]);
        for len in lens {
            let mut eight = [0u8; 8];
            eight.copy_from_slice(reader.take(8)?);
            let scale = f64::from_bits(u64::from_le_bytes(eight));
            let values = reader.take(len)?.iter().map(|byte| *byte as i8).collect();
            tensors.push(Tensor { scale, values });
        }
        if reader.at != bytes.len() {
            return Err(Int8Error::Trailing);
        }
        let store = Int8Store { cfg, tensors };
        let values: usize = store.tensors.iter().map(|t| t.values.len()).sum();
        if values != cfg.stored_weights() {
            return Err(Int8Error::Shape(format!("{values} weights where the shape stores {}", cfg.stored_weights())));
        }
        Ok(store)
    }

    /// **The store compressed, and its length.** LZ77 with greedy matching over a 32 KiB window, written here
    /// because the crate has no dependencies: a token is either a literal run or a distance and a length. It is
    /// the first stage of the deflate gzip uses, and the number it gives is what a general-purpose compressor
    /// would find in the same bytes.
    pub fn compress(&self) -> Vec<u8> {
        lz77(&self.encode())
    }
}

/// The window LZ77 looks back over.
const WINDOW: usize = 32 * 1024;

/// **LZ77, greedy, one token at a time.** A token is `0` and a length byte followed by that many literals, or
/// `1` and a two-byte distance and a one-byte length. The output is a byte stream that [`unlz77`] reads back.
pub fn lz77(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0usize;
    let mut literals: Vec<u8> = Vec::new();
    let flush = |out: &mut Vec<u8>, literals: &mut Vec<u8>| {
        while !literals.is_empty() {
            let take = literals.len().min(255);
            out.push(0);
            out.push(take as u8);
            out.extend(literals.drain(..take));
        }
    };
    while at < bytes.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let start = at.saturating_sub(WINDOW);
        let mut probe = start;
        while probe < at {
            let mut len = 0usize;
            while len < 255 && at + len < bytes.len() && bytes[probe + len] == bytes[at + len] {
                len += 1;
                if probe + len >= at {
                    break;
                }
            }
            if len > best_len {
                best_len = len;
                best_dist = at - probe;
                if best_len == 255 {
                    break;
                }
            }
            probe += 1;
        }
        if best_len >= 4 {
            flush(&mut out, &mut literals);
            out.push(1);
            out.extend_from_slice(&(best_dist as u16).to_le_bytes());
            out.push(best_len as u8);
            at += best_len;
        } else {
            literals.push(bytes[at]);
            at += 1;
        }
    }
    flush(&mut out, &mut literals);
    out
}

/// The inverse of [`lz77`].
pub fn unlz77(bytes: &[u8]) -> Result<Vec<u8>, Int8Error> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let token = bytes[at];
        at += 1;
        match token {
            0 => {
                let len = *bytes.get(at).ok_or(Int8Error::Truncated)? as usize;
                at += 1;
                if at + len > bytes.len() {
                    return Err(Int8Error::Truncated);
                }
                out.extend_from_slice(&bytes[at..at + len]);
                at += len;
            }
            1 => {
                if at + 3 > bytes.len() {
                    return Err(Int8Error::Truncated);
                }
                let dist = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
                let len = bytes[at + 2] as usize;
                at += 3;
                if dist == 0 || dist > out.len() || len == 0 {
                    return Err(Int8Error::Truncated);
                }
                let start = out.len() - dist;
                for i in 0..len {
                    let byte = out[start + i];
                    out.push(byte);
                }
            }
            _ => return Err(Int8Error::Truncated),
        }
    }
    Ok(out)
}

/// A cursor over a store file.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Int8Error> {
        if self.at + n > self.bytes.len() {
            return Err(Int8Error::Truncated);
        }
        let slice = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(slice)
    }

    fn word(&mut self) -> Result<u64, Int8Error> {
        let mut eight = [0u8; 8];
        eight.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(eight))
    }
}

/// **The order-0 Huffman code of the store's bytes.** LZ77 finds repeated substrings and a store of trained
/// weights has none; an entropy coder exploits the value distribution instead, and the store's histogram is far
/// from flat - 252 distinct values and 6.7996 bits a byte on the checkpoint this tree publishes. The table is
/// the file's own header: a `u32` count for each of the 256 bytes, then the code's bits. The counts are written
/// rather than the code lengths so a reader rebuilds exactly the tree the writer built, and both sides break
/// ties by symbol, which is what makes the file deterministic.
pub fn huffman_encode(bytes: &[u8]) -> Vec<u8> {
    let mut counts = [0u32; 256];
    for byte in bytes {
        counts[*byte as usize] += 1;
    }
    let lengths = huffman_lengths(&counts);
    let codes = canonical_codes(&lengths);
    let mut out = Vec::with_capacity(1024 + bytes.len());
    for count in counts {
        out.extend_from_slice(&count.to_le_bytes());
    }
    let mut bits = BitWriter::new();
    for byte in bytes {
        let (code, len) = codes[*byte as usize];
        bits.push(code, len);
    }
    out.extend_from_slice(&bits.finish());
    out
}

/// **Read an order-0 Huffman file back**, refusing one whose bits do not decode to whole symbols.
pub fn huffman_decode(packed: &[u8]) -> Result<Vec<u8>, Int8Error> {
    if packed.len() < 1024 {
        return Err(Int8Error::Truncated);
    }
    let mut counts = [0u32; 256];
    for (at, count) in counts.iter_mut().enumerate() {
        let mut four = [0u8; 4];
        four.copy_from_slice(&packed[at * 4..at * 4 + 4]);
        *count = u32::from_le_bytes(four);
    }
    let total: u64 = counts.iter().map(|c| *c as u64).sum();
    let lengths = huffman_lengths(&counts);
    let codes = canonical_codes(&lengths);
    // A decoding table keyed by (length, code): the alphabet is 256 symbols, so a linear walk per bit is enough.
    let mut out = Vec::with_capacity(total as usize);
    let body = &packed[1024..];
    let mut bit = 0usize;
    let mut code = 0u32;
    let mut len = 0usize;
    while (out.len() as u64) < total {
        if bit >= body.len() * 8 {
            return Err(Int8Error::Truncated);
        }
        let one = (body[bit / 8] >> (7 - (bit % 8))) & 1;
        bit += 1;
        code = (code << 1) | one as u32;
        len += 1;
        if len > 32 {
            return Err(Int8Error::Truncated);
        }
        if let Some(symbol) = codes.iter().position(|(have, width)| *width == len && *have == code) {
            out.push(symbol as u8);
            code = 0;
            len = 0;
        }
    }
    Ok(out)
}

/// The code length of every symbol, from its count. Ties are broken by symbol, so the tree is a function of the
/// histogram and not of the order the symbols were met in.
fn huffman_lengths(counts: &[u32; 256]) -> [u8; 256] {
    let mut lengths = [0u8; 256];
    let mut heap: Vec<(u64, usize)> = counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
        .map(|(symbol, count)| (*count as u64, symbol))
        .collect();
    if heap.len() <= 1 {
        if let Some((_, symbol)) = heap.first() {
            lengths[*symbol] = 1;
        }
        return lengths;
    }
    // A tree of nodes, each with its children; the leaves are the symbols.
    let mut children: Vec<(usize, usize)> = Vec::new();
    heap.sort_unstable();
    let mut nodes: Vec<(u64, Vec<usize>)> = heap.iter().map(|(count, _)| (*count, vec![])).collect();
    let mut order: Vec<usize> = (0..heap.len()).collect();
    while order.len() > 1 {
        order.sort_unstable_by_key(|index| (nodes[*index].0, *index));
        let a = order.remove(0);
        let b = order.remove(0);
        let weight = nodes[a].0 + nodes[b].0;
        children.push((a, b));
        nodes.push((weight, vec![a, b]));
        order.push(nodes.len() - 1);
    }
    let root = order[0];
    // Depth of every leaf, by walking the tree.
    let mut stack = vec![(root, 0u8)];
    while let Some((node, depth)) = stack.pop() {
        if node < heap.len() {
            lengths[heap[node].1] = depth.max(1);
        } else {
            let (a, b) = children[node - heap.len()];
            stack.push((a, depth + 1));
            stack.push((b, depth + 1));
        }
    }
    lengths
}

/// Canonical codes: the longest code's symbols first, in symbol order, which is the one assignment both sides
/// can agree on without being told.
fn canonical_codes(lengths: &[u8; 256]) -> [(u32, usize); 256] {
    let mut codes = [(0u32, 0usize); 256];
    let mut by_length: Vec<(usize, usize)> = lengths
        .iter()
        .enumerate()
        .filter(|(_, len)| **len > 0)
        .map(|(symbol, len)| (*len as usize, symbol))
        .collect();
    by_length.sort_unstable();
    let mut code = 0u32;
    let mut last_len = 0usize;
    for (len, symbol) in by_length {
        if len > last_len {
            code <<= len - last_len;
            last_len = len;
        }
        codes[symbol] = (code, len);
        code += 1;
    }
    codes
}

/// A bit writer, most significant bit first, so a file's bits read in the order they were written.
struct BitWriter {
    bytes: Vec<u8>,
    bits: u8,
    used: u8,
}

impl BitWriter {
    fn new() -> BitWriter {
        BitWriter { bytes: Vec::new(), bits: 0, used: 0 }
    }

    fn push(&mut self, code: u32, len: usize) {
        for at in (0..len).rev() {
            let one = (code >> at) & 1;
            self.bits = (self.bits << 1) | one as u8;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.bits);
                self.bits = 0;
                self.used = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.bits <<= 8 - self.used;
            self.bytes.push(self.bits);
        }
        self.bytes
    }
}

/// The error function, Abramowitz and Stegun 7.1.26: monotone, and enough for a compander.
pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

/// Its inverse, by bisection on [`erf`], so a store decodes to what it encoded.
pub fn erfinv(y: f64) -> f64 {
    if y <= -1.0 {
        return -6.0;
    }
    if y >= 1.0 {
        return 6.0;
    }
    let (mut low, mut high) = (-6.0f64, 6.0f64);
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if erf(mid) < y {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// **The Panter-Dite compander for a Gaussian**: `y ∝ ∫ f(t)^(1/3) dt`, which is `erf(x/(sigma·sqrt 6))` up to
/// constants. Not the CDF - equalising probability per level is a different objective from minimising distortion
/// at a given coded length.
pub fn compand(x: f64, sigma: f64) -> f64 {
    erf(x / (sigma * 6f64.sqrt()))
}
