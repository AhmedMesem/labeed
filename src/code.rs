//! **The store's code length: a dictionary of the values it holds, and a reference a value.**
//!
//! `J` charges the store at eight bits a byte, and eight bits a byte is the price of a store whose every byte
//! is as likely as every other. A store is not that: the map's weights are written at `1/8` grain, so a
//! `d = 16` map holds a few dozen distinct values in a few hundred places, and a table of those values with a
//! reference at each place is shorter than the values written out. `79d7546` is the worked example in this
//! tree - one table for the whole file, references at six bits, `209` bytes to `205` - and this module is
//! that shape as arithmetic a run can call.
//!
//! **The scheme is declared once and applied to every store.** A store is a sequence of values; the code
//! length is
//!
//! ```text
//! bits = 8·8·distinct + values·ceil(log2(distinct))
//! ```
//!
//! with the table's own values at eight bytes each and one reference a value at the width the table's size
//! needs. It is a dictionary and not an entropy coder: a value that appears once costs its own eight bytes
//! plus a reference, so a store of continuous weights is *dearer* under it than at eight bits a byte, and the
//! line says so instead of hiding it. That is the honest answer to "what does this store cost to write
//! down": a store of numbers nobody has quantised cannot be compressed by naming its values, and a store on
//! a grid can.

/// The bits a table entry costs: the value written out at eight bytes.
pub const ENTRY_BITS: usize = 64;

/// **A store's code: how many values it holds, how many of them are distinct, and what the two cost.**
#[derive(Clone, Copy, Debug)]
pub struct Code {
    /// The values in the store.
    pub values: usize,
    /// The distinct values among them.
    pub distinct: usize,
    /// The bits a reference to a table entry takes: `ceil(log2(distinct))`, and zero when there is one value.
    pub ref_bits: usize,
    /// The empirical entropy of the values, in bits a value: what a reference costs when the references are
    /// as short as the table's own distribution allows. A dictionary with a fixed width is this number when
    /// every value is as likely as every other, and is dearer when it is not.
    pub entropy: f64,
}

impl Code {
    /// The table's bits: one entry a distinct value.
    pub fn table_bits(&self) -> f64 {
        (self.distinct * ENTRY_BITS) as f64
    }

    /// The references' bits: one a value at the width a fixed dictionary needs.
    pub fn ref_bits_total(&self) -> f64 {
        (self.values * self.ref_bits) as f64
    }

    /// **The store's code length in bits**: the table, and the values at their own entropy.
    pub fn bits(&self) -> f64 {
        self.table_bits() + self.values as f64 * self.entropy
    }

    /// The same store at a fixed reference width, for the line that shows what the entropy buys.
    pub fn bits_fixed(&self) -> f64 {
        self.table_bits() + self.ref_bits_total()
    }

    /// The store's code length in bytes, rounded up: a store is written in bytes.
    pub fn bytes(&self) -> usize {
        (self.bits() / 8.0).ceil() as usize
    }

    /// What the store costs at eight bits a byte, for the line that prints both.
    pub fn flat_bytes(&self) -> usize {
        self.values
    }
}

/// **The code of a store**, given its values: the dictionary's size is the count of distinct numbers, and a
/// reference is as wide as that count needs. The values are compared by their bits, so two numbers that are
/// equal are one entry and a `-0.0` is not a `0.0`.
pub fn code(values: &[f64]) -> Code {
    let mut distinct: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
    distinct.sort_unstable();
    let count = distinct.len();
    let values_len = distinct.len();
    let mut entropy = 0.0;
    let mut at = 0usize;
    while at < count {
        let mut end = at + 1;
        while end < count && distinct[end] == distinct[at] {
            end += 1;
        }
        let share = (end - at) as f64 / values_len as f64;
        entropy -= share * share.log2();
        at = end;
    }
    distinct.dedup();
    let count = distinct.len();
    let ref_bits = if count <= 1 { 0 } else { usize::BITS as usize - (count - 1).leading_zeros() as usize };
    Code { values: values.len(), distinct: count, ref_bits, entropy }
}

/// The same code over bytes: the fact table's rows are bytes and its values are not numbers to a dictionary
/// of eight-byte entries, so an entry is a byte and the reference is over the byte's values.
pub fn code_bytes(values: &[u8]) -> Code {
    let mut sorted: Vec<u8> = values.to_vec();
    sorted.sort_unstable();
    let mut entropy = 0.0;
    let mut at = 0usize;
    while at < sorted.len() {
        let mut end = at + 1;
        while end < sorted.len() && sorted[end] == sorted[at] {
            end += 1;
        }
        let share = (end - at) as f64 / sorted.len() as f64;
        entropy -= share * share.log2();
        at = end;
    }
    sorted.dedup();
    let count = sorted.len();
    let ref_bits = if count <= 1 { 0 } else { usize::BITS as usize - (count - 1).leading_zeros() as usize };
    Code { values: values.len(), distinct: count, ref_bits, entropy }
}

/// What a byte-coded store's table costs: one byte an entry.
pub fn table_bits_bytes(code: &Code) -> f64 {
    code.distinct as f64 * 8.0
}

/// A byte-coded store's code length in bits: a byte a table entry and the values at their own entropy.
pub fn bits_bytes(code: &Code) -> f64 {
    table_bits_bytes(code) + code.values as f64 * code.entropy
}

/// **How a store is charged**: eight bits a byte, or what it costs to write down.
///
/// The law's `V` is bits, and `8·V` is the same store at eight bits a byte. A store that can be written in
/// fewer bits is worth fewer, and a store whose code is dearer than its bytes is still written as bytes, so
/// `Coded` charges the smaller of the two. `Flat` is the default: every number already in this tree was
/// measured with `8·V`, and a switch that changed the default would change them all at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Price {
    /// `8·V`: a byte a value, the price the tree has always charged.
    Flat,
    /// The store's code length, and never more than `8·V`.
    Coded,
}

impl Price {
    /// The switch, read once from `STORE_PRICE`: `flat` (the default) or `coded`.
    pub fn from_env() -> Price {
        match std::env::var("STORE_PRICE").unwrap_or_else(|_| "flat".to_string()).as_str() {
            "coded" => Price::Coded,
            _ => Price::Flat,
        }
    }

    /// The store's bits under this price: `8·flat` bytes, or the code length capped at it.
    ///
    /// `flat` is the store's own size in bytes, the number the run prints as `V`: a code is only ever a
    /// saving on a store that was already counted, so a store whose code is dearer keeps its own size.
    pub fn bits(self, code: &Code, flat: usize) -> f64 {
        match self {
            Price::Flat => 8.0 * flat as f64,
            Price::Coded => code.bits().min(8.0 * flat as f64),
        }
    }

    /// The store's bytes under this price, rounded up: what a run prints beside `V`.
    pub fn bytes(self, code: &Code, flat: usize) -> usize {
        (self.bits(code, flat) / 8.0).ceil() as usize
    }

    /// The name the line carries.
    pub fn name(self) -> &'static str {
        match self {
            Price::Flat => "flat",
            Price::Coded => "coded",
        }
    }
}

/// **`J` under a declared store price**: `N·H + store + log2(M)`, with the store's term the price the run
/// asked for. `crate::objective` is this function at `Price::Flat`, so a run that does not name a price gets
/// the number it always got.
pub fn objective(price: Price, h: f64, n: usize, code: &Code, flat: usize, m: usize) -> f64 {
    h * n as f64 + price.bits(code, flat) + (m.max(1) as f64).log2()
}

/// **The dictionary form written down.** `code_bytes` says what a dictionary of the store's values would cost;
/// this writes it: the distinct values at a byte each, then a reference at each place at the width the table
/// needs, packed most significant bit first. A store that is only a projection until it is a byte string is a
/// store nobody can ship, so the form is real and its length is the file's.
pub fn encode_bytes(values: &[u8]) -> Vec<u8> {
    let mut table: Vec<u8> = values.to_vec();
    table.sort_unstable();
    table.dedup();
    let ref_bits = if table.len() <= 1 { 0 } else { (table.len() as f64).log2().ceil() as usize };
    let mut out = Vec::with_capacity(12 + table.len() + (values.len() * ref_bits).div_ceil(8));
    out.extend_from_slice(&(table.len() as u32).to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    out.extend_from_slice(&table);
    let mut bits = 0u64;
    let mut used = 0usize;
    for value in values {
        let index = table.binary_search(value).expect("the value is in its own table") as u64;
        bits = (bits << ref_bits) | index;
        used += ref_bits;
        while used >= 8 {
            used -= 8;
            out.push((bits >> used) as u8);
            bits &= (1u64 << used) - 1;
        }
    }
    if used > 0 {
        out.push((bits << (8 - used)) as u8);
    }
    out
}

/// The inverse of [`encode_bytes`]: the references back as the values they name.
pub fn decode_bytes(coded: &[u8]) -> Option<Vec<u8>> {
    if coded.len() < 12 {
        return None;
    }
    let mut four = [0u8; 4];
    four.copy_from_slice(&coded[..4]);
    let table_len = u32::from_le_bytes(four) as usize;
    let mut eight = [0u8; 8];
    eight.copy_from_slice(&coded[4..12]);
    let count = u64::from_le_bytes(eight) as usize;
    if table_len == 0 || coded.len() < 12 + table_len {
        return None;
    }
    let table = &coded[12..12 + table_len];
    let ref_bits = if table_len <= 1 { 0 } else { (table_len as f64).log2().ceil() as usize };
    let body = &coded[12 + table_len..];
    // One distinct value is a table and no references: every place is that value.
    if ref_bits == 0 {
        return Some(vec![table[0]; count]);
    }
    let mut out = Vec::with_capacity(count);
    let mut bits = 0u64;
    let mut used = 0usize;
    for byte in body {
        bits = (bits << 8) | *byte as u64;
        used += 8;
        while used >= ref_bits && ref_bits > 0 {
            used -= ref_bits;
            let index = (bits >> used) & ((1u64 << ref_bits) - 1);
            out.push(*table.get(index as usize)?);
        }
    }
    if out.len() != count {
        return None;
    }
    Some(out)
}
