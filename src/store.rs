//! **`memory.bin`: one file for the whole store, and a version so an old one is refused.**
//!
//! A text checkpoint in this tree is a model and nothing else: `labeed-transformer 1` followed by the shape
//! and the tensors, one number at a time. That is the right file for a walk that is training and the wrong
//! one for a store, because the store is more than the weights now - the blocks, the optimiser, and the fact
//! table - and a reader that meets a file it does not understand has to refuse it instead of reading the
//! first numbers it recognises.
//!
//! **The header is the version, and it is the first thing read.** A file whose magic is not this one is not
//! this store; a file whose version is not [`VERSION`] is an older store, and the read says which version it
//! is and which one this build writes rather than loading the bytes that happen to line up. The reader also
//! refuses a file it does not consume exactly, so a truncated file is a read that fails and not a store with
//! a zero where a weight was.
//!
//! **The numbers are their bits.** A weight is written as `f64::to_bits` in little endian and read back the
//! same way, so a round trip is bit for bit and `J` after a load is the `J` before it. A decimal text form is
//! what `Net::save` writes, and it is a lossy one: a walk resumed from it is a walk on a slightly different
//! model. That is the reason this file exists beside it and not instead of it.

use std::io::{Error, ErrorKind, Result};

use crate::facts::Facts;
use crate::transformer::{Adam, Config, Net};

/// The eight bytes every `memory.bin` starts with.
pub const MAGIC: [u8; 8] = *b"LABEED\x00\x00";

/// The version this build writes and the only one it reads. A file of another version is refused.
pub const VERSION: u32 = 1;

/// **The whole store: the model, the walk's optimiser, and the fact table.** One of these is one file.
#[derive(Clone, Debug)]
pub struct Store {
    /// The weights, the blocks, and the shape that prices them.
    pub net: Net,
    /// The step the walk had reached.
    pub step: usize,
    /// The optimiser, so a walk resumes as the same walk and not as a fresh one on old weights.
    pub adam: Adam,
    /// The rows of `(context -> next)` the model wrote at run time.
    pub facts: Facts,
}

/// A writer that is a `Vec<u8>`, so the file is built once and written once.
struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn new() -> Writer {
        Writer { bytes: Vec::new() }
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    fn slice(&mut self, values: &[u8]) {
        self.bytes.extend_from_slice(values);
    }
}

/// A reader over the same bytes, with the position kept so a short file is an error.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(count).ok_or_else(|| short(self.at, count))?;
        if end > self.bytes.len() {
            return Err(short(self.at, count));
        }
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        let mut word = [0u8; 8];
        word.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(word))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn len(&mut self) -> Result<usize> {
        let value = self.u64()?;
        usize::try_from(value).map_err(|_| Error::new(ErrorKind::InvalidData, format!("a length of {value} is not a length")))
    }
}

fn short(at: usize, count: usize) -> Error {
    Error::new(ErrorKind::InvalidData, format!("memory.bin ends at {at} and {count} more bytes were asked for"))
}

impl Store {
    /// **The store as bytes.** The header, the shape, the step, the optimiser, every tensor in the model's
    /// own order, and the rows of the fact table.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Writer::new();
        out.slice(&MAGIC);
        out.u32(VERSION);
        out.u32(self.net.cfg.d as u32);
        out.u32(self.net.cfg.layers as u32);
        out.u32(self.net.cfg.heads as u32);
        out.u32(self.net.cfg.ff as u32);
        out.u32(self.net.cfg.ctx as u32);
        out.u32(self.net.cfg.vocab as u32);
        out.u64(self.step as u64);
        out.u64(self.adam.t as u64);
        out.f64(self.adam.beta1);
        out.f64(self.adam.beta2);
        out.f64(self.adam.eps);
        let tensors = self.net.tensors();
        out.u64(tensors.len() as u64);
        for tensor in tensors {
            out.u64(tensor.len() as u64);
            for value in tensor.iter() {
                out.f64(*value);
            }
        }
        out.u64(self.adam.m.len() as u64);
        for moment in self.adam.m.iter() {
            out.u64(moment.len() as u64);
            for value in moment.iter() {
                out.f64(*value);
            }
        }
        out.u64(self.adam.v.len() as u64);
        for moment in self.adam.v.iter() {
            out.u64(moment.len() as u64);
            for value in moment.iter() {
                out.f64(*value);
            }
        }
        out.u32(self.facts.k as u32);
        out.f64(self.facts.sure);
        out.u64(self.facts.rows.len() as u64);
        for (context, next) in self.facts.rows.iter() {
            out.u64(context.len() as u64);
            out.slice(context);
            out.slice(&[*next]);
        }
        out.bytes
    }

    /// **The store back, or a refusal.** The magic and the version are read first, and a file of another
    /// version is named instead of being read as if the layout had not changed.
    pub fn decode(bytes: &[u8]) -> Result<Store> {
        let mut reader = Reader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC {
            return Err(Error::new(ErrorKind::InvalidData, "not a labeed memory.bin: the first eight bytes are not its magic"));
        }
        let version = reader.u32()?;
        if version != VERSION {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("memory.bin is version {version} and this build reads version {VERSION}: refusing it rather than reading it as another layout"),
            ));
        }
        let d = reader.u32()? as usize;
        let layers = reader.u32()? as usize;
        let heads = reader.u32()? as usize;
        let ff = reader.u32()? as usize;
        let ctx = reader.u32()? as usize;
        let vocab = reader.u32()? as usize;
        let cfg = Config::new(d, layers, heads, ff, ctx);
        if vocab != cfg.vocab {
            return Err(Error::new(ErrorKind::InvalidData, format!("memory.bin holds {vocab} bytes in the vocabulary and a {d}-wide model reads {}", cfg.vocab)));
        }
        let step = reader.u64()? as usize;
        let adam_t = reader.u64()? as usize;
        // **The optimiser's count and the walk's count are the same count.** `Adam::step` increments `t` once
        // a step, so a store whose two numbers differ is a store written by two different walks or by a
        // writer that dropped one of them, and a resume would carry the wrong bias correction into every
        // update. The loader refuses it and names both numbers instead of continuing on a wrong optimiser.
        if adam_t != step {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("memory.bin says step {step} and adam.t {adam_t}: the optimiser's count and the walk's count are one count"),
            ));
        }
        let beta1 = reader.f64()?;
        let beta2 = reader.f64()?;
        let eps = reader.f64()?;
        let mut net = Net::new(cfg, 0);
        {
            let mut targets = net.tensors_mut();
            let count = reader.len()?;
            if count != targets.len() {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!("memory.bin holds {count} tensors and a {d}-wide model of {layers} blocks has {}", targets.len()),
                ));
            }
            for (id, target) in targets.iter_mut().enumerate() {
                let len = reader.len()?;
                if len != target.len() {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        format!("tensor {id} is {len} numbers in the file and {} in the shape", target.len()),
                    ));
                }
                for value in target.iter_mut() {
                    *value = reader.f64()?;
                }
            }
        }
        let mut adam = Adam::new(&net.tensors());
        adam.t = adam_t;
        adam.beta1 = beta1;
        adam.beta2 = beta2;
        adam.eps = eps;
        for (which, moments) in [("m", &mut adam.m), ("v", &mut adam.v)] {
            let count = reader.len()?;
            if count != moments.len() {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!("memory.bin holds {count} adam.{which} tensors and the model has {}", moments.len()),
                ));
            }
            for (id, moment) in moments.iter_mut().enumerate() {
                let len = reader.len()?;
                *moment = read_tensor(&mut reader, len)?;
                let want = net.tensors()[id].len();
                if moment.len() != want {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        format!("adam.{which} tensor {id} is {} long and its weight is {want}", moment.len()),
                    ));
                }
            }
        }
        let k = reader.u32()? as usize;
        let sure = reader.f64()?;
        let mut facts = Facts::new(k, sure);
        let rows = reader.len()?;
        for _ in 0..rows {
            let len = reader.len()?;
            let context = reader.take(len)?.to_vec();
            let next = reader.take(1)?[0];
            facts.insert(&context, next);
        }
        if reader.at != bytes.len() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("memory.bin holds {} bytes and the store in it ends at {}", bytes.len(), reader.at),
            ));
        }
        Ok(Store { net, step, adam, facts })
    }

    /// Write the store to a path.
    pub fn save(&self, path: &str) -> Result<usize> {
        let bytes = self.encode();
        std::fs::write(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Read a store from a path.
    pub fn load(path: &str) -> Result<Store> {
        Store::decode(&std::fs::read(path)?)
    }
}

fn read_tensor(reader: &mut Reader<'_>, len: usize) -> Result<Vec<f64>> {
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(reader.f64()?);
    }
    Ok(values)
}
