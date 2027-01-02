//! **One file that ships: the store's sections in one container, and `V` its length.**
//!
//! A store is more than its weights - the int8 weights, the fact table, and whatever else a run carries - and
//! until now each was its own file with its own length. A shipped artifact is one file: a reader that has it
//! has the whole description, and `V` is the length of the thing that is shipped rather than the sum of the
//! lengths of the parts, which is what `8·V` was quietly charging.
//!
//! **The container is the description, and the working file is not in it.** `memory.bin` is the walk's own
//! file: every weight as an `f64`, eight bytes a weight, plus the optimiser's two moments. It is scratch. It
//! is not shipped and it is not priced, and it must not go in here: a container that carried the checkpoint
//! would be eight times its own description, and every price would then need a subtraction to get back to the
//! store - a derived number where a measured one was the whole point. Two artifacts, two purposes, and the
//! doc says which is which so nobody merges them later.
//!
//! **Sections, and their headers are priced.** `labeed-store 1`, the count, then each section's name length,
//! its name, its length and its bytes. A section header is part of the description - a reader needs it to find
//! the section - so it is counted in the container's length and not free.

/// What a container file starts with.
pub const CONTAINER_MAGIC: &[u8] = b"labeed-store 1\n";

/// A container that is not one, or one this build cannot read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    NotAContainer,
    Truncated,
    Trailing,
    Duplicate(String),
}

impl std::fmt::Display for ContainerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContainerError::NotAContainer => write!(f, "not a labeed container"),
            ContainerError::Truncated => write!(f, "the container ends before its sections do"),
            ContainerError::Trailing => write!(f, "the container has bytes after its last section"),
            ContainerError::Duplicate(name) => write!(f, "the container holds {name} twice"),
        }
    }
}

/// The sections a store ships, in the order they are written.
#[derive(Clone, Debug, Default)]
pub struct Container {
    sections: Vec<(String, Vec<u8>)>,
}

impl Container {
    pub fn new() -> Container {
        Container { sections: Vec::new() }
    }

    /// **Add a section.** Names are what a reader asks for, so a name that is already in the container is
    /// refused rather than shadowed.
    pub fn push(&mut self, name: &str, bytes: Vec<u8>) -> Result<(), ContainerError> {
        if self.sections.iter().any(|(have, _)| have == name) {
            return Err(ContainerError::Duplicate(name.to_string()));
        }
        self.sections.push((name.to_string(), bytes));
        Ok(())
    }

    /// The section's bytes, if it is in the container.
    pub fn section(&self, name: &str) -> Option<&[u8]> {
        self.sections.iter().find(|(have, _)| have == name).map(|(_, bytes)| bytes.as_slice())
    }

    /// The sections' names, in the order they are written.
    pub fn names(&self) -> Vec<&str> {
        self.sections.iter().map(|(name, _)| name.as_str()).collect()
    }

    /// The bytes the sections take, without the container's own header or their names.
    pub fn payload(&self) -> usize {
        self.sections.iter().map(|(_, bytes)| bytes.len()).sum()
    }

    /// **The container as the file it ships as.**
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes());
        out.extend_from_slice(CONTAINER_MAGIC);
        out.extend_from_slice(&(self.sections.len() as u64).to_le_bytes());
        for (name, bytes) in &self.sections {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        out
    }

    /// **`V`: the length of the file that ships.**
    pub fn bytes(&self) -> usize {
        CONTAINER_MAGIC.len() + 8 + self.sections.iter().map(|(name, bytes)| 16 + name.len() + bytes.len()).sum::<usize>()
    }

    /// `8·V`, in the unit every other price in the tree is in.
    pub fn bits(&self) -> f64 {
        (self.bytes() * crate::BITS) as f64
    }

    /// **Read a container back.** A file that is not one, that stops before its sections do, or that carries
    /// bytes after its last section is refused.
    pub fn decode(bytes: &[u8]) -> Result<Container, ContainerError> {
        let mut reader = Reader { bytes, at: 0 };
        if reader.take(CONTAINER_MAGIC.len())? != CONTAINER_MAGIC {
            return Err(ContainerError::NotAContainer);
        }
        let count = reader.word()? as usize;
        let mut container = Container::new();
        for _ in 0..count {
            let name_len = reader.word()? as usize;
            let name = String::from_utf8(reader.take(name_len)?.to_vec())
                .map_err(|_| ContainerError::Truncated)?;
            let len = reader.word()? as usize;
            let bytes = reader.take(len)?.to_vec();
            container.push(&name, bytes)?;
        }
        if reader.at != bytes.len() {
            return Err(ContainerError::Trailing);
        }
        Ok(container)
    }
}

/// A cursor over a container file.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ContainerError> {
        if self.at + n > self.bytes.len() {
            return Err(ContainerError::Truncated);
        }
        let slice = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(slice)
    }

    fn word(&mut self) -> Result<u64, ContainerError> {
        let mut eight = [0u8; 8];
        eight.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(eight))
    }
}
