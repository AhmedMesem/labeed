//! The crate root: one model, and the corpus its measurements run on.
//!
//! `hex` is the whole engine in one file - the stack of floors and cells, the ring the arithmetic
//! is written on, the cells as a unit of computation, the readout, the reference ladder every
//! number is against, and the store that keeps a cell in `memory.bin`.
//!
//! `train` is the corpus and nothing else. The arms that used to reach the engine through the old
//! module names are gone, so their thin paths into `hex` are gone with them: `hex` is the one path.

pub mod hex;

/// Bytes to symbols and back, total over every byte: the ground every measurement stands on.
pub mod encode;

/// A word as a set of points and the distance between two sets: the shape above the symbol.
pub mod setword;

/// The corpus the measurements run on, and nothing else.
pub mod train;

/// One request, with the reply's head kept and its body handed on: what a crawler
/// needs and the transport's own `fetch` and `stream` each answer with half of.
pub mod fetch;

/// A page read as text and as links in one pass, as its bytes arrive.
pub mod html;

/// The reader on the open web: a seed, its links, robots, the rate, and the text.
pub mod crawl;
