//! The crate root: the counter the crawler counts with, the crawler itself, and the corpus the
//! measurements run on. The model is not here; it is one binary, `src/bin/rutrix.rs`.

pub mod counter;

/// The corpus the measurements run on, and nothing else.
pub mod train;

/// One request, with the reply's head kept and its body handed on: what a crawler
/// needs and the transport's own `fetch` and `stream` each answer with half of.
pub mod fetch;

/// A page read as text and as links in one pass, as its bytes arrive.
pub mod html;

/// The reader on the open web: a seed, its links, robots, the rate, and the text.
pub mod crawl;
