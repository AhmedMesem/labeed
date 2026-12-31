//! **The identity of the tree this binary was built from, baked in at build time.**
//!
//! A binary that reads `git rev-parse HEAD` when it runs answers with the tree it is sitting in and not the tree it
//! was built from: a stale `target/debug/hier` in a fresh checkout reports the new commit and the old numbers, which is
//! the one way a measurement can be attributed to the wrong code without anything looking wrong. The three values here
//! are read once, when cargo runs this script, and the run prints them on `CONFIG`.

use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// **What git says, or `None` when there is no git to ask.** A source package without `.git` is not an error: the run
/// prints `unknown` and a reader knows the number came from a tree with no identity to give.
fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
}

fn main() {
    let head = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let dirty = match git(&["status", "--porcelain"]) {
        Some(text) if text.is_empty() => "no",
        Some(_) => "yes",
        None => "unknown",
    };
    let built = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    println!("cargo:rustc-env=LABEED_HEAD={head}");
    println!("cargo:rustc-env=LABEED_DIRTY={dirty}");
    println!("cargo:rustc-env=LABEED_BUILT={built}");
    // **Every input that can change one of the three, and nothing else.** `src` because a source change is a rebuild
    // whose identity has to be re-read, `.git/HEAD` and `.git/index` because a commit or a checkout changes the answer
    // without touching a source file, and the manifest because it is what this script is attached to.
    for path in ["src", "build.rs", "Cargo.toml", ".git/HEAD", ".git/index"] {
        println!("cargo:rerun-if-changed={path}");
    }
}
