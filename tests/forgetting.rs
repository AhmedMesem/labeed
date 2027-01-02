//! **The forgetting column as arithmetic and as a measurement.**
//!
//! He & Lin (2020) price forgetting as the increase in code length on the old data after the model has seen
//! the new one, clamped at zero. The tree's code length is `N·H`, so the column is `max(N·ΔH, 0)` and nothing
//! else - the first test holds that identity, the second holds the two cases the definition has to get right:
//! the same task twice forgets nothing, and a task with no structure in common costs the old one real bits.

use labeed::latent::{self, Map};

/// The column, exactly as `src/bin/forget.rs` prints it.
fn forgetting(h_before: f64, h_after: f64, n: usize) -> f64 {
    ((h_after - h_before) * n as f64).max(0.0)
}

/// The old task: the line of text the other tests in this tree read, so the two tests here and the binaries
/// agree about what English is. A sentence repeated to length was tried first and does not do: a map trained
/// on a period reads worse than chance on it, and nothing can be forgotten that was never learned.
fn old_task() -> Vec<u8> {
    std::fs::read("tests/line/text.txt").expect("the line of text the tree tests on")
}

/// Bytes with no structure at all, drawn from the tree's own generator.
fn random(len: usize, seed: u64) -> Vec<u8> {
    (0..len).map(|at| (latent::splitmix64(seed, at as u64) >> 33) as u8).collect()
}

/// The same task twice: the old task is the new task, so the code length can only fall or stay.
#[test]
fn the_same_task_twice_forgets_exactly_nothing() {
    let d = 16;
    let steps = latent::depth(d);
    let old = old_task();
    let mut map = Map::new(3, d);
    map.quantize();
    latent::train(&mut map, &old, 20, 0.5, steps, 1024, 1.0);
    map.quantize();
    let (h_before, n) = latent::bits_per_position(&map, &old, steps, true);

    latent::train(&mut map, &old, 20, 0.5, steps, 1024, 1.0);
    map.quantize();
    let (h_after, n_after) = latent::bits_per_position(&map, &old, steps, true);

    assert_eq!(n, n_after, "the same text is the same number of positions");
    let f = forgetting(h_before, h_after, n);
    assert_eq!(f, 0.0, "F was {f} bits, H {h_before} -> {h_after}");
}

/// The overwrite: a new task with no structure in common spends the capacity the old task was using, and the
/// old task's code length rises by exactly the amount the column reports.
#[test]
fn an_overwriting_task_costs_the_old_one_n_times_dh() {
    let d = 16;
    let steps = latent::depth(d);
    let old = old_task();
    let new = random(old.len(), 7);
    let mut map = Map::new(3, d);
    map.quantize();
    latent::train(&mut map, &old, 20, 0.5, steps, 1024, 1.0);
    map.quantize();
    let (h_before, n) = latent::bits_per_position(&map, &old, steps, true);

    latent::train(&mut map, &new, 20, 0.5, steps, 1024, 1.0);
    map.quantize();
    let (h_after, n_after) = latent::bits_per_position(&map, &old, steps, true);

    assert_eq!(n, n_after, "the old text is the same number of positions");
    let f = forgetting(h_before, h_after, n);
    assert!(f > 0.0, "the overwrite cost nothing: H {h_before} -> {h_after}");
    let dh = h_after - h_before;
    assert!((f - dh * n as f64).abs() < 1e-9, "F {f} is not N·ΔH {}", dh * n as f64);
}
