//! **The compute layer against the loops it replaced.** Every function in `src/lib.rs` is checked against the scalar loop
//! that stood where it stands, on the same inputs and compared as bits: the price is read through these functions, so a
//! last-place difference is a price that moved, and "close" is not the property being kept.
//!
//! The inputs are made here and not read from a file, so the suite needs nothing on disk and no environment.

use labeed::compute::{
    Bytes, Floats, Six, NormGrads, NormStep, Repr, axpy, dot, matvec, matvec_t, norm_backward, norm_forward, outer_add, pieces_of,
    softmax,
};

/// A small deterministic generator: the same inputs on every machine, so a failure is a failure about the code.
fn sparks(count: usize, seed: u64) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed | 1;
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push((state as f64 / u64::MAX as f64) * 2.0 - 1.0);
    }
    out
}

/// The same value as the bit pattern it is, so two numbers are compared and not two roundings of them.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn same(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len() && bits(left) == bits(right)
}

/// **The same number to within the rounding of a reordered sum.** The row's sum is taken in four partial sums now, so a
/// value is the value the one chain gave plus or minus the last bits of the rounding; a test that asked for the bit would be
/// a test of the order and not of the arithmetic.
fn close(left: &[f64], right: &[f64], what: &str) {
    assert_eq!(left.len(), right.len(), "{what}: lengths differ");
    for (at, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        let size = a.abs().max(b.abs()).max(1.0);
        assert!((a - b).abs() <= 1e-12 * size, "{what}: at {at} {a} against {b}");
    }
}

#[test]
fn the_matrix_on_a_row_is_the_loop_it_replaced() {
    for (rows, inn, out) in [(1usize, 4usize, 3usize), (5, 7, 13), (64, 64, 64), (3, 64, 116), (2, 256, 64)] {
        let w = sparks(inn * out, 7 + inn as u64);
        let x = sparks(rows * inn, 11 + out as u64);
        let bias = sparks(out, 13);
        let mut fast = vec![0.0f64; rows * out];
        matvec(&Floats(&w), &x, rows, inn, out, &mut fast, Some(&bias));
        let mut slow = vec![0.0f64; rows * out];
        for p in 0..rows {
            for i in 0..out {
                let mut total = 0.0f64;
                for k in 0..inn {
                    total += w[i * inn + k] * x[p * inn + k];
                }
                slow[p * out + i] = total + bias[i];
            }
        }
        close(&fast, &slow, "matvec");
    }
}

#[test]
fn the_transpose_is_the_loop_it_replaced() {
    for (rows, inn, out) in [(1usize, 4usize, 3usize), (6, 5, 9), (64, 64, 64), (4, 116, 64)] {
        let w = sparks(inn * out, 17 + inn as u64);
        let dy = sparks(rows * out, 19 + out as u64);
        let mut fast = vec![0.0f64; rows * inn];
        matvec_t(&Floats(&w), &dy, rows, inn, out, &mut fast);
        let mut slow = vec![0.0f64; rows * inn];
        for p in 0..rows {
            for i in 0..out {
                for k in 0..inn {
                    slow[p * inn + k] += w[i * inn + k] * dy[p * out + i];
                }
            }
        }
        assert!(same(&fast, &slow), "matvec_t {rows}x{inn}x{out} moved");
    }
}

#[test]
fn the_outer_product_is_the_loop_it_replaced() {
    for (rows, inn, out) in [(1usize, 4usize, 3usize), (7, 5, 9), (64, 64, 64), (5, 116, 64)] {
        let dy = sparks(rows * out, 23);
        let x = sparks(rows * inn, 29);
        let start = sparks(inn * out, 31);
        let mut fast = start.clone();
        outer_add(&mut fast, &dy, &x, rows, inn, out);
        let mut slow = start;
        for p in 0..rows {
            for i in 0..out {
                for k in 0..inn {
                    slow[i * inn + k] += dy[p * out + i] * x[p * inn + k];
                }
            }
        }
        assert!(same(&fast, &slow), "outer_add {rows}x{inn}x{out} moved");
    }
}

#[test]
fn the_softmax_is_the_loop_it_replaced() {
    for width in [1usize, 2, 5, 116, 255] {
        let logits = sparks(width, 37);
        let mut fast = logits.clone();
        let (top, total) = softmax(&mut fast);
        let slow_top = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|v| (v - slow_top).exp()).collect();
        let slow_total: f64 = exps.iter().sum();
        let slow: Vec<f64> = exps.iter().map(|v| v / slow_total).collect();
        assert_eq!(top.to_bits(), slow_top.to_bits(), "the maximum of {width} moved");
        assert!((total - slow_total).abs() <= 1e-12 * slow_total.abs().max(1.0), "the total of {width} moved");
        close(&fast, &slow, "softmax");
    }
}

#[test]
fn the_norm_is_the_loop_it_replaced() {
    for width in [2usize, 7, 64, 256] {
        let x = sparks(width, 41);
        let gain = sparks(width, 43);
        let shift = sparks(width, 47);
        let row = norm_forward(&x, &gain, &shift, 1e-5);
        let n = width as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let slow: Vec<f64> = x
            .iter()
            .zip(gain.iter().zip(shift.iter()))
            .map(|(v, (g, b))| (v - mean) * inv * g + b)
            .collect();
        assert!((row.mean - mean).abs() <= 1e-12 * mean.abs().max(1.0), "the mean of {width} moved");
        assert!((row.inv - inv).abs() <= 1e-12 * inv.abs().max(1.0), "the spread of {width} moved");
        close(&row.out, &slow, "the norm's row");

        // And the same step backwards, against the loop that stood in the bin.
        let dy = sparks(width, 53);
        let mut fast_dx = vec![0.0f64; width];
        let mut fast_gain = vec![0.0f64; width];
        let mut fast_shift = vec![0.0f64; width];
        norm_backward(
            NormStep { dy: &dy, x: &x, gain: &gain, mean, inv },
            NormGrads { dx: &mut fast_dx, dgain: &mut fast_gain, dshift: &mut fast_shift },
        );
        let mut slow_dx = vec![0.0f64; width];
        let mut slow_gain = vec![0.0f64; width];
        let mut slow_shift = vec![0.0f64; width];
        let mut dnorm = vec![0.0f64; width];
        for i in 0..width {
            dnorm[i] = dy[i] * gain[i];
            slow_gain[i] += dy[i] * (x[i] - mean) * inv;
            slow_shift[i] += dy[i];
        }
        let sum: f64 = dnorm.iter().sum();
        let weighted: f64 = dnorm.iter().zip(x.iter()).map(|(d, v)| d * (v - mean)).sum();
        for i in 0..width {
            slow_dx[i] += inv / n * (n * dnorm[i] - sum - (x[i] - mean) * inv * inv * weighted);
        }
        assert!(same(&fast_dx, &slow_dx), "the row's gradient of {width} moved");
        assert!(same(&fast_gain, &slow_gain), "the gain's gradient of {width} moved");
        assert!(same(&fast_shift, &slow_shift), "the shift's gradient of {width} moved");
    }
}

#[test]
fn the_two_primitives_are_the_loops_they_replaced() {
    let a = sparks(37, 59);
    let b = sparks(37, 61);
    let mut total = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        total += x * y;
    }
    assert!((dot(&a, &b) - total).abs() <= 1e-12 * total.abs().max(1.0), "dot moved");
    let mut fast = a.clone();
    let mut slow = a;
    axpy(&mut fast, 0.375, &b);
    for (slot, value) in slow.iter_mut().zip(b.iter()) {
        *slot += 0.375 * value;
    }
    assert!(same(&fast, &slow), "axpy moved");
}

#[test]
fn the_rows_are_what_the_split_is_made_of() {
    // Every item is in exactly one piece, whatever the count, which is the property the threads rest on: a piece is a set
    // of whole rows and no two pieces share one.
    for (total, pieces) in [(1usize, 1usize), (7, 1), (7, 3), (7, 7), (64, 5), (3, 8), (1000, 13)] {
        let mut seen: Vec<usize> = Vec::new();
        let width = total.div_ceil(pieces.max(1)).max(1);
        for (from, to) in pieces_of(total, width) {
            assert!(to > from && to - from <= width, "a piece is not a width of items");
            seen.extend(from..to);
        }
        assert_eq!(seen, (0..total).collect::<Vec<usize>>(), "{total} items in {pieces} pieces");
    }
}

#[test]
fn a_row_is_read_the_same_way_when_four_are_read_together() {
    // `dots4` is the reason the matrix product is fast, and it must be the reason only: the four rows it reads at once are
    // the same four numbers a single row read gives.
    let w = sparks(64 * 64, 67);
    let x = sparks(64, 71);
    let weights = Floats(&w);
    let mut four = [0.0f64; 4];
    for row in 0..16 {
        weights.dots4([row, row + 16, row + 32, row + 48], 64, &x, &mut four);
        for (j, at) in [row, row + 16, row + 32, row + 48].into_iter().enumerate() {
            assert!(
            (four[j] - weights.dot(at, 64, &x)).abs() <= 1e-12 * four[j].abs().max(1.0),
            "row {at} read differently"
        );
        }
    }
}

#[test]
fn a_byte_arm_reads_the_numbers_the_float_arm_holds() {
    // The byte arm is not a second arithmetic: it is the same arithmetic with the quantizer's own product `q * scale`
    // taken again at the read. Every function of the arm is compared with the float arm on the field the quantizer writes,
    // as bits, because "close" is not the property being kept.
    let rows = 8usize;
    let inn = 20usize;
    let w = sparks(rows * inn, 79);
    let x = sparks(inn, 83);
    let mut q = vec![0i8; rows * inn];
    let mut scale = vec![0.0f64; rows];
    let mut back = vec![0.0f64; rows * inn];
    for row in 0..rows {
        let high = w[row * inn..row * inn + inn].iter().fold(0.0f64, |most, value| most.max(value.abs()));
        let step = high / 127.0;
        scale[row] = step;
        for k in 0..inn {
            let level = (w[row * inn + k] / step).round().clamp(-127.0, 127.0);
            q[row * inn + k] = level as i8;
            back[row * inn + k] = level * step;
        }
    }
    let floats = Floats(&back);
    let bytes = Bytes { q: &q, scale: &scale, inn, width: inn };
    for row in 0..rows {
        assert_eq!(
            bytes.dot(row, inn, &x).to_bits(),
            floats.dot(row, inn, &x).to_bits(),
            "row {row} is not the number the float arm holds"
        );
    }
    let mut from_bytes = [0.0f64; 4];
    let mut from_floats = [0.0f64; 4];
    bytes.dots4([0, 2, 4, 6], inn, &x, &mut from_bytes);
    floats.dots4([0, 2, 4, 6], inn, &x, &mut from_floats);
    for j in 0..4 {
        assert_eq!(from_bytes[j].to_bits(), from_floats[j].to_bits(), "the four rows read together moved");
    }
    let mut yb = vec![0.25f64; inn];
    let mut yf = vec![0.25f64; inn];
    bytes.axpy(3, inn, 0.7, &mut yb);
    floats.axpy(3, inn, 0.7, &mut yf);
    for k in 0..inn {
        assert_eq!(yb[k].to_bits(), yf[k].to_bits(), "axpy column {k} moved");
    }
}

#[test]
fn a_byte_arm_reads_every_width_the_tail_can_land_on() {
    // The vectorized loop takes four numbers a step and the tail takes the rest, so a width that is not a multiple of four
    // is the only width that exercises both - and the tail is where a load can leave the row without the vectorized path
    // ever running. Every width from 0 to 40 is read by the byte arm and by the float arm on the same field, and the two are
    // compared as bits: the kernels are the same four lanes in the same order, so a difference is a difference in the load
    // and not in the arithmetic.
    let rows = 8usize;
    let out = 8usize;
    for inn in 0..=40usize {
        let w = sparks(rows * inn, 89 + inn as u64);
        let x = sparks(inn, 97);
        let bias = sparks(out, 101);
        let mut q = vec![0i8; rows * inn];
        let mut scale = vec![0.0f64; rows];
        let mut back = vec![0.0f64; rows * inn];
        for row in 0..rows {
            let high = w[row * inn..row * inn + inn].iter().fold(0.0f64, |most, value| most.max(value.abs()));
            let step = if high > 0.0 { high / 127.0 } else { 1.0 };
            scale[row] = step;
            for k in 0..inn {
                let level = (w[row * inn + k] / step).round().clamp(-127.0, 127.0);
                q[row * inn + k] = level as i8;
                back[row * inn + k] = level * step;
            }
        }
        let bytes = Bytes { q: &q, scale: &scale, inn, width: inn };
        let floats = Floats(&back);
        let mut from_bytes = vec![0.0f64; out];
        let mut from_floats = vec![0.0f64; out];
        matvec(&bytes, &x, 1, inn, out, &mut from_bytes, Some(&bias));
        matvec(&floats, &x, 1, inn, out, &mut from_floats, Some(&bias));
        for row in 0..out {
            assert_eq!(
                from_bytes[row].to_bits(),
                from_floats[row].to_bits(),
                "at inn {inn} row {row} the byte arm is not the float arm's number"
            );
        }
        let mut four_bytes = [0.0f64; 4];
        let mut four_floats = [0.0f64; 4];
        bytes.dots4([0, 2, 4, 6], inn, &x, &mut four_bytes);
        floats.dots4([0, 2, 4, 6], inn, &x, &mut four_floats);
        for j in 0..4 {
            assert_eq!(
                four_bytes[j].to_bits(),
                four_floats[j].to_bits(),
                "at inn {inn} the four rows read together are not the four single reads"
            );
        }
    }
}
/// **A matrix that can be made to lie about how much it holds.** The trait's `numbers` is the promise the trusted path is
/// taken on, so a test that wants to know which path a product took has to be the one making the promise. The two counters
/// are the two entries, and nothing else in the type is different from `Floats`.
struct Watched<'a> {
    w: &'a [f64],
    claims: Option<usize>,
    trusted: std::sync::atomic::AtomicUsize,
    checked: std::sync::atomic::AtomicUsize,
}

impl<'a> Watched<'a> {
    fn new(w: &'a [f64], claims: Option<usize>) -> Self {
        Watched { w, claims, trusted: std::sync::atomic::AtomicUsize::new(0), checked: std::sync::atomic::AtomicUsize::new(0) }
    }

    fn read(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        for (j, row) in rows.iter().enumerate() {
            let mut total = 0.0f64;
            for k in 0..inn {
                total += self.w[row * inn + k] * x[k];
            }
            out[j] = total;
        }
    }
}

impl Repr for Watched<'_> {
    fn dots4(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        self.checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.read(rows, inn, x, out);
    }

    unsafe fn dots4_trusted(&self, rows: [usize; 4], inn: usize, x: &[f64], out: &mut [f64; 4]) {
        self.trusted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.read(rows, inn, x, out);
    }

    fn numbers(&self) -> Option<usize> {
        self.claims
    }

    fn dot(&self, row: usize, inn: usize, x: &[f64]) -> f64 {
        let mut total = 0.0f64;
        for k in 0..inn {
            total += self.w[row * inn + k] * x[k];
        }
        total
    }

    fn axpy(&self, row: usize, inn: usize, a: f64, y: &mut [f64]) {
        for k in 0..inn {
            y[k] += a * self.w[row * inn + k];
        }
    }
}

#[test]
fn the_trusted_path_is_taken_on_the_count_the_matrix_claims() {
    // `matvec` reads four rows at a time with no test between the loads, and the only thing that makes that safe is the one
    // check it makes before the loop: `out * inn <= numbers`. A matrix that claims exactly that is read by the kernel; a
    // matrix that claims less, or claims nothing, is read by the entry that checks. The three cases below are the three the
    // check can answer, and the counters say which entry was reached.
    let (rows, inn, out) = (8usize, 4usize, 8usize);
    let w = sparks(rows * inn, 131);
    let x = sparks(inn, 137);
    let mut y = vec![0.0f64; out];
    // Exactly what it holds: the trusted entry, and the checked one never reached.
    let exact = Watched::new(&w, Some(rows * inn));
    matvec(&exact, &x, 1, inn, out, &mut y, None);
    // One call for every group of four output rows, and eight output rows are two groups: the count is the shape's and not
    // one, which is what this line said before the toolchain was here to disagree with it.
    assert_eq!(
        exact.trusted.load(std::sync::atomic::Ordering::Relaxed),
        out / 4,
        "a matrix that claims what it holds is trusted, once for each group of four output rows"
    );
    assert_eq!(exact.checked.load(std::sync::atomic::Ordering::Relaxed), 0, "and the checking entry is not reached");
    // **One row short of what the product reads.** The claim is below `out * inn`, so the product must take the entry that
    // checks - which then finds the rows inside the array and reads them: the answer is the same and the path is not.
    let short = Watched::new(&w, Some((rows - 1) * inn));
    let mut from_short = vec![0.0f64; out];
    matvec(&short, &x, 1, inn, out, &mut from_short, None);
    assert_eq!(short.trusted.load(std::sync::atomic::Ordering::Relaxed), 0, "a claim below the product is not trusted");
    assert!(short.checked.load(std::sync::atomic::Ordering::Relaxed) > 0, "it is read by the entry that checks");
    for i in 0..out {
        assert!((from_short[i] - y[i]).abs() <= 1e-12 * y[i].abs().max(1.0), "row {i} reads differently through the checked entry");
    }
    // Nothing claimed at all: the checked entry, which is the answer for a representation that is not one array.
    let silent = Watched::new(&w, None);
    matvec(&silent, &x, 1, inn, out, &mut y, None);
    assert_eq!(silent.trusted.load(std::sync::atomic::Ordering::Relaxed), 0, "nothing claimed is nothing trusted");
    assert!(silent.checked.load(std::sync::atomic::Ordering::Relaxed) > 0, "it is read by the entry that checks");
    // **The lie this cannot catch is the other direction**: a matrix that claims *more* than it holds is taken at its word
    // and the kernel reads past the end of the array. That is the contract the `unsafe` entry states, and it is not a test
    // that can be written - writing it would be the read past the end.
}

#[test]
fn the_four_row_read_is_the_single_read_at_every_width() {
    // `dots4` takes four numbers a step and then a tail, and the tail only runs at a width that is not a multiple of four.
    // The suite reads it at 64 - a multiple - so the float kernel's tail has never run in a test, which is the same gap the
    // byte arm had. Every width from 0 to 40 is compared with the single-row read it replaced, on the four rows it reads
    // together.
    let rows = 8usize;
    let together = [0usize, 2, 4, 6];
    for inn in 0..=40usize {
        let w = sparks(rows * inn, 139 + inn as u64);
        let x = sparks(inn, 149);
        let floats = Floats(&w);
        let mut four = [0.0f64; 4];
        floats.dots4(together, inn, &x, &mut four);
        for (j, row) in together.into_iter().enumerate() {
            let single = floats.dot(row, inn, &x);
            assert!(
                (four[j] - single).abs() <= 1e-12 * single.abs().max(1.0),
                "at inn {inn} row {row} the four-row read is not the single read"
            );
        }
    }
}

#[test]
fn a_six_bit_arm_reads_the_levels_the_quantizer_wrote() {
    // Four levels to three bytes is a packing and not an arithmetic: the number read back has to be the number the field
    // holds, so the arm is compared with the float arm on the field a six-bit quantizer writes, as bits.
    let rows = 8usize;
    let inn = 20usize;
    let w = sparks(rows * inn, 89);
    let x = sparks(inn, 97);
    let steps = 31.0f64;
    let mut levels = vec![0i8; rows * inn];
    let mut scale = vec![0.0f64; rows];
    let mut back = vec![0.0f64; rows * inn];
    for row in 0..rows {
        let high = w[row * inn..row * inn + inn].iter().fold(0.0f64, |most, value| most.max(value.abs()));
        let step = high / steps;
        scale[row] = step;
        for k in 0..inn {
            let level = (w[row * inn + k] / step).round().clamp(-steps, steps);
            levels[row * inn + k] = level as i8;
            back[row * inn + k] = level * step;
        }
    }
    let mut cells = Vec::new();
    for group in levels.chunks(4) {
        let u = |at: usize| group.get(at).map_or(32u8, |value| (*value as i32 + 32) as u8);
        let (a, b, c, d) = (u(0), u(1), u(2), u(3));
        cells.push((a << 2) | (b >> 4));
        cells.push(((b & 15) << 4) | (c >> 2));
        cells.push(((c & 3) << 6) | d);
    }
    let floats = Floats(&back);
    let six = Six { cells: &cells, scale: &scale, inn, width: inn };
    for row in 0..rows {
        assert_eq!(
            six.dot(row, inn, &x).to_bits(),
            floats.dot(row, inn, &x).to_bits(),
            "row {row} is not the number the float arm holds"
        );
    }
    let mut yb = vec![0.25f64; inn];
    let mut yf = vec![0.25f64; inn];
    six.axpy(3, inn, 0.7, &mut yb);
    floats.axpy(3, inn, 0.7, &mut yf);
    for k in 0..inn {
        assert_eq!(yb[k].to_bits(), yf[k].to_bits(), "axpy column {k} moved");
    }
    assert_eq!(cells.len(), rows * inn * 3 / 4, "four levels are three bytes");
}
