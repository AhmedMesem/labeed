//! **The two rates the work term is priced with, measured on one machine with one bench.**
//!
//! `J` charges a MAC at `c` bits and, with the byte term, charges a byte at `c·ρ` where `ρ` is the rate of multiply-adds
//! over the rate of bytes read on the same machine. The two numbers are a property of the machine and not of the model, so
//! they are measured here rather than quoted: the arithmetic is the same dot product the model's matrices are read with,
//! and the bytes are one sequential scan of a buffer the size of the weights.
//!
//! No second is printed and none is used in a decision: the rates are a ratio, and the ratio is what the term carries.

use std::hint::black_box;
use std::time::Instant;

use labeed::compute::{Floats, Repr, dot, matvec, matvec_t};

/// **Multiply-adds per second**, over the same shape the model's matrices have: rows of `d` and a matrix of `rows` of them.
fn macs(d: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..rows * d).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let vector: Vec<f64> = (0..d).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let began = Instant::now();
    let mut carried = 0.0f64;
    for _ in 0..rounds {
        for row in 0..rows {
            let mut sum = 0.0f64;
            for k in 0..d {
                sum += weights[row * d + k] * vector[k];
            }
            carried += sum;
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * rows as f64 * d as f64) / seconds
}

/// **Bytes per second**, over one sequential scan of a buffer, which is how a matrix is read when it is too large to stay
/// in a cache and is read once per symbol.
fn bytes(size: usize, rounds: usize) -> f64 {
    let buffer: Vec<u8> = (0..size).map(|at| (at % 251) as u8).collect();
    let began = Instant::now();
    let mut carried = 0u64;
    for _ in 0..rounds {
        for byte in &buffer {
            carried = carried.wrapping_add(*byte as u64);
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * size as f64) / seconds
}


/// **The same multiply-adds with the weights in four bytes instead of eight.** The vector is still `f64` and the sum is
/// still taken in `f64`; only the storage is narrower, so the two rates below differ by the bytes read and by nothing else
/// in the arithmetic. It is the read side measured and not a kernel: the vector arm of `compute` is not written for `f32`
/// weights, and this is what would decide whether it is worth writing.
fn macs_half(d: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f32> = (0..rows * d).map(|at| ((at % 17) as f32 - 8.0) / 8.0).collect();
    let vector: Vec<f64> = (0..d).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let began = Instant::now();
    let mut carried = 0.0f64;
    for _ in 0..rounds {
        for row in 0..rows {
            let mut sum = 0.0f64;
            for k in 0..d {
                sum += weights[row * d + k] as f64 * vector[k];
            }
            carried += sum;
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * rows as f64 * d as f64) / seconds
}

/// **The primitive every matrix here is read with**: one row of `d` weights against one vector, which is the call the
/// attention makes and the one `dot` answers. The rate is in multiply-adds a second, the same unit as `macs`.
fn dots(d: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..rows * d).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let vector: Vec<f64> = (0..d).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let began = Instant::now();
    let mut carried = 0.0f64;
    for _ in 0..rounds {
        for row in 0..rows {
            carried += dot(&weights[row * d..row * d + d], &vector);
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(carried);
    (rounds as f64 * rows as f64 * d as f64) / seconds
}

/// **The product the step calls**: one position, `out` rows of `inn` weights and a bias, which is the shape the two-level
/// model reads a symbol through. Every row of the matrix is read once, as the model reads it.
fn products(inn: usize, out: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..out * inn).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let vector: Vec<f64> = (0..inn).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let bias: Vec<f64> = (0..out).map(|at| ((at % 3) as f64 - 1.0) / 4.0).collect();
    let mut y = vec![0.0f64; out];
    let began = Instant::now();
    for _ in 0..rounds {
        matvec(&Floats(&weights), &vector, 1, inn, out, &mut y, Some(&bias));
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(&y);
    (rounds as f64 * inn as f64 * out as f64) / seconds
}

/// **The primitive the transpose is built from**: one row of `d` weights added into a buffer at a scale, which is what
/// `axpy` answers. The row is read and the buffer is written, and the same `d` multiply-adds are done either way, so the
/// rate is the one the backward's widest loop runs at.
fn axpys(inn: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..rows * inn).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let w = Floats(&weights);
    let mut y = vec![0.0f64; inn];
    let began = Instant::now();
    for _ in 0..rounds {
        for row in 0..rows {
            w.axpy(row, inn, 1.0, &mut y);
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(&y);
    (rounds as f64 * rows as f64 * inn as f64) / seconds
}

/// **The transpose the backward calls.** `matvec_t` adds every row of the weight into a column of the gradient at a scale,
/// so it does the multiply-adds the forward product does and reads the weight the other way round: the forward reduces a
/// row against a vector, the transpose walks a column of rows. Both are measured on the same shape, and the two rates
/// differ by that pattern and by nothing else.
fn transposes(inn: usize, out: usize, rows: usize, rounds: usize) -> f64 {
    let weights: Vec<f64> = (0..out * inn).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let dy: Vec<f64> = (0..rows * out).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let mut dx = vec![0.0f64; rows * inn];
    let began = Instant::now();
    for _ in 0..rounds {
        matvec_t(&Floats(&weights), &dy, rows, inn, out, &mut dx);
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(&dx);
    (rounds as f64 * rows as f64 * inn as f64 * out as f64) / seconds
}

/// **One position of the channel, and the same work with the carry taken out.** The channel is
/// `carry[a] = lambda * carry[a] + gain * moved[a]` with `moved = W * row_i`, and the carry is what makes the walk
/// sequential: position `i` cannot finish until `i - 1` has. The second arm does the same multiply-adds with no `carry`
/// on the right-hand side, so the steps are independent; the two rates differ by the chain and by nothing else.
fn chain(d: usize, steps: usize, serial: bool) -> f64 {
    let weights: Vec<f64> = (0..d * d).map(|at| ((at % 17) as f64 - 8.0) / 8.0).collect();
    let rows: Vec<f64> = (0..steps * d).map(|at| ((at % 5) as f64 - 2.0) / 4.0).collect();
    let mut carry = vec![0.0f64; d];
    let mut moved = vec![0.0f64; d];
    let (lambda, gain) = (0.5f64, 0.5f64);
    let began = Instant::now();
    let mut sink = 0.0f64;
    for i in 0..steps {
        let row = &rows[i * d..i * d + d];
        for a in 0..d {
            let mut sum = 0.0f64;
            for k in 0..d {
                sum += weights[a * d + k] * row[k];
            }
            moved[a] = sum;
        }
        if serial {
            for a in 0..d {
                carry[a] = lambda * carry[a] + gain * moved[a];
            }
            sink += carry[0];
        } else {
            // The same multiply-adds with nothing carried between steps: the row is written and no step reads what the one
            // before it wrote, so the steps are independent.
            for a in 0..d {
                carry[a] = gain * moved[a];
            }
            sink += carry[0];
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    black_box(sink);
    seconds * 1e9 / steps as f64
}

fn main() {
    let d: usize = std::env::var("D").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let size: usize = std::env::var("BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(44_432);
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let repeats: usize = std::env::var("REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let mut mac_rates = Vec::new();
    let mut byte_rates = Vec::new();
    for round in 0..repeats {
        let mac = macs(d, 128, rounds);
        let byte = bytes(size, rounds);
        println!("BENCH|round {round}|mac per second {mac:.0}|bytes per second {byte:.0}|rho {:.4}|measured", mac / byte);
        mac_rates.push(mac);
        byte_rates.push(byte);
    }
    let mean = |values: &Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
    let spread = |values: &Vec<f64>| {
        let m = mean(values);
        (values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (values.len() as f64 - 1.0)).sqrt()
    };
    // The two calls the model's own work is made of, in the same units: multiply-adds a second. `DOT` is one row against a
    // vector and `PRODUCT` is one position through a matrix, which is what a step does a few hundred times.
    let shapes: [(usize, usize); 2] = [(d, 4096), (d, 16384)];
    for (inn, rows) in shapes {
        let rates: Vec<f64> = (0..repeats).map(|_| dots(inn, rows, rounds)).collect();
        let best = rates.iter().cloned().fold(0.0f64, f64::max);
        println!(
            "DOT|d {inn}|rows {rows}|rounds {rounds}|best {best:.0}|mean {:.0} +- {:.0}|mac per second|measured",
            mean(&rates),
            spread(&rates)
        );
    }
    for (inn, out) in [(d, 120usize), (d, 224)] {
        let rates: Vec<f64> = (0..repeats).map(|_| products(inn, out, rounds)).collect();
        let best = rates.iter().cloned().fold(0.0f64, f64::max);
        println!(
            "PRODUCT|inn {inn}|out {out}|rounds {rounds}|best {best:.0}|mean {:.0} +- {:.0}|mac per second|measured",
            mean(&rates),
            spread(&rates)
        );
    }
    // **The backward's two calls, at the shapes the walk reads.** The transpose is the same multiply-adds as the product
    // on the same shape and the other access pattern; `axpy` is the loop it is built from. The ratio is what the backward
    // pays against the forward for the same work, and it is a ratio of two rates on one machine, not a second.
    let positions = 64usize;
    for (inn, out) in [(d, 120usize), (d, 224)] {
        let axpy_rates: Vec<f64> = (0..repeats).map(|_| axpys(inn, 4096, rounds)).collect();
        let axpy_best = axpy_rates.iter().cloned().fold(0.0f64, f64::max);
        println!(
            "AXPY|inn {inn}|rows 4096|rounds {rounds}|best {axpy_best:.0}|mean {:.0} +- {:.0}|mac per second|measured",
            mean(&axpy_rates),
            spread(&axpy_rates)
        );
        let product_rates: Vec<f64> = (0..repeats).map(|_| products(inn, out, rounds)).collect();
        let transpose_rates: Vec<f64> = (0..repeats).map(|_| transposes(inn, out, positions, rounds)).collect();
        let product_best = product_rates.iter().cloned().fold(0.0f64, f64::max);
        let transpose_best = transpose_rates.iter().cloned().fold(0.0f64, f64::max);
        println!(
            "TRANSPOSE|inn {inn}|out {out}|positions {positions}|rounds {rounds}|best {transpose_best:.0}|mean {:.0} +- {:.0}|mac per second|measured",
            mean(&transpose_rates),
            spread(&transpose_rates)
        );
        println!(
            "TRANSPOSEVSPRODUCT|inn {inn}|out {out}|transpose {transpose_best:.0}|product {product_best:.0}|transpose/product {:.3}|measured",
            transpose_best / product_best
        );
    }
    // **The same shape, twice: eight bytes a weight and four.** A matrix large enough that it is read from outside the
    // cache, which is the case the bytes term is charged for.
    let rows = 8192usize;
    let wide: Vec<f64> = (0..repeats).map(|_| macs(d, rows, rounds)).collect();
    let half: Vec<f64> = (0..repeats).map(|_| macs_half(d, rows, rounds)).collect();
    let (wide_best, half_best) = (
        wide.iter().cloned().fold(0.0f64, f64::max),
        half.iter().cloned().fold(0.0f64, f64::max),
    );
    println!(
        "DOTHALF|d {d}|rows {rows}|rounds {rounds}|f64 best {wide_best:.0}|f32 best {half_best:.0}|f32/f64 {:.3}|mac per second|measured",
        half_best / wide_best
    );
    // **The chain, at the width the channel is walked at.** One arm keeps the carry and the other does not, and both do
    // the same multiply-adds: the difference is the depth of the walk and not its work.
    let steps: usize = std::env::var("CHAIN_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
    let serial: Vec<f64> = (0..repeats).map(|_| chain(d, steps, true)).collect();
    let parallel: Vec<f64> = (0..repeats).map(|_| chain(d, steps, false)).collect();
    let (serial_best, parallel_best) = (
        serial.iter().cloned().fold(f64::MAX, f64::min),
        parallel.iter().cloned().fold(f64::MAX, f64::min),
    );
    println!(
        "CHAIN|d {d}|steps {steps}|serial {serial_best:.1} ns a position|no carry {parallel_best:.1} ns a position|serial/no carry {:.2}|measured",
        serial_best / parallel_best
    );
    let (mac, byte) = (mean(&mac_rates), mean(&byte_rates));
    println!(
        "RHO|mac per second {mac:.0} +- {:.0}|bytes per second {byte:.0} +- {:.0}|rho {:.4} +- {:.4}|buffer {size} bytes|measured",
        spread(&mac_rates),
        spread(&byte_rates),
        mac / byte,
        (spread(&mac_rates) / mac + spread(&byte_rates) / byte) * (mac / byte)
    );
}
