//! **The extractor on the planet: a law with a lag and a class, found rather than fitted.**
//!
//! `planet.rs` builds the world and fits three models of it that we wrote. This runs the other half of the question:
//! the world's numbers go in, and what comes out is the law - which columns multiply, at which exponent, at which lag,
//! and for which bands - chosen by the same price and not by us.
//!
//! **What the extractor sees.** A table of `(latitude, day) -> temperature`, and the columns built from it before the
//! search starts: `F`, the daily mean radiation at that latitude on that day, `M`, the same radiation averaged over the
//! year, and `cos`, the cosine of the latitude. It is not told the mask, the lag, the exponent, or the form.
//!
//! **The law it looks for is a sum of terms, each a constant times a product of factors.** A factor is a column at a
//! power (`F^p`), a column at a lag (`F(day-Δ)`), or a class (`1[band ∈ class]`). Only addition and multiplication are
//! in it. Every factor is one choice in the search and one charge in the price, and the search keeps the cheapest law.
//!
//! **The price is `planet.rs`'s**, so the two records are the same currency: `J = b·V + N·H` with `b = ½·log2 N` and
//! `H = ½·log2(2πeσ²)`, plus the bits it costs to name each factor out of the grid it was drawn from - a column of
//! four, an exponent of seven, a lag of ninety-one.
//!
//! **The class key is read off the weights, and not out of a table.** An earlier version of this run proposed the split
//! from a table of sixty-eight candidate masks, keyed by the data and priced at `log2 68`; a table whose size is a knob
//! is a table, and it is gone. Each band's own amplitude is fitted first, the bands are put in order of it, and the
//! class boundary is the widest jump in that order. The key costs nothing to name, because the weights it is read from
//! are fitted whether the class is used or not.
//!
//! **What it is asked to answer.** Not "is there a lag" - `planet.rs` fits one and finds it - but whether the lag and
//! the class can come out of the data with nobody writing the form down. The falsifier is written before the run: a law
//! with a lag and a class, or one law for all bands and a failure said plainly.
//!
//! **The generator is `planet.rs`'s**, copied here because one binary cannot import another. The constants, the mask,
//! the lag and the noise are the same ones, so the two records describe the same world; when the two runs become one
//! binary this block is what goes.
//!
//! **The `F` this builds, and the defect it was written against.** The copy of `planet.rs` read at 4:58 converted the
//! declination to radians twice - `declination` returned radians and `radiation` called `.to_radians()` on it - which
//! divides the seasonal swing by `57`: `f max 0.317402`, and the per-band lags came out scattered (19.5 to 90, mean 45 on
//! land). That is fixed in the `planet.rs` that landed (`declination` returns degrees, `radiation` converts once), and
//! `radiation` below is the same function; the first line of the run is the check: `f max 0.396275`. The paragraph stays
//! because a world with no summer in it is one line away, and the line is the same one in both files.

use std::process::ExitCode;

use labeed::knobs;
use labeed::world::Rng;

// ---------------------------------------------------------------- the world

const L: usize = 18;
const DAYS: usize = 72;
const YEARS: usize = 8;
const STEP: f64 = 5.0;
const YEAR: f64 = 360.0;
const TILT: f64 = 23.44;
const SIGMA: f64 = 0.7;
const TAU_LAND: f64 = 12.0;
const TAU_SEA: f64 = 60.0;

fn latitude(band: usize) -> f64 {
    -85.0 + 10.0 * band as f64
}

fn sea(band: usize) -> bool {
    band % 3 != 2
}

fn declination(day: f64) -> f64 {
    let radians = std::f64::consts::TAU * (day - 80.0) / YEAR;
    TILT.to_radians() * radians.sin()
}

/// The daily mean radiation at a latitude on a day, normalised by its own maximum.
fn radiation(lat: f64, day: f64) -> f64 {
    let phi = lat.to_radians();
    // **`declination` is already in radians.** Converting it again divides the seasonal swing by `57`; that defect is what
    // this column exists to remove, and it is the first thing the run below checks.
    let delta = declination(day);
    let x = -(phi.tan() * delta.tan());
    if x >= 1.0 {
        return 0.0;
    }
    let omega = if x <= -1.0 { std::f64::consts::PI } else { x.acos() };
    (omega * phi.sin() * delta.sin() + phi.cos() * delta.cos() * omega.sin()) / std::f64::consts::PI
}

fn tau(band: usize) -> f64 {
    let base = if sea(band) { TAU_SEA } else { TAU_LAND };
    base * (1.0 + 0.6 * latitude(band).to_radians().sin().abs())
}

fn amplitude(band: usize) -> f64 {
    let w = std::f64::consts::TAU / YEAR;
    let t = tau(band);
    1.0 / (1.0 + (w * t) * (w * t)).sqrt()
}

fn planted_lag(band: usize) -> f64 {
    let w = std::f64::consts::TAU / YEAR;
    (w * tau(band)).atan() / w
}

fn level(band: usize) -> f64 {
    let cos = latitude(band).to_radians().cos();
    if sea(band) {
        -5.0 + 25.0 * cos
    } else {
        -10.0 + 35.0 * cos
    }
}

fn normal(rng: &mut Rng) -> f64 {
    let a = (rng.below(1 << 20) as f64 + 1.0) / (1u64 << 20) as f64;
    let b = (rng.below(1 << 20) as f64 + 1.0) / (1u64 << 20) as f64;
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

// ---------------------------------------------------------------- the extractor

/// How many half-day steps a year has: the resolution a lag is drawn from.
const HALVES: usize = 720;
/// The offsets a lag may be drawn from, in half days: every day from `0` to `90`.
const SHIFT_DAYS: usize = 91;

/// **The sums one band carries at one power and one lag**, over the three columns `1`, `M` and `F`. Everything the search
/// needs is a sum of these over the bands of a side, so a split costs no second pass over the data.
/// The columns a law may be built from, in the order the masks index them.
const COLUMNS: [&str; 4] = ["1", "cos", "M", "F"];

#[derive(Clone, Copy, Default)]
struct Sums {
    gram: [[f64; 4]; 4],
    moment: [f64; 4],
    yy: f64,
}

impl Sums {
    fn add(&mut self, other: &Sums) {
        for i in 0..4 {
            for j in 0..4 {
                self.gram[i][j] += other.gram[i][j];
            }
            self.moment[i] += other.moment[i];
        }
        self.yy += other.yy;
    }
}

/// **A law per class**: the split, and each side's own subset and lag.
#[derive(Clone)]
struct ClassLaw {
    price: f64,
    split: u32,
    power: f64,
    left: Side,
    right: Side,
    coefficients: Vec<f64>,
    rss: f64,
}

/// **One side's law**: which of `1`, `cos`, `M`, `F` it carries, at which lag, and what it costs.
#[derive(Clone)]
struct Side {
    mask: u8,
    lag: usize,
    coefficients: Vec<f64>,
    rss: f64,
}

fn solve(sums: &Sums, mask: u8) -> Option<(Vec<f64>, f64)> {
    let mut index = Vec::new();
    for bit in 0..4 {
        if mask >> bit & 1 == 1 {
            index.push(bit);
        }
    }
    let k = index.len();
    if k == 0 {
        return None;
    }
    let gram = sums.gram;
    let moment = sums.moment;
    let mut matrix = vec![vec![0.0f64; k + 1]; k];
    for (row, i) in index.iter().enumerate() {
        for (col, j) in index.iter().enumerate() {
            matrix[row][col] = gram[*i][*j];
        }
        matrix[row][k] = moment[*i];
    }
    for col in 0..k {
        let mut pivot = col;
        for row in col + 1..k {
            if matrix[row][col].abs() > matrix[pivot][col].abs() {
                pivot = row;
            }
        }
        matrix.swap(col, pivot);
        if matrix[col][col].abs() < 1e-9 {
            return None;
        }
        for row in 0..k {
            if row != col {
                let factor = matrix[row][col] / matrix[col][col];
                for cell in col..=k {
                    matrix[row][cell] -= factor * matrix[col][cell];
                }
            }
        }
    }
    let mut coefficients = Vec::new();
    let mut explained = 0.0;
    for (row, _) in index.iter().enumerate() {
        let coefficient = matrix[row][k] / matrix[row][row];
        coefficients.push(coefficient);
        explained += coefficient * moment[index[row]];
    }
    let rss = (sums.yy - explained).max(0.0);
    Some((coefficients, rss))
}

/// The subsets of `{1, M, F}` a side may carry.
const SUBSETS: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

fn entropy(n: f64, rss: f64) -> f64 {
    0.5 * (std::f64::consts::TAU * std::f64::consts::E * (rss / n).max(1e-18)).log2()
}

/// What naming one factor costs: one column of three, at one power of seven, and at one lag of ninety-one.
fn factor_bits(lag: bool) -> f64 {
    let mut bits = (COLUMNS.len() as f64).log2() + (7.0f64).log2();
    if lag {
        bits += (SHIFT_DAYS as f64).log2();
    }
    bits
}

/// **The class key read off the weights**: the bands in order of their own fitted amplitude, split where that order
/// jumps furthest. A function of the weights and of nothing else - no candidate table, no threshold to choose, no knob
/// whose size is a price.
fn key_from_weights(weight: &[f64]) -> u32 {
    let mut order: Vec<usize> = (0..weight.len()).collect();
    order.sort_by(|a, b| weight[*a].partial_cmp(&weight[*b]).unwrap());
    let mut cut = 1;
    let mut widest = f64::NEG_INFINITY;
    for index in 1..order.len() {
        let low = weight[order[index - 1]].abs();
        let high = weight[order[index]].abs();
        let scale = low.max(high);
        let gap = if scale > 1e-12 { (high - low).abs() / scale } else { 0.0 };
        if gap > widest {
            widest = gap;
            cut = index;
        }
    }
    let mut mask = 0u32;
    for band in order.iter().take(cut) {
        mask |= 1 << *band;
    }
    mask
}

fn subset_bits(mask: u8) -> f64 {
    let mut bits = 0.0;
    for bit in 0..4 {
        if mask >> bit & 1 == 1 {
            bits += factor_bits(bit == 3);
        }
    }
    bits
}

fn subset_label(mask: u8, power: f64, lag: usize) -> String {
    let mut parts = Vec::new();
    for (bit, name) in COLUMNS.iter().enumerate() {
        if mask >> bit & 1 == 1 {
            if bit == 3 {
                parts.push(format!("F^{power:.4}(day-{lag})"));
            } else {
                parts.push((*name).to_string());
            }
        }
    }
    parts.join(" + ")
}

fn main() -> ExitCode {
    let mut rng = Rng::new(knobs::number("SEED", 11) as u64);

    let mut f_max: f64 = 0.0;
    for band in 0..L {
        for j in 0..DAYS {
            let f = radiation(latitude(band), j as f64 * STEP);
            if f > f_max {
                f_max = f;
            }
        }
    }

    // The planted world.
    let mut band_of = Vec::new();
    let mut day_of = Vec::new();
    let mut y = Vec::new();
    for b in 0..L {
        for _year in 0..YEARS {
            for j in 0..DAYS {
                let day = j as f64 * STEP;
                let f = radiation(latitude(b), day - planted_lag(b)) / f_max;
                let planted = 30.0 * amplitude(b) * f.max(0.0).powf(0.25) + level(b);
                band_of.push(b);
                day_of.push(day);
                y.push(planted + SIGMA * normal(&mut rng));
            }
        }
    }
    let n = y.len();

    // **The two columns, built from (latitude, day) before the extractor.**
    let m_of: Vec<f64> = (0..L)
        .map(|b| (0..DAYS).map(|j| radiation(latitude(b), j as f64 * STEP)).sum::<f64>() / DAYS as f64)
        .collect();
    let m_max = m_of.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut m_row = vec![0.0f64; n];
    let mut cos_row = vec![0.0f64; n];
    for row in 0..n {
        m_row[row] = m_of[band_of[row]] / m_max;
        cos_row[row] = latitude(band_of[row]).to_radians().cos();
    }

    // **The radiation at a shifted day, `[band][half day]`, and it is computed, not stored.** Its size is `18 * 720`,
    // fixed by the world's constants and not by the data, so it is not a table in the sense this tree refuses - but a
    // constant that is stored still has to be paid for. It is not stored: every value here is `radiation` evaluated at
    // the start of this run, so the function is the description and the buffer is a cache of it, and it enters the price
    // nowhere. Stored instead, it would cost `log2(18 * 720) = 13.66` bits in `bits()` on every law the run reports.
    let mut f_at = vec![0.0f64; L * HALVES];
    for b in 0..L {
        for half in 0..HALVES {
            f_at[b * HALVES + half] = radiation(latitude(b), half as f64 * 0.5) / f_max;
        }
    }

    let y_low = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let y_high = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let data_step = (y_high - y_low) / 1024.0;

    println!(
        "WORLD|planet|bands {L}|days {DAYS}|years {YEARS}|N {n}|tilt {TILT}|noise {SIGMA}|f max {f_max:.6}|step {data_step:.6}|measured"
    );
    println!(
        "MASK|{}|the planted mask, hidden from the extractor|set",
        (0..L).map(|b| if sea(b) { 'S' } else { 'L' }).collect::<String>()
    );
    println!(
        "TABLE|bits {:.0}|{n} temperatures written at one part in 1024 of the range|measured",
        n as f64 * ((y_high - y_low) / data_step).log2()
    );

    let b_parameter = 0.5 * (n as f64).log2();

    // The empty law: one constant, and every residual.
    let mean = y.iter().sum::<f64>() / n as f64;
    let rss_null = y.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>();
    let j_null = n as f64 * entropy(n as f64, rss_null);
    println!("NULL|J {j_null:.1}|one constant|V 1|measured", );

    // The class candidates: a split of the bands at each threshold of a statistic the search computes.
    // The residual statistic is the one a first pass over the bands gives, and the lag statistic is the per-band lag.
    // Both are computed inside the grids below, and the count is what naming one costs.
    let mut per_band_lag = [0.0f64; L];

    let mut per_band_best: Vec<(f64, f64)> = vec![(f64::INFINITY, 0.0); L];

    let mut last_class: Option<(f64, f64)> = None;
    for grid in [
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.0 / 3.0],
        [0.25, 1.0 / 3.0, 0.5, 1.0, 1.5, 2.0, 3.0],
    ] {
        println!(
            "GRID|{:?}|seven powers, one of which is what an exponent costs to name|measured",
            grid
        );

        // The sums per band, per power, per lag.
        let mut best_one: Option<(f64, f64, usize, u8, Vec<f64>, f64)> = None;
        let mut best_class: Option<ClassLaw> = None;

        for power in grid {
            let mut sums = vec![vec![Sums::default(); SHIFT_DAYS]; L];
            for b in 0..L {
                for (lag_index, lag) in (0..SHIFT_DAYS).enumerate() {
                    let mut acc = Sums::default();
                    for row in 0..n {
                        if band_of[row] != b {
                            continue;
                        }
                        let half = ((day_of[row] - lag as f64).rem_euclid(YEAR) * 2.0).round() as usize;
                        let f = f_at[b * HALVES + half % HALVES].powf(power);
                        let basis = [1.0, cos_row[row], m_row[row], f];
                        for i in 0..4 {
                            for j in 0..4 {
                                acc.gram[i][j] += basis[i] * basis[j];
                            }
                            acc.moment[i] += basis[i] * y[row];
                        }
                        acc.yy += y[row] * y[row];
                    }
                    sums[b][lag_index] = acc;
                }
            }

            // **One law for all bands**: every band on one side.
            {
                let mut total = vec![Sums::default(); SHIFT_DAYS];
                for band_sums in &sums {
                    for (slot, band_slot) in total.iter_mut().zip(band_sums.iter()) {
                        slot.add(band_slot);
                    }
                }
                for (lag_index, sums_at) in total.iter().enumerate() {
                    for mask in SUBSETS {
                        if let Some((coefficients, rss)) = solve(sums_at, mask) {
                            let price = b_parameter * coefficients.len() as f64
                                + n as f64 * entropy(n as f64, rss)
                                + subset_bits(mask);
                            if best_one.as_ref().map(|(held, ..)| price < *held).unwrap_or(true) {
                                best_one = Some((price, power, lag_index, mask, coefficients, rss));
                            }
                        }
                    }
                }
            }

            // **A law per class**: each side of a split carries its own lag and its own factors.
            // **The key is read off the weights and nothing else.** Each band's own amplitude is fitted first, the
            // bands are put in order of it, and the class boundary is the widest jump in that order. There is no
            // candidate table and no threshold to choose, so the split costs nothing beyond the weights it is read
            // from - and the weights are fitted whether the class is used or not, because a law per band is the other
            // description this run prices.
            let mut weight_of = vec![0.0f64; L];
            for (b, band_sums) in sums.iter().enumerate() {
                let mut best = (f64::INFINITY, 0.0f64, 0.0f64);
                for (lag_index, sums_at) in band_sums.iter().enumerate() {
                    if let Some((coefficients, rss)) = solve(sums_at, 9)
                        && rss < best.0
                    {
                        best = (rss, lag_index as f64, coefficients[1]);
                    }
                }
                weight_of[b] = best.2;
                if best.0 < per_band_best[b].0 {
                    per_band_best[b] = (best.0, best.1);
                }
                if power == grid[grid.len() - 1] {
                    per_band_lag[b] = best.1;
                }
            }
            let splits = vec![(key_from_weights(&weight_of), "the widest jump in the per-band weights".to_string())];

            for (mask, label) in &splits {
                let mut inside = vec![Sums::default(); SHIFT_DAYS];
                let mut outside = vec![Sums::default(); SHIFT_DAYS];
                for (b, band_sums) in sums.iter().enumerate() {
                    let target = if mask >> b & 1 == 1 { &mut inside } else { &mut outside };
                    for (slot, band_slot) in target.iter_mut().zip(band_sums.iter()) {
                        slot.add(band_slot);
                    }
                }
                // Each side's best option for each subset, at its own lag.
                let mut side_options: Vec<Vec<Side>> = Vec::new();
                for side in [&inside, &outside] {
                    let mut options = Vec::new();
                    for subset in SUBSETS {
                        let mut best: Option<Side> = None;
                        for (lag_index, sums_at) in side.iter().enumerate() {
                            if let Some((coefficients, rss)) = solve(sums_at, subset)
                                && best.as_ref().map(|held| rss < held.rss).unwrap_or(true)
                            {
                                best = Some(Side { mask: subset, lag: lag_index, coefficients, rss });
                            }
                        }
                        if let Some(side_law) = best {
                            options.push(side_law);
                        }
                    }
                    side_options.push(options);
                }
                for left in &side_options[0] {
                    for right in &side_options[1] {
                        let rss = left.rss + right.rss;
                        let parameters = left.coefficients.len() + right.coefficients.len();
                        let price = b_parameter * parameters as f64
                            + n as f64 * entropy(n as f64, rss)
                            + subset_bits(left.mask)
                            + subset_bits(right.mask);
                        if best_class.as_ref().map(|held| price < held.price).unwrap_or(true) {
                            best_class = Some(ClassLaw {
                                price,
                                split: *mask,
                                power,
                                left: left.clone(),
                                right: right.clone(),
                                coefficients: [left.coefficients.clone(), right.coefficients.clone()].concat(),
                                rss,
                            });
                        }
                    }
                }
                let _ = label;
            }
        }

        let (one_price, one_power, one_lag, one_mask, one_coefficients, one_rss) = best_one.clone().unwrap();
        println!(
            "ONELAW|p {one_power:.4}|{}|J {one_price:.1}|H {:.5}|V {}|rss {one_rss:.1}|coefficients {:?}|measured",
            subset_label(one_mask, one_power, one_lag),
            entropy(n as f64, one_rss),
            one_coefficients.len(),
            one_coefficients.iter().map(|c| format!("{c:.4}")).collect::<Vec<_>>()
        );

        let class_law = best_class.clone().unwrap();
        last_class = Some((class_law.price, class_law.power));
        let ClassLaw { price: class_price, split, power, left, right, coefficients, rss } = class_law;
        let (lag_a, mask_a) = (left.lag, left.mask);
        let (lag_b, mask_b) = (right.lag, right.mask);
        let inside = (0..L).filter(|band| split >> band & 1 == 1).collect::<Vec<_>>();
        let outside = (0..L).filter(|band| split >> band & 1 == 0).collect::<Vec<_>>();
        println!(
            "PERCLASS|split {inside:?} and {outside:?}|p {power:.4}|side A {}|side B {}|J {class_price:.1}|H {:.5}|V {}|rss {rss:.1}|coefficients {:?}|measured",
            subset_label(mask_a, power, lag_a),
            subset_label(mask_b, power, lag_b),
            entropy(n as f64, rss),
            coefficients.len(),
            coefficients.iter().map(|c| format!("{c:.4}")).collect::<Vec<_>>()
        );

        let agree = inside.iter().filter(|band| !sea(**band)).count()
            + outside.iter().filter(|band| sea(**band)).count();
        let agree = agree.max(L - agree);
        println!(
            "CLASS|inside {inside:?}|outside {outside:?}|agrees with the planted land mask on {agree} of {L}|the key is read off the weights, so it costs nothing to name|measured"
        );
        println!(
            "LAGS|side A {}|side B {}|planted land {:.1} to {:.1}|planted sea {:.1} to {:.1}|measured",
            lag_a as f64,
            lag_b as f64,
            (0..L).filter(|b| !sea(*b)).map(planted_lag).fold(f64::INFINITY, f64::min),
            (0..L).filter(|b| !sea(*b)).map(planted_lag).fold(f64::NEG_INFINITY, f64::max),
            (0..L).filter(|b| sea(*b)).map(planted_lag).fold(f64::INFINITY, f64::min),
            (0..L).filter(|b| sea(*b)).map(planted_lag).fold(f64::NEG_INFINITY, f64::max),
        );
        let class_pays = class_price < one_price;
        let has_lag = one_mask & 8 == 8 || mask_a & 8 == 8 || mask_b & 8 == 8;
        println!(
            "VERDICT|one law {one_price:.1}|law per class {class_price:.1}|the class pays {class_pays}|a lag in the law {has_lag}|{}|measured",
            if class_pays && has_lag && mask_a & 8 == 8 && mask_b & 8 == 8 {
                "a law with a lag and a class"
            } else {
                "one law for all bands"
            }
        );
    }

    // **A law per band**, the description a class law has to beat: two parameters a band (a constant and an amplitude,
    // since `M` is constant inside a band and is absorbed by the constant) at that band's own lag.
    let per_band_rss_total = per_band_best.iter().map(|(rss, _)| *rss).sum::<f64>();
    let per_band_price = b_parameter * (2 * L) as f64
        + n as f64 * entropy(n as f64, per_band_rss_total)
        + (L as f64) * (factor_bits(false) + factor_bits(true));
    println!(
        "PERBAND|J {per_band_price:.1}|V {}|H {:.5}|a constant and an amplitude a band, at that band's own lag|measured",
        2 * L,
        entropy(n as f64, per_band_rss_total)
    );
    // **The margin that keeps the class honest.** The class law is the cheaper description against one law for all
    // bands and the dearer one against a law per band; both comparisons are printed, because the second is the result
    // and not a remark about the first.
    if let Some((class_price, class_power)) = last_class {
        println!(
            "MARGIN|p {class_power:.4}|class law {class_price:.1}|per-band law {per_band_price:.1}|the class law is {:.1} bits above the law per band|measured",
            class_price - per_band_price
        );
    }
    println!(
        "PERBANDLAGS|per band {:?}|measured",
        per_band_best.iter().map(|(_, lag)| format!("{lag:.0}")).collect::<Vec<_>>()
    );
    println!(
        "LAGBYBAND|per band {:?}|land {:?}|sea {:?}|measured",
        per_band_lag.iter().map(|lag| format!("{lag:.1}")).collect::<Vec<_>>(),
        (0..L).filter(|band| !sea(*band)).map(|band| format!("{:.1}", per_band_lag[band])).collect::<Vec<_>>(),
        (0..L).filter(|band| sea(*band)).map(|band| format!("{:.1}", per_band_lag[band])).collect::<Vec<_>>()
    );
    println!(
        "PLANTED|per band {:?}|measured",
        (0..L).map(|band| format!("{:.1}", planted_lag(band))).collect::<Vec<_>>()
    );
    ExitCode::SUCCESS
}
