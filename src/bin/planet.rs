//! **A planet: latitude bands, radiation, a thermal lag, and three models of it.**
//!
//! The generator is the design's: `18` bands of `10` degrees, `72` days at a step of `5`, `8` independent years, an axial
//! tilt of `23.44` degrees, a land mask hidden from the model, a one-pole thermal response whose time constant is `12` days
//! on land and `60` at sea scaled by `1 + 0.6·|sin φ|`, and noise of `0.7` K. The model sees `(latitude, day) -> temperature`
//! and nothing else: the radiation, the mask and the time constants are hidden.
//!
//! **Three models of the same observations.**
//! - `M1` one global mean: one parameter.
//! - `M2` a law a band: `(A_i, Δ_i, B_i)`, so `A` and the lag are free on every band.
//! - `M3` the class key: `(A_c, Δ_c)` shared by a class of bands and `B_i` a band, and the assignment of bands to classes is
//!   paid for at `log2 C(18,6)` because saying which six are the land is information the model has to carry.
//!
//! **The price is the critic's, not the proposer's.** A parameter costs `½·log2 N = 6.67` bits and not eight, `M3` pays for
//! its own split, and the four polar bands leave the score with their lag leaving `M2`'s count: `54` parameters become `50`.
//! `J = b·V + N·H`, `H = ½·log2(2πe·σ²_resid)`.
//!
//! **Three claims are tested, each with its threshold written here before the run.**
//! 1. There is a lag: the land bands' `Δ`, with `p` pinned at `0.25` and the amplitude free a band, over the `14` non-polar
//!    bands, is `16.1 ± 2` days.
//! 2. The lag splits by surface: the recovered classes agree with the planted mask on `≥ 16` of `18` bands.
//! 3. The class key is cheaper: `J(M3) < J(M2)` under the corrected price.
//!
//! And one deciding experiment, and it is the **free** exponent: `DECIDE` prints the pinned fit's lag beside the free fit's.
//! If the free exponent pushes `Δ` toward `3` the exponent was trading off against the lag; if the lag holds, the amplitude
//! is what the class key loses.

use std::process::ExitCode;
use labeed::world::{Rng};
use labeed::knobs;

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

/// The declination in **degrees**, which is the unit the design writes it in; the radiation converts once.
fn declination(day: f64) -> f64 {
    let radians = std::f64::consts::TAU * (day - 80.0) / YEAR;
    TILT * radians.sin()
}

/// The daily mean radiation at a latitude on a day, in the units the design normalises by its own maximum.
fn radiation(lat: f64, day: f64) -> f64 {
    let phi = lat.to_radians();
    let delta = declination(day).to_radians();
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

fn lag(band: usize) -> f64 {
    let w = std::f64::consts::TAU / YEAR;
    (w * tau(band)).atan() / w
}

fn level(band: usize) -> f64 {
    let cos = latitude(band).to_radians().cos();
    if sea(band) { -5.0 + 25.0 * cos } else { -10.0 + 35.0 * cos }
}

/// One observation: the band, the day of the year, and the temperature.
struct Obs {
    band: usize,
    day: f64,
    temp: f64,
}

fn normal(rng: &mut Rng) -> f64 {
    let a = (rng.below(1 << 20) as f64 + 1.0) / (1u64 << 20) as f64;
    let b = (rng.below(1 << 20) as f64 + 1.0) / (1u64 << 20) as f64;
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

/// **The fit of one band at a fixed lag and exponent**: `T = A·X + B`, and `A` and `B` are the least-squares pair.
fn fit_band_at(obs: &[Obs], band: usize, f_max: f64, delta: f64, p: f64) -> (f64, f64, f64) {
    let mut sxx = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxy = 0.0;
    let mut n = 0.0;
    for ob in obs.iter().filter(|ob| ob.band == band) {
        let f = radiation(latitude(band), ob.day - delta) / f_max;
        let x = f.max(0.0).powf(p);
        sxx += x * x;
        sx += x;
        sy += ob.temp;
        sxy += x * ob.temp;
        n += 1.0;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return (0.0, sy / n, 0.0);
    }
    let a = (n * sxy - sx * sy) / denom;
    // **The amplitude is a physical amplitude and it is positive.** With the sign free, a band can flip its amplitude and
    // buy a lower residual at a lag half a year from the true one, and the lag it reports is then meaningless. A negative
    // amplitude is refused and its lag is not a candidate.
    if a <= 0.0 {
        return (a, 0.0, f64::INFINITY);
    }
    let b = (sy - a * sx) / n;
    let mut rss = 0.0;
    for ob in obs.iter().filter(|ob| ob.band == band) {
        let f = radiation(latitude(band), ob.day - delta) / f_max;
        let x = f.max(0.0).powf(p);
        let r = ob.temp - (a * x + b);
        rss += r * r;
    }
    (a, b, rss / n)
}

/// The best lag for one band at a pinned exponent, and the residual variance there.
fn best_lag(obs: &[Obs], band: usize, f_max: f64, p: f64) -> (f64, f64, f64) {
    let mut best = (0.0, 0.0, f64::INFINITY, 0.0);
    let mut delta = 0.0;
    while delta <= 90.0 {
        let (a, b, var) = fit_band_at(obs, band, f_max, delta, p);
        if var < best.2 {
            best = (a, b, var, delta);
        }
        delta += 0.5;
    }
    (best.0, best.1, best.3)
}

fn entropy(variance: f64) -> f64 {
    0.5 * (std::f64::consts::TAU * std::f64::consts::E * variance).log2()
}

fn main() -> ExitCode {
    let seed = knobs::number("SEED", 11) as u64;
    let mut rng = Rng::new(seed);

    // **The maximum the radiation is normalised by**, over the grid the world is drawn on.
    let mut f_max: f64 = 0.0;
    for band in 0..L {
        for j in 0..DAYS {
            let f = radiation(latitude(band), j as f64 * STEP);
            if f > f_max {
                f_max = f;
            }
        }
    }

    // **The planted world.**
    let mut obs: Vec<Obs> = Vec::with_capacity(L * DAYS * YEARS);
    for band in 0..L {
        for _year in 0..YEARS {
            for j in 0..DAYS {
                let day = j as f64 * STEP;
                let f = radiation(latitude(band), day - lag(band)) / f_max;
                let planted = 30.0 * amplitude(band) * f.max(0.0).powf(0.25) + level(band);
                obs.push(Obs { band, day, temp: planted + SIGMA * normal(&mut rng) });
            }
        }
    }
    let n = obs.len() as f64;
    println!(
        "WORLD|bands {L}|days {DAYS}|years {YEARS}|positions {}|N {}|tilt {TILT}|noise {SIGMA}|land bands {}|sea bands {}|f max {f_max:.6}|measured",
        L * DAYS,
        obs.len(),
        (0..L).filter(|b| !sea(*b)).count(),
        (0..L).filter(|b| sea(*b)).count()
    );
    println!("MASK|{}|the planted mask, hidden from every model|set",
        (0..L).map(|b| if sea(b) { 'S' } else { 'L' }).collect::<String>());

    if knobs::number("DEBUG_RAD", 0) > 0 {
        for day in [0.0, 60.0, 90.0, 180.0, 270.0, 355.0] {
            println!("RAD|day {day}|decl {:.4}|F {:.6}", declination(day), radiation(-5.0, day));
        }
        for band in 0..L {
            let mut hi = (0.0f64, 0.0f64);
            for j in 0..DAYS {
                let f = radiation(latitude(band), j as f64 * STEP);
                if f > hi.1 { hi = (j as f64 * STEP, f); }
            }
            println!("RADMAX|band {band}|lat {:.0}|day {:.0}|F {:.6}", latitude(band), hi.0, hi.1);
        }
    }
    if knobs::number("DEBUG_BAND", 0) > 0 {
        let band = knobs::number("DEBUG_BAND", 0);
        debug_band(&obs, band, f_max);
        println!("DBG2|amplitude {:.6}|30A {:.4}|level {:.4}|lag {:.4}|tau {:.4}", amplitude(band), 30.0*amplitude(band), level(band), lag(band), tau(band));
        for ob in obs.iter().filter(|ob| ob.band == band).take(4) {
            let f = radiation(latitude(band), ob.day - lag(band)) / f_max;
            println!("DBG3|day {:.0}|F {:.6}|x {:.6}|temp {:.4}", ob.day, f, f.max(0.0).powf(0.25), ob.temp);
        }
    }
    // **M1**: one mean.
    let mean = obs.iter().map(|ob| ob.temp).sum::<f64>() / n;
    let var1 = obs.iter().map(|ob| (ob.temp - mean) * (ob.temp - mean)).sum::<f64>() / n;

    // **M2**: a law a band, with the exponent pinned at the planted quarter.
    let mut a_of = [0.0f64; L];
    let mut b_of = [0.0f64; L];
    let mut d_of = [0.0f64; L];
    let mut rss2 = 0.0f64;
    for band in 0..L {
        let (a, b, _unused, var) = {
            let mut best = (0.0, 0.0, f64::INFINITY, 0.0);
            let mut delta = 0.0;
            while delta <= 90.0 {
                let (a, b, var) = fit_band_at(&obs, band, f_max, delta, 0.25);
                if var < best.2 {
                    best = (a, b, var, delta);
                }
                delta += 0.5;
            }
            best
        };
        a_of[band] = a;
        b_of[band] = b;
        d_of[band] = var;
        rss2 += _unused * obs.iter().filter(|ob| ob.band == band).count() as f64;
    }
    let var2 = rss2 / n;

    // **The same fit with the exponent free**, which is the deciding experiment's other half.
    let mut free_p = 0.25f64;
    let mut best_free = f64::INFINITY;
    let mut p = 0.05;
    while p <= 0.6001 {
        let mut total = 0.0;
        for band in 0..L {
            let (_, _, var) = best_lag(&obs, band, f_max, p);
            total += var * obs.iter().filter(|ob| ob.band == band).count() as f64;
        }
        if total < best_free {
            best_free = total;
            free_p = p;
        }
        p += 0.01;
    }
    let mut d_free = [0.0f64; L];
    let mut rss_free = 0.0f64;
    for (band, slot) in d_free.iter_mut().enumerate() {
        let (_, _, delta) = best_lag(&obs, band, f_max, free_p);
        *slot = delta;
        let (_, _, var) = fit_band_at(&obs, band, f_max, delta, free_p);
        rss_free += var * obs.iter().filter(|ob| ob.band == band).count() as f64;
    }
    let var_free = rss_free / n;

    // **M3**: the class key. The six bands with the smallest lag are one class and the rest another, the classes share
    // `(A, Δ)`, and each band keeps its own `B`. The assignment is paid for, not free.
    let mut order: Vec<usize> = (0..L).collect();
    order.sort_by(|a, b| d_of[*a].partial_cmp(&d_of[*b]).unwrap());
    let mut class_of = [1usize; L];
    for band in order.iter().take(6) {
        class_of[*band] = 0;
    }
    let mut class_delta = [0.0f64; 2];
    let mut class_amp = [0.0f64; 2];
    for class in 0..2 {
        let members: Vec<usize> = (0..L).filter(|b| class_of[*b] == class).collect();
        let mut best = (0.0, 0.0, f64::INFINITY);
        let mut delta = 0.0;
        while delta <= 90.0 {
            // The class's amplitude by least squares over every observation of its bands, with each band's own level
            // subtracted first: the level is a band's, so it is fitted against the amplitude and the two alternate.
            // **The amplitude in closed form, with each band's level profiled out.** Alternating between the amplitude
            // and the levels converges slowly and, where `x` spans a narrow range - which is every low latitude, because the
            // fourth root of a ratio near one is near one - it stops far from the answer. The within-band covariance gives
            // the same least-squares amplitude in one step, and the levels follow from it.
            let mut levels = [0.0f64; L];
            let mut means = vec![(0.0f64, 0.0f64); L];
            for band in &members {
                let mut sx = 0.0;
                let mut st = 0.0;
                let mut count = 0.0;
                for ob in obs.iter().filter(|ob| ob.band == *band) {
                    let f = radiation(latitude(*band), ob.day - delta) / f_max;
                    sx += f.max(0.0).powf(0.25);
                    st += ob.temp;
                    count += 1.0;
                }
                means[*band] = (sx / count, st / count);
            }
            let mut sxy = 0.0;
            let mut sxx = 0.0;
            for band in &members {
                let (mx, mt) = means[*band];
                for ob in obs.iter().filter(|ob| ob.band == *band) {
                    let f = radiation(latitude(*band), ob.day - delta) / f_max;
                    let x = f.max(0.0).powf(0.25) - mx;
                    sxy += x * (ob.temp - mt);
                    sxx += x * x;
                }
            }
            let a = if sxx > 0.0 { sxy / sxx } else { 0.0 };
            for band in &members {
                let (mx, mt) = means[*band];
                levels[*band] = mt - a * mx;
            }
            let mut rss = 0.0;
            for band in &members {
                for ob in obs.iter().filter(|ob| ob.band == *band) {
                    let f = radiation(latitude(*band), ob.day - delta) / f_max;
                    let r = ob.temp - (a * f.max(0.0).powf(0.25) + levels[*band]);
                    rss += r * r;
                }
            }
            if rss < best.2 {
                best = (a, delta, rss);
            }
            delta += 0.5;
        }
        class_amp[class] = best.0;
        class_delta[class] = best.1;
        let _ = best.2;
    }
    let mut rss3 = 0.0f64;
    for (band, class) in class_of.iter().copied().enumerate() {
        let level3 = obs
            .iter()
            .filter(|ob| ob.band == band)
            .map(|ob| {
                let f = radiation(latitude(band), ob.day - class_delta[class]) / f_max;
                ob.temp - class_amp[class] * f.max(0.0).powf(0.25)
            })
            .sum::<f64>()
            / obs.iter().filter(|ob| ob.band == band).count() as f64;
        for ob in obs.iter().filter(|ob| ob.band == band) {
            let f = radiation(latitude(band), ob.day - class_delta[class]) / f_max;
            let r = ob.temp - (class_amp[class] * f.max(0.0).powf(0.25) + level3);
            rss3 += r * r;
        }
    }
    let var3 = rss3 / n;

    // **The price, the critic's.** `b` is half a bit a parameter, the polar bands leave the score, and the class key pays
    // for the split that says which bands are one class.
    let b = 0.5 * n.log2();
    // **The price is charged on what the code fits.** `M2` fits `A`, `Δ` and `B` on all eighteen bands - `54` parameters -
    // and the residuals of all eighteen are in the entropy, so all eighteen are charged. Dropping the four polar bands from
    // the score while they stay in the fit would have been a cheaper price for the same model. That the lag is not
    // identifiable up there is a measured note about the lag and not an exemption from the price.
    let polar = [0usize, 1, 16, 17];
    let v1 = 1.0f64;
    let v2 = (3 * L) as f64;
    let assignment = 18.0f64;
    let v3 = 2.0 * 2.0 + 18.0;
    let split_cost = (0..6).map(|k| (18.0 - k as f64) / (k as f64 + 1.0)).map(|v| v.ln() / 2.0f64.ln()).sum::<f64>();
    let _ = assignment;
    let j1 = b * v1 + n * entropy(var1);
    let j2 = b * v2 + n * entropy(var2);
    let j3 = b * v3 + split_cost + n * entropy(var3);

    println!("M1|V {v1:.0}|H {:.5}|J {j1:.1}|one mean|measured", entropy(var1));
    println!("M2|V {v2:.0}|H {:.5}|J {j2:.1}|A and the lag a band, B a band, p 0.25|measured", entropy(var2));
    println!("M3|V {v3:.0}|split {split_cost:.2}|H {:.5}|J {j3:.1}|A and the lag a class, B a band|measured", entropy(var3));
    println!(
        "PRICE|b {b:.4}|N {n:.0}|bands scored {L}|M2 parameters {v2:.0}|polar bands {polar:?} are in the fit and in the price|measured"
    );

    // **Claim 1**: the lag on land, pinned exponent, over the scored bands.
    let land: Vec<usize> = (0..L).filter(|band| !polar.contains(band) && !sea(*band)).collect();
    let mean_land = land.iter().map(|band| d_of[*band]).sum::<f64>() / land.len() as f64;
    println!(
        "LAG|land mean {mean_land:.2} days|bands {}|per band {:?}|threshold 16.1 +- 2|the polar bands are not in this note because a lag is not identifiable there|measured",
        land.len(),
        land.iter().map(|band| format!("{:.1}", d_of[*band])).collect::<Vec<_>>()
    );

    // **Claim 2**: the recovered classes against the planted mask.
    let agree = (0..L).filter(|band| (class_of[*band] == 0) == !sea(*band)).count();
    println!(
        "CLASSES|class 0 {:?}|class 1 {:?}|delta {:.2} and {:.2}|amp {:.4} and {:.4}|agreement {agree} of {L}|threshold 16|measured",
        (0..L).filter(|b| class_of[*b] == 0).collect::<Vec<_>>(),
        (0..L).filter(|b| class_of[*b] == 1).collect::<Vec<_>>(),
        class_delta[0],
        class_delta[1],
        class_amp[0],
        class_amp[1]
    );

    // **Claim 3**: the class key's price against the law a band.
    // **Choosing the model is part of the model.** The run settles on one of `M1`, `M2` and `M3`, and the one it settles
    // on has to say which - `log2 3 = 1.58` bits. Without it the line reads as "M3 is the model", which is a choice made
    // for free; the margin between `M2` and `M3` does not move, the price of the answer does.
    let choice = 3f64.log2();
    let settled = if j3 < j2 { j3 } else { j2 };
    println!("CHOICE|models 3|bits {choice:.2}|paid by the settled model|J settled {:.1}|measured", settled + choice);
    let margin = j2 - j3;
    // **What the class key saves and what it pays.** It saves `b·(V2 - V3)` in parameters and pays `log2 C(18,6)` for
    // saying which bands are one class, so the model term is the saving less the split, and the break-even is where the
    // data term reaches it.
    let saved = b * (v2 - v3);
    let model_term = saved - split_cost;
    let break_even = if entropy(var3) > entropy(var2) {
        model_term / (entropy(var3) - entropy(var2))
    } else {
        f64::INFINITY
    };
    println!(
        "CLAIM3|J2 {j2:.1}|J3 {j3:.1}|margin {margin:.1}|choice {choice:.2}|margin after choice {:.1}|saved {saved:.2}|split {split_cost:.2}|model term {model_term:.2}|data term {:.1}|break even N {break_even:.0}|cheaper {}|measured",
        margin - choice,
        n * (entropy(var3) - entropy(var2)),
        j3 < j2
    );

    // **The accept rule is `J`, and it is the same rule the toys use.** The tree stands on the law a band and takes the
    // split only when the total price falls: the parameters the split saves, less what the split costs to describe, against
    // what the shared amplitude costs in the data. A rule that watches `H` alone cannot see the parameter saving, and a
    // rule that watches the parameter saving alone cannot see the data.
    let accept = j3 < j2;
    let settled = if accept { "M3" } else { "M2" };
    let settled_j = if accept { j3 } else { j2 };
    println!(
        "ACCEPT|split {}|settled {settled}|J {settled_j:.1}|margin {:.1}|rule J falls|measured",
        if accept { "taken" } else { "refused" },
        j2 - j3
    );

    // **The deciding experiment**: the free exponent, and the lags it returns.
    let mean_free_land = land.iter().map(|band| d_free[*band]).sum::<f64>() / land.len() as f64;
    println!(
        "DECIDE|p pinned 0.25|land lag {mean_land:.2}|p free {free_p:.2}|land lag free {mean_free_land:.2}|H free {:.5}|J free {:.1}|measured",
        entropy(var_free),
        b * (v2 + 1.0) + n * entropy(var_free)
    );
    ExitCode::SUCCESS
}

#[allow(dead_code)]
fn debug_band(obs: &[Obs], band: usize, f_max: f64) {
    for d in [0.0, 6.0, 12.0, 12.43, 18.0, 24.0, 48.0, 71.0] {
        let (a, b, var) = fit_band_at(obs, band, f_max, d, 0.25);
        println!("DBG|band {band}|delta {d}|a {a:.4}|b {b:.4}|var {var:.6}");
    }
}
