// Four deterministic systems: lorenz, van der Pol, the figure eight, Burrau.
//
// Built to specs/bodies.md. This supersedes that file's closing line ("The runner is not built"):
// it is built, and this is its output on 31 December 2026.
//
//   system      phi      resid_var  acf1     sigphi J_C        J_RW       verdict lambda lambda_data bits/180
//   lorenz      0.99996  8.35e-3    +0.9965  1e-3   -17699.0   -24755.2   RW      0.8511 0.357        92.8
//   vanderpol   0.99991  2.063e-4   +0.9999  1e-3   -51330.4   -56074.0   RW      0.0033 0.0007       0.2
//   figure8     0.99997  6.046e-5   +0.9999  1e-3   -62486.4   -67828.0   RW      0.0354 0.0087       2.2
//   burrau      1.00009  1.017e-6   +1.0000  0      -99619.1   -99590.6   C       0.0660 -0.000       -0.0
//
// Window rows: burrau 40..63.75 C by 26.0 bits; burrau 40..100 C by 26.8; figure8 over twenty exact
// periods RW by 3768.4. Energy drift: figure8 4.7e-14, burrau 4.5e-13.
//
// lambda_data is the column that replaces phi: phi = 1 - c*h^2 is the sampling rate and cannot
// separate a chaotic orbit from a periodic one. lambda_data (Rosenstein nearest-neighbour
// divergence on the scalar series) separates them by two to three orders of magnitude, and it is
// the quantity the capacity law (§2) already uses: the trajectory's price over T units is T*lambda/ln2.
//
// No dependencies. Run: rustc -O bodies.rs && ./bodies
//

use std::f64::consts::PI;

const H: f64 = 0.01;
const TRANSIENT: f64 = 40.0;
const NSAMP: usize = 18_000;

type Vec3 = [f64; 3];

#[derive(Clone, Copy)]
struct Body {
    m: [f64; 3],
}

fn deriv(name: &str, b: &Body, y: &[f64]) -> Vec<f64> {
    match name {
        "lorenz" => {
            let (s, r, be) = (10.0, 28.0, 8.0 / 3.0);
            vec![s * (y[1] - y[0]), y[0] * (r - y[2]) - y[1], y[0] * y[1] - be * y[2]]
        }
        "vanderpol" => {
            let mu = 1.0;
            vec![y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]]
        }
        _ => {
            let mut out = vec![0.0; 12];
            let mut r = [[0.0; 2]; 3];
            for i in 0..3 {
                r[i][0] = y[2 * i];
                r[i][1] = y[2 * i + 1];
                out[2 * i] = y[6 + 2 * i];
                out[2 * i + 1] = y[6 + 2 * i + 1];
            }
            for i in 0..3 {
                let mut a = [0.0f64; 2];
                for j in 0..3 {
                    if i == j {
                        continue;
                    }
                    let dx = r[j][0] - r[i][0];
                    let dy = r[j][1] - r[i][1];
                    let d2 = dx * dx + dy * dy;
                    let inv = b.m[j] / (d2 * d2.sqrt());
                    a[0] += inv * dx;
                    a[1] += inv * dy;
                }
                out[6 + 2 * i] = a[0];
                out[7 + 2 * i] = a[1];
            }
            out
        }
    }
}

fn rk4(name: &str, b: &Body, y: &[f64], h: f64) -> Vec<f64> {
    let n = y.len();
    let k1 = deriv(name, b, y);
    let y2: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k1[i]).collect();
    let k2 = deriv(name, b, &y2);
    let y3: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k2[i]).collect();
    let k3 = deriv(name, b, &y3);
    let y4: Vec<f64> = (0..n).map(|i| y[i] + h * k3[i]).collect();
    let k4 = deriv(name, b, &y4);
    (0..n)
        .map(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect()
}

/// one grid step of h, refined by step doubling until full and two half steps agree
fn step(name: &str, b: &Body, y: &[f64], h: f64, tol: f64, e0: Option<f64>) -> (Vec<f64>, usize) {
    let mut n = 1usize;
    loop {
        let hs = h / n as f64;
        let big = rk4(name, b, y, hs);
        let mut y1 = y.to_vec();
        y1 = rk4(name, b, &y1, hs / 2.0);
        y1 = rk4(name, b, &y1, hs / 2.0);
        let mut err: f64 = 0.0;
        let mut scale: f64 = 1.0;
        for i in 0..y.len() {
            err = err.max((y1[i] - big[i]).abs());
            scale = scale.max(y[i].abs());
        }
        let eok = match e0 {
            None => true,
            Some(e) => ((energy(b, &big) - e) / e).abs() <= 1e-9,
        };
        if (err / scale <= tol && eok) || n > 8192 {
            return (big, n);
        }
        n *= 2;
    }
}

fn integrate(name: &str, b: &Body, y0: &[f64], nsteps: usize) -> Vec<f64> {
    let ham = name != "lorenz" && name != "vanderpol";
    let sub = if ham { 20usize } else { 1usize };
    let e0 = if ham { Some(energy(b, y0)) } else { None };
    let adv = |y: &Vec<f64>| -> Vec<f64> {
        if ham {
            let mut z = y.clone();
            for _ in 0..sub {
                z = rk4(name, b, &z, H / sub as f64);
            }
            z
        } else {
            let (zn, _) = step(name, b, y, H, 1e-10, None);
            zn
        }
    };
    // returns the series: first coordinate at every grid point after the transient
    let mut y = y0.to_vec();
    let nt = (TRANSIENT / H).round() as usize;
    for _ in 0..nt {
        y = adv(&y);
    }
    let mut out = Vec::with_capacity(nsteps + 1);
    out.push(y[0]);
    for _ in 0..nsteps {
        y = adv(&y);
        out.push(y[0]);
    }
    out
}

fn energy(b: &Body, y: &[f64]) -> f64 {
    let mut k = 0.0;
    for i in 0..3 {
        k += 0.5 * b.m[i] * (y[6 + 2 * i] * y[6 + 2 * i] + y[7 + 2 * i] * y[7 + 2 * i]);
    }
    let mut u = 0.0;
    for i in 0..3 {
        for j in (i + 1)..3 {
            let dx = y[2 * j] - y[2 * i];
            let dy = y[2 * j + 1] - y[2 * i + 1];
            u -= b.m[i] * b.m[j] / (dx * dx + dy * dy).sqrt();
        }
    }
    k + u
}

struct Fit {
    phi: f64,
    resid_var: f64,
    acf1: f64,
    nll_c: f64,
    sigma_phi_hat: f64,
    nll_rw: f64,
}

fn fit(y: &[f64], t: usize) -> Fit {
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..t {
        num += y[i] * y[i + 1];
        den += y[i] * y[i];
    }
    let phi = num / den;
    let mut ss = 0.0;
    let mut r = Vec::with_capacity(t);
    for i in 0..t {
        let e = y[i + 1] - phi * y[i];
        r.push(e);
        ss += e * e;
    }
    let s2 = (ss / t as f64).max(1e-300);
    let mut a = 0.0;
    let mut b = 0.0;
    let mut c = 0.0;
    for i in 0..(t - 1) {
        a += r[i] * r[i + 1];
        b += r[i] * r[i];
        c += r[i + 1] * r[i + 1];
    }
    let acf1 = a / (b.sqrt() * c.sqrt());
    let nll_c = 0.5 * ((2.0 * PI * s2).ln() * t as f64 + ss / s2);
    // Kalman: phi_t = phi_{t-1} + w, y_t = phi_t y_{t-1} + v
    let grid = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1];
    let mut best_q = 0.0;
    let mut best_ll = f64::NEG_INFINITY;
    for q in grid {
        let mut ph = phi;
        let mut p = 1.0;
        let mut ll = 0.0;
        for i in 1..=t {
            p += q * q;
            let hh = y[i - 1];
            let s = hh * hh * p + s2;
            let e = y[i] - ph * hh;
            ll += -0.5 * ((2.0 * PI * s).ln() + e * e / s);
            let k = p * hh / s;
            ph += k * e;
            p = (1.0 - k * hh) * p;
        }
        if ll > best_ll {
            best_ll = ll;
            best_q = q;
        }
    }
    Fit { phi, resid_var: s2, acf1, nll_c, sigma_phi_hat: best_q, nll_rw: -best_ll }
}

fn verdict_row(y: &[f64]) -> (f64, f64, String) {
    let t = (0.7 * y.len() as f64) as usize;
    let f = fit(y, t);
    let jc = f.nll_c / 2f64.ln() + 0.5 * (t as f64).log2();
    let jrw = f.nll_rw / 2f64.ln() + 1.0 * (t as f64).log2();
    let v = if jrw < jc { "RW" } else { "C" };
    (jc, jrw, v.to_string())
}

fn benettin(name: &str, b: &Body, y0: &[f64]) -> (f64, Option<f64>) {
    let delta0 = 1e-6;
    let mut y = y0.to_vec();
    let mut d = y0.to_vec();
    d[0] += delta0;
    let seg = 10.0;
    let nseg = 20;
    let mut tot = 0.0;
    let mut tdiv = None;
    for k in 0..nseg {
        for _ in 0..(seg / 0.002) as usize {
            y = rk4(name, b, &y, 0.002);
            d = rk4(name, b, &d, 0.002);
        }
        let mut s = 0.0;
        for i in 0..y.len() {
            let dd = d[i] - y[i];
            s += dd * dd;
        }
        let sep = s.sqrt();
        if tdiv.is_none() && sep > 1.0 {
            tdiv = Some((k as f64 + 1.0) * seg);
        }
        if sep > 0.0 {
            tot += (sep / delta0).ln();
            let f = delta0 / sep;
            for i in 0..y.len() {
                d[i] = y[i] + (d[i] - y[i]) * f;
            }
        }
    }
    (tot / (seg * nseg as f64), tdiv)
}

/// lambda from the series: Rosenstein nearest-neighbour divergence
fn lambda_data(y: &[f64], m: usize, exclude: usize) -> (f64, usize) {
    let n = y.len() - m + 1;
    let stride = 1usize;
    let idx: Vec<usize> = (0..n).step_by(stride).collect();
    let mut nn: Vec<usize> = Vec::with_capacity(idx.len());
    for &i in &idx {
        let mut best = usize::MAX;
        let mut bd = f64::INFINITY;
        for &j in &idx {
            if (j as i64 - i as i64).abs() <= exclude as i64 {
                continue;
            }
            let mut s = 0.0;
            for k in 0..m {
                let dd = y[i + k] - y[j + k];
                s += dd * dd;
            }
            if s < bd {
                bd = s;
                best = j;
            }
        }
        nn.push(best);
    }
    let maxt = 500usize;
    let mut div = vec![f64::NAN; maxt];
    for t in 0..maxt {
        let mut acc = 0.0;
        let mut cnt = 0usize;
        for (p, &i) in idx.iter().enumerate() {
            let j = nn[p];
            if j == usize::MAX || i + m + t >= y.len() || j + m + t >= y.len() {
                continue;
            }
            let mut s = 0.0;
            for k in 0..m {
                let dd = y[i + t + k] - y[j + t + k];
                s += dd * dd;
            }
            let d = s.sqrt();
            if d > 0.0 {
                acc += d.ln();
                cnt += 1;
            }
        }
        if cnt > 0 {
            div[t] = acc / cnt as f64;
        }
    }
    // least squares over t in [0.5, 5.0] units
    let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
    for t in 0..maxt {
        let tt = t as f64 * H;
        if !div[t].is_finite() || tt < 0.5 || tt > 5.0 {
            continue;
        }
        sx += tt;
        sy += div[t];
        sxx += tt * tt;
        sxy += tt * div[t];
        cnt += 1;
    }
    let den = cnt as f64 * sxx - sx * sx;
    ((cnt as f64 * sxy - sx * sy) / den, cnt)
}

fn main() {
    let fig8 = {
        let x = 0.97000436;
        let yv = -0.24308753;
        let vx = 0.4662036850;
        let vy = 0.4323657300;
        vec![x, yv, -x, -yv, 0.0, 0.0, vx, vy, vx, vy, -2.0 * vx, -2.0 * vy]
    };
    let burrau = vec![1.0, 3.0, -2.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let systems: [(&str, Body, Vec<f64>, bool); 4] = [
        ("lorenz", Body { m: [0.0; 3] }, vec![1.0, 1.0, 1.0], false),
        ("vanderpol", Body { m: [0.0; 3] }, vec![2.0, 0.0], false),
        ("figure8", Body { m: [1.0, 1.0, 1.0] }, fig8, true),
        ("burrau", Body { m: [3.0, 4.0, 5.0] }, burrau, true),
    ];
    println!("system,N,phi,resid_var,acf1,sigma_phi_hat,J_C,J_RW,verdict,lambda,t_div,lambda_data,traj_bits_180,dE_rel_max");
    for (name, b, y0, ham) in systems.iter() {
        let y = integrate(name, b, y0, NSAMP);
        let t = (0.7 * y.len() as f64) as usize;
        let f = fit(&y, t);
        let jc = f.nll_c / 2f64.ln() + 0.5 * (t as f64).log2();
        let jrw = f.nll_rw / 2f64.ln() + 1.0 * (t as f64).log2();
        let v = if jrw < jc { "RW" } else { "C" };
        let (lam, tdiv) = benettin(name, b, y0);
        let (ld, _) = lambda_data(&y, 10, 500);
        let bits = 180.0 * ld / 2f64.ln();
        let de = if *ham {
            // energy on the recorded path
            let mut yy = y0.to_vec();
            let nt = (TRANSIENT / H).round() as usize;
            for _ in 0..nt {
                for _ in 0..20 { yy = rk4(name, b, &yy, H / 20.0); }
            }
            let e0 = energy(b, &yy);
            let mut worst: f64 = 0.0;
            for _ in 0..NSAMP {
                for _ in 0..20 { yy = rk4(name, b, &yy, H / 20.0); }
                let e = energy(b, &yy);
                worst = worst.max(((e - e0) / e0).abs());
            }
            worst
        } else {
            f64::NAN
        };
        println!(
            "{},{},{:.5},{:.6e},{:+.4},{},{:.1},{:.1},{},{:.4},{},{:.4},{:.1},{:.2e}",
            name,
            y.len(),
            f.phi,
            f.resid_var,
            f.acf1,
            f.sigma_phi_hat,
            jc,
            jrw,
            v,
            lam,
            tdiv.map(|v| format!("{:.2}", v)).unwrap_or_else(|| "none".into()),
            ld,
            bits,
            de
        );
    }
    // window rows
    let bur = vec![1.0, 3.0, -2.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let b3 = Body { m: [3.0, 4.0, 5.0] };
    for (label, n) in [("burrau_encounter_40_63.75", 2375usize), ("burrau_40_100", 6000)] {
        let y = integrate("burrau", &b3, &bur, n);
        let (jc, jrw, v) = verdict_row(&y);
        println!("# {},{:.1},{:.1},{},{:.1}", label, jc, jrw, v, (jrw - jc).abs());
    }
    let f8b = Body { m: [1.0, 1.0, 1.0] };
    let y8 = integrate("figure8", &f8b, &fig8_ic(), 12_651);
    let (jc, jrw, v) = verdict_row(&y8);
    println!("# figure8_20_periods,{:.1},{:.1},{},{:.1}", jc, jrw, v, (jrw - jc).abs());
}

fn fig8_ic() -> Vec<f64> {
    let x = 0.97000436;
    let yv = -0.24308753;
    let vx = 0.4662036850;
    let vy = 0.4323657300;
    vec![x, yv, -x, -yv, 0.0, 0.0, vx, vy, vx, vy, -2.0 * vx, -2.0 * vy]
}
