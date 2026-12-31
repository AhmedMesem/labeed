// Four deterministic systems: lorenz, van der Pol, the figure eight, Burrau.
//
// Built to specs/bodies.md. This supersedes that file's closing line ("The runner is not built").
//
// Every step is taken by the halving loop in `step`: it refines until the full step and two half
// steps agree to `1e-10` AND, for the Hamiltonian systems, until the local energy drift over the
// grid step is at or below `1e-12` relative. Both conditions are applied on both branches; the
// energy condition is only meaningful where an energy exists. A step that reaches the refinement
// cap without satisfying them is counted and printed, so a run that fails says so.
//
// No dependencies. Run: rustc -O bodies.rs && ./bodies

use std::f64::consts::PI;

const H: f64 = 0.01;
const TRANSIENT: f64 = 40.0;
const NSAMP: usize = 18_000;
const TOL: f64 = 1e-10;
const E_TOL: f64 = 1e-12;
const CAP: usize = 4096;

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
                out[2 * i + 1] = y[7 + 2 * i];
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

/// one grid step of h: halve until full and two half steps agree to `tol`
/// and, when `e_tol` is Some, until the local energy drift over this step is at or below it.
/// returns (state at the end of the step, substeps used, hit the cap)
fn step(name: &str, b: &Body, y: &[f64], h: f64, tol: f64, e_tol: Option<f64>) -> (Vec<f64>, usize, bool) {
    let e_before = e_tol.map(|_| energy(b, y));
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
        let eok = match (e_tol, e_before) {
            (Some(t), Some(e0)) => {
                let e1 = energy(b, &big);
                ((e1 - e0) / e0.abs().max(1e-300)).abs() <= t
            }
            _ => true,
        };
        if err / scale <= tol && eok {
            return (big, n, false);
        }
        if n >= CAP {
            return (big, n, true);
        }
        n *= 2;
    }
}

struct Path {
    series: Vec<f64>,
    max_sub: usize,
    capped: usize,
    worst_local_de: f64,
}

fn integrate(name: &str, b: &Body, y0: &[f64], nsteps: usize) -> Path {
    let ham = name != "lorenz" && name != "vanderpol";
    let e_tol = if ham { Some(E_TOL) } else { None };
    let mut y = y0.to_vec();
    let mut max_sub = 1usize;
    let mut capped = 0usize;
    let mut worst = 0.0f64;
    let advance = |y: &Vec<f64>, max_sub: &mut usize, capped: &mut usize, worst: &mut f64| -> Vec<f64> {
        let e_before = if ham { Some(energy(b, y)) } else { None };
        let (yn, n, cap) = step(name, b, y, H, TOL, e_tol);
        *max_sub = (*max_sub).max(n);
        if cap {
            *capped += 1;
        }
        if let Some(e0) = e_before {
            let e1 = energy(b, &yn);
            *worst = (*worst).max(((e1 - e0) / e0.abs().max(1e-300)).abs());
        }
        yn
    };
    let nt = (TRANSIENT / H).round() as usize;
    for _ in 0..nt {
        y = advance(&y, &mut max_sub, &mut capped, &mut worst);
    }
    let mut series = Vec::with_capacity(nsteps + 1);
    series.push(y[0]);
    for _ in 0..nsteps {
        y = advance(&y, &mut max_sub, &mut capped, &mut worst);
        series.push(y[0]);
    }
    Path { series, max_sub, capped, worst_local_de: worst }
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
            p *= 1.0 - k * hh;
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

fn benettin(name: &str, b: &Body, y0: &[f64]) -> f64 {
    // **The separation is started at the constant this document names.** It was `1e-6` while `specs/bodies.md` said
    // `1e-8` and recorded `lambda = 0.8501`, which is the value at `1e-8`: the run that produced the recorded number
    // was not the run this code makes. Measured on lorenz, `1e-6` gives `0.8511` and `1e-8` gives `0.8501`.
    let delta0 = 1e-8;
    let mut y = y0.to_vec();
    let mut d = y0.to_vec();
    d[0] += delta0;
    let seg = 10.0;
    let nseg = 20usize;
    let mut tot = 0.0;
    for _ in 0..nseg {
        let steps = (seg / 0.002) as usize;
        for _ in 0..steps {
            y = rk4(name, b, &y, 0.002);
            d = rk4(name, b, &d, 0.002);
        }
        let mut s = 0.0;
        for i in 0..y.len() {
            let dd = d[i] - y[i];
            s += dd * dd;
        }
        let sep = s.sqrt();
        if sep > 0.0 {
            tot += (sep / delta0).ln();
            let f = delta0 / sep;
            for i in 0..y.len() {
                d[i] = y[i] + (d[i] - y[i]) * f;
            }
        }
    }
    tot / (seg * nseg as f64)
}

/// **When a separation of `delta0` reaches one.** The crossing was looked for inside the Benettin loop, and that loop
/// renormalises the separation back to `delta0` at the end of every ten-unit segment: it can never reach one, so `t_div`
/// printed `none` for every system at every `delta0`. The crossing needs the separation left alone, so it is its own
/// pass, over the same 200 units and the same `dt` the exponent is measured at.
fn divergence_time(name: &str, b: &Body, y0: &[f64], delta0: f64) -> Option<f64> {
    let mut y = y0.to_vec();
    let mut d = y0.to_vec();
    d[0] += delta0;
    let dt = 0.002;
    let mut t = 0.0;
    while t < 200.0 {
        y = rk4(name, b, &y, dt);
        d = rk4(name, b, &d, dt);
        t += dt;
        let mut s = 0.0;
        for i in 0..y.len() {
            let dd = d[i] - y[i];
            s += dd * dd;
        }
        if s.sqrt() > 1.0 {
            return Some(t);
        }
    }
    None
}

fn lambda_data(y: &[f64], m: usize, exclude: usize) -> (f64, usize) {
    let n = y.len() - m + 1;
    let idx: Vec<usize> = (0..n).collect();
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
    let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
    for (t, d) in div.iter().enumerate().take(maxt) {
        let tt = t as f64 * H;
        if !d.is_finite() || tt < 0.5 || tt > 5.0 {
            continue;
        }
        sx += tt;
        sy += *d;
        sxx += tt * tt;
        sxy += tt * *d;
        cnt += 1;
    }
    let den = cnt as f64 * sxx - sx * sx;
    ((cnt as f64 * sxy - sx * sy) / den, cnt)
}

fn fig8_ic() -> Vec<f64> {
    let x = 0.97000436;
    let yv = -0.24308753;
    let vx = 0.4662036850;
    let vy = 0.4323657300;
    vec![x, yv, -x, -yv, 0.0, 0.0, vx, vy, vx, vy, -2.0 * vx, -2.0 * vy]
}

fn burrau_ic() -> Vec<f64> {
    vec![1.0, 3.0, -2.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

fn acf1_raw(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..y.len() {
        let a = y[i] - mean;
        den += a * a;
        if i + 1 < y.len() {
            num += a * (y[i + 1] - mean);
        }
    }
    num / den
}

fn main() {
    let systems: [(&str, Body, Vec<f64>, bool); 4] = [
        ("lorenz", Body { m: [0.0; 3] }, vec![1.0, 1.0, 1.0], false),
        ("vanderpol", Body { m: [0.0; 3] }, vec![2.0, 0.0], false),
        ("figure8", Body { m: [1.0, 1.0, 1.0] }, fig8_ic(), true),
        ("burrau", Body { m: [3.0, 4.0, 5.0] }, burrau_ic(), true),
    ];
    println!("# systems");
    println!("system,N,phi,resid_var,acf1,sigma_phi_hat,J_C,J_RW,verdict,lambda,t_div,lambda_data,traj_bits_180,worst_local_dE,max_substeps,capped_steps");
    for (name, b, y0, _ham) in systems.iter() {
        let p = integrate(name, b, y0, NSAMP);
        let y = &p.series;
        let t = (0.7 * y.len() as f64) as usize;
        let f = fit(y, t);
        let jc = f.nll_c / 2f64.ln() + 0.5 * (t as f64).log2();
        let jrw = f.nll_rw / 2f64.ln() + 1.0 * (t as f64).log2();
        let v = if jrw < jc { "RW" } else { "C" };
        let lam = benettin(name, b, y0);
        let tdiv = divergence_time(name, b, y0, 1e-8);
        let (ld, _) = lambda_data(y, 10, 500);
        let bits = 180.0 * ld / 2f64.ln();
        println!(
            "{},{},{:.5},{:.6e},{:+.4},{},{:.1},{:.1},{},{:.4},{},{:.4},{:.1},{:.2e},{},{}",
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
            p.worst_local_de,
            p.max_sub,
            p.capped
        );
    }
    println!("# windows");
    println!("label,J_C,J_RW,verdict,margin_bits,max_substeps,capped_steps");
    let b3 = Body { m: [3.0, 4.0, 5.0] };
    let f8b = Body { m: [1.0, 1.0, 1.0] };
    for (label, name, body, ic, n) in [
        ("burrau_encounter_40_63.75", "burrau", b3, burrau_ic(), 2375usize),
        ("burrau_40_100", "burrau", b3, burrau_ic(), 6000usize),
        ("figure8_20_periods", "figure8", f8b, fig8_ic(), 12_651usize),
    ] {
        let p = integrate(name, &body, &ic, n);
        let (jc, jrw, v) = verdict_row(&p.series);
        println!(
            "{},{:.1},{:.1},{},{:.1},{},{}",
            label,
            jc,
            jrw,
            v,
            (jrw - jc).abs(),
            p.max_sub,
            p.capped
        );
    }
    println!("# sampling rate: phi = 1 - c*h^2");
    println!("system,h,acf1,(1-acf1)/h^2");
    for name in ["lorenz", "vanderpol"] {
        let (body, ic) = match name {
            "lorenz" => (Body { m: [0.0; 3] }, vec![1.0, 1.0, 1.0]),
            _ => (Body { m: [0.0; 3] }, vec![2.0, 0.0]),
        };
        for h in [0.01, 0.005, 0.002] {
            let mut y = ic.clone();
            let mut series = Vec::new();
            let n = (60.0 / h) as usize;
            for _ in 0..n {
                let (yn, _, _) = step(name, &body, &y, h, TOL, None);
                y = yn;
                series.push(y[0]);
            }
            let a = acf1_raw(&series);
            println!("{},{},{:.6},{:.3}", name, h, a, (1.0 - a) / (h * h));
        }
    }
}
