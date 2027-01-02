//! **Where the 1.2 bits a weight goes: the scale, and what a finer one buys.**
//!
//! `grainfloor` measured the grain at 5.29 times the distortion floor at eight bits, which is 1.20 bits a
//! weight of headroom, and the quantiser it compared against (`step^2/12`) matched to within a percent - so the
//! implementation is what a per-tensor uniform scale should be, and the loss is in the shape of the quantiser.
//! The obvious suspect is the scale: one scale per tensor is set by the tensor's largest weight, and a
//! heavy-tailed tensor spends most of its range on a few tails and starves the bulk.
//!
//! This measures the cheap fix first. A scale per block of `BLOCK` weights costs four bytes a block - an `f32`
//! each - which is charged, and the question is whether the distortion it saves is worth the bytes it costs.
//! The store's length is what matters: the weights, the scales, the header, and then the Huffman code over the
//! whole file, because that is what `V` prices.

use std::process::ExitCode;

use labeed::int8::{huffman_encode, Int8Store};
use labeed::transformer::{Config, Net};

/// The bytes a grain's file spends before its first scale: the magic and three words.
const GRAIN_HEADER: usize = labeed::int8::INT8_MAGIC.len() + 24;

/// One tensor at a grain, with the scales it needs.
struct Grain {
    values: Vec<i8>,
    scales: Vec<f32>,
    block: usize,
}

impl Grain {
    /// **The file read back**, so a grain that does not decode to what it encoded is a red run and not a trade.
    fn decode(bytes: &[u8]) -> Option<Grain> {
        if bytes.len() < GRAIN_HEADER || &bytes[..labeed::int8::INT8_MAGIC.len()] != labeed::int8::INT8_MAGIC {
            return None;
        }
        let word = |at: usize| {
            let mut eight = [0u8; 8];
            eight.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(eight)
        };
        let block = word(labeed::int8::INT8_MAGIC.len()) as usize;
        let len = word(labeed::int8::INT8_MAGIC.len() + 8) as usize;
        let scales_len = word(labeed::int8::INT8_MAGIC.len() + 16) as usize;
        let mut at = GRAIN_HEADER;
        let mut scales = Vec::with_capacity(scales_len);
        for _ in 0..scales_len {
            let mut four = [0u8; 4];
            four.copy_from_slice(&bytes[at..at + 4]);
            scales.push(f32::from_le_bytes(four));
            at += 4;
        }
        let values = bytes[at..].iter().map(|byte| *byte as i8).collect::<Vec<i8>>();
        if values.len() != len {
            return None;
        }
        Some(Grain { values, scales, block })
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(GRAIN_HEADER + self.values.len() + 4 * self.scales.len());
        out.extend_from_slice(labeed::int8::INT8_MAGIC);
        out.extend_from_slice(&(self.block as u64).to_le_bytes());
        out.extend_from_slice(&(self.values.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.scales.len() as u64).to_le_bytes());
        for scale in &self.scales {
            out.extend_from_slice(&scale.to_le_bytes());
        }
        out.extend(self.values.iter().map(|value| *value as u8));
        out
    }

    /// **The bytes a whole model costs at this block size**, header, scales, weights, and the Huffman code over
    /// the lot - the packed length is what `V` prices when it is the smaller one.
    fn model(net: &Net, block: usize) -> (Grain, f64) {
        let mut values = Vec::new();
        let mut scales = Vec::new();
        let mut error = 0.0;
        let mut count = 0usize;
        for tensor in net.tensors() {
            let width = block.min(tensor.len()).max(1);
            for chunk in tensor.chunks(width) {
                let high = chunk.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let scale = if high == 0.0 { 1.0 } else { high / 127.0 };
                scales.push(scale as f32);
                let scale32 = scale as f32 as f64;
                for value in chunk {
                    let q = (value / scale32).round().clamp(-127.0, 127.0);
                    let back = q * scale32;
                    error += (value - back) * (value - back);
                    values.push(q as i8);
                    count += 1;
                }
            }
        }
        let grain = Grain { values, scales, block };
        (grain, error / count as f64)
    }
}

/// The error function, Abramowitz and Stegun 7.1.26 - enough for a compander and monotone, which is what
/// matters here.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    sign * y
}

/// Its inverse, by bisection on [`erf`]: exact enough that a store round-trips, and monotone by construction.
fn erfinv(y: f64) -> f64 {
    if y <= -1.0 {
        return -6.0;
    }
    if y >= 1.0 {
        return 6.0;
    }
    let (mut low, mut high) = (-6.0f64, 6.0f64);
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if erf(mid) < y {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// **The Panter-Dite compander for a Gaussian.** The distortion-optimal characteristic at high rate is
/// `y ∝ ∫ f(t)^(1/3) dt`; for `f` Gaussian that is `erf(x/(sigma·sqrt 6))` up to constants. Not the CDF, which
/// equalises probability per level and is a different objective.
fn compand(x: f64, sigma: f64) -> f64 {
    erf(x / (sigma * 6f64.sqrt()))
}

fn expand(y: f64, sigma: f64) -> f64 {
    erfinv(y) * sigma * 6f64.sqrt()
}

/// A model quantised through the compander at `bits`, with the indices it stores, the error it takes, and the
/// model it rebuilds - because the number that decides whether it is worth having is the code length of that
/// rebuilt model, not its distortion.
fn companded(net: &Net, bits: usize, sigma: f64) -> (Vec<i8>, Vec<f32>, f64, Net) {
    let levels = (1usize << bits) as f64;
    let mut values = Vec::new();
    let mut scales = Vec::new();
    let mut error = 0.0;
    let mut count = 0usize;
    let mut rebuilt = net.clone();
    let shapes: Vec<usize> = net.tensors().iter().map(|tensor| tensor.len()).collect();
    {
        let mut out = rebuilt.tensors_mut();
        for (at, tensor) in net.tensors().iter().enumerate() {
            let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            // The compander's sigma is tied to the tensor's range, not its variance: a Gaussian compander built
            // on the variance maps everything past 2.4 sigma to the top level, and the norm gains are thirty
            // sigma out.
            let spread = if high > 0.0 { high / 3.0 } else { sigma };
            scales.push(high as f32);
            for (i, value) in tensor.iter().enumerate() {
                let y = compand(*value, spread).clamp(-1.0, 1.0);
                let index = ((y + 1.0) / 2.0 * (levels - 1.0)).round().clamp(0.0, levels - 1.0);
                let back = expand(2.0 * index / (levels - 1.0) - 1.0, spread);
                error += (value - back) * (value - back);
                values.push((index as i32 - 128) as i8);
                out[at][i] = back;
                count += 1;
            }
        }
    }
    debug_assert_eq!(shapes.len(), rebuilt.tensors().len());
    (values, scales, error / count as f64, rebuilt)
}

fn main() -> ExitCode {
    let load = std::env::var("LOAD").unwrap_or_else(|_| "corpus/ckpt-a.txt".to_string());
    let net = match Net::load(&load).map(|(net, _step, _adam)| net) {
        Ok(net) => net,
        Err(error) => {
            eprintln!("cannot load {load}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let _cfg = Config::new(64, 2, 4, 256, 64);
    let mut variance_total = 0.0;
    let mut weights = 0usize;
    for tensor in net.tensors() {
        let mean = tensor.iter().sum::<f64>() / tensor.len() as f64;
        variance_total += tensor.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        weights += tensor.len();
    }
    let variance = variance_total / weights as f64;
    println!("MODEL|tensors {}|values {weights}|variance {variance:.12}|measured", net.tensors().len());

    // The current store, for the comparison: one scale a tensor, which is what `Int8Store` writes.
    let store = Int8Store::from_net(&net);
    let file = store.encode();
    let packed = huffman_encode(&file);
    let mut error = 0.0;
    let mut count = 0usize;
    for (before, after) in net.tensors().iter().zip(store.dequantize().iter()) {
        for (a, b) in before.iter().zip(after.iter()) {
            error += (a - b) * (a - b);
            count += 1;
        }
    }
    let measured = error / count as f64;
    let floor = variance * 2f64.powi(-16) * 2.0 * std::f64::consts::PI * std::f64::consts::E / 12.0;
    println!(
        "BLOCK|block tensor|scales {}|store {} bytes|packed {} bytes|distortion {measured:.12}|over floor {:.4}|measured",
        store.tensors.len(),
        file.len(),
        packed.len(),
        measured / floor
    );

    for bits in [8usize, 6] {
        let (values, scales, distortion, rebuilt) = companded(&net, bits, variance.sqrt());
        for tensor in net.tensors() {
            let mean = tensor.iter().sum::<f64>() / tensor.len() as f64;
            let spread = (tensor.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / tensor.len() as f64).sqrt();
            let high = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            eprintln!("tensor len {} spread {spread:.6} max {high:.6}", tensor.len());
        }
        let grain = Grain { values, scales, block: 0 };
        let encoded = grain.encode();
        let packed = huffman_encode(&encoded);
        let read = Grain::decode(&encoded).expect("the companded file this build wrote");
        assert_eq!(read.values, grain.values, "a companded store that does not decode to what it encoded");
        // **The number that decides it.** The rebuilt model's code length on the same held-out slice, and `J`
        // with the packed store as `V` - so the bytes the compander saves are set against the bits it costs.
        let eval = std::fs::read("corpus/held.txt").unwrap_or_default();
        let slice: usize = std::env::var("SLICE").ok().and_then(|v| v.parse().ok()).unwrap_or(8000);
        let eval = &eval[..slice.min(eval.len())];
        let (h, n) = labeed::transformer::price_text(&rebuilt, eval, labeed::transformer::Ablate::None);
        let n = labeed::transformer::positions(n);
        let v = 46 + packed.len();
        let j = h * n as f64 + 8.0 * v as f64;
        println!(
            "COMPAND|bits {bits}|scales {}|store {} bytes|packed {} bytes|distortion {distortion:.12}|over floor {:.4}|H {h:.6}|N {n}|V {v} bytes|J {j:.4}|measured",
            grain.scales.len(),
            encoded.len(),
            packed.len(),
            distortion / floor
        );
    }

    for block in [1usize, 8, 16, 32, 64, 128] {
        let (grain, distortion) = Grain::model(&net, block);
        let encoded = grain.encode();
        let read = Grain::decode(&encoded).expect("the file this build wrote");
        assert_eq!(read.values, grain.values, "a grain that does not decode to what it encoded");
        assert_eq!(read.scales, grain.scales, "a scale that does not read back");
        let packed = huffman_encode(&encoded);
        println!(
            "BLOCK|block {block}|scales {}|store {} bytes|packed {} bytes|distortion {distortion:.12}|over floor {:.4}|measured",
            grain.scales.len(),
            encoded.len(),
            packed.len(),
            distortion / floor
        );
    }
    ExitCode::SUCCESS
}
