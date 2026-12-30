# Which law a series is worth, and how often the rule gets it right

`src/bin/verdict.rs` is the reference. Run `cargo run --release --bin verdict`. Every number this file quotes comes from
that binary and from nothing else.

## The generator

Written in the binary, no dependency. `SplitMix64` from the seed fills four words; those are a `xoshiro256**`; a normal is
Box-Muller on two uniforms taken as `(next >> 11) + 1` over `2^53`, so a uniform is never zero and the logarithm is finite.

`seed = crc32(utf8("{shape}|{N}|{sigma}|{v}"))`, and the k-th sequence of a cell is seeded `seed ^ (k * 0x9E3779B97F4A7C15)`.

**This is the reference stream, and it is not numpy's.** The Python numbers in the specification were the ordering check,
not a bit-level target: the binary is what a reader reproduces.

## The grid

`shape` in {`rw`, `break`}, `N` in {1000, 10000}, `sigma` in {0.001, 0.005, 0.02, 0.1, 0.4, 1.0}, `v` in {0.0, 0.001,
0.003, 0.01, 0.03, 0.06, 0.1, 0.2}, 100 seeds a cell. The boundary table adds `N` in {300, 3000, 30000}, and the four cells
the boundary leans on are run at 1000 seeds.

## The draw order

1. `eps[t] = normal(0, sigma)` for every t.
2. `phi`: `rw` with `v > 0` is `0.5 + cumsum(normal(0, v))`; `rw` with `v == 0` is 0.5 throughout; `break` is 0.5, and
   `phi[N/2..] += v` when `v > 0`.
3. `phi = clip(phi, -0.99, 0.99)`.
4. `y[t] = phi[t] * y[t-1] + eps[t]`, from `y[-1] = 0`.

## The two laws

`T = int(0.7 * N)`. The constant law is one coefficient from the training run, `phi_hat = sum(y[t] y[t+1]) / sum(y[t]^2)`,
and `NLL_C = 0.5 * (log(2 pi s2) * T + sum(resid^2 / s2))` with `s2 = max(mean(resid^2), 1e-300)`. **The floor is
reported**: a cell that needed it has a constant law that fits exactly, and that is a boundary, not a result.

The moving law is a Kalman filter run once for each of eleven assumed steps,
`[0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1]`, each on its own and the best log-likelihood
taken. **The grid is the specification**: there is no continuous search, because the acceptance numbers were produced on
this grid.

`J_C = NLL_C / ln2 + 0.5 * log2(T)` and `J_RW = NLL_RW / ln2 + 1.0 * log2(T)`; the rule answers `J_RW < J_C`, the truth
is `v > 0`, and `match` is the share of seeds where the two agree.

## The boundary

The smallest `v` whose match is at least 0.9, straight-line in `log v` between the two points that straddle it. **Never
between `v = 0` and the first non-zero `v`**: if the first non-zero point already clears 0.9, that point is the boundary.

## What the numbers look like

`rw`, `N = 1000`, `sigma = 0.1`, across the `v` grid: 1.00, 0.00, 0.00, 0.17, 0.73, 0.72, 0.69, 0.76. `rw`, `N = 10000`,
same sigma: 1.00, 0.09, 0.74, 0.99, 0.86, 0.82. The Python reference for the same two rows was 100, 0, 0, 9, 76, 78, 67,
71 and 100, 4, 75, 100, 89, 82: the same shape and the same size, which is what the ordering check asks for.

The four cells at a thousand seeds: `rw 10000 v=0.003` 0.750000, `rw 10000 v=0.01` 0.990000, `rw 30000 v=0.001` 0.731000,
`rw 30000 v=0.003` 0.999000.
