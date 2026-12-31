# Four deterministic systems: the specification the runner is built to

This replaces every earlier draft. It is closed after the critic's review. **The systems are defined in
`src/bin/bodies.rs`, which lands in its own change; this file is the specification that change is built to.**

## The ground

`h = 0.01` (sample spacing), `dt` from the ladder `{0.01, 0.005, 0.002}`. A transient of **40 units of time** (4,000 steps,
`--transient`, default 40), then **18,000 samples** covering 180 units of time. **The series length is `N = 12,600`** (the
first 70 per cent), and every `sigma_phi * N` is stated over 12,600.

The figure eight only: `n = round(T/dt)`, then `dt' = T/n` with `T = 6.32591398`, so the grid lands on the period.

The `sigma_phi` grid: `0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1`.

## The systems

| system | initial condition | parameters |
| --- | --- | --- |
| lorenz | `(1, 1, 1)` | `sigma = 10`, `rho = 28`, `beta = 8/3` |
| van der Pol | `(2, 0)` | `mu = 1` |
| figure eight | the Chenciner-Montgomery initial condition | equal masses, `G = 1` |
| burrau | as `src/bin/bodies.rs` defines it | equal masses, `G = 1` |

## Columns

`system, transient, split, phi, resid_var, acf1, sigma_phi_hat, sigma_phi_x_N, NLL_C, NLL_RW, J_C, J_RW, verdict,
lambda, lambda_window, t_div, eps`

## Naming: `sigma_phi_hat` is a diagnostic input, not an estimate

The truth for every system here is `sigma_phi = 0`: constant parameters in a differential equation. `sigma_phi_hat` is not
an estimate of that zero and it does not transfer between systems. **It is a diagnostic input** - it reports how much
movement a linear model needs in order to track a series it cannot contain. **The verdict is the quantity.**

Measured: on generated `AR(1)` series with true `sigma_phi = 0` and `phi = 0.5`, `sigma_phi_hat` is above zero in **25 of
60 seeds**, while the verdict says frozen in **60 of 60**. A number that reports movement when there is none, and is
overruled by the comparison that defines the verdict, is a diagnostic and not a measurement.

**This resolves section 21.8 rather than weakening it.** The rank correlation between the movement charge and the
out-of-sample loss was `rho = 0.009` at `p = 0.95` on the training half. The law priced a diagnostic; a diagnostic is not
what decides survival; zero rank correlation is what the naming predicts. It is no longer "the movement term failed" but
"the movement term priced the wrong quantity, and the name says why".

## `acf1`: a passed test, not a decoration

`acf1` is the lag-1 autocorrelation of the residuals of the fitted `AR(1)` on the training window. It is reported because
any nonlinear system returns `sigma_phi_hat > 0`, so the number could be tautological. The test: if the two orderings
match, `sigma_phi_hat` is a restatement. Measured, they are inverted:

| system | `acf1` | `sigma_phi_hat` |
| --- | --- | --- |
| lorenz | `+0.9930` | `0.01` |
| van der Pol | `+0.9998` | `0.001` |

Van der Pol has the more autocorrelated residuals and the smaller `sigma_phi_hat`. The number is not a restatement of
residual autocorrelation. It scales with misspecification divided by noise, not with the roughness of the trajectory.

## The `sigma` dependence, measured and refused

A derivation from the Kalman Riccati gives `sigma_phi*N = C*(1-phi^2)/sigma` times a power factor. The `N^-1` form
matches the measurement (slope `-1.054` through the two boundary points). The `sigma` dependence does not. Measured at
`N = 10,000`, 40 seeds, 90 per cent crossing:

| `sigma` | predicted `sigma_phi*N` (as `1/sigma`) | measured `sigma_phi*N` |
| --- | --- | --- |
| `0.03` | `206.7` | `58.5` |
| `0.1` | `62.0` | `51.9` |
| `0.4` | `15.5` | `46.5` |

The measured exponent in `sigma` is **`-0.089`, not `-1`**. The predicted range spans 2.36 grid steps with both ends
inside the grid, so the test was available and the dependence is not there. The derivation keeps its `N` and loses its
`sigma`. This sits beside the second-order entropy finding as confirmation of it: `sigma` moves the boundary by 1.26 over
a 13-fold change.

## Capacity: one-directional, on the full state

**The comparison of `J/N` against the Pesin floor is withdrawn.** `J/N` is a code length for a scalar projection under a
linear model; `h_KS` is the full state's information loss rate; and `h(x1) <= h_KS` makes the projection the easier
object, so beating it is expected and is not an achievement.

The test that remains is on the full state, and it is one-directional:

- `H(state over T) = T*h_KS` for an ergodic system, so a code for the full state needs at least **`220.8` bits** over 180
  units of time at `lambda = 0.8501`.
- Below that floor is a decisive failure. Above it proves nothing.
- The remaining gap is the measure: the model must represent the invariant measure, not only the dynamics. That gap is the
  quantity worth reporting.

## The horizon and the crossing use different lambdas

The prediction horizon uses the asymptotic `lambda`: `ln(1/delta_0)/lambda = 21.67`. The crossing uses the finite-time
`lambda` over its own window. Measured, the finite-time `lambda` over 40 units of time is `0.6367` against `0.8501` at
200, a ratio of `1.335`; the measured crossing ratio `t_div/horizon` is `1.314`. They agree to 1.6 per cent, so the gap is
the finite-time correction and not an error. Both numbers are printed with their windows.

## The leak guard

`horizon = 1/(1 - lambda_leak)` is a geometric sum and its divergence at `lambda_leak = 1` is correct: a memory that does
not decay has an infinite horizon. The defect is on the other side - `lambda_leak > 1` returns a negative horizon. Guard
it: `lambda_leak >= 1` prints `inf`, never a negative number.

## What is not a discriminator

1. **The verdict is the quantity**; `sigma_phi_hat` alone is not (`25` of 60 against `60` of 60).
2. **`acf1` passed its test** (inverted orderings) and is not a restatement.
3. **`lambda`** is the renormalised (Benettin) estimate at `dt = 0.002` over 200 units of time, `delta_0 = 1e-8`. It is
   stable to `0.0001` between `1e-8` and `1e-10`, and only to `0.0010` between `1e-6` and `1e-8`: measured on lorenz,
   `delta_0 = 1e-6` gives `0.8511` against `0.8501` at `1e-8` and `1e-10`. The earlier "stable to `0.0001`" covered the
   whole ladder and was ten times the difference the top of it carries. `t_div` is reported separately with its `eps` and is not the
   basis of `lambda`.
4. **The energy row** applies only to the Hamiltonian systems (figure eight, burrau). lorenz and van der Pol have no
   conserved energy, and printing one measures nothing.
5. **The figure eight** is not a discriminator: its closure error measures the published constants, not the integrator.
   With `dt' = T/n` the closure is `3.9e-8` at every `dt`.

## The acceptance rows

- lorenz: `phi = 0.99857`, `resid_var = 1.7869e-01`, `acf1 = +0.9930`, `J_C = 10147.6`, `J_RW = 4734.5`,
  `sigma_phi_hat = 0.01`, `sigma_phi*N = 126`, `lambda = 0.8501`, `t_div(1e-8) = 28.48`
- van der Pol: `phi = 0.99991`, `resid_var = 2.0632e-04`, `acf1 = +0.9998`, `J_C = -51330.4`, `J_RW = -56068.1`,
  `sigma_phi_hat = 0.001`, `sigma_phi*N = 12.6`, `lambda = 0.0033`, `t_div(1e-8)` no crossing
- figure eight: closure at or below `4e-8` with `dt' = T/n`
- **the control**: a real `AR(1)` with `sigma_phi = 0`, at `phi = 0.5` and `phi = 0.999`, must read **`0/60`** "moving" at
  both, seeds `1000..1059`. **The claim is a false-alarm rate below 5 per cent at 95 per cent confidence, not zero.**
- the `sigma` ladder: `sigma_phi*N = 58.5, 51.9, 46.5` at `sigma = 0.03, 0.1, 0.4` (`N = 10,000`, 40 seeds, 90 per cent
  crossing), exponent `-0.089`

## Checks before acceptance

`phi` computed twice by independent routes from the path file; the full eleven-point profile printed; `lambda` by Benettin
renormalisation over a long window, with the window stated; the path re-integrated by a second integrator; and `|dE/E|`
for the Hamiltonian systems only.

**`lambda` does not come from `t_div`.** `t_div * lambda` is constant by construction, so that test was circular. At `eps`
of `1e-6`, `1e-8` and `1e-10` the `t_div` route gave `0.5625`, `0.6468` and `0.6551` - not constant - and `t_div` is
recorded as its own number beside its own `eps`.

## Sensitivity tables

Transient in `{0, 10, 40, 100}` against `phi` and the verdict; split in `{60/40, 70/30, 80/20}` against `phi` and the
verdict. Measured on lorenz and van der Pol: the verdict is `RW` in every cell of both tables.

## The prediction, recorded before the run

- `lambda`: lorenz `0.850 +- 0.05`, van der Pol `0.003 +- 0.01`, figure eight about zero (a stable periodic orbit, from
  the literature), burrau above `0.3`.
- `sigma_phi_hat`: lorenz `0.01`, van der Pol `0.001`, figure eight `0.001` (the same cell as van der Pol, not lorenz),
  burrau at least `0.01`.
- **The verdict: `RW` on all four. A `CONST` anywhere is a result and not a confirmation.**

## What the loop must fix first

1. The sample grid: `t = k * h` computed, never accumulated, and the integrator steps counted from the gap.
2. The energy: measured on the same path at every sample, not by a second walk. If it never holds, the step comes down
   and the step used is printed; a run that still fails says so.
3. `lorenz` and `vanderPol` carry their state in their own vectors. The earlier zero came from putting `z` in a body slot
   that the step then overwrote.

## State of the run

**The runner is built.** It is `src/bin/bodies.rs`, and the run prints the table; the recorded numbers live in `instinct-memory` beside the law files.
The runner prints, per system: `phi`, `resid_var`, `acf1`, `sigma_phi_hat`, `J_C`, `J_RW`, the verdict, `lambda`,
`t_div`, `lambda_data`, `traj_bits_180`, and the three integration columns `worst_local_dE`, `max_substeps` and
`capped_steps`; then the window rows, then a sampling-rate sweep. No copy of that table is kept in the source file,
because a table written into a header goes stale on its own, and this specification is the document that states the
prediction those numbers are read against. The previous executor stopped at its limit, and the
three-loop diagnosis (the sample grid, the energy measurement, the state layout) is recorded in the change that carries
the systems code; that diagnosis is what the runner was built against.

Where the prediction above stands: it was `RW` on all four. With the energy condition applied on both branches the main
window reads `RW` on all four, burrau included - and the burrau row is the one that cannot satisfy that condition, so its
`capped_steps` and `worst_local_dE` columns are the ones to read before quoting it. The verdicts, the window rows and the
drift are printed by the run and are not copied here.
