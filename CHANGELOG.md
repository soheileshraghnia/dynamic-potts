# Changelog

## 0.2.2 (2026-12-23; revision candidate)

- Added node-specific persistence vectors of shape ``(N,)`` while preserving scalar persistence as a backward-compatible shared value.
- Added validation for persistence vector shape, finiteness, and boolean rejection.
- Preserved vector persistence in simulation metadata as a JSON-compatible list.
- Added five automated tests covering node-specific persistence, invalid persistence inputs, output metadata, parallel transitions, and panel generation.
- Clarified in documentation that persistence changes the baseline Boltzmann target in general and must be treated as a distinct transition model.
- Clarified the Ising/Potts relationship and limitations of mean-field reference claims in the accompanying tutorial materials.
- This is a revision candidate, not a public release; author/rights-holder metadata remain unresolved.


## 0.2.1 (2026-10-28; audited source revision)

- Reject fractional/non-finite state codes, node/category indices, persistence values, malformed contextual fields, and non-integer simulation controls rather than silently coercing them.
- Check exact-enumeration state-space size before allocating the configuration matrix.
- Compute normalized exact probabilities from log weights, retaining a valid probability vector when the reported partition function exceeds floating-point range.
- Add mean-field saddle-node reference calculation and plot marker, keeping it distinct from the critical point and disordered spinodal.
- Add synthetic recovery smoke tests for equilibrium and synchronous-transition pseudo-likelihood on a six-process CPTSD-shaped network; these are software checks, not clinical validation.
- Expand the suite to 92 tests and align the CPTSD tutorial's exact cluster enumeration with the companion manuscript.

## 0.2.0 (2026-10-16)

Scientific-correctness and reproducibility revision.

- Corrected the guarantee: uniform random-permutation Gibbs sweeps are reversible; fixed-order sequential sweeps generally are not.
- Fixed pseudo-likelihood feature construction for heterogeneous category counts.
- Added explicit categorical data validation; incomplete / invalid panels are rejected instead of being silently indexed as a valid category.
- Fixed field identification by reference coding (last category set to zero).
- Standard pseudo-AIC is returned only for unpenalized fits; regularized fits return NaN.
- Rejected Metropolis and pseudo-likelihood estimation for directed interaction matrices; directed Gibbs dynamics remain available as non-equilibrium dynamics.
- Energy calculations explicitly reject directed models; directed simulations report NaN energies.
- Optimised long simulations through preallocation and in-place Gibbs updates.
- Added five regression tests covering these issues and random-permutation detailed balance.

## 0.1.0 (2026-10-15)

Initial release.

- `PottsModel` with nominal categorical nodes (heterogeneous q_i), symmetric or
  directed couplings, category-specific external fields, alignment parameter beta.
- Energy function, local conditional energies, exact enumeration (partition
  function, Boltzmann probabilities).
- Transition kernels: single-site Gibbs, Metropolis, parallel (synchronous);
  update schedules: random-order asynchronous, sequential sweep, random
  permutation sweep, parallel.
- Optional persistence (inertia) extension and time-varying contextual fields
  (documented as changing the stationary law).
- Simulation runner with burn-in, thinning, update history, reproducible seeds,
  rich metadata.
- Diagnostics: exact transition matrices, stationarity and detailed-balance
  checks, parallel-kernel discrepancy, simulate-vs-exact validation, dwell-time
  and lag-one statistics, mean-field solver with analytic beta_c / spinodal.
- Pseudo-likelihood estimation (equilibrium and transition, with persistence)
  and parameter-recovery tests.
- EMA-style panel simulation with missingness.
- Visualisation helpers.
- 55 original automated tests; revised package expands this suite with regression tests.
