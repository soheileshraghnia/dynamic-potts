# Limitations and intended use

## What the package supports

- Forward simulation of nominal-state networks under four mechanisms/schedules.
- Exact equilibrium mathematics for small state spaces (enumeration, Z, π).
- Kernel-level verification (stationarity, detailed balance, parallel discrepancy).
- Pseudo-likelihood estimation for symmetric models and complete categorical panels (identified couplings, reference-coded field contrasts, and optional ρ).
- Mean-field analysis of the symmetric zero-field case.

## What it does *not* support (and does not claim)

- **Full-likelihood / Bayesian estimation.** Only conditional
  (pseudo-likelihood) estimators are implemented.
- **Exact inference on large state spaces.** Enumeration is capped; large
  networks are simulated, not exactly solved.
- **Scale identification.** β is not separately identified from equilibrium snapshots; only κ = βJ and reference-coded field contrasts are identified. Transition data under an explicit interval mechanism do not by themselves identify β separately from J and a.
- **Measurement/latent-state inference.** The package treats categorical states as observed input; it does not infer nominal modes from noisy questionnaire items or sensor measurements.
- **Equilibrium claims for parallel updating or persistence.** Both generally change the stationary law; the package measures or documents this instead of hiding it.
- **Directed Hamiltonians or directed-parameter estimation.** Directed matrices are available for non-equilibrium Gibbs dynamics only. Energy/equilibrium calculations, Metropolis updates, and current estimators reject directed models.
- **Automatic missing-data estimation.** `insert_missingness` creates `−1` codes for simulation studies, but the current estimators reject incomplete panels. Users must select and document a principled missing-data procedure before fitting.
- **Full-likelihood AIC.** `pseudo_aic` is a descriptive criterion based on pseudo-likelihood, not ordinary full-likelihood AIC. Penalised fits return `NaN`.
- **Ordinal data.** The Potts family treats categories as *nominal*.
  Ordinal states are better served by ordinal PNMs (e.g., bgms).
- **Clinical interpretation.** Simulation parameters are not clinical constructs; no clinical utility is implied or tested.
- **Irregular observation intervals.** The transition estimator does not model elapsed time or variable update opportunities between observations.

## Honesty policy

Every property claim in the docstrings is either (a) derived in
`docs/mathematical_background.md` and tested computationally, or (b)
explicitly labelled as not guaranteed. If a test cannot verify a claim,
the claim is not made.
