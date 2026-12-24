# A short dynamic_potts tutorial

This tutorial uses a two-node, three-category symmetric model and walks through
simulation, exact verification, and pseudo-likelihood estimation.

```python
import numpy as np
from dynamic_potts import (
    PottsModel, simulate, exact_distribution,
    check_stationarity, check_detailed_balance,
    fit_pseudo_likelihood,
)

J = np.array([[0.0, 0.7], [0.7, 0.0]])
model = PottsModel([3, 3], interaction_matrix=J, beta=1.0)

# Simulate asynchronous single-site Gibbs updates.
result = simulate(model, n_steps=20_000, burn_in=2_000, random_state=42)
print(result.states.shape)  # (18000, 2)

# Exact equilibrium checks are possible for a small state space.
X, p, Z = exact_distribution(model)
print(len(X), Z)
print(check_stationarity(model))
print(check_detailed_balance(model))

# Fit identified coupling and reference-coded field contrasts to a complete panel.
fit = fit_pseudo_likelihood(model, result.states)
print(fit.kappa[0, 1], fit.h, fit.pseudo_aic)
```

## Interpretation cautions

- Categories are nominal, not ordinal. Equality/matching is the interaction
  structure, so category labels must be meaningfully comparable across nodes.
- Equilibrium snapshots identify products and field contrasts, not a separately
  identified global `beta` and raw `J`/`a` scale.
- The last category for each node is the reference category (`h=0`).
- Estimators require complete valid categorical data. Missingness coded as `-1`
  is rejected; it is not silently imputed or interpreted as an ordinary category.
- Directed models may be simulated with Gibbs-style dynamics but do not have a
  common Potts Hamiltonian in this implementation. Energy/equilibrium routines,
  Metropolis updates, and the current estimators reject directed models.
- A fixed sequential sweep preserves the Boltzmann target but generally is not
  reversible; a random-permutation sweep is reversible under a uniform order mixture. A uniformly random-permutation sweep is reversible because every
  order and its reverse occur with equal probability.
- Persistence may be supplied as one shared scalar or an `(N,)` vector; it generally changes the baseline stationary law. With time-varying fields or parallel updating, do not claim the baseline Boltzmann law is stationary without a separate proof.
- The transition pseudo-likelihood assumes one synchronous re-evaluation per recorded interval. It is not a generic estimator for irregular or asynchronous EMA intervals.
