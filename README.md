# dynamic_potts

**Dynamic Potts (categorical) probabilistic network modeling for psychological and social systems.**

`dynamic_potts` is a general-purpose Python package for specifying, simulating, verifying, and estimating **categorical-state network models** with an explicit **dynamic extension**, following the Potts probabilistic network model (PNM) family described by Finnemann, Waldorp, Borsboom, Marsman, and van der Maas (2026, *Psychological Methods*, Equation 11) and the classical Potts model (Potts, 1952).

## What it models

Each of `N` nodes carries a **nominal** (unordered) categorical state `x_i ∈ {0, …, q_i − 1}`. An energy function defines the equilibrium distribution,

```
H(x) = − Σ_{i<j} J_ij · I(x_i = x_j)  −  Σ_i Σ_c a_ic · I(x_i = c)
π(x) = exp(−β H(x)) / Z ,
```

where `J_ij` are category-matching couplings, `a_ic` category-specific external fields, and `β` the global alignment parameter. **Temporal behaviour is a separate, explicit modelling step** — the package implements and compares:

| Mechanism | Schedule | Preserves Boltzmann π? | Detailed balance? |
|---|---|---|---|
| single-site Gibbs | random-order asynchronous | ✔ yes | ✔ yes |
| single-site Gibbs | fixed sequential sweep | ✔ yes | ✗ generally no |
| single-site Gibbs | uniform random-permutation sweep | ✔ yes | ✔ yes |
| Metropolis | random-order asynchronous | ✔ yes | ✔ yes |
| synchronous Gibbs | parallel | ✗ **no** (measurable) | ✗ no |

Extensions: shared-scalar or node-specific **persistence** ρᵢ (generally changes the stationary law), **time-varying contextual fields** `a_ic(t)`, **heterogeneous category counts** `qᵢ`, and **directed** couplings for non-equilibrium Gibbs dynamics. Directed models have no common Potts Hamiltonian under this specification: exact equilibrium calculations, energy evaluation, Metropolis updates, and current pseudo-likelihood estimators require symmetric couplings.

## Installation

```bash
# From the unpacked source checkout (the package must be published separately)
pip install -e ".[test,viz]"
```

The public repository and PyPI release URL must be inserted by the authors before public release; this archive does not claim that a public release is already available.

Requires Python ≥ 3.9, NumPy ≥ 1.23, SciPy ≥ 1.9. Optional: `matplotlib` (plots), `networkx` (network snapshots), `pytest` (tests).

## Quick start

```python
import numpy as np
from dynamic_potts import PottsModel, simulate, exact_distribution

# two processes, three nominal modes each, matching interaction
J = np.array([[0.0, 0.7],
              [0.7, 0.0]])
model = PottsModel([3, 3], interaction_matrix=J, beta=1.0)

# asynchronous Gibbs dynamics
result = simulate(model, n_steps=20_000, burn_in=2_000,
                  schedule="random", random_state=42)
print(result.states.shape)        # (18000, 2)

# exact check on a small network
X, p, Z = exact_distribution(model)
```

## Verification

The v0.2.1 baseline audit reported 92 automated tests across grouped/isolated executions. Version 0.2.2 adds node-specific persistence support and five persistence-related tests, for 97 collected tests. In the 2026-12-23 revision audit, all 97 tests passed across grouped and isolated executions; a single uninterrupted full-suite invocation exceeded the execution time limit. The suite includes synthetic-data recovery for a six-process CPTSD-shaped topology, exact-versus-simulated checks, strict input validation, pre-allocation guards for exact enumeration, stable probabilities when the partition function overflows floating-point range, and the mean-field saddle-node reference. Exact commands and outcomes are recorded in `reproducibility/QA_REPORT_2026-12-23_v0.2.2.md` and `reproducibility/Full_QA_Audit_FA_v0.2.2.md`.

- energy values against hand-computed references;
- conditional probabilities against analytic softmax formulas;
- exact enumeration, partition functions, and Boltzmann probabilities;
- `π^T K = π^T` stationarity and `π(x)K(x,y) = π(y)K(y,x)` detailed balance for the kernels that claim them;
- that the parallel kernel **breaks** the Boltzmann distribution (TV distance > 0.05);
- long-run simulated frequencies against exact probabilities (TV < 0.01);
- pseudo-likelihood parameter recovery (equilibrium and transition);
- mean-field phase-transition facts: β_c = 2 (q=2, continuous) and β_c = 2(q−1)ln(q−1)/(q−2) (q≥3, first order with bistability);
- reproducibility under identical seeds; edge cases (single node, isolated nodes, heterogeneous q, invalid inputs).

Run them with:

```bash
pip install -e ".[test]"
pytest
```

## CPTSD companion-example alignment

`examples/02_cptsd_hypothetical.py` is a **hypothetical illustration**, not a fit to CPTSD participant data. Its six-node order is `ATT, AFF, ARO, SEL, REL, ACT`; the PTSD cluster is `ATT, ARO, ACT`, the DSO cluster is `AFF, SEL, REL`, and four bridges connect the clusters. The script recreates the contextual trajectory protocol described in the companion CPTSD manuscript and computes the cluster-diagnostic figure by exact enumeration of all `3^6 = 729` configurations. It uses the same three identified-coupling conditions as that manuscript: `(κw, κb) = (0.5, 0.25)`, `(2, 0.25)`, and `(2, 1.5)`.

The exact cluster results are model probabilities under zero fields, not clinical estimates: conditional cross-cluster agreement is approximately `0.576`, `0.576`, and `0.995`; the probability of coherent-but-dissociated clusters is approximately `0.034`, `0.346`, and `0.0047`, respectively. The synthetic parameter-recovery examples in `examples/05_tutorial_figures.py` are separate software demonstrations using generated data; they do **not** constitute parameter-recovery validation for the CPTSD model. The companion CPTSD manuscript explicitly leaves that evaluation for future work.

For figure generation, run `PYTHONPATH="$PWD/src" python examples/02_cptsd_hypothetical.py` from the package root. The source script contains the coupling matrix, contextual fields, update count, recording interval, and random seed.

## Estimation

Two estimators (with simulation-based recovery tests):

- `fit_pseudo_likelihood` — Besag equilibrium pseudo-likelihood for `(κ = βJ, h = βa)` from configuration data;
- `fit_transition_pseudo_likelihood` — dynamic pseudo-likelihood for occasion pairs, with node-specific persistence ρᵢ; the interval assumption (one synchronous re-evaluation per occasion) is explicit and its failure mode is documented and tested.

The package does **not** pretend to estimate more than it does: the alignment β is not separately identified from equilibrium snapshots; time-scale identification requires transition data. Field coefficients are reported using the last category for each node as the reference (zero) category. Complete categorical panels are required: missing code −1 is rejected, not silently imputed. The backwards-compatible `aic` field is a descriptive pseudo-AIC for unpenalized pseudo-likelihood fits (also exposed as `pseudo_aic`); it is not full-likelihood AIC. For L2-penalised fits it is NaN.

## Documentation

- `docs/mathematical_background.md` — the model, derivations, and notation table
- `docs/model_specification.md` — the authoritative single mathematical specification
- `docs/tutorial.md` — a walkthrough from installation to interpretation
- `docs/limitations.md` — what the package does *not* support

## Citation

If you use `dynamic_potts` in your work, please cite both the package and the methodological sources listed in `CITATION.cff`.

## License

MIT — see `LICENSE`.

## References

- Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas, H. L. J. (2026). A theory-construction methodology for network theories in psychology. *Psychological Methods, 31*(5), 1168–1195. https://doi.org/10.1037/met0000829
- Haslbeck, J. M. B., & Waldorp, L. J. (2020). mgm: Estimating time-varying mixed graphical models in high-dimensional data. *Journal of Statistical Software, 93*(8), 1–46. https://doi.org/10.18637/jss.v093.i08
- Nicolao, L., & Ostilli, M. (2019). Critical states in Political Trends. How much reliable is a poll on Twitter? A study by means of the Potts Model. *Physica A: Statistical Mechanics and its Applications, 533*, 121920. https://doi.org/10.1016/j.physa.2019.121920
- Potts, R. B. (1952). Some generalized order-disorder transformations. *Mathematical Proceedings of the Cambridge Philosophical Society, 48*(1), 106–109.


## Repository layout

- `src/dynamic_potts/`: installable package source.
- `tests/`: unit, regression, mathematical-property, validation, and synthetic-recovery tests.
- `examples/`: executable examples and figure-generation scripts.
- `docs/`: model specification, mathematical background, API, limitations, and CPTSD alignment.
- `paper/figures/`: generated individual PNG figure assets.
- `reproducibility/`: audit report, grouped test/example logs, environment snapshot, and numerical summaries.
- `scripts/run_reproducibility.sh` / `scripts/run_reproducibility.ps1`: grouped reproduction commands suitable for Unix-like shells and Windows PowerShell.

## Before public release

This repository snapshot is prepared for upload but still carries placeholder author metadata. Complete `RELEASE_CHECKLIST.md`, replace generic authorship metadata in `pyproject.toml` and `CITATION.cff`, run CI on the destination repository, and add the permanent repository and archival DOI to the manuscript only after those identifiers exist. Do not represent this pre-release snapshot as an already published or archived release.
