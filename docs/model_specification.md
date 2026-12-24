# Model specification (authoritative)

# Mathematical background

This document is the **single authoritative mathematical specification** of
the dynamic Potts framework implemented in `dynamic_potts`. The notation
matches the accompanying manuscripts.

## Notation table

| Symbol | Meaning | Where |
|---|---|---|
| `N` | number of network elements (nodes) | model |
| `x_i` | state of node `i`; `x_i ∈ {0, …, q_i − 1}` (nominal categories) | model |
| `q_i` | number of categories of node `i` | model |
| `x = (x_1, …, x_N)` | full configuration | model |
| `J_ij` | category-matching coupling between `i` and `j` | model |
| `a_ic` | external field on node `i`, category `c` | model |
| `β` | alignment / inverse temperature ≥ 0 | model |
| `H(x)` | energy of configuration `x` | energy.py |
| `π(x)` | Boltzmann equilibrium distribution | energy.py |
| `Z` | partition function | energy.py |
| `H_i(c; x_−i)` | local energy of node `i` in category `c` given the rest | energy.py |
| `P(X_i = c \| x_−i)` | single-site Gibbs conditional | transitions.py |
| `ρ_i` | persistence (inertia) parameter of node `i`; scalar input is broadcast | transitions.py |
| `κ = βJ`, `h = βa` | identified coupling / field products | inference.py |
| `K(x, y)` | transition kernel | diagnostics.py |
| `z_1` | mean-field occupancy of a reference category | diagnostics.py |
| `β_c`, `β_sp` | mean-field critical / spinodal alignment | diagnostics.py |

## 1. Base (equilibrium) model

For a network of `N` elements with nominal states, the Potts energy
(Finnemann et al., 2026, Eq. 11; Potts, 1952) is

```
H(x) = − Σ_{(i,j)∈E, i<j} J_ij I(x_i = x_j) − Σ_i Σ_{c=0}^{q_i−1} a_ic I(x_i = c),
```

with `I(·)` the indicator function. **Sign convention:** positive `J_ij`
*lowers* energy when connected nodes occupy the *same* category (favours
matching); positive `a_ic` favours category `c` for node `i`. Every
undirected edge is counted once. When `q_i` differs across nodes, integer
category codes must still have shared substantive meanings for equality
matching to be interpretable; otherwise an explicit mapping or richer
category-pair interaction is needed. The
equilibrium distribution over the finite configuration space is

```
π(x) = exp(−β H(x)) / Z,      Z = Σ_x exp(−β H(x)).
```

`Z` exists because the space is finite; no restrictions on `J`, `a` are
needed for normalisability. `β = 0` yields the uniform distribution;
`β → ∞` concentrates mass on energy minima.

**The energy fixes the equilibrium only.** A temporal process requires an
explicit transition mechanism (Section 3).


### 1.1 Relationship to Ising and Blume–Capel models

For ``q=2``, the Potts model is exactly reparameterisable as an Ising model.
Writing the two categories as ``s_i ∈ {-1,+1}``,
``I(s_i=s_j) = (1+s_i s_j)/2``. Thus a Potts pair term
``-J_ij I(s_i=s_j)`` equals ``-(J_ij/2)s_i s_j`` plus a configuration-
independent constant. Two category-specific fields become an Ising field
contrast plus another constant. Consequently, the binary Ising model is a
special case of the q-state Potts family; the manuscript must not claim that
its product interaction has no Potts counterpart.

The spin-1 Blume–Capel model is not generally equivalent to a q=3 Potts
model: its pair interaction depends on the numerical spin values
``S_i S_j`` and its single-ion crystal-field term distinguishes the zero
state. A q=3 Potts model instead uses category matching. A category-specific
Potts field can represent a one-node preference pattern analogous to a
crystal field, but it does not turn the pairwise interaction into the
Blume–Capel interaction. Model choice therefore depends on the substantive
state geometry and interaction hypothesis, not merely on the number of
categories.

## 2. Local structure

Terms of `H` not involving node `i` are constant when `x_i` varies, so the
local energy is

```
H_i(c; x_−i) = − Σ_{j: (i,j)∈E} J_ij I(x_j = c) − a_ic.
```

**Sign check.** `H(x) − H(x′)` for two configurations differing only at
node `i` equals `H_i(x_i; x_−i) − H_i(x_i′; x_−i)` exactly; the package
tests this identity (`test_energy.py::test_local_energy_is_global_difference`).

## 3. Dynamic extension: transition mechanisms

### 3.1 Single-site Gibbs (baseline)

```
P(X_{i,t+1} = c | X_{−i,t}) =
    exp(β[Σ_j J_ij I(X_{j,t} = c) + a_ic]) /
    Σ_r exp(β[Σ_j J_ij I(X_{j,t} = r) + a_ir]),
```

derived by inserting the local energy into the Boltzmann conditional and
observing the cancellation of `Z`. This is a softmax over categories.

### 3.2 Update schedules (semantics)

- **Random-order asynchronous.** At each unit, a node is drawn uniformly
  and resampled. Kernel `K = (1/N) Σ_i K_i` is a mixture of Gibbs kernels;
  each `K_i` leaves `π` invariant and satisfies detailed balance, hence so
  does `K`. The chain is irreducible (all conditionals positive for finite
  β) and aperiodic (`K(x,x) > 0`), so `π` is the unique stationary law.
- **Sequential sweep.** Nodes are updated once per sweep in fixed order. A sweep is a composition of `π`-preserving kernels and therefore preserves `π`, but detailed balance generally fails.
- **Uniform random-permutation sweep.** Each sweep selects a uniformly random permutation and updates nodes in that order. The average kernel preserves `π` and satisfies detailed balance: each order and its reverse occur with equal probability.
- **Parallel (synchronous).** All nodes redrawn from conditionals given the
  *same* previous configuration; `K_par(x,y) = Π_i P(X_i′ = y_i | x_−i)`.
  This kernel does **not** preserve `π` in general; the package measures
  the discrepancy (`diagnostics.tv_distance_stationary`).

### 3.3 Metropolis variant

For a symmetric model, propose `c ~ Uniform{0..q_i−1}` for a uniformly selected node and accept with probability `min(1, exp(−β ΔH))`. The resulting mixture has the Boltzmann distribution as stationary and satisfies detailed balance. Directed models are rejected by the Metropolis implementation because the current directed-dynamics specification has no common Potts Hamiltonian.


### 3.4 Persistence extension (optional, non-equilibrium-preserving)

```
P(X_{i,t+1} = c | x_t) ∝ exp( β[Σ_j J_ij I(x_j,t = c) + a_ic] + ρ_i I(c = x_i,t) ).
```

`ρ_i > 0` favours remaining in the current category (temporal inertia /
dwell time). The API accepts either one scalar broadcast to all nodes or an
``(N,)`` vector of node-specific values. **This defines a different Markov chain whose stationary law
is generally not the Boltzmann distribution**; the package tests the shift
(`test_stationarity.py::test_persistence_changes_stationary_law`) and
documents it in the API. `ρ_i` must not be confused with `β`.

### 3.5 Time-varying fields

`a_ic(t)` renders the chain time-inhomogeneous: contextual driving without
changing the functional form of the conditional.

## 4. Mean-field theory

Under the fully-connected, zero-field ansatz of Nicolao & Ostilli (2019)
(as presented by Finnemann et al., 2026), the occupancy `z_1` of a
reference category satisfies

```
z_1 = exp(β z_1) / [ exp(β z_1) + (q−1) exp(β (1−z_1)/(q−1)) ],
```

with all other categories sharing `(1−z_1)/(q−1)`.

Properties (implemented and tested):

- `f′(1/q) = β/q`, so the disordered solution loses stability at the
  spinodal `β_sp = q`;
- for `q = 2` the transition at `β_c = 2` is **continuous** (pitchfork);
- for `q ≥ 3` the equilibrium mean-field transition at

  ```
  β_c = 2(q−1) ln(q−1) / (q−2)
  ```

  is **first order**. The non-disordered ordered branch appears at the
  saddle-node `β_sn` (computed by `saddle_node_beta_mf(q)`), while the
  disordered branch loses local stability at `β_sp = q`. The interval
  `β_sn < β < q` contains coexisting locally stable branches, with the
  mean-field free-energy crossing at `β_c`. Hysteresis requires a specified
  quasi-static driving and metastable branch-tracking protocol; it is not
  automatically demonstrated by a finite-network simulation.

## 5. Identification and estimation

Only `κ_ij = β J_ij` and field contrasts `h_ic − h_i,ref = β(a_ic − a_i,ref)` enter the conditionals; `β` is not separately identified from equilibrium snapshots. To remove the additive shift invariance in each node's fields, the last category is the reference and its fitted field is fixed at zero. Besag pseudo-likelihood maximises `Σ_t Σ_i log P(x_it | x_{−i,t}; κ, h)`; the transition pseudo-likelihood adds `ρ_i` and models occasion pairs under the explicit assumption of one synchronous re-evaluation per interval. The current estimators require symmetric couplings, complete valid categorical data, and a prespecified candidate edge set encoded by the nonzero pattern of the model template; they do not select a graph. Missing values (including code `−1`) are rejected rather than implicitly treated as a category. Recovery is simulation-based. The reported `pseudo_aic` is a descriptive criterion based on pseudo-likelihood, not ordinary full-likelihood AIC; for L2-penalised fits it is NaN. No automatic standard errors or serial-dependence corrections are provided.

## 6. Time scale

A simulation unit is **not** a measurement occasion by default. A fixed-order
or random-permutation sweep updates every node exactly once. By contrast,
`schedule='random'` selects nodes with replacement; `N` updates are only one
expected update per node, not a sweep. The `data.simulate_panel` helper uses
random asynchronous updates and sets the interval length to
`N × sweeps_per_occasion`; its argument therefore denotes sweep-equivalent
update exposure, not a guaranteed one-update-per-node schedule. The mapping
from observed intervals to latent update opportunities is an analyst-specified
assumption. Irregular elapsed times are not modelled by the current transition
pseudo-likelihood.


## 7. Pseudo-likelihood information criteria

The reported ``pseudo_aic`` (also exposed through the backwards-compatible
``FitResult.aic`` attribute) is computed from the maximised, unpenalised
pseudo-log-likelihood and the nominal number of free parameters. It is not
AIC based on the full joint likelihood. Because nodewise conditional terms
are dependent within a configuration and observations may be serially
dependent, this quantity is a descriptive pseudo-information criterion; it
should not be interpreted as ordinary likelihood AIC or used uncritically
for comparisons across different dependence structures or sampling designs.
