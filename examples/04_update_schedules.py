"""Example 04 — Update schedules are not interchangeable.

Demonstrates, on a small strongly coupled network, that (i) random-order
asynchronous Gibbs reproduces the exact Boltzmann distribution, (ii) sweeps
do too, but (iii) the parallel (synchronous) kernel does not — and the
package measures the discrepancy.
"""
import numpy as np

from dynamic_potts import (PottsModel, exact_distribution, simulate,
                           tv_distance_stationary)

J = 0.9 * (np.ones((3, 3)) - np.eye(3))
model = PottsModel([2, 2, 2], interaction_matrix=J, beta=2.2)

X, p, _ = exact_distribution(model)
index = {tuple(x): k for k, x in enumerate(X)}

# Thinning records does not change the number of transition updates; it limits
# retained snapshots and makes this illustrative example practical to rerun.
for schedule in ("random", "sequential", "random_permutation", "parallel"):
    res = simulate(model, n_steps=20_000, burn_in=2_000, record_every=5,
                   schedule=schedule, random_state=9)
    counts = np.zeros(len(X))
    for row in res.states:
        counts[index[tuple(row)]] += 1
    phat = counts / counts.sum()
    tv = 0.5 * np.abs(phat - p).sum()
    print(f"{schedule:>20}: TV(simulated, Boltzmann) = {tv:.4f}")

tv_direct = tv_distance_stationary(model, max_iter=5_000, seed=4)
print(f"\nDirect long-run parallel-kernel TV distance = {tv_direct:.4f}")
print("(Asynchronous and sweep schedules agree with the exact distribution;")
print(" the parallel kernel does not — as documented and tested.)")
