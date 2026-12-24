"""Example 01 — Exact verification on a two-node categorical network.

Enumerates the full state space of a two-node, three-category Potts model,
compares exact Boltzmann probabilities with long-run asynchronous Gibbs
frequencies, and verifies stationarity and detailed balance of the kernel.

Run:  python examples/01_two_node_exact.py
"""
import numpy as np

from dynamic_potts import (PottsModel, check_detailed_balance,
                           check_stationarity, exact_distribution, simulate)

rng_seed = 20261015

J = np.array([[0.0, 0.8], [0.8, 0.0]])
a = np.array([[0.25, -0.10, 0.0], [-0.15, 0.0, 0.30]])
model = PottsModel([3, 3], interaction_matrix=J, external_fields=a, beta=1.0)

X, p, Z = exact_distribution(model)
print(f"Partition function Z = {Z:.4f}")
print("Exact Boltzmann probabilities (configuration -> probability):")
for x, pr in zip(X, p):
    print(f"  ({x[0]},{x[1]}) -> {pr:.4f}")

st = check_stationarity(model)
db = check_detailed_balance(model)
print(f"\nStationarity  pi^T K = pi^T : max|dev| = {st['max_abs_dev']:.2e}  (passed: {st['passed']})")
print(f"Detailed balance             : max asym = {db['max_asymmetry']:.2e}  (passed: {db['passed']})")

res = simulate(model, n_steps=600_000, burn_in=60_000, random_state=rng_seed)
index = {tuple(x): k for k, x in enumerate(X)}
counts = np.zeros(len(X))
for row in res.states:
    counts[index[tuple(row)]] += 1
phat = counts / counts.sum()
tv = 0.5 * np.abs(phat - p).sum()
print(f"\nSimulated vs exact over {res.n_recorded:,} recorded updates:")
print(f"  total-variation distance = {tv:.4f}  (Monte Carlo tolerance 0.01)")
for k in np.argsort(-p)[:5]:
    print(f"  config ({X[k][0]},{X[k][1]}): exact {p[k]:.4f}  simulated {phat[k]:.4f}")
assert tv < 0.01
print("\nVerification passed.")
