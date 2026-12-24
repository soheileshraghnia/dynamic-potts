#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p reproducibility/run_logs
run() { local name="$1"; shift; echo "=== $name ==="; "$@" 2>&1 | tee "reproducibility/run_logs/${name}.log"; }
run tests_group_1 python -m pytest -q -o addopts='' tests/test_additional_robustness.py tests/test_cptsd_synthetic_recovery.py tests/test_mean_field.py
run tests_group_2 python -m pytest -q -o addopts='' tests/test_edge_cases.py tests/test_energy.py tests/test_stationarity.py
run tests_group_3 python -m pytest -q -o addopts='' tests/test_transitions.py
run tests_group_4 python -m pytest -q -o addopts='' tests/test_validation.py -k 'not long_run_matches_exact and not long_run_matches_exact_heterogeneous and not sweep_and_random_agree_on_occupancy and not transition_pl_rho_inflated_for_async_data'
run test_long_run_matches_exact python -m pytest -q -o addopts='' tests/test_validation.py::test_long_run_matches_exact
run test_long_run_matches_exact_heterogeneous python -m pytest -q -o addopts='' tests/test_validation.py::test_long_run_matches_exact_heterogeneous
run test_sweep_and_random_agree_on_occupancy python -m pytest -q -o addopts='' tests/test_validation.py::test_sweep_and_random_agree_on_occupancy
run test_transition_pl_rho_inflated_for_async_data python -m pytest -q -o addopts='' tests/test_validation.py::test_transition_pl_rho_inflated_for_async_data
for f in examples/01_two_node_exact.py examples/02_cptsd_hypothetical.py examples/03_mode_coordination.py examples/04_update_schedules.py examples/05_tutorial_figures.py examples/06_conceptual_figures.py; do
  label="$(basename "$f" .py)"
  run "$label" python "$f"
done
echo "All grouped test/example steps completed successfully."
