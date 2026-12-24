$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD/src;$env:PYTHONPATH"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
New-Item -ItemType Directory -Force -Path "reproducibility/run_logs" | Out-Null
function Invoke-Logged([string]$Name, [string[]]$Command) {
  Write-Host "=== $Name ==="
  & $Command[0] $Command[1..($Command.Length-1)] 2>&1 | Tee-Object -FilePath "reproducibility/run_logs/$Name.log"
  if ($LASTEXITCODE -ne 0) { throw "Step $Name failed with exit code $LASTEXITCODE" }
}
Invoke-Logged "tests_group_1" @("python","-m","pytest","-q","-o","addopts=","tests/test_additional_robustness.py","tests/test_cptsd_synthetic_recovery.py","tests/test_mean_field.py")
Invoke-Logged "tests_group_2" @("python","-m","pytest","-q","-o","addopts=","tests/test_edge_cases.py","tests/test_energy.py","tests/test_stationarity.py")
Invoke-Logged "tests_group_3" @("python","-m","pytest","-q","-o","addopts=","tests/test_transitions.py")
Invoke-Logged "tests_group_4" @("python","-m","pytest","-q","-o","addopts=","tests/test_validation.py","-k","not long_run_matches_exact and not long_run_matches_exact_heterogeneous and not sweep_and_random_agree_on_occupancy and not transition_pl_rho_inflated_for_async_data")
Invoke-Logged "test_long_run_matches_exact" @("python","-m","pytest","-q","-o","addopts=","tests/test_validation.py::test_long_run_matches_exact")
Invoke-Logged "test_long_run_matches_exact_heterogeneous" @("python","-m","pytest","-q","-o","addopts=","tests/test_validation.py::test_long_run_matches_exact_heterogeneous")
Invoke-Logged "test_sweep_and_random_agree_on_occupancy" @("python","-m","pytest","-q","-o","addopts=","tests/test_validation.py::test_sweep_and_random_agree_on_occupancy")
Invoke-Logged "test_transition_pl_rho_inflated_for_async_data" @("python","-m","pytest","-q","-o","addopts=","tests/test_validation.py::test_transition_pl_rho_inflated_for_async_data")
foreach ($file in @("01_two_node_exact.py","02_cptsd_hypothetical.py","03_mode_coordination.py","04_update_schedules.py","05_tutorial_figures.py","06_conceptual_figures.py")) { Invoke-Logged ([IO.Path]::GetFileNameWithoutExtension($file)) @("python", "examples/$file") }
Write-Host "All grouped test/example steps completed successfully."
