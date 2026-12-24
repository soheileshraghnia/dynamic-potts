# Installation

## Requirements

Python ≥ 3.9 with NumPy ≥ 1.23 and SciPy ≥ 1.9. The archive does not assert that the package has already been published to PyPI or a public Git repository.

```bash
# From the unpacked dynamic-potts-package directory
python -m pip install -e ".[test,viz]"
```

When the authors publish the repository, replace this local-checkout instruction with the verified public repository URL and create a tagged release. Do not use placeholder URLs in a paper or software citation.

## Verifying the installation

```python
import dynamic_potts as dp
print(dp.__version__)
print(dp.environment_report())
```

Run the test suite from the repository root with `python -m pytest -vv`.
