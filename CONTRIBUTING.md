# Contributing to dynamic_potts

Thank you for considering a contribution.

## Workflow

1. Open an issue describing the bug or proposed change.
2. Fork, create a feature branch, and make your change.
3. Add or extend tests. Every mathematical claim in the docs or docstrings
   that is computationally testable must have a test.
4. Ensure the full suite passes: `pytest`.
5. Submit a pull request describing what changed and why.

## Mathematical changes

If your change touches the model specification (energy, kernels, schedules,
estimators), update `docs/model_specification.md` in the same pull request so
that the single authoritative specification stays in sync.

## Style

- Type-annotate all public functions.
- Doctests are appreciated for small examples.
- Follow PEP 8 (line length 100).
