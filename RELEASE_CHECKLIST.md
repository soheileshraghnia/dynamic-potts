# Public release checklist

Before creating a public GitHub/Zenodo release:

- [ ] Replace generic author information in `pyproject.toml` and `CITATION.cff` with verified author names and identifiers.
- [ ] Add a public repository URL to the manuscript/software availability statement and README after the repository exists.
- [ ] Create a release matching the package version in `pyproject.toml` (currently 0.2.2).
- [ ] Archive the release to obtain a persistent DOI; update `CITATION.cff` and manuscript metadata.
- [ ] Run the grouped reproduction script from a fresh environment and preserve the logs.
- [ ] Confirm license compatibility for all figure/code assets and approve the release contents.
- [ ] Check CI status in the destination GitHub repository.
