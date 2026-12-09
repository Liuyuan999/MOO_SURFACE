# SURFACE experiment supplement

This folder contains the code, registered configurations, compact numerical artifacts, and presentation assets used for the paper experiments.

- `surface/`: algorithms, benchmark interfaces, transport, evaluation, and experiment runners.
- `configs/`: registered controlled, synthetic, and policy-experiment configurations.
- `scripts/`: portable Slurm launchers; adapt modules and environment activation locally.
- `artifacts/`: compact numerical inputs underlying the reported tables and figures.
- `figures/` and `tables/`: final presentation assets.
- `tests/`: focused regression and numerical-invariant tests.

`pyproject.toml` defines the installable Python package and its optional dependency groups. `CONTENTS.txt` lists every packaged file.

`MANIFEST.sha256` records SHA-256 checksums for integrity verification with `sha256sum -c MANIFEST.sha256`. SHA-256 is the 256-bit Secure Hash Algorithm standardized in [NIST FIPS 180-4](https://doi.org/10.6028/NIST.FIPS.180-4); the `.sha256` suffix is a conventional label for a checksum manifest.
