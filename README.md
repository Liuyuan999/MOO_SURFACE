# SURFACE: Preference Distribution Matching on Pareto Fronts via Scalarization Steering

[![arXiv](https://img.shields.io/badge/arXiv-2611.17484-b31b1b.svg)](https://arxiv.org/abs/2611.17484)

**Liuyuan Jiang, Prasanna Sattigeri, and Lisha Chen** (2026)

This repository contains the implementation and experimental materials for [**SURFACE: Preference Distribution Matching on Pareto Fronts via Scalarization Steering**](https://arxiv.org/abs/2611.17484).

## Overview

SURFACE (**S**calarization **U**pdates for **R**edistributing **F**inite **A**pproximations with **C**hart **E**stimation) is a geometry-aware framework for matching a finite Pareto representation to a desired preference distribution. It adaptively redistributes scalarization weights based on the estimated geometry of the Pareto front (PF), enabling both uniform coverage and preference-guided allocation of Pareto solutions.

SURFACE supports parallel, warm-started, and inexact optimization using standard single-objective solvers. The accompanying paper establishes convergence guarantees under stated regularity conditions and evaluates the method on synthetic benchmarks and multi-objective reinforcement learning problems.

## Related work: SURF (two objectives)

For the bi-objective setting ($M=2$), see our earlier work:

**[SURF: Steering the Scalarization Weight to Uniformly Traverse the Pareto Front](https://arxiv.org/abs/2605.20619)**  
Liuyuan Jiang, Chentong Huang, and Lisha Chen. *NeurIPS 2026.*

Code and experiments: [MOO_Uniform_PF](https://github.com/Liuyuan999/MOO_Uniform_PF).

SURF uses arc-length CDF reconstruction and inversion to adapt scalarization weights for uniform coverage of a one-dimensional PF. SURFACE builds on this geometric perspective to address general preference distribution matching, including higher-dimensional Pareto fronts.

## Installation

Python 3.10 or later is required. From the repository root, run:

```bash
pip install -e .
```

Optional dependencies for GPU acceleration, baselines, and multi-objective RL experiments are defined in `pyproject.toml`. Install the groups needed for your experiments, for example:

```bash
pip install -e '.[gpu,baselines,rl]'
```

## Repository structure

- `surface/`: algorithms, benchmark interfaces, transport, evaluation, and experiment runners.
- `configs/`: registered controlled, synthetic, and policy-experiment configurations.
- `scripts/`: portable Slurm launchers; adapt modules and environment activation locally.
- `artifacts/`: compact numerical inputs underlying the reported tables and figures.
- `figures/` and `tables/`: final presentation assets.
- `tests/`: focused regression and numerical-invariant tests.

`pyproject.toml` defines the installable Python package and its optional dependency groups. `CONTENTS.txt` lists the packaged files.

## Artifact integrity

`MANIFEST.sha256` records SHA-256 checksums for integrity verification. From the repository root, run:

```bash
sha256sum -c MANIFEST.sha256
```

## Citation

If you use SURFACE in your research, please cite:

```bibtex
@article{jiang2026surface,
  author  = {Jiang, Liuyuan and Sattigeri, Prasanna and Chen, Lisha},
  title   = {{SURFACE}: Preference Distribution Matching on {Pareto} Fronts via Scalarization Steering},
  journal = {arXiv preprint arXiv:2611.17484},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.17484}
}
```

For the bi-objective SURF method, please also cite:

```bibtex
@inproceedings{jiang2026surf,
  author    = {Jiang, Liuyuan and Huang, Chentong and Chen, Lisha},
  title     = {{SURF}: Steering the Scalarization Weight to Uniformly Traverse the {Pareto} Front},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
