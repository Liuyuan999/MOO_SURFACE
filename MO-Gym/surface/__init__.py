"""SURFACE experiments: uniform Pareto-surface sampling on KL-regularized tabular MORL.

Modules
-------
mdp          build exact (S, A, P, r_vec) models for MO-Gymnasium grid-worlds
soft_solver  KL/entropy-regularized soft value iteration + exact vector policy evaluation
surrogate    weight->PF surrogate f_hat and the simplex-constrained least-squares inverse chart
cvt          cloud-based Lloyd constrained CVT with pinned extreme-solution vertices
baselines    uniform-weight sampling and the Das-Dennis O(N^{M-1}) grid
metrics      CV_vol, mesh ratio, hypervolume, IGD, EUM, surrogate errors
quadratic    closed-form quadratic testbed (eq:quad_J) for exact-ground-truth validation
"""
