# SURFACE experiments — KL-regularized MORL grid-worlds

Empirical study for the SURFACE paper (`../surface.tex`): uniform Pareto-**surface** coverage with
`O(N)` probes on many-objective (M ≥ 3) tabular MO-Gymnasium grid-worlds, versus uniform-weight
sampling and the `O(N^{M-1})` Das–Dennis grid.

## The setting: KL/entropy-regularized MORL

Plain linear scalarization on a *finite* MDP returns a **deterministic** optimal policy, so the
weight→return map `f_PF(w)` is piecewise-constant and the front is the boundary of a convex
polytope (the convex coverage set). That violates SURFACE's injectivity / non-degeneracy /
smooth-`(M-1)`-manifold assumptions.

We therefore probe the **KL/entropy-regularized** problem (the occupancy-measure "hidden strong
convexity" of the bi-objective SURF paper `../../2objective_SURF/surf_arxiv_knot.tex`, generalized
to `M ≥ 3`): for weight `w`, reference policy `π_ref` (uniform) and temperature `β > 0`,

```
max_π  E[ Σ_t γ^t ( w·r(s_t,a_t) − β·KL(π(·|s_t) ‖ π_ref(·|s_t)) ) ]
```

solved exactly by **soft value iteration** (`V(s)=β·logsumexp_a Q(s,a)/β`, Gibbs policy
`π_w=softmax(Q/β)`) followed by exact **vector policy evaluation** of the stochastic soft policy.
For `β > 0` this makes `f_PF(w)` a **smooth, injective, non-degenerate `(M-1)`-manifold**, exactly
the object SURFACE's theory needs. `β→0` recovers the degenerate polytope; larger `β` contracts the
front toward the `π_ref` return point (see the β-sweep figure).

## Environments (all exactly solvable; models built by BFS, no `env.P` needed)

| env | M | states | notes |
|---|---|---|---|
| `fruit-tree` (d=6) | 6 | 64 | headline many-objective case; `O(N)` vs `O(N^5)` grid |
| `resource-gathering` | 3 | 94 | ships an analytic Pareto front; one 10% stochastic branch |
| `four-room` | 3 | ~9.5k | reduced maze (2 shape cells per type); collect-and-reach-goal |
| `deep-sea-treasure` | 2 | 63 | M=2 sanity: SURFACE reduces to SURF (equal arc length) |

## Method (Algorithm 1)

`probe sparse design → fit surrogate f̂_PF (RBF in barycentric coords) → J-weighted point cloud →
constrained Lloyd CVT with the M extreme solutions pinned (inverse chart = simplex-constrained
least squares) → re-solve exactly at the converged weights.`

## Metrics

- **`cv_nn`** — CV of nearest-neighbor gaps (robust uniformity signal, all `M`; primary at high `M`).
- **`CV_vol`** — CV of the `(M-1)`-volumes of a triangulation (SURF's spacing CV at `M=2`; reliable
  for `M ≤ 3`, unstable at `M=6` due to sliver simplices in a 5-D Delaunay — reported but not led on).
- **`γ_mesh = h/q`** and fill distance `h` — coverage / separation (uniform sampling yields coincident
  points, `q→0`, `γ_mesh=∞`).
- **IGD, hypervolume, EUM** — quality against the dense KL reference front.

## Run

```bash
../../.venv/bin/python run_experiment.py            # all envs (+ quadratic validation)
../../.venv/bin/python run_experiment.py --quick    # smaller sizes, fast smoke run
../../.venv/bin/python -m surface.theory            # theory-validation experiments -> results/theory.json
../../.venv/bin/python plots.py                     # figures/  from results/
../../.venv/bin/python tests/test_surface.py        # verification suite
```

Results: `results/<env>.json` (metrics) + `results/<env>.npz` (arrays); figures in `figures/`.

## Theory validation (testifying the convergence claims)

On the closed-form quadratic testbed (exact ground truth), `surface/theory.py` verifies the paper's
convergence theory (figures `theory_convergence`, `theory_floor_vs_N`, `theory_equidistribution`):

- **Centroidal residual `R_t -> 0` floor-free** (Cor. residual) and **energy gap `E_t -> 0`** with
  exact geometry (Rule explicit / the deterministic case): confirmed to machine precision
  (`E_inf ~ 1e-16`). With a surrogate (Rule general), `R_t` still -> 0 but `E_t` plateaus at the
  reconstruction floor (`~1e-4`). This is the exact-vs-surrogate distinction of the theorem.
- **Reconstruction floor `~ N^{-2/(M-1)}`** (Thm., rem:tightness): the r=2 (piecewise-linear /
  chord) surrogate error tracks `N^{-2}` at M=2 (matching the 2-obj SURF figure) and `N^{-1}` at M=3.
- **Equidistribution** (prop:equidistribution): multiple restarts recover lower cell-mass CV than a
  single Lloyd init, illustrating that reaching the *energy-minimal* CVT is the global-Lloyd-convergence
  question the paper leaves open (rem:energy_uniform) — restarts are the practical remedy.

## Results (SURFACE vs uniform weighting, same `O(N)` probe budget)

SURFACE wins on every robust coverage metric across all four environments (lower is better):

| env (M, N) | fill dist | IGD | `γ_mesh=h/q` | `cv_nn` |
|---|---|---|---|---|
| DST (2, 15)                | 0.99 vs 1.05  | 0.27 vs 0.31  | 4.3 vs ∞ | 0.68 vs 0.95 |
| Resource-Gathering (3, 28) | 0.075 vs 0.10 | 0.035 vs 0.040| 1.6 vs ∞ | 0.21 vs 0.84 |
| Four-Room (3, 28)          | 0.044 vs 0.053| 0.015 vs 0.019| 1.9 vs ∞ | 0.52 vs 0.58 |
| Fruit-Tree (6, 48)         | 0.39 vs 0.46  | 0.19 vs 0.32  | 1.8 vs ∞ | 0.47 vs 0.49 |

`CV_vol` favors SURFACE at M=2 and resource-gathering (0.61 vs 0.78; 0.46 vs 0.91) but is
unreliable for four-room/fruit-tree (sliver simplices, see Metrics). Hypervolume is roughly tied
(a quality, not uniformity, metric). The quadratic testbed confirms surrogate/inverse-chart error
decays with fill distance, and the β-sweep confirms `J_max/J_min` blows up as `β→0` while the front
contracts as `β` grows.

## Budget-matched policy-gradient experiment (`run_pg.py`)

The default runs solve each scalarization *exactly* (soft value iteration) — legitimate for tabular
testbeds and fast, but not policy *training*. `run_pg.py` instead trains a tabular softmax policy by
finite-K **natural policy gradient** (`surface/policy_grad.py`) in policy space, with a fair budget:

- Same `N`, and the same total inner-optimization budget per slot: SURFACE's `(inner_rounds K) x
  (outer_rounds T)` = uniform's rounds. SURFACE spends it as T warm-started rounds with a CVT weight
  refinement between rounds; uniform spends all `T*K` steps at fixed evenly-spaced weights. Uniform
  is exactly `N` points (a Das-Dennis sub-sample), same as SURFACE.
- `policy_grad.validate` confirms NPG converges to the exact soft-VI (Gibbs) returns to ~1e-11 on
  every env (incl. resource-gathering), so the KL-regularized optimum *is* the soft/Gibbs policy;
  the finite-K regime is the only inexactness.

Result (identical `N` and `T*K` inner steps/slot): SURFACE beats uniform on every uniformity/coverage
metric on all four envs, e.g. `cv_nn` DST 0.10/0.95, RG 0.11/0.85, four-room 0.24/0.71, fruit-tree
0.44/0.46; uniform is `mesh=inf` everywhere. The budget sweep (`--budget-sweep`,
`figures/pg_budget_sweep.pdf`) shows SURFACE keeps improving with more steps while uniform is stuck
(~0.85) — uniform's deficit is weight *placement*, which more training cannot fix. Run:
`../../.venv/bin/python run_pg.py [--budget-sweep]`.

## Honest framing

SURFACE uniformly covers the **smooth β-regularized solution manifold** with `O(N)` soft solves,
whereas uniform-weight sampling clusters and the Das–Dennis grid matches SURFACE's uniformity only
at `O(N^{M-1})` cost. This is *not* a claim of uniform coverage of the true Pareto front / convex
coverage set — the β-front is a smooth surface interior to (dominated by) the CCS; the gap to the
shipped `pareto_front(γ)` is reported for context. Plain (β→0) linear scalarization is the
degenerate baseline that motivates the regularizer.

## Layout

```
surface/  mdp soft_solver surrogate cvt baselines metrics quadratic envs
run_experiment.py   driver (per-env config, β-sweep, cost ladder, quadratic validation)
plots.py            figures
tests/              bandit closed-form, eq:quad_J, DST M=2 sanity, row-stochastic
theory.py           round-2 deterministic theory checks: R_t/E_t -> 0, floor rate, equidistribution
```

## Known limitations & recommended next steps (from an adversarial verification pass)

The math (soft VI, J-weighting, metrics, HV) was verified correct; the SURFACE-beats-uniform
*direction* holds on fill/IGD/mesh/`cv_nn` in all four envs. Three caveats remain:

1. **CVT uniformity is currently cloud-noise / iteration limited.** The Lloyd layout uses one frozen
   random cloud and a 60-step cap, so achieved uniformity carries `O(1/sqrt(pts-per-cell))` sampling
   noise and under-converges (worst at small N, e.g. DST). A denser **even/quasi-uniform cloud**
   (Das-Dennis or Sobol, or per-iteration resampling) plus **more Lloyd iterations** (or a real
   relative-move convergence test) would give cleaner, seed-robust uniformity; the reported *direction*
   is unaffected, the *magnitude* would tighten. Note `R_t->0` alone does not certify a uniform design
   on a frozen cloud (it can settle at a non-uniform fixed point).
2. **`cv_vol` is unreliable beyond M=2 / clean M=3** (sliver simplices in a high-D Delaunay): it already
   flips to favor uniform at the irregular M=3 four-room front, not only at M=6. Lead on `cv_nn`, fill
   distance, IGD, and mesh ratio.
3. **mo-gymnasium's resource-gathering `pareto_front` over-discounts by one gamma** (`gamma^{steps}` vs
   the env's true `gamma^{steps-1}`); our solve matches the true env rollout, and shipped PFs are used
   for context only, never in the reported metrics.
