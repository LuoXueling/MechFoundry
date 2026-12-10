# Octree GMG benchmarks (stage C5a)

`bench_gmg_box.py` runs the GMG preconditioner of `src/warp_wrapper/core/gmg.py` on
linear-elasticity boxes (E = 1, ν = 0.3, trilinear hexahedra, hanging nodes condensed,
one face fixed) and runs JAX-AMG/AMGX with MechFoundry's current configuration on the
same matrices. Run it only through the GPU gate.

Results of 2026-12-09, one RTX A6000, random load. Iterations are PCG iterations to
‖r‖/‖b‖ ≤ 1e-8 (f64). Times are for AMGX's own tolerance (1e-6 in f64, 5e-6 in f32).
"update" is one numeric `update_values` (coarse operators, Lanczos and Chebyshev, and
the coarse factorization). "solve" is the PCG time.

| case, f64 | free DOFs | GMG its | OC | update | V-cycle | solve | AMGX its | AMGX cold / warm |
|---|---|---|---|---|---|---|---|---|
| beam d5 | 7 776 | 8 | 1.14 | 13 ms | 1.7 ms | 16 ms | 127 | 0.53 / 0.04 s |
| beam d6 | 55 488 | 8 | 1.15 | 21 ms | 3.1 ms | 22 ms | 194 | 0.37 / 0.12 s |
| beam d7 | 418 176 | 8 | 1.15 | 55 ms | 9.4 ms | 69 ms | 297 | 1.87 / 0.92 s |
| beam d8 | 3 244 800 | 8 | 1.15 | 300 ms | 72 ms | 527 ms | 501 | 18.0 / 11.1 s |
| face d8 | 927 510 | 8 | 1.33 | 126 ms | 23 ms | 163 ms | 107 | 3.67 / 1.83 s |
| face5 d8 | 1 015 794 | 8 | 1.32 | 133 ms | 25 ms | 175 ms | 134 | 4.37 / 2.35 s |
| edge5 d8 | 123 468 | 8 | 1.25 | 73 ms | 4.8 ms | 37 ms | 94 | 0.50 / 0.15 s |

The beam is the uniform box 1 × ¼ × ¼; `face`, `face5` and `edge5` are the unit cube
graded from level 3 or 5 toward a face or an edge. In f32 GMG needs 5–6 iterations to
5e-6, and today's f32 AMGX configuration fails on `face` and `face5` at depth 8 (AMGX
"CUDA kernel launch error" after running out of memory in its dense LU coarse set-up,
also in a fresh process).

Weak coarsening (edge5, f64, iterations to 1e-8 / operator complexity):

| depth | family merges (default) | clamp | clamp + skip weak (0.6) |
|---|---|---|---|
| 6 | 8 / 1.16 | 8 / 2.12 | 9 / 1.14 |
| 7 | 8 / 1.20 | 8 / 3.02 | 15 / 1.14 |
| 8 | 8 / 1.25 | 8 / 3.78 | 23 / 1.13 |

# Stage C5b: GMG on diffuse-Nitsche systems (`cg_backend_assembled="gmg"`)

## Wiring
- `resolve_amgx_backend` accepts `"gmg"`; `solve_linear_system` dispatches it to
  `core/gmg_backend.py`, and redoes the solve with `gmg_fallback` (default `"amgx"`) when GMG
  is unavailable, a level is not SPD, or PCG does not converge in `maxiter` (default 200).
- Per-mesh cache `_mesh_cache["gmg_cache"]` (reset in `_init_solver_cache`, i.e. on every new
  mesh). The hierarchy is built at the first solve from `OctreeCut.from_octree_dict(params.octree_mesh)`
  (the trimmed mesh), `free_mask_wp` and `_constraint_groups`.
- `step()` calls `gmg_backend.update(cache, K)` (`update_values`) after the Dirichlet projection
  of every forward tangent. The tape pass does not update; the adjoint closure receives the
  per-mesh cache explicitly and loads the tape pass's K on first use.
- Precision: float32 K (MechFoundry's default tangent) gives a float32 hierarchy. With
  `use_mixed_precision` the outer PCG runs in float64 on a float64 copy of K under the float32
  V-cycle; CG is kept (FCG gave the same iterations, see the table). Tolerances are JAX-AMG's
  (5e-6 / 1e-6), relative to the initial residual as AMGX's `RELATIVE_INI`.
- λmax is warm-started across Newton iterations (`lanczos_warm_steps=4` from the previous Ritz
  vector instead of 10 random-start steps). No CUDA graph (the PCG loop syncs three scalars per
  iteration; the V-cycle is 3–17 ms).
- Fixed components (Dirichlet, hanging slaves) get the block-Jacobi value in the V-cycle output
  instead of zero, so RHS entries on identity rows (the adjoint's slave rows) converge.
- Trimmed cuts: family merges whose parent has missing children are blocked when the parent
  touches a leaf two levels finer (they broke vertex balance); the coarsest Cholesky accepts a
  semi-definite matrix with a 1e-12 relative shift.
- Block Jacobi: each 3×3 block is shifted by 1e-6 (float32 hierarchy) of its mean eigenvalue and
  inverted in float64. On the bunny at depth 8, coarse nodes that barely reach the cut cells give
  diagonal blocks with condition numbers up to 1e15; their float32 inverse was indefinite and
  Lanczos broke down (GMG then fell back).

Tools: `bench_gmg_nitsche.py` (one case per process, Probe B's set-up), `summarize_c5b.py`,
`bench50_backend.py` (run_baseline.py with another backend).

## Correctness (C0 goldens, `--override cg_backend_assembled="gmg"`, against AMGX)

| case | u rel. L∞ vs AMGX (run-to-run noise) | Newton AMGX → GMG | Newton-solve wall s AMGX → GMG |
|---|---|---|---|
| fwd_sphere_d7 (f32) | 7.2e-6 (7.0e-6) | 3 → 4 | 5.5 → 3.1 (case) |
| fwd_sphere_d7_f64 | 4.9e-9 (5.7e-9) | 3 → 3 | 7.3 → 4.5 (case) |
| fwd_beam_d7 (f64) | 4.6e-9 | 5 → 5 | 11.4 → 5.2 (case) |
| fwd_bunny_d7 (f64) | 1.0e-8 (1.3e-8) | 5 → 5 | 21.2 → 7.1 |
| fwd_bunny_example (f32) | 1.8e-7 (2.0e-7) | 7 → 7 | 5.1 → 3.5 (case) |

Adjoint: `tests/test_gmg_backend.py` (CPU) checks forward u against native CG (trimmed and
untrimmed sphere) and the adjoint solve of a taped step (box). On the sphere the converged-pass
tangent that the adjoint reuses is indefinite in today's code (min eigenvalue −1.3e-3 against
+2e-5 in the forward tangents, max 3.5 against 7.05), so GMG detects it and falls back there.

`fwd_mug_ramp` and the shape-optimization goldens go through `ShapeOptTrimmed`/`run_forward`,
which the recorder's override does not reach; they ran on AMGX. Default path (no override):
equal to `dev_c9` within run-to-run noise. `fwd_beam_d7` differs by 1.4e-8 and `so_cantilever`
remeshes differently at step 1, but an unmodified export of 5dac601 rerun today differs from
`dev_c9` by the same amounts (6.9e-9, AMGX totals 1499 vs 1519); the stored noise for beam d7
(1.3e-12, measured before C9) is too tight for today's Newton path.

## Go/no-go measurement (C5c criteria)

`bench_gmg_nitsche.py`, Probe B's cases at depths 6–8, f32 and f64 (`use_mixed_precision`, K is
float32), two load steps, up to 6 Newton iterations per step (f32 Newton stalls at its residual
floor, rel. ~2e-3, as Probe D found; the systems are still valid). Every forward Newton system is
solved by GMG; AMGX (today's configuration) is timed on the first system of each case (cold =
fresh JAX-AMG cache, resetup, warm). One RTX A6000. Times in seconds; "update" is the median warm
`update_values` (RAP, warm Lanczos, block inverse, coarse Cholesky), "solve" the median PCG time.

| case | DOFs | GMG its per Newton system | OC | setup | update | solve | AMGX its / cold / resetup / warm |
|---|---|---|---|---|---|---|---|
| sphere d6 f32 | 55 893 | 6 6 5 6 6 5 5 5 5 | 1.20 | 0.10 | 0.024 | 0.021 | 115 / 0.49 / 0.10 / 0.06 |
| sphere d7 f32 | 238 827 | 6 6 5 5 5 5 | 1.21 | 0.15 | 0.036 | 0.033 | 193 / 0.77 / 0.41 / 0.24 |
| sphere d8 f32 | 1 112 991 | 7 6 5 5 5 5 | 1.21 | 0.27 | 0.101 | 0.094 | 324 / 2.56 / 2.02 / 1.54 |
| sphere d6 f64 | 55 893 | 7 6 7 6 | 1.20 | 0.10 | 0.025 | 0.024 | 134 / 0.77 / 0.12 / 0.10 |
| sphere d7 f64 | 238 827 | 7 6 7 6 | 1.21 | 0.14 | 0.037 | 0.045 | 232 / 1.60 / 0.58 / 0.50 |
| sphere d8 f64 | 1 112 991 | 8 7 8 7 | 1.21 | 0.28 | 0.108 | 0.153 | 409 / 6.52 / 3.54 / 3.44 |
| beam d6 f32 | 39 381 | 7 5 6 5 5 5 | 1.23 | 0.09 | 0.024 | 0.020 | 242 / 0.50 / 0.19 / 0.16 |
| beam d7 f32 | 224 823 | 8 6 7 6 6 6 | 1.18 | 0.14 | 0.028 | 0.038 | 509 / 1.01 / 0.66 / 0.69 |
| beam d8 f32 | 894 543 | 9 7 8 7 6 6 | 1.18 | 0.34 | 0.079 | 0.106 | 845 / 4.08 / 3.48 / 3.81 |
| beam d6 f64 | 39 381 | 8 6 6 7 8 6 7 7 | 1.23 | 0.09 | 0.023 | 0.027 | 197 / 0.71 / 0.15 / 0.12 |
| beam d7 f64 | 224 823 | 9 7 8 9 9 7 8 9 | 1.18 | 0.14 | 0.027 | 0.058 | 371 / 1.71 / 0.75 / 0.72 |
| beam d8 f64 | 894 543 | 10 8 9 10 10 8 9 9 | 1.18 | 0.29 | 0.078 | 0.156 | 606 / 6.63 / 4.17 / 4.14 |
| bunny d6 f32 | 119 730 | 17 12 16 9 9 9 | 1.20 | 0.14 | 0.022 | 0.051 | 333 / 0.70 / 0.31 / 0.24 |
| bunny d7 f32 | 563 964 | 18 12 17 10 9 9 | 1.20 | 0.22 | 0.053 | 0.102 | 596 / 2.12 / 1.72 / 1.71 |
| bunny d8 f32 | 2 630 481 | 21 15 20 13 11 10 | 1.21 | 0.51 | 0.193 | 0.496 | fails (Probe B); Probe D tuned 518 its, 6.8 s |
| bunny d6 f64 | 119 730 | 19 14 18 12 19 14 19 13 | 1.20 | 0.14 | 0.023 | 0.083 | 415 / 1.34 / 0.60 / 0.53 |
| bunny d7 f64 | 563 964 | 19 14 19 14 20 14 19 14 | 1.20 | 0.22 | 0.056 | 0.163 | 751 / 4.99 / 3.27 / 3.22 |
| bunny d8 f64 | 2 630 481 | 22 17 22 18 22 17 22 18 | 1.21 | 0.52 | 0.194 | 0.782 | fails (Probe B); Probe D tuned 485 its, 9.7 s |

- 117 systems, **117 converged**, median **8** iterations, p95 20, max 22.
- Growth of first-system iterations from depth 6 to 8: sphere 1.17× / 1.14×, beam 1.29× / 1.25×,
  bunny 1.24× / 1.16× (f32 / f64): all ≤ 1.3×. No mitigation rung was needed.
- Bunny d8 f64: Newton converges (10 iterations over 2 load steps); peak 34.9 GB against
  45–48 GB for today's AMGX attempt.
- f64 variants: FCG under the f32 hierarchy and a full f64 hierarchy give the same iterations
  (±0.5 median); the f64 hierarchy costs 2–4× the update and 1.7× the solve on the bunny at d8.
  So the default is CG on a float32 hierarchy.
- Sphere and beam at depth 7 ran before the block-Jacobi shift was added; every other case was
  rerun with it, and the sphere/beam reruns gave identical iterations.
- The plan's "100 stored systems" are these 117 in-loop systems (18 cases), not C0 dumps.

## End to end: bench50_subset at depth 8 (`bench50_backend.py`, f64 mixed precision)

Both runs used this tree (`MF_REPO`); "amgx" is `run_baseline.py --compare`, "gmg" the wrapper.
Solve = the benchmark's Newton time; total = preparation + solve. u differs by the relative L2 shown.

| object | DOFs | Newton | linear solve s AMGX → GMG | solve s AMGX → GMG | total s AMGX → GMG | rel L2 du | peak MiB |
|---|---|---|---|---|---|---|---|
| claw-hammer | 113 289 | 5 → 5 | 2.94 → 0.51 | 4.46 → 2.25 (1.98×) | 5.18 → 2.96 | 1.6e-9 | 5 362 → 4 822 |
| elephant | 403 875 | 2 → 2 | 4.44 → 0.57 | 6.55 → 2.90 (2.26×) | 8.50 → 4.84 | 9.3e-9 | 14 140 → 12 896 |
| coffee-mug | 1 259 472 | 3 → 3 | 19.98 → 1.63 | 30.04 → 12.00 (2.50×) | 36.06 → 18.00 | 1.4e-10 | 29 498 → 26 098 |
| jackhammer | 88k | — | — | fails in both | | | |

GMG's per-mesh set-up and per-iteration updates land in "other" (0.23–0.41 s). The remaining
solve time is the tangent (1.3–8.2 s), which GMG does not touch.

Jackhammer (rung `pyamgx` in the benchmark, weak supports): the runner cannot run its pyamgx
rung on today's code (its instrumentation rejects `initial_guess`). With GMG, the first Newton
system solves; the second tangent is indefinite: the float32 and the float64 coarse matrices
are not positive semi-definite and PCG then meets p·Kp < 0. GMG falls back to `"amgx"`
(JAX-AMG), which stalls as it does without GMG. Indefinite tangents are a regime GMG cannot
handle; its fallback must then be the backend the case needs (`gmg_fallback="pyamgx"` here).

## Recommendation for C5c

Go on the C5c iteration criteria: ≤ 1.3× growth (max 1.29×), 117/117 converged, median 8
(p95 20). Against today's AMGX: 19–90× fewer iterations; per Newton system (update + solve) against
AMGX's warm solve 1.3× faster at depth 6, 3.5–19× from depth 7 on; and the bunny at depth 8 solves (0.5 s f32, 0.8 s f64) where AMGX fails and Probe D's tuned
AMGX needs 6.8–9.7 s. Keep AMGX for: small meshes (≲ 10⁵ DOFs), indefinite
tangents (jackhammer: GMG's fallback), and non-octree meshes. Not yet checked: shape-optimization
goldens and adjoint gradients with GMG (the recorder's override does not reach
`ShapeOptTrimmed`), the six depth-8 objects on which JAX-AMG failed, and the stress cases of C5c.

# Stage C5c: go/no-go and the switch to `"gmg"`

Decision: **go**. `cg_backend_assembled` defaults to `"gmg"` (core default, configs, examples,
and the workflow's `linear_solver`, whose new default `"gmg"` sits next to `"jaxamg"` and
`"pyamgx"`). AMGX stays selectable and is the automatic choice where no octree cut exists
(grid meshes, 2-D, scalar systems) and the fallback (`gmg_fallback="amgx"`). Change report:
`baselines/goldens/reports/c5c.md`.

Before the switch, C5c cut GMG's fixed costs: CUDA-graph V-cycle, one host read per PCG
iteration, light updates (λmax and coarse factor reused while solves stay cheap), coarse level
1000 unknowns.

Stress cases (bench50 at depth 8, f64; AMGX = the benchmark's accepted rung of today's ladder):

| object | DOFs | Newton | solve s AMGX → GMG | rel L2 du | note |
|---|---|---|---|---|---|
| horse (jaxamg_4000) | 353 613 | 4 → 4 | 13.19 → 3.23 | 5.4e-7 | |
| bar-stool (pyamgx) | 353 046 | 3 → 3 | 7.97 → 2.63 | 8.6e-8 | |
| park-bench (pyamgx), thin | 399 726 | 3 → 3 | 9.58 → 2.98 | 3.6e-9 | |
| school-chair (pyamgx), thin | 336 039 | 4 → 4 | 11.14 → 2.79 | 1.2e-9 | |
| pogo-stick (jaxamg_4000) | 48 030 | 3 → 3 | 1.87 → 0.51 | 1.3e-5 | |
| loaf-of-bread (10 load steps) | 983 166 | 23 → 23 | 33.96 (pyamgx) → 20.75 | 1.2e-7 | 5 GMG solves fell back to JAX-AMG |
| jackhammer (pyamgx) | 88k | 17 → fails | 18.44 → — | | indefinite tangent at Newton 1; JAX-AMG fallback stalls |
