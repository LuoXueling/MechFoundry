# The energy of MechFoundry's diffuse-Nitsche neo-Hookean body

This note answers the open question of plan stage I5 (and §9 of the plan):
is the residual that `NitscheNeoHookean` solves the gradient of a computable
energy, and is the `skip_d2P=False` tangent its exact Hessian? Both answers
are yes, for the default symmetric form. The code is `core/nitsche_energy.py`,
and the finite-difference checks are in `tests/test_nitsche_energy.py`.

## 1. The discrete form that the code solves

Notation, with the code names in brackets:

- s is the SDF, and φ = ½(1 − tanh(s/ε)) is the phase field (`_phi_nodal`,
  `precompute_qp_phi_grad`). ∇φ points into the body, and −∇φ → n δ_Γ as
  ε → 0.
- w(φ) = (1 − φ_f) φ + φ_f is the volume weight, with the material floor
  φ_f = `phi_floor` (default 10⁻⁴). With `sharp_volumetric` it becomes the
  smoothed step H_s(φ).
- W(F) = μ/2 (J^(−2/3) I₁ − 3) + κ/2 (ln J)², and P = ∂W/∂F
  = μ J^(−2/3) (F − I₁/3 F^(−T)) + κ ln J F^(−T) (`neoHookean.py`).
- ψ_D ∈ {0,1}³ selects the Dirichlet components, ū (`u_bar`) is the
  Dirichlet data, scaled by the load factor s_b; t̄ and n_f are the Neumann
  traction and face normal; β (`beta_qp`) is the per-element penalty from
  `_compute_stabilization_beta`, which is frozen at the reference state.
- χ_D(q) = [ψ_D,q ≠ 0 and φ_q > φ_thr], and likewise χ_N(q), are the per-point
  gates of the Nitsche integrand. φ_thr = `nitsche_phi_threshold`, which
  defaults to φ_f.

There are two quadratures:

- **Standard** (`_standard_quadrature`): 2×2×2 Gauss on every element, with
  w(φ_q) baked into the weights. Band elements get the weight 10⁻¹⁰ instead.
  The integrand is `NeoHookean.stress`.
- **Band** (`_correction_quadrature`, or one quadrature per `NitscheChunk`):
  2×2×2 Gauss, or sub-cell points, on the surface ("band") elements. The
  integrand is `_make_nitsche_stress`.

For every test function v, the residual is

```
R(u)[v] = Σ_std ω_q w_q P(F):∇v
        + Σ_band ω_q { w(φ) P(F):∇v − s_b w(φ) b·v
                       + χ_D [ (P(F)∇φ)·(ψ_D⊙v)                      consistency
                              + σ (DP(F)[∇v] ∇φ)·(ψ_D⊙(u−ū))         symmetry
                              + β|∇φ| (ψ_D⊙(u−ū))·(ψ_D⊙v) ]          penalty
                       − χ_N t̄·v max(0, −∇φ·n_f) }                   Neumann
        − s_b f_body·v − s_b f_N·v
```

Here σ = +1 by default (`_symmetry_sign_mode="default"`), σ = −1 for
`"sym_neg"` and σ = 0 for `"no_sym"`. DP(F)[H] is the Gateaux derivative of P
in the direction H; the code builds it as `dP_v` from `tr_Finv_dF`, `dJ23`,
`dI1`, `dF_inv_T` and `dA`. u lives in the affine space set by the hard
constraints: u = 0 on the six box faces (unless `trim_exterior` is on), and
hanging-node rows u_s = Σ c_sm u_m. Newton solves Cᵀ R = 0 on the free
degrees of freedom.

As ε → 0, with ∇φ dε → −n dΓ, the band terms become today's sharp-interface
Nitsche terms:

```
−∫_Γ (Pn)·v − σ∫_Γ (DP[∇v]n)·(u−ū) + β∫_Γ (u−ū)·v − ∫_Γ t̄·v.
```

## 2. The energy exists (σ = +1)

Define

```
Π(u) = Σ_std ω_q w_q W(F)
     + Σ_band ω_q { w(φ) W(F) − s_b w(φ) b·u
                    + χ_D [ (P(F)∇φ)·g + β/2 |∇φ| |g|² ]   with g = ψ_D⊙(u−ū)
                    − χ_N t̄·u max(0, −∇φ·n_f) }
     − s_b f_body·u − s_b f_N·u.
```

The first variation in the direction v is computed term by term:

- D_u W(F)[v] = P:∇v.
- D_u [(P(F)∇φ)·g][v] = (DP(F)[∇v]∇φ)·g + (P(F)∇φ)·(ψ_D⊙v). The first part
  is the symmetry term with σ = +1, and the second is the consistency term.
- D_u [½|g|²][v] = g·(ψ_D⊙v). Since ψ_D is 0/1, this is the penalty term.
- The body, Neumann and load terms are linear in u.

Hence **DΠ(u)[v] = R(u)[v] exactly, for σ = +1**. The quadrature points,
weights, per-point arrays (φ, ∇φ, |∇φ|, β, ū, ψ_D, t̄, n_f), floor and gates
are the residual's own, so the identity also holds for the discrete sums,
not only for the integrals.

Some details make this work:

- The gates χ_D and χ_N depend on φ and ψ, not on u. So Π is C^∞ in u on
  {J > 0}. The φ threshold is therefore not a switch in u. The plan's worry
  in I5 step 1 does not arise for the solver. It is a switch only in the
  design SDF, which matters for shape derivatives, not for IPC.
- β does not depend on u: it is computed once per mesh build from the mesh,
  the material and φ. (The old `update_beta_per_newton` option recomputed the
  same β every Newton iteration; it is retired and ignored.)
- ū and t̄ are fixed within a load step. Π is evaluated at the current load
  factor and the current scaled ū, the state that `_evaluate_residual` uses.
- The hard box Dirichlet rows and the hanging-node rows are constraints on
  the domain of Π. The constrained gradient is Cᵀ∇Π, which is exactly what
  Newton drives to zero.

**Why the general warning does not apply.** "Symmetric Nitsche at finite
strain is not the gradient of an energy" is true for the forms whose
symmetry term is *not* DP(F)[∇v]. Three examples:

1. The reference-linearised symmetry term C₀[∇v]∇φ·g together with the
   P(F) consistency term. Its Jacobian has the boundary part
   A(F)[∇w]∇φ·ψv + C₀[∇v]∇φ·ψw. That is not symmetric unless A(F) = C₀,
   where A = ∂P/∂F.
2. Current-configuration Cauchy-stress forms with deformed normals.
3. The non-symmetric σ = −1 and σ = 0 variants. Their Jacobians differ from
   their transposes by (1 − σ)(…) ≠ 0. A C¹ map on a simply connected set is
   a gradient only if its Jacobian is symmetric, so they have no energy.

MechFoundry's symmetry term is the exact Gateaux derivative of the stress.
This makes it the nonlinear version of the textbook Nitsche energy
½a(u,u) − ∫σ(u)n·(u−g) + β/2∫|u−g|²: ½a becomes ∫W, and σ(u)n becomes
P(F)n.

**Answer to (a):** yes, an exact energy exists for today's default form.
**Answer to (b):** no variant is needed. Π is the potential of the residual
that is solved today, so the discrete solution, its accuracy, its
consistency and the adjoint stay as they are. The variants I considered are
all worse:

- **Penalty-only**, Π = ∫wW + β/2∫|∇φ||g|². It is convex in the boundary
  term but not consistent: it has an O(1/β) boundary error.
- **Reference-linearised Nitsche**, with ∫C₀[∇u]∇φ·g in Π. It has an energy,
  but its consistency term uses C₀∇u instead of P(F). That leaves an O(|∇u|²)
  inconsistency at finite strain.
- **σ = −1.** It has no energy, and its K is non-symmetric.

## 3. The exact Hessian, and why the tangent omits a term

```
D²Π(u)[v,w] = Σ_std ω w A(F)[∇w]:∇v
            + Σ_band ω { w(φ) A[∇w]:∇v
                         + χ_D [ (A[∇w]∇φ)·ψ_D⊙v + (A[∇v]∇φ)·ψ_D⊙w       (cons. + sym.)
                                + (D²P(F)[∇v,∇w]∇φ)·g                    (the "d²P" term)
                                + β|∇φ| (ψ_D⊙w)·(ψ_D⊙v) ] }
```

This is exactly `_make_nitsche_tangent` with `skip_d2P_flag = 0`. I checked
its d²P block line by line against D²P = D³W:

- The isochoric part comes from differentiating μ(dJ23·A + J^(−2/3)dA).
- The volumetric part comes from differentiating κ(tr F^(−1)H F^(−T) + ln J G).
- The derivative of G = −F^(−T)HᵀF^(−T) is (B₂B₁ + B₁B₂)F^(−T).

The finite-difference checks below confirm the block. D²P is symmetric in
its two arguments, so K is symmetric. Today's `skip_d2P=False` path is
correct.

The skip_d2P=True tangent K_GN drops the term (D²P[∇v,∇w]∇φ)·g. That term is
**weighted by the boundary gap g = ψ_D(u−ū)**. This is the same structure as
Gauss–Newton, which drops the residual-weighted second derivatives:

- At any state where the gap is not zero, K_GN ≠ ∂R/∂u. This includes the
  converged state, because a diffuse Nitsche solution has a small but
  non-zero gap. So Newton with K_GN converges only linearly, at a rate
  proportional to the gap.
- K_GN does not depend on the gap. With β ≥ β_min(F), it is SPD, by the
  usual Nitsche argument: the inverse estimate
  ∫_band |∇φ| |A[∇v]|² ≤ C_I ∫ w A[∇v]:∇v, then Young's inequality. So
  −K_GN⁻¹R is always a descent direction for Π.
- The d²P term has size ~ |D²P| |g| ∫_band |∇φ| |∇v|², which is
  ~ (C |g|/h) × (volume stiffness), by the same inverse estimate. Therefore
  **D²Π is SPD when the gap is small compared to the band element size h**,
  as it is near a converged solution. It can be **indefinite when |g| is a
  sizeable fraction of h**. This happens at the start of a load step whose
  Dirichlet increment Δū is comparable to h.

  The two regimes need different treatment. Near the solution, the exact
  Hessian gives quadratic convergence. Far from it, K_GN is the natural
  PSD replacement for the Hessian: it drops exactly the indefinite,
  gap-weighted part. A diagonal shift is a cruder choice.

The measurements are in section 4.

## 4. Verification and measurements

### 4.1 Finite differences

The checks run on the Warp `cpu` device in double precision
(`use_mixed_precision`, `tangent_f64`):

- **Meshes.** Hanging-node octrees from `hierarchical_extraction`
  (init depth 2–3, depth 4–5), with ε = h/2.
- **Bodies.** A sphere (R = 0.5) with a Dirichlet cap ū = 0 and a Neumann
  cap. A box (1 × 0.6 × 0.6) with a clamped face and a componentwise
  Dirichlet face (u_x = 0.05, u_y = 0.02).
- **State.** A smooth non-zero displacement (amplitude 0.05) plus noise. The
  direction d is a random unit vector.
- **Raw quantities.** R and K are taken before condensation and projection,
  so the checks cover every node, hanging nodes and box nodes included.

Each quantity is a relative error. The columns are:

- E→R: |central FD of Π − R·d| / |R·d|.
- R→K: ‖central FD of R − K·d‖ / ‖central FD of R‖, for K_exact and for K_GN.
- asym: ‖K − Kᵀ‖_F / ‖K‖_F.

| case | nodes | E→R t=1e-2 | t=1e-3 | t=1e-4 (best) | R→K_exact t=1e-3 | t=1e-5 | R→K_GN (any t) | asym |
|---|---|---|---|---|---|---|---|---|
| sphere d4 | 2,773 | 2.0e-5 | 2.0e-7 | 2.1e-9 (4.7e-10) | 4.8e-8 | 2.6e-11 | 2.5e-2 | 6e-17 |
| sphere d5 | 10,313 | 3.1e-5 | 3.1e-7 | 8.8e-9 | 4.8e-8 | 3.4e-11 | 3.5e-2 | 6e-17 |
| box d4 | 2,677 | 1.3e-6 | 1.3e-8 | 2.5e-10 (1.6e-11) | 3.5e-8 | 5.7e-11 | 1.1e-1 | 6e-17 |
| box d5 | 8,553 | 2.2e-5 | 2.2e-7 | 2.9e-8 (7.0e-9) | 5.3e-8 | 7.2e-11 | 1.6e-1 | 6e-17 |
| sphere d4, sub-cell (flat), B ≠ 0 | 2,773 | 1.4e-5 | 1.4e-7 | 3.1e-9 | 4.9e-8 | 1.0e-10 | 2.6e-2 | 6e-17 |
| box d4, sub-cell chunks, B ≠ 0 | 2,677 | 9.7e-7 | 9.7e-9 | 5.1e-12 | 3.6e-8 | 3.0e-10 | 1.2e-1 | 6e-17 |

The E→R error falls by 100× per decade of t, which is O(t²), until
round-off sets in at 10⁻⁹–10⁻¹¹. So Π is the potential of R. R→K_exact also
falls as O(t²), to 10⁻¹¹, so K_exact = ∂R/∂u. K_GN keeps a constant 2–16%
error: that is the d²P term. Both matrices are symmetric to machine
precision.

### 4.2 Newton iterations: skip_d2P vs exact vs hybrid

Three tangents were compared on the same cases:

- **GN**: today's default, `skip_d2P=True`.
- **exact**: `skip_d2P=False`.
- **hybrid**: GN on the first Newton iteration of each load step, exact
  afterwards.

The residual, and hence the converged solution, is the same for all three.
The line search is off, so that the steps are the plain Newton steps. Each
cell counts the linear solves needed to reach a relative residual of 10⁻⁶ /
10⁻⁸, summed over the load steps. "fail" means the run broke down: a NaN
residual (J ≤ 0) after the first step, or a JAX-AMG PCG solve that did not
converge on the indefinite K.

**Synthetic large-deformation cases** (ε = h/2, double precision):

- On the CPU, the linear solves are sparse direct solves, so the tangent is
  the only difference between the runs.
- On the GPU (RTX A6000, through `gpu_run.sh`), the solver is JAX-AMG, as in
  production.
- "box" is the box of 4.1 with its right face pulled by amp × (0.05, 0.02).
  The initial gap per load step is |Δū| = 0.054 amp / steps. That is
  0.09 h (box d4, amp 0.2) and 0.43 h (box d4, amp 1; box d5, amp 0.5;
  box d6, amp 1 in 4 steps). It is 0.86 h for box d6, amp 0.5. "sphere" is the Neumann-loaded sphere, with its
  traction scaled by amp; its Dirichlet data are ū = 0.

| case | GN | exact | hybrid |
|---|---|---|---|
| box d4, amp 0.2, 1 step (CPU) | 2 / 3 | 3 / 3 | 2 / 2 |
| box d4, amp 1, 1 step (CPU) | 3 / 4 | fail (NaN) | 2 / 3 |
| box d4, amp 1, 4 steps (CPU) | 10 / 14 | 12 / 12 | 8 / 11 |
| box d5, amp 0.5, 1 step (CPU) | 2 / 3 | fail (NaN) | 2 / 3 |
| box d5, amp 1, 4 steps (CPU) | 10 / 14 | 12 / 16 | 8 / 9 |
| sphere d4, amp 1 (CPU) | 4 / 5 | 3 / 3 | 3 / 3 |
| sphere d4, amp 4 (CPU) | 5 / 6 | 3 / 4 | 3 / 4 |
| sphere d5, amp 2 (CPU) | 4 / 5 | 3 / 3 | 3 / 3 |
| box d6, amp 0.5, 1 step (GPU, JAX-AMG) | 2 / 3 | fail (PCG) | 2 / 3 |
| box d6, amp 1, 4 steps (GPU, JAX-AMG) | 9 / 13 | fail (PCG) | 8 / 9 |
| sphere d6, amp 4 (GPU, JAX-AMG) | 10 / 14 | 4 / 4 | 4 / 4 |

Two examples show the convergence rates:

- Box d6, amp 1, first load step:
  - GN: 5.5e-1 → 3.7e-5 → 4.2e-8 → 1.7e-10, linear at a rate of about 10⁻³.
  - Hybrid: 5.5e-1 → 3.7e-5 → 2.3e-9, quadratic once it is exact.
- Sphere d6, amp 4:
  - GN: 15 iterations, at a rate of about 0.35.
  - Exact and hybrid: 2.7e-3 → 4.5e-3 → 6.5e-5 → 9.1e-8 → 2.5e-12.

**Why the exact tangent fails.** At u = 0, the start of the step, I took the
dense spectrum of the condensed, projected K on the box at depth 4. The
eigenvalues are Jacobi-scaled, and 4,713 free degrees of freedom remain.

| | amp 0.2 (gap 0.09 h) | amp 1 (gap 0.43 h) |
|---|---|---|
| λ_min of K_GN | +4.8e-3 | +4.8e-3 |
| λ_min of K_exact | +4.8e-3 | **−10.2** |

K_GN does not depend on the gap. K_exact becomes strongly indefinite once
the gap is a sizeable fraction of h, as section 3 predicts. After the first
GN step the gap is at the level of the Nitsche error, and K_exact is then
SPD and quadratically convergent.

**Production cases** (bench50_subset, through `workflow_tool.run_forward`):
mixed precision, relative tolerance 10⁻⁶, JAX-AMG, RTX A6000.

| case | DOFs | Newton iterations GN / exact / hybrid | Nitsche tangent per iteration, GN → exact |
|---|---|---|---|
| lighthouse d7 | 99,702 | 2 / 2 / 2 | 180 → 187 ms (+4%), then 135 → 137 ms |
| coffee-mug d7 | 260,466 | 2 / 2 / 2 | 430 → 434 ms (+1%), then 387 → 390 ms |

These are small-strain runs (E ≈ 10¹¹ Pa), where the gap and the d²P term
are negligible. The residual histories agree to 3 digits; for example
4.6e5 → 13.8 → 3.8e-4 on the lighthouse. The extra cost of the d²P block is
1–4% of the Nitsche tangent. It is evaluated only at Dirichlet-active band
points. That is far from the "~38% faster" that the `_make_nitsche_tangent`
docstring claims for skipping it.

## 5. Recommendation

### For the forward `NitscheNeoHookean` path (Part 1)

The exact tangent alone must **not** become the default. It fails, with a
NaN or a non-converging PCG, whenever a Dirichlet increment is a sizeable
fraction of h (4 of the 11 large-deformation runs above).

The **hybrid rule is never worse than today's GN in any measured case**:

- It is strictly better in 9 of the 11 synthetic cases at 10⁻⁸, and equal
  in the other 2. For example: 14 → 4 iterations on the GPU sphere, 13 → 9
  on the GPU box with 4 steps, and 14 → 9 on the CPU box at depth 5 with 4
  steps.
- It is equal on the production cases.
- It costs 1–4% more per Nitsche tangent.

By the change policy, it replaces `skip_d2P=True` outright: the residual
and the solution are unchanged, and the solver is no slower. The option
`skip_d2P` can then go. The change is about 5 lines in `_add_to_tangent`
and `_pre_newton_iteration`: use skip on iteration 0 of every load step,
exact afterwards.

Stage C9 made this change (branch `stage/c9`). The choice is made in one
place in `AbstractField.step()` (`self._tangent_skip_d2P`), which
`_add_to_tangent` reads; the converged (tape) pass is always exact, so the
adjoint's K is dR/du. An exact iteration is redone with K_GN when its solve
fails, its update is NaN, its line search fails, or its update is not a
descent direction (-R·du ≤ 0, the negative-curvature test, because neither
JAX-AMG nor Warp's CG reports p·Kp ≤ 0). The `skip_d2P` option is gone.

### For C8 (values-only tangent)

If the hybrid rule becomes the path, the values-only kernel must support
`skip_d2P_flag = 0`. Otherwise every iteration after the first falls back
to `fem.integrate`. What to port:

- **Where.** Only at Dirichlet-active band points (χ_D = 1), with
  g_q = ψ_D⊙(u_q − ū_q), a vector per point.
- **What.** The extra block is the F-Hessian of the scalar
  Φ_q(F) = (P(F)∇φ_q)·g_q, a symmetric 9×9 matrix
  H_q[(i,k),(j,l)] = ∂²Φ_q/∂F_ik∂F_jl. It enters as
  K_ab[i,j] += ω_q Σ_kl H_q[(i,k),(j,l)] ∂_kN_a ∂_lN_b.
  This is the same "two gradients through a 9×9" contraction as the volume
  term. So the per-point kernel can fold it in: A_eff = w(φ)A + χ_D H_q, and
  the per-block kernel stays unchanged.
- **How to compute H_q.** Either evaluate the existing d²P expression of
  `_make_nitsche_tangent` for the 9×9 unit pairs (H₁, H₂), contracting each
  with ∇φ and g, or use a closed form.
- **Cost and storage.** It costs 81 more numbers per Dirichlet point in the
  buffer, or none if A_eff replaces A.
- **Keep the flag at run time.** The flag must stay a runtime argument, not
  a compile-time constant, because the hybrid rule switches it per
  iteration.
- **C8's acceptance test.** C8's test "a directional finite difference of R
  matches K·d to 10⁻⁶ in double precision" passes only for the exact
  tangent, or at u = ū on the band. With `skip_d2P=True`, at a generic
  non-zero state, the mismatch is 2–16% (section 4.1). C8 should run that
  check with `skip_d2P_flag = 0`, or on its parity test against
  `fem.integrate` only.
