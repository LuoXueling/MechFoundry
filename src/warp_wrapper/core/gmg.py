"""Geometric multigrid (GMG) preconditioner for octree hex meshes (stage C5a).

The hierarchy is built from an :class:`~.octree_cut.OctreeCut` and the
condensed, Dirichlet-projected system matrix ``K`` that MechFoundry solves
(``K = Cᵀ K C`` with identity rows on Dirichlet components and on hanging
slaves, one 3×3 block row per mesh node, in the cut's node order).

Levels (methodology section 8)
------------------------------
* Level 0 is the cut itself.  Each coarser candidate comes from the
  previous one by a family-merge step (default): every family of sibling
  leaves that has no finer vertex neighbour merges into its parent, which
  keeps vertex balance.  With ``coarsening="clamp"`` a candidate is instead
  the clamp of the previous one one level up (``clamp_cut``); on uniform
  cuts both rules give the same levels, and below the coarsest leaf level
  both yield uniform grids.  Either way every level has only edge and face
  hanging nodes and no master is a slave.  The hierarchy stops at the first
  candidate with at most ``coarse_max_dofs`` free unknowns.
* Optionally, weak levels are skipped: a candidate whose free unknowns
  exceed ``skip_weak_ratio`` times those of the last kept level is not kept,
  and the prolongations across it are composed (fix 1 of the methodology).
  Off by default: on edge-graded boxes it lets iterations grow with depth.

Prolongation (lattice parity, no point location)
------------------------------------------------
For a clamp step, let ``u`` be a fine node's lattice index at the fine level
``l + 1``.  If all
components are even the node is a coarse node (weight 1).  Otherwise, with
``k`` odd components, it takes the ``2^k`` coarse nodes obtained by rounding
each odd component down or up, with weight ``2^-k``.  Coarse slaves are
expanded into their masters (one pass suffices because masters are never
slaves).  A family step uses the same rule at the level of the merged parent
cell that contains the node.  Blocks are ``w · diag(free_f ⊙ free_c)``: fine slave and Dirichlet
rows and coarse slave and Dirichlet columns are zero.  A coarse component is
Dirichlet when its coincident fine node is; a coarse component whose column is
empty is treated as fixed.

Coarse operators
----------------
``A_c = R A P`` with ``R = Pᵀ`` stored explicitly.  The two Warp ``bsr_mm``
products are run once in ``"compact"`` mode to find the patterns (the symbolic
phase); every later :meth:`GMGHierarchy.update_values` reruns them in
``"masked"`` mode on the stored patterns, which is a pure gather with no sort
and no atomics.  Those masked products run from product plans built once per
pattern (``_MMPlan``: each output block's contributing block pairs in Warp's
order), bit for bit Warp's masked ``bsr_mm``.  Identity is then added on fixed coarse components and the
coarse matrix is symmetrised blockwise (exactly symmetric in both precisions).

Smoother, coarse solve, cycle
-----------------------------
Chebyshev of degree ``cheb_degree`` on 3×3 block Jacobi over
``[cheb_lo_ratio·λ, cheb_hi_factor·λ]``, ``λ`` from ``lanczos_steps`` steps of
CG-Lanczos on ``D⁻¹A``.  The coarsest level is inverted densely (float64
Cholesky in torch; up to ``GMGHierarchy.COARSE_INVERSE_MAX`` unknowns and a
diagonally scaled condition number of ``COARSE_INVERSE_COND_MAX`` its explicit
inverse is formed
once per full update and applied by one Warp product, otherwise the factor
solves on Warp's stream).  The V-cycle uses
the same smoother before and after the coarse correction, so it is a
symmetric positive definite preconditioner for CG (up to rounding).  In
single precision the fine matrix itself is only symmetric to rounding, so
flexible CG (``krylov="fcg"``) is available as a safeguard.

Stage C5b wires it into MechFoundry as ``cg_backend_assembled="gmg"``
(``utils.solve_linear_system`` and the glue below); since stage C5c it is
the default backend, with AMGX where no octree cut exists and as fallback.

MechFoundry glue for the GMG preconditioner (``cg_backend_assembled="gmg"``)
----------------------------------------------------------------------------
Stage C5b added it; since C5c it is the default.  Fields without an octree mesh
(grid meshes) and 2-D problems use AMGX automatically (``AbstractField.
_init_solver_cache`` and ``utils.solve_linear_system`` check the capability).

The hierarchy lives in a per-mesh cache dict (``_mesh_cache["gmg_cache"]``),
built lazily at the first solve on a mesh from
``params.octree_mesh`` (the trimmed mesh: its ``octree_cut`` reference when it
has one, else ``OctreeCut.from_octree_dict``), the
field's free mask and its hanging-node constraint groups.  ``step()`` calls
:func:`update` after the Dirichlet projection of every tangent; the adjoint
receives the same cache dict, so it reuses the tape pass's values.

Precision.  The hierarchy follows ``K`` (MechFoundry's tangent is float32
unless ``tangent_f64``); if a float32 hierarchy fails (a coarse matrix that is
not positive semi-definite, a Lanczos breakdown), it is rebuilt once in
float64 before GMG falls back.  With ``use_mixed_precision`` the outer Krylov solve
runs in float64 on a float64 copy of ``K`` and the float32 V-cycle is the
preconditioner (vectors are cast at its boundary).  An explicitly requested
float32 hierarchy (``gmg_options={"precision": "f32"}``, e.g. under a float64
``K``) has two more safeguards: a failed build is retried in float64 as well,
and a solve that fails with it (no convergence, a V-cycle or a search direction
that is not positive definite, after the light-update and λmax retries) has
the hierarchy rebuilt in float64 and is solved again before the fallback
backend is used; so is a refresh with cold λmax estimates that a caller
asks for after a failed solve of its own (``update(lanczos_steps=)``, e.g. a
Krylov loop around ``GMGHierarchy.vcycle``).  These switch the mesh to float64
for good (logged; counted in ``cache["f32_fallbacks"]``).

Tolerances default to JAX-AMG's (5e-6 relative in float32, 1e-6 in float64,
relative to ``‖b − K x₀‖`` as AMGX's ``RELATIVE_INI``), so the backends stop at
the same accuracy.  ``gmg_options={"stop": "rz"}`` stops at
``rᵀz ≤ tol r₀ᵀz₀`` instead (``GMGOptions.stop``, libuipc's test; ``gmg_tol``
then defaults to 1e-4); it applies to every solve through the cache, the
adjoint's included.  If GMG fails (no octree mesh, a non-SPD level, no
convergence within ``maxiter``) the solve is redone with ``gmg_fallback``
(default ``"amgx"``) and the reason is logged once per mesh.  GPU errors
(:func:`is_gpu_error`: out of device memory, a CUDA error, a failed Warp
allocation) are not GMG failures and are raised: the fallback backend runs on
the same device and would meet them again, or, after a sticky CUDA error,
compute on a broken context.

Parameters read from the field (all optional):
``gmg_options`` (dict of :class:`~.gmg.GMGOptions` fields), ``gmg_tol``,
``gmg_maxiter``, ``gmg_fallback``.
"""

from __future__ import annotations

import contextlib
import math
import time
import weakref
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import warp as wp
from warp._src.types import Any
from warp.sparse import (
    BsrMatrix,
    bsr_assign,
    bsr_block_index,
    bsr_copy,
    bsr_get_diag,
    bsr_matrix_t,
    bsr_mm,
    bsr_mv,
    bsr_row_index,
    bsr_set_from_triplets,
    bsr_transposed,
    bsr_zeros,
)

from .launch_cache import launch as _launch
from .octree_cut import (
    OctreeCut,
    SortedKeySet,
    _compact1by2_w,
    _find_w,
    _part1by2_w,
    referenced_cut,
    clamp_cut,
    leaves_to_mesh,
    morton_decode,
    morton_encode,
    node_key,
)
from .utils import array_cast as _array_cast

__all__ = [
    "GMGOptions",
    "GMGHierarchy",
    "solve_gmg",
    "IndefinitePreconditioner",
    "is_gpu_error",
    "parity_prolongation_triplets",
    "slave_expansion",
    "slave_mask",
    "coarse_pattern",
    "coarsen_families",
    "family_prolongation_triplets",
    "bsr_to_torch",
    "bsr_from_torch",
    "bsr_from_compact",
    "element_pair_keys",
    # MechFoundry glue
    "make_cache",
    "update",
    "solve",
]


class IndefinitePreconditioner(RuntimeError):
    """PCG met r·M⁻¹r ≤ 0: the V-cycle is not positive definite.

    On an SPD ``K`` this means a Chebyshev interval missed the top of the
    spectrum of D⁻¹A (``GMGHierarchy._setup_smoother``): beyond about
    1.05 × its upper end the smoother's residual polynomial exceeds 1 in
    magnitude, and the V-cycle loses definiteness.  ``solve`` then
    re-estimates λmax with a converged Lanczos run and retries.
    """


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


@dataclass
class GMGOptions:
    """Options of the GMG preconditioner (plan C5a "New API").

    ``coarsening="family"`` (default) merges, per step, every family of
    sibling leaves whose merge keeps vertex balance (fix 2 of the methodology
    for graded cuts; it falls back to a clamp step when no family can merge).
    ``"clamp"`` makes level ``l`` the clamp of the cut at ``l``.  On uniform
    cuts both give the same levels.  On graded cuts clamping coarsens weakly
    (free-unknown ratios above 0.9 per level near a refined edge), and the
    C5a box benchmark found family merges flat at 8 PCG iterations from depth
    5 to 8 with operator complexity 1.15-1.33, where clamping needs complexity
    up to 3.8 and clamping with ``skip_weak_ratio=0.6`` (fix 1, the plan's
    default) grows from 9 to 23 iterations.  So fix 1 is off by default.

    ``precision=None`` follows the scalar type of ``K``.  ``"f32"`` with an
    f64 ``K`` builds a single-precision hierarchy under a double-precision
    outer Krylov solve (vectors are cast at the preconditioner boundary).

    ``lanczos_warm_steps`` (C5b): after the first :meth:`GMGHierarchy.update_values`
    on a topology, each level's λmax estimate is warm-started from the previous
    top Ritz vector and runs this many Lanczos steps instead of
    ``lanczos_steps`` (Newton tangents change little between iterations).
    ``0`` restarts from a random vector with ``lanczos_steps`` every time.

    ``jacobi_shift`` (C5b): relative shift of each 3×3 diagonal block before
    its (float64) inversion; ``None`` = 1e-6 in a float32 hierarchy, 1e-12 in
    float64.  Needed for barely cut coarse nodes on Nitsche systems.

    ``stop`` (PCG's stopping test, ``krylov="cg"`` and ``"fcg"``):
    ``"residual"`` (default) stops at ``‖r‖ ≤ tol ‖b‖`` (or ``tol ‖r₀‖``,
    :func:`solve_gmg`'s ``relative_to_initial``), tested every iteration.
    ``"rz"`` stops at ``rᵀz ≤ tol r₀ᵀz₀`` (z = M⁻¹r, the preconditioned
    residual; from a given x₀ the smaller of r₀ᵀz₀ and the zero start's
    bᵀM⁻¹b), libuipc's test (its fused PCG,
    ``tol_rate``, on |rᵀz|): rᵀz is the squared M⁻¹-norm of r, so ``tol = 1e-4`` there
    is about ``1e-2`` on ``‖r‖_{M⁻¹} / ‖r₀‖_{M⁻¹}``.  As libuipc, the test
    comes after the V-cycle of the new residual, and an iteration whose rᵀz
    passes it makes no update (the returned x is the one it tested).

    ``rz_cap`` (with ``stop="rz"``; None: libuipc's test alone): the test
    also asks ``‖r‖ ≤ rz_cap ‖b‖`` (r the recursive residual), an inexact
    Newton forcing term.  rᵀz weighs r by M⁻¹, nearly blind to the stiff
    modes of a near-incompressible body: on a sphere with E = 1e11, ν = 0.499
    rᵀz passes after 1–3 iterations at ‖r‖ = 1–14 ‖b‖ (the energy error is
    still below 1 %), a Newton iteration then leaves a force residual larger
    than the one it started from, and a Newton loop that stops on that
    residual stalls.  The cap keeps every update reducing it.
    """

    smoother: str = "chebyshev"
    cheb_degree: int = 3
    cheb_lo_ratio: float = 1.0 / 20.0
    cheb_hi_factor: float = 1.15
    lanczos_steps: int = 10
    lanczos_warm_steps: int = 4
    jacobi_shift: Optional[float] = None
    cuda_graph: bool = True
    coarse_max_dofs: int = 1000
    coarse_solver: str = "dense"
    skip_weak_ratio: Optional[float] = None
    coarsening: str = "family"
    precision: Optional[str] = None
    krylov: str = "cg"
    stop: str = "residual"
    rz_cap: Optional[float] = None
    tol: float = 1e-8
    maxiter: int = 200
    seed: int = 1234

    def __post_init__(self):
        if self.smoother != "chebyshev":
            raise ValueError(f"unsupported smoother {self.smoother!r} (only 'chebyshev')")
        if self.coarse_solver != "dense":
            raise ValueError(
                f"unsupported coarse_solver {self.coarse_solver!r} "
                "(C5a implements 'dense'; 'jaxamg' is deferred)"
            )
        if self.coarsening not in ("clamp", "family"):
            raise ValueError(f"coarsening must be 'clamp' or 'family', got {self.coarsening!r}")
        if self.precision not in (None, "f32", "f64"):
            raise ValueError(f"precision must be None, 'f32' or 'f64', got {self.precision!r}")
        if self.krylov not in ("cg", "fcg"):
            raise ValueError(f"krylov must be 'cg' or 'fcg', got {self.krylov!r}")
        if self.stop not in ("residual", "rz"):
            raise ValueError(f"stop must be 'residual' or 'rz', got {self.stop!r}")
        if self.rz_cap is not None and not self.rz_cap > 0.0:
            raise ValueError(f"rz_cap must be None or > 0, got {self.rz_cap!r}")
        if self.cheb_degree < 1:
            raise ValueError("cheb_degree must be >= 1")
        if self.lanczos_warm_steps < 0:
            raise ValueError("lanczos_warm_steps must be >= 0")


# ---------------------------------------------------------------------------
# Warp kernels (generic over float32 / float64)
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _k_cheb_first(
    r: wp.array(dtype=Any),
    dinv: wp.array(dtype=Any),
    x: wp.array(dtype=Any),
    d: wp.array(dtype=Any),
    c: Any,
    accumulate: int,
):
    i = wp.tid()
    di = c * (dinv[i] * r[i])
    d[i] = di
    if accumulate != 0:
        x[i] = x[i] + di
    else:
        x[i] = di


@wp.kernel(enable_backward=False)
def _k_cheb_step(
    r: wp.array(dtype=Any),
    dinv: wp.array(dtype=Any),
    x: wp.array(dtype=Any),
    d: wp.array(dtype=Any),
    c1: Any,
    c2: Any,
):
    i = wp.tid()
    di = c1 * d[i] + c2 * (dinv[i] * r[i])
    d[i] = di
    x[i] = x[i] + di


@wp.kernel(enable_backward=False)
def _k_add_inplace(x: wp.array(dtype=Any), y: wp.array(dtype=Any)):
    i = wp.tid()
    x[i] = x[i] + y[i]


@wp.kernel(enable_backward=False)
def _k_mask(x: wp.array(dtype=Any), m: wp.array(dtype=Any)):
    i = wp.tid()
    x[i] = wp.cw_mul(x[i], m[i])


@wp.kernel(enable_backward=False)
def _k_fixed_out(
    x: wp.array(dtype=Any), r: wp.array(dtype=Any), dinv: wp.array(dtype=Any),
    free: wp.array(dtype=Any), fixed: wp.array(dtype=Any),
):
    # free components keep the cycle's result; fixed components (identity or
    # decoupled rows of K: Dirichlet components, hanging slaves) get the exact
    # block-Jacobi value, so the preconditioner stays nonsingular there
    i = wp.tid()
    x[i] = wp.cw_mul(x[i], free[i]) + wp.cw_mul(dinv[i] * r[i], fixed[i])


@wp.func
def _shifted_inverse(blk: Any, shift: wp.float64, out_blk: Any):
    # (d + shift tr I)⁻¹ of a 3×3 block d (cast to float64), tr = trace(d) / 3, returned as out_blk's type
    # (``GMGHierarchy._invert_blocks``); 0 for a zero block (tr = 0), NaN for a singular one
    d = wp.mat33d()
    for r in range(3):
        for c in range(3):
            d[r, c] = wp.float64(blk[r, c])
    tr = (d[0, 0] + d[1, 1] + d[2, 2]) / wp.float64(3.0)
    inv = wp.mat33d()
    if tr != wp.float64(0.0):
        a = shift * tr
        d[0, 0] = d[0, 0] + a
        d[1, 1] = d[1, 1] + a
        d[2, 2] = d[2, 2] + a
        if wp.determinant(d) == wp.float64(0.0):
            inv = wp.mat33d() * wp.float64(wp.nan)
        else:
            inv = wp.inverse(d)
    o = out_blk
    for r in range(3):
        for c in range(3):
            o[r, c] = type(o[0, 0])(inv[r, c])
    return o


@wp.kernel(enable_backward=False)
def _k_invert_blocks(diag: wp.array(dtype=Any), shift: wp.float64, out: wp.array(dtype=Any)):
    i = wp.tid()
    out[i] = _shifted_inverse(diag[i], shift, out[i])


@wp.kernel(enable_backward=False)
def _k_invert_diag_blocks(offsets: wp.array(dtype=int), row_counts: wp.array(dtype=int),
                          columns: wp.array(dtype=int), values: wp.array(dtype=Any), shift: wp.float64,
                          out: wp.array(dtype=Any)):
    # ``_k_invert_blocks`` of a BSR matrix's diagonal blocks (``bsr_get_diag``: a zero block where a row has none)
    i = wp.tid()
    k = bsr_block_index(i, i, offsets, columns, row_counts)
    d = type(values[0])()
    if k != -1:
        d = values[k]
    out[i] = _shifted_inverse(d, shift, out[i])


@wp.kernel(enable_backward=False)
def _k_mm_plan_list(x_offsets: wp.array(dtype=int), x_row_counts: wp.array(dtype=int),
                    x_columns: wp.array(dtype=int), y_offsets: wp.array(dtype=int),
                    y_row_counts: wp.array(dtype=int), y_columns: wp.array(dtype=int), z_nrow: int,
                    z_offsets: wp.array(dtype=int), z_row_counts: wp.array(dtype=int),
                    z_columns: wp.array(dtype=int), fill: int, plan_offsets: wp.array(dtype=int),
                    plan_pairs: wp.array(dtype=wp.vec2i)):
    # The product plan of z = x y on z's pattern (``_MMPlan``): for each block of z, the (x block, y block)
    # pairs whose products Warp's untiled masked ``bsr_mm`` (``_bsr_mm_compute_values``) sums into it, in its
    # order (the x blocks of z's row in storage order, those whose row of y has z's column).  ``fill == 0``:
    # count them into ``plan_offsets[blk + 1]``; ``fill == 1``: list them from ``plan_offsets[blk]``
    # (the counts' prefix sums).  Blocks of z outside its rows (padded rows) get none.
    blk = wp.tid()
    row = bsr_row_index(z_offsets, z_nrow, blk, z_row_counts)
    n = int(0)
    if row != -1:
        x_beg = x_offsets[row]
        x_end = x_offsets[row + 1]
        if x_row_counts:
            x_end = x_beg + x_row_counts[row]
        col = z_columns[blk]
        pos = int(0)
        if fill != 0:
            pos = plan_offsets[blk]
        for x_block in range(x_beg, x_end):
            y_block = bsr_block_index(x_columns[x_block], col, y_offsets, y_columns, y_row_counts)
            if y_block != -1:
                if fill != 0:
                    plan_pairs[pos + n] = wp.vec2i(x_block, y_block)
                n += 1
    if fill == 0:
        plan_offsets[blk + 1] = n
        if blk == 0:
            plan_offsets[0] = 0


@wp.kernel(enable_backward=False)
def _k_mm_plan(alpha: Any, plan_offsets: wp.array(dtype=int), plan_pairs: wp.array(dtype=wp.vec2i),
               x_flat: wp.array(dtype=Any), y_flat: wp.array(dtype=Any), z_flat: wp.array(dtype=Any)):
    # z = alpha x y on z's pattern from its product plan (``GMGHierarchy._mm_masked``; 3x3 blocks, values as
    # flat scalars): Warp's ``bsr_mm(x, y, z, topology="masked")`` (its untiled ``_bsr_mm_compute_values``
    # after zeroing z) bit for bit, one thread per entry (a, b) of a block of z.  Warp's block product forms
    # entry (a, b) as an fma chain over k (``muladd``, from 0): a 1x3 by 3x1 product here, the same chain.
    # Its block sums are entrywise: the same terms added in the same (the plan's) order to a sum from 0,
    # then 0 + alpha * sum.
    blk, e = wp.tid()
    a = e // 3
    b = e - 3 * a
    zero = type(alpha)(0.0)
    mm_val = zero
    for k in range(plan_offsets[blk], plan_offsets[blk + 1]):
        p = plan_pairs[k]
        xo = p[0] * 9 + a * 3
        yo = p[1] * 9 + b
        x_row = wp.matrix_from_rows(wp.vector(x_flat[xo], x_flat[xo + 1], x_flat[xo + 2]))
        y_col = wp.matrix_from_cols(wp.vector(y_flat[yo], y_flat[yo + 3], y_flat[yo + 6]))
        mm_val += (x_row * y_col)[0, 0]
    z_flat[blk * 9 + e] = zero + alpha * mm_val


@wp.kernel(enable_backward=False)
def _k_blockmv(out: wp.array(dtype=Any), diag: wp.array(dtype=Any), y: wp.array(dtype=Any)):
    i = wp.tid()
    out[i] = diag[i] * y[i]


@wp.kernel(enable_backward=False)
def _k_lincomb(z: wp.array(dtype=Any), t: wp.array(dtype=Any), y: wp.array(dtype=Any), alpha: Any, beta: Any):
    # z = alpha * t + beta * y   (z may alias y)
    i = wp.tid()
    z[i] = alpha * t[i] + beta * y[i]


@wp.kernel(enable_backward=False)
def _k_scale(z: wp.array(dtype=Any), t: wp.array(dtype=Any), alpha: Any):
    i = wp.tid()
    z[i] = alpha * t[i]


@wp.kernel(enable_backward=False)
def _k_add_diag(values: wp.array(dtype=Any), diag_idx: wp.array(dtype=wp.int32), fixed: wp.array(dtype=Any)):
    i = wp.tid()
    k = diag_idx[i]
    values[k] = values[k] + wp.diag(fixed[i])


@wp.kernel(enable_backward=False)
def _k_symmetrize(values: wp.array(dtype=Any), tpos: wp.array(dtype=wp.int32), half: Any):
    k = wp.tid()
    t = tpos[k]
    if k < t:
        s = (values[k] + wp.transpose(values[t])) * half
        values[k] = s
        values[t] = wp.transpose(s)
    elif k == t:
        a = values[k]
        values[k] = (a + wp.transpose(a)) * half


@wp.kernel(enable_backward=False)
def _k_pcg_update(
    x: wp.array(dtype=Any), r: wp.array(dtype=Any), p: wp.array(dtype=Any), q: wp.array(dtype=Any), alpha: Any
):
    i = wp.tid()
    x[i] = x[i] + alpha * p[i]
    r[i] = r[i] - alpha * q[i]


@wp.kernel(enable_backward=False)
def _k_pcg_dir(p: wp.array(dtype=Any), z: wp.array(dtype=Any), beta: Any):
    i = wp.tid()
    p[i] = z[i] + beta * p[i]


@wp.kernel(enable_backward=False)
def _k_pcg_dir_dev(p: wp.array(dtype=Any), z: wp.array(dtype=Any), rz: wp.array(dtype=Any), rz_old: wp.array(dtype=Any)):
    # p = z + (rz / rz_old) p, with the scalars on the device
    i = wp.tid()
    p[i] = z[i] + (rz[0] / rz_old[0]) * p[i]


@wp.kernel(enable_backward=False)
def _k_pcg_update_dev(
    x: wp.array(dtype=Any), r: wp.array(dtype=Any), p: wp.array(dtype=Any), q: wp.array(dtype=Any),
    rz: wp.array(dtype=Any), pq: wp.array(dtype=Any),
):
    i = wp.tid()
    alpha = rz[0] / pq[0]
    x[i] = x[i] + alpha * p[i]
    r[i] = r[i] - alpha * q[i]


@wp.kernel(enable_backward=False)
def _k_pcg_update_dev_rz(
    x: wp.array(dtype=Any), r: wp.array(dtype=Any), p: wp.array(dtype=Any), q: wp.array(dtype=Any),
    rz: wp.array(dtype=Any), pq: wp.array(dtype=Any), rzt: wp.array(dtype=Any),
):
    # ``_k_pcg_update_dev`` unless the "rz" test passed (``_k_rz_decide``)
    if rzt[4] != rzt.dtype(0.0):
        return
    i = wp.tid()
    alpha = rz[0] / pq[0]
    x[i] = x[i] + alpha * p[i]
    r[i] = r[i] - alpha * q[i]


@wp.kernel(enable_backward=False)
def _k_rz_decide(rz: wp.array(dtype=Any), rr: wp.array(dtype=Any), rzt: wp.array(dtype=Any)):
    # rzt[4] = 1 when the "rz" test passes: |r·z| ≤ rzt[1] = tol b·M⁻¹b and r·r ≤ rzt[3] (rz_cap² b·b, or inf)
    rzt[4] = rzt.dtype(0.0)
    if wp.abs(rz[0]) <= rzt[1] and rr[0] <= rzt[3]:
        rzt[4] = rzt.dtype(1.0)


@wp.kernel(enable_backward=False)
def _k_rz_target(rz: wp.array(dtype=Any), rzt: wp.array(dtype=Any)):
    # rzt = (tol, ·, b·M⁻¹b or ≤ 0, ·, ·): the "rz" test's threshold tol r₀·z₀ from the
    # first r·z, with a warm start at most tol b·M⁻¹b (the zero start's)
    ref = rz[0]
    if rzt[2] > rzt.dtype(0.0):
        ref = wp.min(ref, rzt[2])
    rzt[1] = rzt[0] * ref


@wp.kernel(enable_backward=False)
def _k_gather4(a: wp.array(dtype=Any), b: wp.array(dtype=Any), c: wp.array(dtype=Any), rzt: wp.array(dtype=Any),
               out: wp.array(dtype=wp.float64)):
    out[0] = wp.float64(a[0])
    out[1] = wp.float64(b[0])
    out[2] = wp.float64(c[0])
    out[3] = wp.float64(rzt[4])


@wp.kernel(enable_backward=False)
def _k_gather3(a: wp.array(dtype=Any), b: wp.array(dtype=Any), c: wp.array(dtype=Any), out: wp.array(dtype=wp.float64)):
    out[0] = wp.float64(a[0])
    out[1] = wp.float64(b[0])
    out[2] = wp.float64(c[0])


@wp.kernel(enable_backward=False)
def _k_axpy(y: wp.array(dtype=Any), x: wp.array(dtype=Any), alpha: Any):
    i = wp.tid()
    y[i] = y[i] + alpha * x[i]


@wp.kernel(enable_backward=False)
def _k_axpy_dev(y: wp.array(dtype=Any), x: wp.array(dtype=Any), num: wp.array(dtype=Any), den: wp.array(dtype=Any)):
    # y += -(num / den) x with the scalars on the device: ``_k_axpy`` with alpha = -(num / den) formed on the
    # host gives the same alpha bit for bit (IEEE-rounded division on both sides; for float32 scalars the
    # host's float64 quotient rounded to float32 equals the float32 quotient)
    i = wp.tid()
    alpha = -(num[0] / den[0])
    y[i] = y[i] + alpha * x[i]


@wp.kernel(enable_backward=False)
def _k_axpy_dev_at(y: wp.array(dtype=Any), x: wp.array(dtype=Any), s: wp.array(dtype=Any), num: int, den: int):
    # ``_k_axpy_dev`` with the scalars at s[num] and s[den] (the same operations: the same result bit for bit)
    i = wp.tid()
    alpha = -(s[num] / s[den])
    y[i] = y[i] + alpha * x[i]


@wp.kernel(enable_backward=False)
def _k_pcg_dir_dev_at(p: wp.array(dtype=Any), z: wp.array(dtype=Any), s: wp.array(dtype=Any), rz: int, rz_old: int):
    # ``_k_pcg_dir_dev`` with the scalars at s[rz] and s[rz_old]
    i = wp.tid()
    p[i] = z[i] + (s[rz] / s[rz_old]) * p[i]


@wp.kernel(enable_backward=False)
def _k_sub(out: wp.array(dtype=Any), a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = wp.tid()
    out[i] = a[i] - b[i]


_MV_LANES = 8  # threads per block row in ``_k_bsr_mv_lanes``


def _lanes(n: int, device) -> int:
    """Threads per row for the lane kernels: ``n`` on a GPU; 1 on the CPU,
    where Warp runs a tile kernel's blocks one thread each."""
    return int(n) if wp.get_device(device).is_cuda else 1


@wp.kernel(enable_backward=False)
def _k_bsr_mv_lanes(
    offsets: wp.array(dtype=int), row_counts: wp.array(dtype=int), columns: wp.array(dtype=int),
    values: wp.array(dtype=Any), x: wp.array(dtype=Any), alpha: Any, beta: Any, lanes: int,
    y: wp.array(dtype=Any),
):
    # y = alpha A x + beta y for a 3×3 BSR matrix: one thread block of
    # ``lanes`` per block row, the lanes over the row's blocks, summed in the
    # block (fixed order: deterministic).  Warp's ``bsr_mv`` runs one thread
    # per row through the whole row; on GMG's levels (~25 blocks a row) its
    # serial loads leave the GPU waiting (``GMGHierarchy._mv``).
    i, lane = wp.tid()
    beg = offsets[i]
    end = offsets[i + 1]
    if row_counts:
        end = beg + row_counts[i]
    acc = type(y[i])()
    k = beg + lane
    while k < end:
        acc = acc + values[k] * x[columns[k]]
        k += lanes
    s = wp.tile_sum(wp.tile(acc, preserve_type=True))
    if lane == 0:
        v = alpha * s[0]
        if beta != type(beta)(0.0):
            v = v + beta * y[i]
        y[i] = v


_MV_ROWS = wp.constant(8)  # block rows per thread block of ``_k_bsr_mv_rows``
_MV_ROWS_MIN = 512  # block rows from which ``GMGHierarchy._mv`` takes ``_k_bsr_mv_rows`` (GPU)
# ``_k_bsr_mv_rows``' own Warp module: its tiles have a fixed size (``_MV_ROWS`` x ``_MV_LANES`` threads), so
# it is built for that block size only, not with this module's other kernels (8 and 32 threads).
_ROWS_MODULE = "core.gmg_rows"


@wp.func(module=_ROWS_MODULE)
def _rows_sum(acc: Any, t: int):
    # the lanes' sum of thread t's block row (one of the thread block's _MV_ROWS rows of 8 lanes), in the
    # order of ``wp.tile_sum``'s warp reduction over the 8 threads of ``_k_bsr_mv_lanes`` (a + shuffle_down(a,
    # 4), then 2, then 1): ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
    tl = wp.tile_reshape(wp.tile(acc, preserve_type=True), shape=(_MV_ROWS, 8))
    s4 = wp.tile_view(tl, offset=(0, 0), shape=(_MV_ROWS, 4)) + wp.tile_view(tl, offset=(0, 4), shape=(_MV_ROWS, 4))
    s2 = wp.tile_view(s4, offset=(0, 0), shape=(_MV_ROWS, 2)) + wp.tile_view(s4, offset=(0, 2), shape=(_MV_ROWS, 2))
    s1 = wp.tile_view(s2, offset=(0, 0), shape=(_MV_ROWS, 1)) + wp.tile_view(s2, offset=(0, 1), shape=(_MV_ROWS, 1))
    return s1[t // 8, 0]


@wp.kernel(enable_backward=False, module=_ROWS_MODULE)
def _k_bsr_mv_rows(
    offsets: wp.array(dtype=int), row_counts: wp.array(dtype=int), columns: wp.array(dtype=int),
    values: wp.array(dtype=Any), x: wp.array(dtype=Any), alpha: Any, beta: Any, nrow: int,
    y: wp.array(dtype=Any),
):
    # ``_k_bsr_mv_lanes`` (8 lanes) with _MV_ROWS block rows per thread block of 8 _MV_ROWS threads: the
    # same sums bit for bit (each lane sums its blocks as there, the lanes of a row are added in
    # ``wp.tile_sum``'s order: ``_rows_sum``).  One row per block of 8 threads caps the resident threads per
    # multiprocessor (16 or 32 blocks); on the large levels this kernel keeps the multiprocessors full.
    blk, t = wp.tid()
    i = blk * _MV_ROWS + t // 8
    lane = t % 8
    acc = type(y[0])()
    if i < nrow:
        beg = offsets[i]
        end = offsets[i + 1]
        if row_counts:
            end = beg + row_counts[i]
        k = beg + lane
        while k < end:
            acc = acc + values[k] * x[columns[k]]
            k += 8
    s = _rows_sum(acc, t)
    if lane == 0 and i < nrow:
        v = alpha * s
        if beta != type(beta)(0.0):
            v = v + beta * y[i]
        y[i] = v


_DENSE_LANES = 32  # threads per row in ``_k_tri_mv_lanes`` (one warp)


@wp.kernel(enable_backward=False)
def _k_tri_mv_lanes(C: wp.array2d(dtype=wp.float64), x: wp.array(dtype=Any), lanes: int, upper: int,
                    y: wp.array(dtype=Any)):
    # y = T x for a triangle T of the coarsest level's packed inverse factor C
    # (``GMGHierarchy._coarse_inverse``, float64): upper = 0 the part on and
    # below the diagonal (L⁻¹), upper = 1 the part on and above it (L⁻ᵀ); x and
    # y flat float32 or float64 vectors.  One thread block of ``lanes`` per
    # row, the lanes over consecutive columns (coalesced reads of the row),
    # summed in the block (fixed order: deterministic).
    i, lane = wp.tid()
    j0 = int(0)
    j1 = i + 1
    if upper != 0:
        j0 = i
        j1 = C.shape[1]
    acc = wp.float64(0.0)
    j = j0 + lane
    while j < j1:
        acc = acc + C[i, j] * wp.float64(x[j])
        j += lanes
    s = wp.tile_sum(wp.tile(acc))
    if lane == 0:
        y[i] = type(y[i])(s[0])


@wp.func
def _probe_coord(a: wp.int64, s: wp.int64, d: int):
    if d < 0:
        return a - wp.int64(1)
    if d > 0:
        return a + s
    return a


@wp.kernel(enable_backward=False)
def _k_neighbor_finer(
    code: wp.array(dtype=wp.int64),
    level: wp.array(dtype=wp.int32),
    zs_sorted: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int64),
    depth: int,
    bad: wp.array(dtype=wp.uint8),
):
    # One thread per leaf: probe the 26 lattice points just outside it, find
    # the leaf containing each (last zstart <= its Morton code) and flag a
    # neighbour finer than the leaf.  The anchor is decoded from the code.
    e = wp.tid()
    m = zs_sorted.shape[0]
    n = wp.int64(1) << wp.int64(depth)
    lv = level[e]
    s = wp.int64(1) << wp.int64(depth - lv)
    c = code[e]
    ax = _compact1by2_w(c >> wp.int64(2)) * s
    ay = _compact1by2_w(c >> wp.int64(1)) * s
    az = _compact1by2_w(c) * s
    out = wp.uint8(0)
    for k in range(27):
        dx = k // 9 - 1
        dy = (k // 3) % 3 - 1
        dz = k % 3 - 1
        px = _probe_coord(ax, s, dx)
        py = _probe_coord(ay, s, dy)
        pz = _probe_coord(az, s, dz)
        inside = px >= wp.int64(0) and py >= wp.int64(0) and pz >= wp.int64(0)
        inside = inside and px < n and py < n and pz < n
        if k != 13 and inside:
            q = (_part1by2_w(px) << wp.int64(2)) | (_part1by2_w(py) << wp.int64(1)) | _part1by2_w(pz)
            lo = int(0)
            hi = m
            while lo < hi:
                mid = (lo + hi) // 2
                if zs_sorted[mid] <= q:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > 0:
                nb = int(order[lo - 1])
                lnb = level[nb]
                if lnb > lv and q < zs_sorted[lo - 1] + (wp.int64(1) << wp.int64(3 * (depth - lnb))):
                    out = wp.uint8(1)
    bad[e] = out


@wp.kernel(enable_backward=False)
def _k_touch(
    code: wp.array(dtype=wp.int64),
    level: wp.array(dtype=wp.int32),
    depth: int,
    present: wp.array(dtype=wp.int32),
    key_sorted: wp.array(dtype=wp.int64),
    perm: wp.array(dtype=wp.int64),
    hits: wp.array(dtype=wp.int32),
):
    # One thread per leaf: its 26 probes just outside it, for every
    # candidate parent level k with lv >= k + 2, looked up among the sorted
    # candidate keys (level << (3 depth + 2) | code); a match counts a touch.
    e = wp.tid()
    lv = level[e]
    s = wp.int64(1) << wp.int64(depth - lv)
    c = code[e]
    ax = _compact1by2_w(c >> wp.int64(2)) * s
    ay = _compact1by2_w(c >> wp.int64(1)) * s
    az = _compact1by2_w(c) * s
    n = wp.int64(1) << wp.int64(depth)
    m = key_sorted.shape[0]
    sh = wp.int64(3 * depth + 2)
    for k in range(27):
        if k != 13:
            px = _probe_coord(ax, s, k // 9 - 1)
            py = _probe_coord(ay, s, (k // 3) % 3 - 1)
            pz = _probe_coord(az, s, k % 3 - 1)
            inside = px >= wp.int64(0) and py >= wp.int64(0) and pz >= wp.int64(0)
            inside = inside and px < n and py < n and pz < n
            if inside:
                q = (_part1by2_w(px) << wp.int64(2)) | (_part1by2_w(py) << wp.int64(1)) | _part1by2_w(pz)
                for kk in range(depth):
                    if present[kk] != 0 and lv >= kk + 2:
                        key = (wp.int64(kk) << sh) | (q >> wp.int64(3 * (depth - kk)))
                        lo = int(0)
                        hi = m
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if key_sorted[mid] < key:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo < m:
                            if key_sorted[lo] == key:
                                wp.atomic_add(hits, int(perm[lo]), 1)


@wp.kernel(enable_backward=False)
def _k_level_masks(
    nG: int, fkeys: wp.array(dtype=wp.int64), nF: int, gkeys: wp.array(dtype=wp.int64),
    cur_dir: wp.array2d(dtype=wp.uint8), slave: wp.array(dtype=wp.uint8), dir_g: wp.array2d(dtype=wp.uint8),
    free_g: wp.array2d(dtype=wp.uint8), fr: wp.array(dtype=wp.int64), fc: wp.array(dtype=wp.int64),
    fw: wp.array(dtype=wp.float64), cur_free: wp.array2d(dtype=wp.uint8), colpos: wp.array2d(dtype=wp.uint8),
):
    # Threads [0, nG): a coarse node's Dirichlet components (those of the fine
    # node with its key, unless it is a slave) and its free components before
    # the column test.  Threads [nG, nG + nnz): the columns with a positive
    # weight from a free fine component (the column sums of the weights over
    # free fine components are positive exactly there: the weights are not
    # negative).
    t = wp.tid()
    if t < nG:
        f = _find_w(fkeys, 0, nF, gkeys[t])
        s = slave[t]
        for c in range(3):
            d = wp.uint8(0)
            if f >= 0 and s == wp.uint8(0):
                if cur_dir[f, c] != wp.uint8(0):
                    d = wp.uint8(1)
            dir_g[t, c] = d
            fg = wp.uint8(0)
            if d == wp.uint8(0) and s == wp.uint8(0):
                fg = wp.uint8(1)
            free_g[t, c] = fg
        return
    e = t - nG
    r = int(fr[e])
    for c in range(3):
        cf = wp.float64(0.0)
        if cur_free[r, c] != wp.uint8(0):
            cf = wp.float64(1.0)
        if fw[e] * cf > wp.float64(0.0):
            colpos[int(fc[e]), c] = wp.uint8(1)


@wp.kernel(enable_backward=False)
def _k_level_weights(
    nG: int, free_g: wp.array2d(dtype=wp.uint8), colpos: wp.array2d(dtype=wp.uint8), fr: wp.array(dtype=wp.int64),
    fc: wp.array(dtype=wp.int64), fw: wp.array(dtype=wp.float64), cur_free: wp.array2d(dtype=wp.uint8),
    wv: wp.array2d(dtype=wp.float64), live: wp.array(dtype=wp.uint8), counts: wp.array(dtype=wp.int32),
):
    # Threads [0, nG): free components without a positive column cleared, and
    # counted.  Threads [nG, nG + nnz): each weight times its fine and coarse
    # free flags (as 1.0 / 0.0, in that order), and whether any is positive
    # (counted).  A coarse flag is read as (free before the column test) and
    # (positive column), whichever of the two writes of thread nG's half it
    # sees.
    t = wp.tid()
    if t < nG:
        n = int(0)
        for c in range(3):
            if free_g[t, c] != wp.uint8(0):
                if colpos[t, c] == wp.uint8(0):
                    free_g[t, c] = wp.uint8(0)
                else:
                    n += 1
        if n > 0:
            wp.atomic_add(counts, 0, n)
        return
    e = t - nG
    r = int(fr[e])
    g = int(fc[e])
    any_pos = int(0)
    for c in range(3):
        cf = wp.float64(0.0)
        if cur_free[r, c] != wp.uint8(0):
            cf = wp.float64(1.0)
        cg = wp.float64(0.0)
        if free_g[g, c] != wp.uint8(0) and colpos[g, c] != wp.uint8(0):
            cg = wp.float64(1.0)
        v = (fw[e] * cf) * cg
        wv[e, c] = v
        if v > wp.float64(0.0):
            any_pos = 1
    live[e] = wp.uint8(any_pos)
    if any_pos != 0:
        wp.atomic_add(counts, 1, 1)


def _level_masks(F: OctreeCut, G: OctreeCut, f_dir, f_free, g_slave, fr, fc, fw):
    """The masks and weights of a coarsening step in two launches: ``G``'s
    Dirichlet and free components (from the fine node with the same key, no
    slaves, a free component needs a positive column of the weights over
    free fine components), the weights times the free flags of both ends,
    which entries stay (a positive weight), and the counts of free
    components and kept entries (device).  As the torch formulation
    (``node_keyset.find``, ``index_add_``), with the column test exact
    because the interpolation weights are not negative."""
    from .transfer import _w as _wt  # descriptors (a fraction of wp.from_torch's host time)

    dev = G.device
    nG, nnz = G.n_nodes, int(fr.numel())
    wdev = wp.device_from_torch(dev)
    stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
    u8 = torch.uint8
    dir_g = torch.empty((nG, 3), dtype=u8, device=dev)
    free_g = torch.empty((nG, 3), dtype=u8, device=dev)
    colpos = torch.zeros((nG, 3), dtype=u8, device=dev)
    wv = torch.empty((max(nnz, 1), 3), dtype=torch.float64, device=dev)
    live = torch.empty(max(nnz, 1), dtype=u8, device=dev)
    counts = torch.zeros(2, dtype=torch.int32, device=dev)
    fr, fc, fw = fr.long().contiguous(), fc.long().contiguous(), fw.to(torch.float64).contiguous()
    fdir = f_dir.contiguous().view(u8)
    ffree = f_free.contiguous().view(u8)
    if nG + nnz:
        a_fr, a_fc, a_fw = _wt(_nz1(fr), wp.int64), _wt(_nz1(fc), wp.int64), _wt(_nz1(fw), wp.float64)
        a_free, a_col, a_ffree = _wt(_nz1(free_g), wp.uint8), _wt(_nz1(colpos), wp.uint8), _wt(_nz1(ffree), wp.uint8)
        wp.launch(_k_level_masks, dim=nG + nnz, device=wdev, stream=stream, inputs=[
            nG, _wt(_nz1(F.node_keys.contiguous()), wp.int64), F.n_nodes, _wt(_nz1(G.node_keys.contiguous()), wp.int64),
            _wt(_nz1(fdir), wp.uint8), _wt(_nz1(g_slave.contiguous().view(u8)), wp.uint8),
            _wt(_nz1(dir_g), wp.uint8), a_free, a_fr, a_fc, a_fw, a_ffree, a_col])
        wp.launch(_k_level_weights, dim=nG + nnz, device=wdev, stream=stream, inputs=[
            nG, a_free, a_col, a_fr, a_fc, a_fw, a_ffree, _wt(wv, wp.float64), _wt(live, wp.uint8),
            _wt(counts, wp.int32)])
    return dir_g.view(torch.bool), free_g.view(torch.bool), wv[:nnz], live[:nnz].view(torch.bool), counts


def _nz1(t):
    """A tensor with at least one element (Warp gets a valid pointer)."""
    return t if t.numel() else torch.zeros((1,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _wt(t, dtype):
    """Kernel argument for a contiguous torch tensor."""
    return wp.from_torch(t, dtype=dtype)


def _types(precision: str):
    if precision == "f64":
        return wp.float64, wp.vec3d, wp.mat33d, torch.float64
    return wp.float32, wp.vec3f, wp.mat33f, torch.float32


def _scalar_of(dtype):
    return getattr(dtype, "_wp_scalar_type_", dtype)


def _sync(device):
    wp.synchronize_device(device)


def _flat_view(a: wp.array, scalar):
    """Scalar view of a vec3 array (no copy)."""
    return wp.array(ptr=a.ptr, dtype=scalar, shape=(a.shape[0] * 3,), device=a.device, copy=False)


def bsr_to_torch(A: BsrMatrix):
    """``(rows, cols, values[nnz, br, bc])`` torch views/copies of a compact BSR matrix."""
    nnz = A.nnz_sync()
    off = wp.to_torch(A.offsets)[: A.nrow + 1].long()
    if A.row_counts is not None:
        rc = wp.to_torch(A.row_counts)[: A.nrow].long()
        if not bool((rc == off[1:] - off[:-1]).all()):
            raise ValueError("bsr_to_torch needs a compact BSR matrix")
    rows = torch.repeat_interleave(torch.arange(A.nrow, device=off.device), off[1:] - off[:-1],
                                   output_size=nnz)
    cols = wp.to_torch(A.columns)[:nnz].long()
    vals = wp.to_torch(A.values)[:nnz]
    return rows, cols, vals


def bsr_from_torch(nrow, ncol, rows, cols, vals, block_type, device) -> BsrMatrix:
    """BSR matrix from torch triplets (duplicates summed, zeros kept)."""
    A = bsr_zeros(nrow, ncol, block_type, device=device)
    if rows.numel() == 0:
        return A
    r = wp.from_torch(rows.to(torch.int32).contiguous(), dtype=wp.int32)
    c = wp.from_torch(cols.to(torch.int32).contiguous(), dtype=wp.int32)
    v = None if vals is None else wp.from_torch(vals.contiguous(), dtype=block_type)
    bsr_set_from_triplets(A, r, c, v, prune_numerical_zeros=False)
    return A


def bsr_from_compact(nrow, ncol, offsets, cols, vals, block_type, device) -> BsrMatrix:
    """BSR matrix with the given compact arrays (rows' columns ascending and
    unique, as ``bsr_set_from_triplets`` leaves them): ``offsets [nrow + 1]``
    and ``cols [nnz]`` torch integer tensors, ``vals`` torch blocks
    ``[nnz, br, bc]`` or None (zeros).  No sort, no host read: the arrays are
    the matrix's own (int32 copies).  The matrix object is made directly
    (``bsr_zeros``' struct type, kept per block type), not by ``bsr_zeros``,
    whose placeholder arrays it would replace at once."""
    st = _BSR_STRUCTS.get(block_type)
    if st is None:
        st = _BSR_STRUCTS[block_type] = bsr_matrix_t(block_type)
    A = st()
    A.nrow, A.ncol, A.nnz = int(nrow), int(ncol), 0
    A.row_counts = None
    nnz = int(cols.numel())
    A.offsets = wp.from_torch(offsets.to(torch.int32).contiguous(), dtype=wp.int32)
    if nnz:
        A.columns = wp.from_torch(cols.to(torch.int32).contiguous(), dtype=wp.int32)
    else:
        A.columns = wp.empty(shape=(0,), dtype=int, device=device)
    if vals is not None and nnz:
        A.values = wp.from_torch(vals.contiguous(), dtype=block_type)
    else:
        A.values = wp.zeros(nnz, dtype=block_type, device=device)
    A.notify_nnz_changed(nnz=nnz)
    return A


_BSR_STRUCTS = {}  # block type -> bsr_matrix_t(block type) (bsr_from_compact)


def bsr_from_sorted_triplets(nrow, ncol, rows, cols, vals, block_type, device) -> BsrMatrix:
    """``bsr_from_torch`` for triplets that are usually sorted by ``(row,
    col)`` and unique (a prolongation's rows): then the compact arrays
    themselves (``bsr_from_compact``: each block copied, what
    ``bsr_set_from_triplets`` makes of them, without its sort and
    read-back), else ``bsr_from_torch``.  One host read (the order test)."""
    if rows.numel() == 0:
        return bsr_from_torch(nrow, ncol, rows, cols, vals, block_type, device)
    rows, cols = rows.long(), cols.long()
    key = rows * ncol + cols
    if not bool((key[1:] > key[:-1]).all()):
        return bsr_from_torch(nrow, ncol, rows, cols, vals, block_type, device)
    return bsr_from_compact(nrow, ncol, torch.searchsorted(rows, torch.arange(nrow + 1, device=rows.device)), cols,
                            vals, block_type, device)


def bsr_transposed_compact(A: BsrMatrix) -> BsrMatrix:
    """``bsr_transposed(A)`` of a compact matrix: its blocks sorted by
    ``(col, row)``, transposed, as the compact arrays of the transpose
    (``bsr_from_compact``), with ``bsr_transposed``'s block type; the same
    matrix bit for bit (each block transposed, times 1), without Warp's
    transpose and allocations.  A padded matrix goes to ``bsr_transposed``."""
    if A.row_counts is not None or A.block_shape == (1, 1):
        return bsr_transposed(A)
    rows, cols, vals = bsr_to_torch(A)
    perm = torch.argsort(cols * A.nrow + rows)
    tr = cols[perm]
    btype = wp.types.matrix(shape=A.block_shape[::-1], dtype=A.scalar_type)
    return bsr_from_compact(A.ncol, A.nrow, torch.searchsorted(tr, torch.arange(A.ncol + 1, device=tr.device)),
                            rows[perm], vals[perm].transpose(1, 2), btype, A.values.device)


@wp.kernel(enable_backward=False)
def _k_pp_count(x_offsets: wp.array(dtype=int), x_columns: wp.array(dtype=int), y_offsets: wp.array(dtype=int),
                y_columns: wp.array(dtype=int), y_ncol: int, cnt: wp.array(dtype=wp.int64),
                lo: wp.array(dtype=int)):
    # One thread per row of x: the number of product terms and the column
    # range they span, and the choice bsr_mm's counting kernel makes from
    # them (more terms than columns in the range: the whole range).
    row = wp.tid()
    n = int(0)
    min_col = y_ncol
    max_col = int(0)
    for xb in range(x_offsets[row], x_offsets[row + 1]):
        xc = x_columns[xb]
        b = y_offsets[xc]
        e = y_offsets[xc + 1]
        if e != b:
            min_col = wp.min(y_columns[b], min_col)
            max_col = wp.max(y_columns[e - 1], max_col)
        n += e - b
    span = wp.max(0, max_col - min_col + 1)
    if n > span:
        cnt[row] = wp.int64(span)
        lo[row] = min_col
    else:
        cnt[row] = wp.int64(n)
        lo[row] = -1


@wp.kernel(enable_backward=False)
def _k_pp_keys(x_offsets: wp.array(dtype=int), x_columns: wp.array(dtype=int), y_offsets: wp.array(dtype=int),
               y_columns: wp.array(dtype=int), m: wp.int64, cnt: wp.array(dtype=wp.int64),
               ends: wp.array(dtype=wp.int64), lo: wp.array(dtype=int), keys: wp.array(dtype=wp.int64)):
    # The row's keys row * m + col: its column range, or every term's column.
    row = wp.tid()
    o = ends[row] - cnt[row]
    r = wp.int64(row) * m
    if lo[row] >= 0:
        for t in range(int(cnt[row])):
            keys[o + wp.int64(t)] = r + wp.int64(lo[row] + t)
    else:
        for xb in range(x_offsets[row], x_offsets[row + 1]):
            xc = x_columns[xb]
            for yb in range(y_offsets[xc], y_offsets[xc + 1]):
                keys[o] = r + wp.int64(y_columns[yb])
                o += wp.int64(1)


def bsr_product_pattern(x: BsrMatrix, y: BsrMatrix) -> Optional[BsrMatrix]:
    """A compact BSR matrix with the block pattern ``bsr_mm(x, y)`` gives
    ``x y`` and zero values: per row the columns of its product terms, or,
    when it has more terms than its columns' range spans, that whole range
    (``bsr_mm``'s counting kernel: such rows get every block of the range,
    zeros included); columns ascending and unique, ``bsr_mm``'s block type.
    Without the product's values, Warp's work arrays and its triplet sort;
    two host reads (the key count, the unique keys).  None for padded
    operands (row counts) or an empty operand: ``bsr_mm`` then."""
    if x.row_counts is not None or y.row_counts is not None or x.nrow == 0:
        return None
    if x.nnz_sync() == 0 or y.nnz_sync() == 0:
        return None
    dev = x.values.device
    tdev = wp.device_to_torch(dev)
    stream = wp.stream_from_torch(torch.cuda.current_stream(tdev)) if dev.is_cuda else None
    n, m = x.nrow, y.ncol
    cnt = torch.empty(n, dtype=torch.int64, device=tdev)
    lo = torch.empty(n, dtype=torch.int32, device=tdev)
    ins = [x.offsets, x.columns, y.offsets, y.columns]
    wp.launch(_k_pp_count, dim=n, device=dev, stream=stream,
              inputs=ins + [m, _wt(cnt, wp.int64), _wt(lo, wp.int32)])
    ends = torch.cumsum(cnt, 0)
    total = int(ends[-1])
    keys = torch.empty(max(total, 1), dtype=torch.int64, device=tdev)
    wp.launch(_k_pp_keys, dim=n, device=dev, stream=stream,
              inputs=ins + [m, _wt(cnt, wp.int64), _wt(ends, wp.int64), _wt(lo, wp.int32), _wt(keys, wp.int64)])
    key = torch.unique(keys[:total])
    rows = key // m
    bs = (x.block_shape[0], y.block_shape[1])
    btype = x.scalar_type if bs == (1, 1) else wp.types.matrix(shape=bs, dtype=x.scalar_type)
    return bsr_from_compact(n, m, torch.searchsorted(rows, torch.arange(n + 1, device=tdev)), key - rows * m,
                            None, btype, dev)


def _pattern_product(x: BsrMatrix, y: BsrMatrix) -> BsrMatrix:
    """``bsr_mm(x, y)``'s pattern and block type with zero values
    (``bsr_product_pattern``), or ``bsr_mm(x, y)`` itself where that does
    not apply: for a product whose values are written later (``A P`` of the
    symbolic phase)."""
    z = bsr_product_pattern(x, y)
    return bsr_mm(x, y) if z is None else z


def _bsr_mv_spec(A: BsrMatrix, x: wp.array, y: wp.array, alpha: float, beta: float):
    """The launch Warp's ``bsr_mv(A, x, y, alpha=alpha, beta=beta)`` makes,
    as ``(kernel, dim, block_dim, inputs)`` (the same kernel and arguments:
    the same product bit for bit); None where ``bsr_mv`` would do something
    else (aliased vectors, a non-CUDA device, a scaled matrix expression) or
    Warp's internals differ."""
    try:
        from warp._src.sparse import _vec_array_view, make_bsr_mv_kernel, make_bsr_mv_tiled_kernel
    except ImportError:
        return None
    if not isinstance(A, BsrMatrix):
        return None
    dev = A.values.device
    if not dev.is_cuda or x.ptr == y.ptr or x.device != dev or y.device != dev:
        return None
    br, bc = A.block_shape
    try:
        xv = _vec_array_view(x, A.scalar_type, expected_scalar_count=A.ncol * bc)
        yv = _vec_array_view(y, A.scalar_type, expected_scalar_count=A.nrow * br)
    except ValueError:
        return None
    alpha, beta = A.scalar_type(alpha), A.scalar_type(beta)
    # bsr_mv's choice (tile_size=0)
    tile = 64
    if A.nnz * A.block_size > 2 * tile * A.shape[0]:
        return (make_bsr_mv_tiled_kernel(tile), (A.nrow, br, tile), tile,
                [alpha, A.offsets, A.row_counts, A.columns, A.scalar_values, xv, beta, yv])
    return (make_bsr_mv_kernel(block_cols=bc), (A.nrow, br), 256,
            [alpha, A.offsets, A.row_counts, A.columns, A.scalar_values, xv, beta, yv])


def _bsr_mv_launch(A: BsrMatrix, x: wp.array, y: wp.array):
    """A recorded launch (``wp.launch(record_cmd=True)``) of the kernel that
    Warp's ``bsr_mv(A, x, y, alpha=1, beta=0)`` launches, with the same
    arguments (``_bsr_mv_spec``), for a loop that repeats the product on the
    same vectors without ``bsr_mv``'s checks and dispatch (~0.1 ms of host
    time a call); None where ``_bsr_mv_spec`` is."""
    spec = _bsr_mv_spec(A, x, y, 1.0, 0.0)
    if spec is None:
        return None
    kernel, dim, block_dim, inputs = spec
    return wp.launch(kernel, device=A.values.device, dim=dim, block_dim=block_dim, inputs=inputs, record_cmd=True)


def _bsr_mv(A: BsrMatrix, x: wp.array, y: wp.array, alpha: float = 1.0, beta: float = 0.0):
    """``bsr_mv(A, x, y, alpha=alpha, beta=beta)``: its launch
    (``_bsr_mv_spec``) through ``launch_cache``, else ``bsr_mv`` itself."""
    spec = _bsr_mv_spec(A, x, y, alpha, beta)
    if spec is None:
        bsr_mv(A, x, y, alpha=alpha, beta=beta)
        return
    kernel, dim, block_dim, inputs = spec
    _launch(kernel, dim=dim, block_dim=block_dim, inputs=inputs, device=A.values.device)


def _inner_at(a: wp.array, b: wp.array):
    """``wp.utils.array_inner(a, b, out=s[k:k + 1])`` as a function ``f(s, k)``
    calling Warp's native reduction directly (the same reduction, without the
    checks and without making the slice ``s[k:k + 1]``); None on a non-CUDA
    device or where Warp's internals differ.  ``a``, ``b``: contiguous
    arrays of one dtype on one device; ``s``: a contiguous scalar array."""
    if not a.device.is_cuda or a.device != b.device or a.size != b.size or not a.is_contiguous or not b.is_contiguous:
        return None
    from warp._src import context
    from warp._src import types as wtypes

    scalar = wtypes.type_scalar_type(a.dtype)
    core_ = getattr(context.runtime, "core", None)
    fn = getattr(core_, {wp.float32: "wp_array_inner_float_device", wp.float64: "wp_array_inner_double_device"}.get(
        scalar, ""), None)
    if fn is None or not wtypes.types_equal(a.dtype, b.dtype):
        return None
    count, ts = a.size, wtypes.type_size(a.dtype)
    sa, sb = wtypes.type_size_in_bytes(a.dtype), wtypes.type_size_in_bytes(b.dtype)
    ssz = wtypes.type_size_in_bytes(scalar)
    pa, pb = a.ptr, b.ptr

    def f(s: wp.array, k: int):
        fn(pa, pb, s.ptr + k * ssz, count, sa, sb, ts)

    return f


@wp.kernel(enable_backward=False)
def _k_bsr_dense(offsets: wp.array(dtype=int), row_counts: wp.array(dtype=int), has_rc: int,
                 columns: wp.array(dtype=int), values: wp.array3d(dtype=Any), br: int, bc: int,
                 out: wp.array2d(dtype=wp.float64)):
    # One thread per block row: its blocks added (in float64) into the zero
    # dense matrix, the sum index_put_(accumulate=True) forms.
    r = wp.tid()
    beg = offsets[r]
    end = offsets[r + 1]
    if has_rc != 0:
        end = beg + row_counts[r]
    for k in range(beg, end):
        c = columns[k]
        for a in range(br):
            for b in range(bc):
                out[r * br + a, c * bc + b] = out[r * br + a, c * bc + b] + wp.float64(values[k, a, b])


def _bsr_dense(A: BsrMatrix) -> torch.Tensor:
    """Dense float64 torch matrix of a block BSR matrix (small sizes only):
    each block added into a zero matrix (one Warp thread per block row, on
    torch's current stream), with no host read."""
    n, m = A.nrow, A.ncol
    br, bc = A.block_shape
    dev = A.offsets.device
    tdev = wp.device_to_torch(dev)
    D = torch.zeros(n * br, m * bc, dtype=torch.float64, device=tdev)
    if n:
        stream = wp.stream_from_torch(torch.cuda.current_stream(tdev)) if dev.is_cuda else None
        rc = A.row_counts
        wp.launch(_k_bsr_dense, dim=n, device=dev, stream=stream, inputs=[
            A.offsets, A.offsets if rc is None else rc, int(rc is not None), A.columns, A.scalar_values, br, bc,
            wp.from_torch(D, dtype=wp.float64)])
    return D


def _as_free_mask(free_mask, n, device) -> torch.Tensor:
    if isinstance(free_mask, wp.array):
        t = wp.to_torch(free_mask)
    else:
        t = torch.as_tensor(free_mask)
    t = t.to(device)
    if t.dim() == 1 and t.numel() == 3 * n:
        t = t.reshape(n, 3)
    if t.shape != (n, 3):
        raise ValueError(f"free_mask must have shape [{n}, 3], got {tuple(t.shape)}")
    if t.dtype != torch.bool:
        t = t > 0.5
    return t


def _slaves_from_groups(constraint_groups, n, device) -> Optional[torch.Tensor]:
    """Slave node set of MechFoundry constraint groups (dicts with ``"slave"``
    Warp arrays, or ``(slaves, masters, weight)`` tuples)."""
    if constraint_groups is None:
        return None
    is_slave = torch.zeros(n, dtype=torch.bool, device=device)
    for g in constraint_groups:
        if isinstance(g, dict):
            s = wp.to_torch(g["slave"]).long().to(device)
        else:
            s = torch.as_tensor(g[0]).long().to(device)
        is_slave.index_fill_(0, s.reshape(-1), True)  # any shape, as is_slave[s] = True took it
    return is_slave


def _slave_flags(cut: OctreeCut):
    """``(is_slave[V], masters, flags)``: :func:`slave_mask` before its host
    read, ``flags`` the device pair (slave count, a master is a slave) that
    :func:`_check_slaves` takes."""
    n = cut.n_nodes
    dev = cut.device
    eh, fh = cut.edge_hanging.long(), cut.face_hanging.long()
    # (index_fill_: an index assignment of a Python scalar copies it to the
    # device and waits for the stream)
    is_slave = torch.zeros(n, dtype=torch.bool, device=dev)
    is_slave.index_fill_(0, eh[:, 0], True).index_fill_(0, fh[:, 0], True)
    masters = torch.cat([eh[:, 1:].reshape(-1), fh[:, 1:].reshape(-1)])
    return is_slave, masters, torch.stack([is_slave.sum(), is_slave[masters].any().long()])


def _check_slaves(cut: OctreeCut, n_slave: int, bad: int):
    """The checks of :func:`slave_mask` on the values of its flags."""
    if n_slave != cut.edge_hanging.shape[0] + cut.face_hanging.shape[0]:
        raise ValueError("a node appears in more than one hanging row")
    if bad:
        raise ValueError("a hanging master is itself a slave (cut is not vertex balanced)")


def slave_mask(cut: OctreeCut):
    """The slave mask of :func:`slave_expansion` with its checks, without the
    triplets: ``(is_slave[V], masters)`` (``masters``: the edge rows'
    masters, then the face rows').  One host read (both checks)."""
    is_slave, masters, flags = _slave_flags(cut)
    _check_slaves(cut, *flags.tolist())
    return is_slave, masters


def slave_expansion(cut: OctreeCut):
    """The constraint matrix ``C`` of a cut as scalar triplets, plus the slave mask.

    Non-slaves map to themselves (weight 1); an edge slave to its two masters
    (½ each); a face slave to its four masters (¼ each).
    Returns ``(is_slave[V], rows, cols, weights)``.  One host read
    (:func:`slave_mask`; its count sizes the non-slave list).
    """
    n = cut.n_nodes
    dev = cut.device
    eh, fh = cut.edge_hanging.long(), cut.face_hanging.long()
    is_slave, masters = slave_mask(cut)
    n_slave = eh.shape[0] + fh.shape[0]
    keep = torch.nonzero_static(~is_slave, size=n - n_slave).squeeze(1)  # torch.nonzero(~is_slave)
    # each slave once per master (repeat_interleave by a constant, without its host read)
    rows = torch.cat([keep, eh[:, 0].unsqueeze(1).expand(-1, 2).reshape(-1),
                      fh[:, 0].unsqueeze(1).expand(-1, 4).reshape(-1)])
    cols = torch.cat([keep, masters])
    w = torch.cat(
        [
            torch.ones(keep.numel(), dtype=torch.float64, device=dev),
            torch.full((2 * eh.shape[0],), 0.5, dtype=torch.float64, device=dev),
            torch.full((4 * fh.shape[0],), 0.25, dtype=torch.float64, device=dev),
        ]
    )
    return is_slave, rows, cols, w


def _compose_with(rows, cols, w, e_rows, e_cols, e_w, n_mid):
    """Scalar triplets of ``T @ E`` (T = (rows, cols, w), E given by triplets)."""
    order = torch.argsort(e_rows, stable=True)
    er, ec, ew = e_rows[order], e_cols[order], e_w[order]
    cnt = torch.bincount(er, minlength=n_mid)
    off = torch.cumsum(cnt, 0) - cnt
    rep = cnt[cols]
    tot = int(rep.sum())
    r2 = rows.repeat_interleave(rep)
    w2 = w.repeat_interleave(rep)
    start = (torch.cumsum(rep, 0) - rep).repeat_interleave(rep)
    j = torch.arange(tot, device=rows.device) - start
    idx = off[cols].repeat_interleave(rep) + j
    return r2, ec[idx], w2 * ew[idx]


def _coalesce(rows, cols, w, ncol):
    key = rows * ncol + cols
    uk, inv = torch.unique(key, return_inverse=True)
    ws = torch.zeros(uk.numel(), dtype=w.dtype, device=w.device).index_add_(0, inv, w)
    return uk // ncol, uk % ncol, ws


def _corner_offsets(device) -> torch.Tensor:
    """``[8, 3]`` int64 corner offsets, corner ``b`` = bits ``(b>>2, b>>1, b) & 1``.

    Built on the device (no host-to-device copy)."""
    b = torch.arange(8, device=device)
    return torch.stack([(b >> 2) & 1, (b >> 1) & 1, b & 1], dim=1)


def parity_prolongation_triplets(fine: OctreeCut, coarse: OctreeCut, fine_level: int):
    """Scalar interpolation ``coarse -> fine`` by lattice parity, slaves expanded.

    ``fine`` must have no leaf finer than ``fine_level`` and ``coarse`` must be
    its clamp at ``fine_level - 1``.  Returns coalesced ``(rows, cols, w)``:
    rows index fine nodes (all of them, slaves included), cols index coarse
    non-slave nodes.  Masking by free masks is left to the caller.
    """
    D = fine.depth
    s = D - int(fine_level)
    if s < 0:
        raise ValueError("fine_level deeper than the cut")
    ijk = fine.node_ijk
    if s > 0 and bool((ijk & ((1 << s) - 1)).any()):
        raise ValueError(f"fine cut has nodes off the level-{fine_level} lattice")
    u = ijk >> s
    odd = u & 1
    lo = u >> 1
    k = odd.sum(1)
    w = torch.pow(0.5, k.to(torch.float64))
    # all 8 corners at once: entry (b, i) when corner offset b rounds only
    # the odd components of fine node i up (corner-major, as the loop over
    # corners it replaces ordered them)
    offs = _corner_offsets(ijk.device)
    valid = (offs.unsqueeze(1) <= odd.unsqueeze(0)).all(dim=2)  # [8, V]
    b, fi = torch.nonzero(valid, as_tuple=True)
    v = lo[fi] + offs[b]
    cols = coarse.node_keyset.find(node_key(v << (s + 1), D))
    if bool((cols < 0).any()):
        raise ValueError(
            "a parity corner is not a coarse node; the coarse cut must be the clamp "
            "of the fine cut one level up"
        )
    rows, ws = fi, w[fi]
    _, er, ec, ew = slave_expansion(coarse)
    rows, cols, ws = _compose_with(rows, cols, ws, er, ec, ew, coarse.n_nodes)
    return _coalesce(rows, cols, ws, coarse.n_nodes)


def _galerkin_pattern_keys(keys: torch.Tensor, n_fine: int, P: BsrMatrix, n_coarse: int) -> torch.Tensor:
    """Coarse keys ``I * n_coarse + J`` of Pᵀ X P for the fine blocks ``keys``
    (``i * n_fine + j``): every pair of a column of P's row i and one of its
    row j.  Sorted and unique."""
    _, pc, _ = bsr_to_torch(P)
    offsets = wp.to_torch(P.offsets)[: n_fine + 1].long()
    off = offsets[:-1]  # P is compact: its row offsets
    deg = offsets[1:] - off
    i, j = keys // n_fine, keys % n_fine
    di, dj = deg[i], deg[j]
    cnt = di * dj
    total = int(cnt.sum())
    if total == 0:
        return torch.empty(0, dtype=torch.int64, device=keys.device)
    e = torch.repeat_interleave(torch.arange(keys.numel(), device=keys.device), cnt, output_size=total)
    local = torch.arange(total, device=keys.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt,
                                                                              output_size=total)
    a, b = local // dj[e], local % dj[e]
    I = pc[off[i[e]] + a]
    J = pc[off[j[e]] + b]
    return torch.unique(I * n_coarse + J)


_SET_W = 40  # 8 corners + 8 x 4 masters


@wp.func
def _set_add(sets: wp.array2d(dtype=wp.int64), e: int, n: int, c: wp.int64) -> int:
    p = n
    for i in range(n):
        if p == n and sets[e, i] >= c:
            p = i
    if p < n:
        if sets[e, p] == c:
            return n
    k = n
    while k > p:
        sets[e, k] = sets[e, k - 1]
        k -= 1
    sets[e, p] = c
    return n + 1


@wp.kernel(enable_backward=False)
def _k_elem_sets(
    el: wp.array2d(dtype=wp.int64),
    srow: wp.array(dtype=wp.int64),
    smast: wp.array2d(dtype=wp.int64),
    sw: wp.array2d(dtype=wp.float64),
    has_s: int,
    keep_slaves: int,
    sets: wp.array2d(dtype=wp.int64),
    size: wp.array(dtype=wp.int32),
    cnt: wp.array(dtype=wp.int64),
):
    # One thread per element: its corners with every hanging slave replaced
    # by its masters (keep_slaves 0), or the corners plus the masters of the
    # slave corners (keep_slaves 1); sorted, unique.
    e = wp.tid()
    n = int(0)
    for k in range(8):
        c = el[e, k]
        h = int(-1)
        if has_s != 0:
            h = int(srow[c])
        if h < 0 or keep_slaves != 0:
            n = _set_add(sets, e, n, c)
        if h >= 0:
            for j in range(4):
                if sw[h, j] != wp.float64(0.0):
                    n = _set_add(sets, e, n, smast[h, j])
    size[e] = n
    cnt[e] = wp.int64(n * n)


@wp.kernel(enable_backward=False)
def _k_elem_pairs(
    sets: wp.array2d(dtype=wp.int64),
    size: wp.array(dtype=wp.int32),
    off: wp.array(dtype=wp.int64),
    n_nodes: wp.int64,
    keys: wp.array(dtype=wp.int64),
):
    e = wp.tid()
    m = size[e]
    o = int(off[e])
    for i in range(m):
        for j in range(m):
            keys[o + i * m + j] = sets[e, i] * n_nodes + sets[e, j]


def element_pair_keys(el: torch.Tensor, n_nodes: int, slave_table, keep_slaves: bool, diag: bool = False):
    """Sorted unique block keys ``row * n + col`` of every pair of nodes of an
    element's set: its corners with hanging slaves replaced by their masters
    (``keep_slaves`` False: the condensed stiffness), or its corners and the
    masters of its slave corners (True: the stiffness pattern extended for
    the condensation ``C^T K C``, ``condensation.extend_bsr_pattern``); with
    ``diag`` also every ``(i, i)``.  One thread per element builds its set
    (``_k_elem_sets``), one writes its pairs; then one sort.  Two host reads.
    ``slave_table``: ``transfer._slave_table``'s ``(slave_row, masters,
    weights)`` or None."""
    dev = el.device
    M = int(el.shape[0])
    n = int(n_nodes)
    if slave_table is None:
        srow = torch.full((1,), -1, dtype=torch.int64, device=dev)
        smast = torch.zeros((1, 4), dtype=torch.int64, device=dev)
        sw = torch.zeros((1, 4), dtype=torch.float64, device=dev)
    else:
        srow, smast, sw = (t.contiguous() for t in slave_table)
    sets = torch.empty((max(M, 1), _SET_W), dtype=torch.int64, device=dev)
    cnt = torch.zeros(max(M, 1), dtype=torch.int64, device=dev)
    size = torch.zeros(max(M, 1), dtype=torch.int32, device=dev)
    wdev = wp.device_from_torch(dev)
    stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
    parts = []
    if M:
        wp.launch(_k_elem_sets, dim=M, device=wdev, stream=stream, inputs=[
            _wt(el.long().contiguous(), wp.int64), _wt(srow, wp.int64), _wt(smast, wp.int64), _wt(sw, wp.float64),
            int(slave_table is not None), int(bool(keep_slaves)), _wt(sets, wp.int64), _wt(size, wp.int32),
            _wt(cnt, wp.int64)])
        off = torch.cumsum(cnt[:M], 0) - cnt[:M]
        total = int(cnt[:M].sum())
        keys = torch.empty(max(total, 1), dtype=torch.int64, device=dev)
        wp.launch(_k_elem_pairs, dim=M, device=wdev, stream=stream, inputs=[
            _wt(sets, wp.int64), _wt(size, wp.int32), _wt(off.contiguous(), wp.int64), n, _wt(keys, wp.int64)])
        parts.append(keys[:total])
    if diag:
        ar = torch.arange(n, device=dev, dtype=torch.int64)
        parts.append(ar * n + ar)
    if not parts:
        return torch.empty(0, dtype=torch.int64, device=dev)
    return torch.unique(torch.cat(parts) if len(parts) > 1 else parts[0])


def coarse_pattern(cut: OctreeCut):
    """Block pattern ``(rows, cols)`` of the condensed stiffness on ``cut``.

    Node pairs that share an element, with slaves replaced by their masters
    on both sides, plus the diagonal; sorted and unique.  Built from the
    elements' master sets (``element_pair_keys``, one Warp thread per
    element) instead of composing the 64 pairs of every element with the
    slave expansion on both sides: the same keys.
    """
    from .transfer import _slave_table

    n = cut.n_nodes
    key = element_pair_keys(cut.elements, n, _slave_table(cut), keep_slaves=False, diag=True)
    return key // n, key % n


def _neighbor_finer(cut: OctreeCut) -> torch.Tensor:
    """Per leaf: does a vertex neighbour finer than the leaf exist?

    One probe per direction suffices: in a balanced cut the leaf-sized cube
    next to a leaf is either inside one leaf of level <= the leaf's, or split
    into leaves one level finer, one of which touches the probe cell.

    One Warp thread per leaf runs the 26 probes with a binary search over the
    sorted zstarts (``_k_neighbor_finer``).  The torch loop over directions it
    replaces cost about 22 ms per level at any mesh size (launch and
    host-to-device overhead); a batched torch probe still took 20 ms on the
    finest level at depth 8 (26 x 284 k probes of temporaries), the kernel
    well under one.
    """
    dev = cut.device
    M = cut.n_elems
    bad = torch.zeros(M, dtype=torch.uint8, device=dev)
    if M == 0:
        return bad.bool()
    wdev = wp.device_from_torch(dev)
    stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
    order = cut.zorder.contiguous()
    wp.launch(
        _k_neighbor_finer,
        dim=M,
        inputs=[
            _wt(cut.elem_code.contiguous(), wp.int64),
            _wt(cut.elem_level.to(torch.int32).contiguous(), wp.int32),
            _wt(cut.elem_zstart[order].contiguous(), wp.int64),
            _wt(order, wp.int64),
            int(cut.depth),
            _wt(bad, wp.uint8),
        ],
        device=wdev,
        stream=stream,
    )
    return bad.bool()


def _parents_touching_finer(cut: OctreeCut, plev: torch.Tensor, pcode: torch.Tensor) -> torch.Tensor:
    """For candidate parent cells ``(plev, pcode)``: does a leaf of level
    ``>= plev + 2`` touch the cell (share at least a vertex)?

    Every leaf probes the 26 lattice points just outside itself; the level-k
    cell containing such a probe touches the leaf.  Exact for any leaf set.
    One Warp thread per leaf probes every candidate level (``_k_touch``), no
    host read.
    """
    D = cut.depth
    dev = plev.device
    hits = torch.zeros(plev.numel(), dtype=torch.int32, device=dev)
    if plev.numel() == 0 or cut.n_elems == 0:
        return hits > 0
    key_c = (plev.long() << (3 * D + 2)) | pcode.long()
    key_sorted, perm = torch.sort(key_c)
    present = (torch.bincount(plev.long().clamp(0, D - 1), minlength=D)[:D] > 0).to(torch.int32)
    wdev = wp.device_from_torch(dev)
    stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
    wp.launch(
        _k_touch,
        dim=cut.n_elems,
        inputs=[
            _wt(cut.elem_code.contiguous(), wp.int64),
            _wt(cut.elem_level.to(torch.int32).contiguous(), wp.int32),
            int(D),
            _wt(present.contiguous(), wp.int32),
            _wt(key_sorted.contiguous(), wp.int64),
            _wt(perm.contiguous(), wp.int64),
            _wt(hits, wp.int32),
        ],
        device=wdev,
        stream=stream,
    )
    return hits > 0


def coarsen_families(cut: OctreeCut):
    """One family-merge step (fix 2 for weakly coarsening graded cuts).

    A family is the set of leaves of a cut that share a parent cell and are
    its only descendants in the cut (children outside a compacted cut may be
    missing).  It merges when none of its leaves has a vertex neighbour finer
    than itself, which keeps the cut vertex balanced.  All such families
    merge at once.  On a cut with holes, vertex balance does not keep masters
    off slaves; merges that would make a master a slave are undone
    (:func:`_parents_in_chains`).  Returns ``(coarse_cut, parents)`` with
    ``parents`` the ``(code, level)`` of the merged cells, or ``(None, None)``.
    """
    D = cut.depth
    lv = cut.elem_level.long()
    code = cut.elem_code
    has_parent = lv >= 1
    plev = lv - 1
    pcode = code >> 3
    # families keyed by (level, code) packed into one int64: the same sorted
    # order as a row-wise unique of the pairs, without its slower dim=0 path
    sh = 3 * D + 2
    pkey = ((plev << sh) | pcode)[has_parent]
    ukey, inv, counts = torch.unique(pkey, return_inverse=True, return_counts=True)
    ul, uc = ukey >> sh, ukey & ((1 << sh) - 1)
    zs_sorted = cut.elem_zstart[cut.zorder]
    pz = uc << (3 * (D - ul))
    span = torch.ones_like(pz) << (3 * (D - ul))
    lo = torch.searchsorted(zs_sorted, pz)
    hi = torch.searchsorted(zs_sorted, pz + span)
    complete = (hi - lo) == counts
    bad = _neighbor_finer(cut)[has_parent].to(torch.int64)
    fam_bad = torch.zeros(ukey.numel(), dtype=torch.int64, device=code.device).index_add_(0, inv, bad)
    merge = complete & (fam_bad == 0)
    # Families with missing children (trimmed or compacted cuts): the parent
    # also covers the missing children's cells, whose neighbours the per-leaf
    # probe above never sees.  Block a parent of level k that touches any leaf
    # of level >= k + 2.
    partial = merge & (counts < 8)
    if bool(partial.any()):
        blocked = _parents_touching_finer(cut, ul[partial], uc[partial])
        idx = torch.nonzero(partial).squeeze(1)
        merge.index_fill_(0, idx[blocked], False)
    # Undo the merges that would make a hanging master a slave, until none
    # does (usually no round: the check is one gather on the new cut).
    while True:
        if not bool(merge.any()):
            return None, None
        new = _merge_families(cut, merge, inv, uc, ul)
        undo = _parents_in_chains(new, uc[merge], ul[merge])
        if undo is None:
            return new, (uc[merge], ul[merge])
        merge.index_fill_(0, torch.nonzero(merge).squeeze(1)[undo], False)


def _merge_families(cut: OctreeCut, merge, inv, uc, ul) -> OctreeCut:
    """The cut with the families ``merge`` (indexing the unique parents
    ``(uc, ul)``; ``inv`` maps leaves with a parent to them) merged."""
    D = cut.depth
    lv = cut.elem_level.long()
    code = cut.elem_code
    has_parent = lv >= 1
    leaf_idx = torch.nonzero(has_parent).squeeze(1)
    merged_leaf = torch.zeros(cut.n_elems, dtype=torch.bool, device=code.device)
    merged_leaf.index_fill_(0, leaf_idx[merge[inv]], True)
    codes = torch.cat([code[~merged_leaf], uc[merge]])
    levels = torch.cat([lv[~merged_leaf], ul[merge]])
    new = leaves_to_mesh(codes, levels, D, cut.frame)
    if cut.keep_elem is not None:
        ka = torch.zeros(uc.numel(), dtype=torch.int8, device=code.device)
        ka.scatter_reduce_(0, inv, cut.keep_elem[has_parent].to(torch.int8), reduce="amax")
        keep_all = torch.cat([cut.keep_elem[~merged_leaf], ka[merge].bool()])
        src_key = node_key(morton_decode(codes) * (torch.ones_like(levels) << (D - levels)).unsqueeze(1), D)
        new_key = node_key(new.elem_anchor, D)
        new.keep_elem = keep_all[SortedKeySet(src_key).find(new_key)]
        new = _compact_active(new)
    new.frame_source = cut.frame_source
    return new


def _leaves_at_nodes(cut: OctreeCut, nodes: torch.Tensor):
    """``(leaf, entry)``: the leaves whose closure holds each node (the
    leaves holding the 8 finest cells around it), with ``entry`` indexing
    ``nodes``."""
    D = cut.depth
    N = 1 << D
    ijk = cut.node_ijk[nodes]
    cells = (ijk.unsqueeze(0) - 1 + _corner_offsets(nodes.device).unsqueeze(1)).reshape(-1, 3)
    entry = torch.arange(nodes.numel(), device=nodes.device).repeat(8)
    ok = ((cells >= 0) & (cells < N)).all(dim=1)
    q = morton_encode(cells.clamp(0, N - 1), D)
    zs = cut.elem_zstart
    pos = torch.searchsorted(zs[cut.zorder], q, right=True) - 1
    leaf = cut.zorder[pos.clamp(min=0)]
    lv = cut.elem_level.long()[leaf]
    ok &= (pos >= 0) & (q < zs[leaf] + (torch.ones_like(q) << (3 * (D - lv))))
    return leaf[ok], entry[ok]


def _parents_in_chains(new: OctreeCut, pcode: torch.Tensor, plev: torch.Tensor) -> Optional[torch.Tensor]:
    """The family merges to undo so that no hanging master of ``new`` is a
    slave: a bool mask over its merged parents ``(pcode, plev)``, or
    ``None`` when no master is a slave.

    ``condense_bsr_inplace`` and :func:`slave_expansion` need no master to
    be a slave.  On a cut that covers its domain, 26-neighbour 2:1 balance
    rules that out; on a cut with holes (trimmed) it does not.  The chain is
    three leaves A, B, C of levels k, k+1, k+2 with one-level contacts only:
    a corner p of B is an edge midpoint or face centre of A (p is a slave),
    and C hangs on an edge or face of B through p (p is its master).  On a
    covering cut, C's parent, which contains that edge or face, is split
    next to p and a leaf of level k+2 there touches A; in a hole it is
    missing.  A family merge makes a chain when one of A, B, C is a merged
    parent whose children did not reach p (or C's hanging node).

    The coarse end is undone: the merged parents on which a slave master
    hangs (A).  If no A was merged, every merged parent touching a node of
    such a row is undone.  ``None`` also when no merged parent is involved
    (the input cut itself has the chain; :func:`slave_expansion` reports it).
    """
    eh, fh = new.edge_hanging.long(), new.face_hanging.long()
    is_slave = torch.zeros(new.n_nodes, dtype=torch.bool, device=eh.device)
    is_slave.index_fill_(0, eh[:, 0], True).index_fill_(0, fh[:, 0], True)
    bad_e = is_slave[eh[:, 1:]].any(dim=1)
    bad_f = is_slave[fh[:, 1:]].any(dim=1)
    if not bool(bad_e.any() | bad_f.any()):
        return None
    sh = 3 * new.depth + 2
    pkey = (plev.long() << sh) | pcode.long()
    lkey = (new.elem_level.long() << sh) | new.elem_code
    # A: leaves on which a slave master hangs (the master is not a corner)
    masters = torch.cat([eh[:, 1:].reshape(-1), fh[:, 1:].reshape(-1)])
    p = torch.unique(masters[is_slave[masters]])
    leaf, entry = _leaves_at_nodes(new, p)
    hang = ((new.node_ijk[p[entry]] - new.elem_anchor[leaf]) % new.elem_scale[leaf].unsqueeze(1) != 0).any(dim=1)
    undo = torch.isin(pkey, lkey[leaf[hang]])
    if bool(undo.any()):
        return undo
    nodes = torch.unique(torch.cat([eh[bad_e].reshape(-1), fh[bad_f].reshape(-1)]))
    leaf, _ = _leaves_at_nodes(new, nodes)
    undo = torch.isin(pkey, lkey[leaf])
    return undo if bool(undo.any()) else None


def family_prolongation_triplets(fine: OctreeCut, coarse: OctreeCut, parents=None):
    """Scalar interpolation ``coarse -> fine`` after a family-merge step.

    A fine node that is a coarse node takes weight 1; any other fine node
    lies in a merged parent cell and takes the trilinear weights of that
    cell's corners (½ per odd coordinate, as in the parity rule at the
    parent's level).  Coarse slaves are expanded into their masters.

    Each row is the interpolation row of the fine node in the coarse cut
    (``transfer.interp_rows``, one Warp thread per fine node: the coarse leaf
    whose closure holds the node, its trilinear weights, coarse slaves
    folded, duplicates merged), which is that rule: at a coarse node the
    weights are 1 there (or its masters' tie weights on a coarse edge or
    face), and inside a merged parent the parent's trilinear weights.  All
    weights are dyadic, so the rows equal those of a torch construction bit
    for bit.  ``parents`` (the merged cells) is not needed.  One host read
    (the entry count).
    """
    from .transfer import interp_rows

    rows = interp_rows(coarse, fine.node_ijk.to(torch.float64))
    nnz, miss = torch.stack([rows.cnt.sum().long(), (rows.elem < 0).sum()]).tolist()
    if miss:
        raise ValueError("a fine node lies outside the coarse cut")
    _, r, cols, w = rows.to_csr(nnz, rows=True)
    return r, cols, w


def _compact_active(c: OctreeCut) -> OctreeCut:
    """Re-mesh a clamped cut on its active leaves only (``keep_elem``)."""
    if c.keep_elem is None or bool(c.keep_elem.all()):
        return c
    keep = c.keep_elem
    new = leaves_to_mesh(c.elem_code[keep], c.elem_level[keep].long(), c.depth, c.frame)
    new.frame_source = c.frame_source
    return new


# ---------------------------------------------------------------------------
# Level storage
# ---------------------------------------------------------------------------


class _MMPlan:
    """Product plan of ``z = x y`` on ``z``'s pattern (``_k_mm_plan_list``):
    for each block of ``z`` the (x block, y block) pairs Warp's untiled masked
    ``bsr_mm`` sums into it, in its order (``offsets``: ``z.nnz + 1`` prefix
    sums into ``pairs``).  Built once per pattern; valid while the three
    patterns' arrays are the ones it was built from (``key``: their device
    pointers, row counts and sizes; it holds the arrays, so none is freed and
    reallocated at the same address).  Like the symbolic key, it assumes a
    matrix's pattern does not change in place."""

    __slots__ = ("refs", "key", "offsets", "pairs", "n_pairs", "views")

    def __init__(self, x: BsrMatrix, y: BsrMatrix, z: BsrMatrix, key: tuple, offsets: wp.array):
        self.refs = tuple((m.offsets, m.columns, m.row_counts) for m in (x, y, z))
        self.key = key
        self.offsets = offsets
        self.pairs = None
        self.n_pairs = 0
        self.views = {}

    def flat(self, values: wp.array) -> wp.array:
        """``values`` (3x3 blocks) as a flat array of scalars (``_k_mm_plan``),
        a view kept per array address, size and type."""
        key = (values.ptr, values.shape[0], values.dtype)
        v = self.views.get(key)
        if v is None:
            if len(self.views) > 8:
                self.views.clear()
            v = self.views[key] = wp.array(ptr=values.ptr, dtype=values.dtype._wp_scalar_type_,
                                           shape=(9 * values.shape[0],), device=values.device)
        return v

    @staticmethod
    def key_of(x: BsrMatrix, y: BsrMatrix, z: BsrMatrix) -> tuple:
        return tuple((m.offsets.ptr, m.columns.ptr, None if m.row_counts is None else m.row_counts.ptr,
                      m.nrow, m.ncol, m.nnz) for m in (x, y, z))

    @property
    def nbytes(self) -> int:
        return 4 * self.offsets.shape[0] + (8 * self.pairs.shape[0] if self.pairs is not None else 0)


class _Level:
    def __init__(self, level: int, cut: OctreeCut, free: torch.Tensor, n_free: Optional[int] = None):
        self.level = int(level)  # octree clamp level
        self.cut = cut
        self.n = cut.n_nodes
        self.free = free  # torch bool [n, 3]
        self.n_free = int(free.sum()) if n_free is None else int(n_free)  # given: read with other scalars
        self.skipped = []  # candidate levels merged into the transfer to this level
        self.coarsened_by = None
        # transfer to the next coarser level (None on the coarsest)
        self.P = None
        self.R = None
        # operator data
        self.A = None
        self.AP = None
        self.diag_idx = None
        self.tpos = None
        self.fixed_vec = None
        self.free_vec = None
        self.dinv = None
        self.lam = None
        self.cheb = None
        self.minv = None  # Cholesky factor of the coarsest level's matrix
        self.coarse_inv = self.coarse_inv_wp = None  # its inverse, L⁻¹ and L⁻ᵀ packed (``_coarse_inverse``)
        self.ritz = None  # top Ritz vector of D⁻¹A (Lanczos warm start)
        self.base_keys = None  # sorted keys of coarse_pattern(cut)
        self.galerkin_extra = 0  # blocks beyond it (Galerkin images of contact couplings)
        self.mm_plans = [None, None]  # product plans of A P and R (A P) (``GMGHierarchy._mm_plans``)
        # work vectors
        self.b = self.x = self.r = self.d = None


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------


class GMGHierarchy:
    """Geometric multigrid hierarchy on an octree cut.

    Typical use::

        h = GMGHierarchy(GMGOptions(), device="cuda:0")
        h.setup_topology(cut, free_mask)          # once per mesh
        h.update_values(K)                        # every new tangent
        x, its, res = solve_gmg(K, b, h)

    ``free_mask`` is ``[V, 3]`` (bool, or float with 1 = free) or MechFoundry's
    ``free_mask_wp``; fixed components are Dirichlet components and hanging
    slaves.  ``constraint_groups`` (MechFoundry's ``_constraint_groups`` or
    ``(slaves, masters, weight)`` tuples) is optional and only checked
    against the cut's own hanging rows.
    """

    def __init__(self, options: Optional[GMGOptions] = None, device=None):
        self.opts = options if options is not None else GMGOptions()
        self.device = wp.get_device(device)
        self.torch_device = torch.device(wp.device_to_torch(self.device))
        self.levels: list = []
        self._topology_ready = False
        self._symbolic_key = None
        self._precision = None
        self._timings = {}
        self._values_ready = False
        self._ext_stream = None
        self._coarse_side = None  # torch stream of the coarse factorization (``_coarse_start``)
        # captured V-cycle: (whole cycle,) or, when the coarse solve cannot be
        # captured, the halves (down, up) around the eager coarse solve
        # (None: capture on next use; False: off)
        self._graph = None

    # -- topology -----------------------------------------------------------
    def setup_topology(self, cut: OctreeCut, free_mask, constraint_groups=None):
        """Build levels, masks and prolongations (no matrix values needed)."""
        t0 = time.perf_counter()
        tdev = self.torch_device
        if cut.device != tdev:
            raise ValueError(f"cut is on {cut.device}, hierarchy on {tdev}")
        n0 = cut.n_nodes
        free0 = _as_free_mask(free_mask, n0, tdev)
        # the slave checks (slave_mask), the groups' slaves and the level's
        # counts in one host read, the checks in slave_mask's order first
        is_slave0, _, sflags = _slave_flags(cut)
        gs = _slaves_from_groups(constraint_groups, n0, tdev)
        gbad = (gs != is_slave0).any().long() if gs is not None else sflags[1]
        free0 = free0 & ~is_slave0.unsqueeze(1)
        dir0 = ~free0 & ~is_slave0.unsqueeze(1)

        opts = self.opts
        n_slave, bad, gbad, lv_max, n_free0 = torch.cat(
            [sflags, torch.stack([gbad, cut.elem_level.max().long(), free0.sum()])]).tolist()
        _check_slaves(cut, n_slave, bad)
        if gs is not None and gbad:
            raise ValueError("constraint_groups slaves differ from the cut's hanging rows")
        levels = [_Level(lv_max, cut, free0, n_free0)]
        cur_cut, cur_free, cur_dir = cut, free0, dir0
        kept = levels[0]
        chain = []  # list of scalar-masked P steps (torch triplets) since the kept level
        pending_skipped = []
        while kept.n_free > opts.coarse_max_dofs and lv_max > 0:  # lv_max: cur_cut's finest level
            G, fr, fc, fw, how = self._coarsen(cur_cut)
            is_slave_g, _, sflags = _slave_flags(G)
            # Dirichlet components of G: those of the coincident fine node (not
            # slaves); free: the others with a positive column of the weights
            # over free fine components; the weights times both ends' free flags
            dir_g, free_g, wv, live, cnt = _level_masks(cur_cut, G, cur_dir, cur_free, is_slave_g, fr, fc, fw)
            # one host read: G's slave checks (slave_mask's, first), its counts
            n_slave, bad, L, n_free_g, n_keep = torch.cat(
                [sflags, torch.stack([G.elem_level.max().long(), cnt[0].long(), cnt[1].long()])]).tolist()
            _check_slaves(G, n_slave, bad)
            keep = torch.nonzero_static(live, size=n_keep).squeeze(1)  # torch.nonzero(live), sized by the read
            chain.append((fr[keep], fc[keep], wv[keep], cur_cut.n_nodes, G.n_nodes))
            lv_max = L
            last = n_free_g <= opts.coarse_max_dofs or L == 0
            ratio = n_free_g / max(kept.n_free, 1)
            cur_cut, cur_free, cur_dir = G, free_g, dir_g
            if (not last) and opts.skip_weak_ratio is not None and ratio > opts.skip_weak_ratio:
                pending_skipped.append(L)
                continue
            lev = _Level(L, G, free_g, n_free_g)
            lev.coarsened_by = how
            lev.skipped = pending_skipped
            pending_skipped = []
            kept._chain = chain
            chain = []
            levels.append(lev)
            kept = lev
        self.levels = levels
        self._topology_ready = True
        self._values_ready = False
        self._symbolic_key = None
        self._precision = None
        self._timings["topology_torch_s"] = time.perf_counter() - t0
        return self

    def _coarsen(self, F: OctreeCut):
        """Next coarser candidate of ``F`` and the scalar interpolation onto it."""
        lmax = int(F.elem_level.max())
        if self.opts.coarsening == "family":
            G, parents = coarsen_families(F)
            if G is not None:
                r, c, w = family_prolongation_triplets(F, G, parents)
                return G, r, c, w, "family"
        G = _compact_active(clamp_cut(F, lmax - 1))
        r, c, w = parity_prolongation_triplets(F, G, lmax)
        return G, r, c, w, "clamp"

    def _build_transfers(self):
        """Prolongation and restriction BSR matrices in the hierarchy precision."""
        scalar, vec, mat, tdt = _types(self._precision)
        dev = self.device
        for i in range(len(self.levels) - 1):
            lev = self.levels[i]
            P = None
            for fr, fc, wv, nf, nc in lev._chain:
                vals = torch.diag_embed(wv.to(tdt))
                step = bsr_from_sorted_triplets(nf, nc, fr, fc, vals, mat, dev)
                P = step if P is None else bsr_mm(P, step)
            # columns emptied by the composition become fixed coarse components
            coarse = self.levels[i + 1]
            if len(lev._chain) > 1:
                rows, cols, vals = bsr_to_torch(P)
                d = torch.diagonal(vals.to(torch.float64), dim1=1, dim2=2)
                colw = torch.zeros(coarse.n, 3, dtype=torch.float64, device=d.device).index_add_(0, cols, d.abs())
                coarse.free = coarse.free & (colw > 0)
                coarse.n_free = int(coarse.free.sum())
            lev.P = P
            lev.R = bsr_transposed_compact(P)
        for lev in self.levels:
            fv = lev.free.to(tdt)
            lev.free_vec = wp.from_torch(fv.contiguous(), dtype=vec)
            lev.fixed_vec = wp.from_torch((1.0 - fv).contiguous(), dtype=vec)
            lev.b = wp.zeros(lev.n, dtype=vec, device=dev)
            lev.x = wp.zeros(lev.n, dtype=vec, device=dev)
            lev.r = wp.zeros(lev.n, dtype=vec, device=dev)
            lev.d = wp.zeros(lev.n, dtype=vec, device=dev)

    def build_transfers(self, precision: str = "f64"):
        """Build ``P`` and ``R`` without matrix values (tests, inspection)."""
        if not self._topology_ready:
            raise RuntimeError("call setup_topology first")
        if self._precision != precision:
            self._precision = precision
            self._build_transfers()
            self._symbolic_key = None
        return self

    # -- values -------------------------------------------------------------
    def update_values(self, K: BsrMatrix, extra=(), light: bool = False,
                      lanczos_steps: Optional[int] = None):
        """Recompute coarse operators, smoother data and the coarse inverse.

        ``K`` is the condensed, projected fine matrix.  The symbolic phase
        (patterns of ``A P`` and ``R A P``) runs on the first call and again
        only if ``K``'s pattern changes.  ``extra`` is reserved for additive
        fine-level terms (stage I5) and must be empty in C5a.

        ``light=True`` (C5c, for a K close to the previous one: later Newton
        iterations, time steps) recomputes the Galerkin operators and the
        block-Jacobi inverses but keeps the Chebyshev intervals (λmax) and the
        coarse Cholesky factor (and inverse) of the last full update.  The V-cycle stays a
        fixed symmetric preconditioner, slightly less exact; the captured
        CUDA graph stays valid.  Ignored when there is no full update to reuse.

        ``lanczos_steps``: a full update whose λmax estimates start cold
        (random vector, no seed, no warm Ritz vector) and run this many steps
        (``solve`` after an ``IndefinitePreconditioner``).

        A light update reads nothing back and waits for no kernel: it only
        queues its work (the ``_timings`` entries are host times).  A full
        update reads back each level's Lanczos scalars once and the coarse
        factorization's status.
        """
        if not self._topology_ready:
            raise RuntimeError("call setup_topology first")
        if extra:
            raise NotImplementedError("extra fine-level terms are reserved for stage I5")
        if K.block_shape != (3, 3):
            raise ValueError("GMG needs 3x3 blocks")
        if K.nrow != self.levels[0].n:
            raise ValueError(f"K has {K.nrow} block rows, the cut {self.levels[0].n} nodes")
        k_scalar = K.scalar_type
        prec = self.opts.precision or ("f64" if k_scalar == wp.float64 else "f32")
        scalar, vec, mat, tdt = _types(prec)
        dev = self.device
        t0 = time.perf_counter()
        if self._precision != prec:
            self._precision = prec
            self._build_transfers()
            self._symbolic_key = None
        if k_scalar != scalar:
            # cast copy of K, reused in place (the captured V-cycle and the
            # symbolic products refer to it)
            A0 = self.levels[0].A
            if (A0 is None or A0 is K or A0.scalar_type != scalar or A0.nrow != K.nrow
                    or A0.nnz != K.nnz_sync()):
                A0 = bsr_copy(K, scalar_type=scalar)
            elif self._symbolic_key == (id(K), K.nnz_sync(), K.columns.ptr, K.offsets.ptr):
                # K's pattern is the one A0 was assigned last time (the
                # symbolic phase's own test): the values only, on A0's
                # pattern (the same cast copy, without the compact
                # rebuild's sort and read-back)
                bsr_assign(dest=A0, src=K, topology="masked")
            else:
                bsr_assign(dest=A0, src=K)
        else:
            A0 = K
        self.levels[0].A = A0
        key = (id(K), K.nnz_sync(), K.columns.ptr, K.offsets.ptr)
        symbolic = self._symbolic_key != key
        if symbolic:
            ts = time.perf_counter()
            self._build_symbolic()
            self._timings["symbolic_s"] = time.perf_counter() - ts
            self._symbolic_key = key
        tn = time.perf_counter()
        half = scalar(0.5)
        self._mm_plans()
        for i in range(len(self.levels) - 1):
            f, c = self.levels[i], self.levels[i + 1]
            self._mm_masked(f.A, f.P, f.AP, f.mm_plans[0])
            self._mm_masked(f.R, f.AP, c.A, f.mm_plans[1])
            _launch(_k_add_diag, dim=c.n, inputs=[c.A.values, c.diag_idx, c.fixed_vec], device=dev)
            _launch(_k_symmetrize, dim=c.A.nnz, inputs=[c.A.values, c.tpos, half], device=dev)
        self._timings["rap_s"] = time.perf_counter() - tn
        light = bool(light) and self._values_ready and not symbolic and all(
            lev.cheb is not None and lev.dinv is not None for lev in self.levels[:-1]
        ) and getattr(self.levels[-1], "minv", None) is not None
        ts = time.perf_counter()
        if lanczos_steps is not None:
            light = False
        coarse = None
        if not light and getattr(self._setup_coarse, "__func__", None) is GMGHierarchy._setup_coarse:
            # The coarse factorization first, read after the smoothers: its
            # kernels (milliseconds of GPU time, on a side stream) run while
            # the host launches the Lanczos estimates and the GPU runs them.
            coarse = self._coarse_start(self.levels[-1])
        if light:
            for lev in self.levels[:-1]:
                self._invert_blocks(lev.A, lev.dinv)
        else:
            for lev in self.levels[:-1]:
                self._setup_smoother(lev, steps=lanczos_steps)
        self._timings["smoother_s"] = time.perf_counter() - ts
        tc = time.perf_counter()
        if coarse is not None:
            self._coarse_finish(self.levels[-1], coarse)
        elif not light:
            self._setup_coarse(self.levels[-1])
        self._timings["coarse_s"] = time.perf_counter() - tc
        self._timings["update_values_s"] = time.perf_counter() - t0
        self._timings["light"] = light
        self._values_ready = True
        if not light and self._graph is not False:
            self._graph = None  # recapture with the new coefficients
        return self

    def _own_mm(self, x: BsrMatrix, y: BsrMatrix, z: BsrMatrix) -> bool:
        """Is ``z = x y`` on ``z``'s pattern one of Warp's untiled masked
        products (``_k_mm_plan`` replicates those)?  Warp takes its tiled
        kernel on a GPU for fewer than 32 blocks of ``z`` per multiprocessor;
        an empty operand is left to ``bsr_mm`` too."""
        dev = self.device
        return not ((dev.is_cuda and z.nnz < 32 * dev.sm_count) or x.nnz == 0 or y.nnz == 0)

    def _mm_plans(self):
        """The product plans (``_MMPlan``) of the Galerkin products whose
        patterns changed since their plan was built, else nothing: once per
        symbolic phase (and for a new fine matrix object).  Counts for all of
        them, one read of their sizes, then the lists."""
        dev = self.device
        todo = []
        for f, c in zip(self.levels[:-1], self.levels[1:]):
            plans = getattr(f, "mm_plans", None)
            if plans is None:
                plans = f.mm_plans = [None, None]
            for k, (x, y, z) in enumerate(((f.A, f.P, f.AP), (f.R, f.AP, c.A))):
                if not self._own_mm(x, y, z):
                    plans[k] = None
                    continue
                key = _MMPlan.key_of(x, y, z)
                if plans[k] is not None and plans[k].key == key:
                    continue
                counts = wp.empty(z.nnz + 1, dtype=wp.int32, device=dev)
                wp.launch(_k_mm_plan_list, dim=z.nnz, device=dev, inputs=[
                    x.offsets, x.row_counts, x.columns, y.offsets, y.row_counts, y.columns, z.nrow, z.offsets,
                    z.row_counts, z.columns, 0, counts, None])
                p = plans[k] = _MMPlan(x, y, z, key, wp.empty(z.nnz + 1, dtype=wp.int32, device=dev))
                wp.utils.array_scan(counts, p.offsets, inclusive=True)
                todo.append((x, y, z, p))
        if not todo:
            return
        sizes = torch.stack([wp.to_torch(p.offsets)[-1] for _, _, _, p in todo]).tolist()
        for (x, y, z, p), n in zip(todo, sizes):
            p.n_pairs = int(n)
            p.pairs = wp.empty(max(p.n_pairs, 1), dtype=wp.vec2i, device=dev)
            wp.launch(_k_mm_plan_list, dim=z.nnz, device=dev, inputs=[
                x.offsets, x.row_counts, x.columns, y.offsets, y.row_counts, y.columns, z.nrow, z.offsets,
                z.row_counts, z.columns, 1, p.offsets, p.pairs])

    def mm_plan_bytes(self) -> int:
        """Device memory of the Galerkin products' plans (``_MMPlan``)."""
        return sum(p.nbytes for lev in self.levels for p in getattr(lev, "mm_plans", ()) if p is not None)

    def _mm_masked(self, x: BsrMatrix, y: BsrMatrix, z: BsrMatrix, plan: Optional["_MMPlan"] = None):
        """``z = x y`` on ``z``'s pattern: ``bsr_mm(x, y, z, topology="masked")``
        in one launch from the product's plan (``_k_mm_plan``, the same sums
        bit for bit), without Warp's search of ``y`` per block of ``x`` and
        without its host-side checks and dispatch (~0.1 ms a call; six a GMG
        update on three levels).  Without a plan (Warp's tiled kernel or an
        empty operand, ``_own_mm``), ``bsr_mm`` itself."""
        if plan is None:
            bsr_mm(x, y, z, topology="masked")
            return
        _launch(_k_mm_plan, dim=(z.nnz, 9), device=self.device, inputs=[
            z.scalar_type(1.0), plan.offsets, plan.pairs, plan.flat(x.values), plan.flat(y.values),
            plan.flat(z.values)])

    def _build_symbolic(self):
        """Patterns of ``A P`` (Warp compact product) and of the coarse matrix.

        The structural pattern of ``R (A P)`` is about five times larger than
        its numerical one: entries between coarse nodes two cells apart are
        sums that cancel exactly (the coarse supports meet on a plane only).
        So the coarse pattern is predicted from the coarse cut instead: the
        node pairs of each coarse element, expanded through the coarse
        hanging constraints, plus the diagonal.  This is exact for any
        element-local bilinear form (elasticity, Nitsche terms).  Blocks of
        the fine matrix outside that pattern (e.g. contact Hessians Eᵀ H E
        whose pair couples vertices of two leaves) add their Galerkin image
        Pᵀ X P to the coarse pattern, level by level (``_extra_keys``,
        ``_galerkin_pattern_keys``); without it the masked product drops
        those entries and the coarse matrix is not Pᵀ A P (not even positive
        semi-definite in general).
        """
        scalar, vec, mat, tdt = _types(self._precision)
        dev = self.device
        bsr_mm = _pattern_product  # for A P below: its pattern (each update's masked product gives the values)
        for i in range(len(self.levels) - 1):
            f, c = self.levels[i], self.levels[i + 1]
            extra = self._extra_keys(f)
            f.AP = bsr_mm(f.A, f.P)
            rows, cols = coarse_pattern(c.cut)
            c.base_keys = rows * c.n + cols
            c.galerkin_extra = 0
            if extra.numel():
                # Fine blocks outside the element pattern (e.g. contact
                # couplings across leaves): their Galerkin image R E P, else
                # the masked product drops it.
                ck = _galerkin_pattern_keys(extra, f.n, f.P, c.n)
                keys = torch.unique(torch.cat([c.base_keys, ck]))
                c.galerkin_extra = int(keys.numel() - c.base_keys.numel())
                rows, cols = keys // c.n, keys % c.n
            # Sorted and unique keys (checked in the read below) are the
            # compact pattern itself: their rows' offsets and their columns,
            # what bsr_set_from_triplets makes of them, without its sort and
            # read-backs, and without reading the pattern back.
            key = rows * c.n + cols
            ar = torch.arange(c.n, device=key.device)
            offs = torch.searchsorted(rows, torch.arange(c.n + 1, device=rows.device))
            # positions of the diagonal and transposed blocks, checked in the same read
            dkey, tkey = ar * (c.n + 1), cols * c.n + rows
            diag = torch.searchsorted(key, dkey).clamp(max=max(key.numel() - 1, 0))
            tpos = torch.searchsorted(key, tkey).clamp(max=max(key.numel() - 1, 0))
            has_diag, symmetric, ordered = torch.stack([
                (key[diag] == dkey).all(), (key[tpos] == tkey).all(), (key[1:] > key[:-1]).all()]).tolist()
            if ordered:
                c.A = bsr_from_compact(c.n, c.n, offs, cols, None, mat, dev)
            else:  # keys not sorted and unique (not coarse_pattern's): Warp sorts them
                c.A = bsr_from_torch(c.n, c.n, rows, cols, None, mat, dev)
                rows, cols, _ = bsr_to_torch(c.A)
                key = rows * c.n + cols
                dkey, tkey = ar * (c.n + 1), cols * c.n + rows
                diag = torch.searchsorted(key, dkey).clamp(max=max(key.numel() - 1, 0))
                tpos = torch.searchsorted(key, tkey).clamp(max=max(key.numel() - 1, 0))
                has_diag, symmetric = torch.stack([(key[diag] == dkey).all(), (key[tpos] == tkey).all()]).tolist()
            if not has_diag:
                raise RuntimeError("coarse pattern lost diagonal blocks")
            if not symmetric:
                raise RuntimeError("coarse pattern is not structurally symmetric")
            c.diag_idx = wp.from_torch(diag.to(torch.int32).contiguous(), dtype=wp.int32)
            c.tpos = wp.from_torch(tpos.to(torch.int32).contiguous(), dtype=wp.int32)

    @staticmethod
    def _extra_keys(lev: _Level) -> torch.Tensor:
        """Keys ``row * n + col`` of ``lev.A``'s blocks outside the element
        pattern of its cut (``coarse_pattern``): none for an element-local
        form; contact couplings across leaves on the fine level and their
        Galerkin images on coarser ones."""
        base = getattr(lev, "base_keys", None)
        if base is None:
            r, c = coarse_pattern(lev.cut)
            base = lev.base_keys = r * lev.n + c
        rows, cols, _ = bsr_to_torch(lev.A)
        keys = rows * lev.n + cols
        if base.numel() == 0:
            return keys
        pos = torch.searchsorted(base, keys).clamp(max=base.numel() - 1)
        # Blocks of a node with no free component (hanging slaves, fixed
        # nodes) are zero in the projected matrix: only free pairs count.
        live = lev.free.reshape(lev.n, -1).any(dim=1).to(keys.device)
        ex = keys[(base[pos] != keys) & live[rows] & live[cols]]
        # both orientations: a coarse pattern must be structurally symmetric
        return torch.unique(torch.cat([ex, (ex % lev.n) * lev.n + ex // lev.n])) if ex.numel() else ex

    def _setup_smoother(self, lev: _Level, steps: Optional[int] = None):
        """Block-Jacobi inverses and the Chebyshev interval of one level.

        ``steps``: a cold Lanczos estimate of λmax with that many steps
        (``update_values``).
        """
        scalar, vec, mat, tdt = _types(self._precision)
        dev = self.device
        diag = bsr_get_diag(lev.A)
        if lev.dinv is None or lev.dinv.shape[0] != lev.n or lev.dinv.dtype != mat:
            lev.dinv = wp.empty(lev.n, dtype=mat, device=dev)
            lev.ritz = None
        self._invert_blocks(diag, lev.dinv)
        lam = self._lanczos_lambda_max(lev, diag, steps=steps)
        o = self.opts
        hi = o.cheb_hi_factor * lam
        lo = o.cheb_lo_ratio * lam
        lev.lam = lam
        theta = 0.5 * (hi + lo)
        delta = 0.5 * (hi - lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        coeffs = []
        for _ in range(o.cheb_degree - 1):
            rho_n = 1.0 / (2.0 * sigma - rho)
            coeffs.append((scalar(rho_n * rho), scalar(2.0 * rho_n / delta)))
            rho = rho_n
        lev.cheb = (scalar(1.0 / theta), coeffs)

    def _invert_blocks(self, diag, out: wp.array):
        """Inverse 3×3 diagonal blocks for block Jacobi, computed in float64
        in one Warp launch (``_k_invert_blocks``; ``diag`` the blocks, or the
        BSR matrix whose diagonal blocks they are: ``_k_invert_diag_blocks``).

        Coarse nodes whose supports barely reach the fine mesh (cut cells
        with the 10⁻⁴ material floor) give diagonal blocks with condition
        numbers up to 10¹⁵ on Nitsche systems (bunny at depth 8), whose
        float32 inverse is not even positive definite.  Each block is
        therefore shifted by ``jacobi_shift`` times its mean eigenvalue
        (default 10⁻⁶ in a float32 hierarchy, 10⁻¹² in float64) and inverted
        in float64.  A zero block (structurally empty row) gets a zero inverse.

        No host read: the inversion's status is not checked here (a shifted
        block of a positive semi-definite matrix is regular).  A singular
        block would give non-finite inverses, which the next Lanczos estimate
        or PCG iteration reports as a breakdown (``IndefinitePreconditioner``
        after a light update, whose retry is a full update).
        """
        shift = self.opts.jacobi_shift
        if shift is None:
            shift = 1e-6 if self._precision == "f32" else 1e-12
        if isinstance(diag, BsrMatrix):  # the matrix itself: its diagonal blocks read in the same launch
            _launch(_k_invert_diag_blocks, dim=out.shape[0], device=self.device,
                   inputs=[diag.offsets, diag.row_counts, diag.columns, diag.values, wp.float64(shift), out])
            return
        _launch(_k_invert_blocks, dim=out.shape[0], inputs=[diag, wp.float64(shift), out], device=self.device)

    def _lanczos_launches(self, lev: _Level, r, z, p, q, sc):
        """The recorded commands of ``_lanczos_lambda_max``'s loop on a GPU:
        ``(mv, inner_pq, inner_rz, axpy, dinv, pdir)``, or None (then the
        loop launches as usual).  ``mv``: Warp's ``bsr_mv(lev.A, p, q)``
        kernel (``_bsr_mv_launch``); ``inner_*``: ``array_inner`` into a slot
        of ``sc`` (``_inner_at``); ``axpy``, ``pdir``: ``_k_axpy_dev`` and
        ``_k_pcg_dir_dev`` reading their scalars at indices of ``sc``
        (``_k_axpy_dev_at``, ``_k_pcg_dir_dev_at``); ``dinv``: a callable,
        z = q = D⁻¹ r (``_k_cheb_first``'s recorded launch)."""
        dev = self.device
        if not dev.is_cuda:
            return None
        mv = _bsr_mv_launch(lev.A, p, q)
        ipq, irz = _inner_at(p, q), _inner_at(r, z)
        if mv is None or ipq is None or irz is None:
            return None
        axpy = wp.launch(_k_axpy_dev_at, dim=lev.n, inputs=[r, q, sc, 0, 1], device=dev, record_cmd=True)
        pdir = wp.launch(_k_pcg_dir_dev_at, dim=lev.n, inputs=[p, z, sc, 2, 0], device=dev, record_cmd=True)
        one = _types(self._precision)[0](1.0)
        dinv = wp.launch(_k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, z, q, one, 0], device=dev,
                         record_cmd=True).launch
        return mv, ipq, irz, axpy, dinv, pdir

    def _lanczos_lambda_max(self, lev: _Level, diag=None, steps: Optional[int] = None) -> float:
        """Largest eigenvalue of D⁻¹A by CG-Lanczos.

        The first call on a level starts from a random vector and runs
        ``lanczos_steps`` steps.  Later calls (new values, same topology)
        start from the previous top Ritz vector mixed with a fixed random
        vector ``y`` (``r₀ = D y``, so the first Lanczos vector is ``y``) and
        run ``lanczos_warm_steps`` steps.
        ``steps`` given: a cold start with that many steps.

        The scalars stay on the device: each reduction writes its slot of a
        buffer, a step's α and β are formed in the kernels that use them
        (``_k_axpy_dev``, ``_k_pcg_dir_dev``), and one read-back after the
        last step runs the recurrence's tests on the host (a breakdown ends
        it there; the steps launched after it are discarded, as are their
        vectors).  The fixed random part of a warm start is kept per level
        (it depends only on the seed, the level and its free mask).

        The Ritz value approaches λmax from below; the Chebyshev interval's
        factor ``cheb_hi_factor`` covers the usual shortfall.
        """
        dev = self.device
        scalar, vec, mat, tdt = _types(self._precision)
        o = self.opts
        warm = (steps is None and o.lanczos_warm_steps > 0
                and getattr(lev, "ritz", None) is not None and diag is not None)
        if steps is None:
            steps = o.lanczos_warm_steps if warm else o.lanczos_steps
        steps = max(1, min(steps, 3 * lev.n))
        keep = o.lanczos_warm_steps > 0 and diag is not None
        if warm:
            # The previous top Ritz vector plus, at equal norm, a fixed random
            # vector.  On a contact tangent the top mode of D⁻¹A is localised
            # at the contact; when the contact moves, a run started from the
            # old Ritz vector alone explores only the old contact's
            # neighbourhood and returns the old, smaller λmax (the V-cycle
            # then loses definiteness).  The random part reaches every mode,
            # and a localised top mode is well separated, so a few steps find it.
            ck = (o.seed, lev.level, lev.n, lev.free)
            c = getattr(lev, "lanczos_rnd", None)
            if c is None or c[0][:3] != ck[:3] or c[0][3] is not ck[3]:
                g = torch.Generator(device="cpu").manual_seed(o.seed + 7919 + lev.level)
                rnd = torch.randn(lev.n, 3, generator=g, dtype=torch.float64).to(self.torch_device)
                if lev.free is not None:
                    rnd = rnd * lev.free.reshape(lev.n, 3).to(rnd)
                c = lev.lanczos_rnd = (ck, rnd / rnd.norm().clamp_min(1e-300))
            rt = lev.ritz.to(torch.float64)
            mix = rt / rt.norm().clamp_min(1e-300) + c[1]
            y = wp.from_torch(mix.to(tdt).contiguous(), dtype=vec)
            r = wp.empty_like(y)
            wp.launch(_k_blockmv, dim=lev.n, inputs=[r, diag, y], device=dev)
        else:
            g = torch.Generator(device="cpu").manual_seed(o.seed + lev.level)
            r0 = torch.randn(lev.n, 3, generator=g, dtype=torch.float64).to(self.torch_device)
            r = wp.from_torch(r0.to(tdt).contiguous(), dtype=vec)
        z = wp.zeros_like(r)
        p = wp.zeros_like(r)
        q = wp.zeros_like(r)
        one = scalar(1.0)
        # sc[0] = r₀·z₀; step k: sc[2k + 1] = p_k·q_k, sc[2k + 2] = r_{k+1}·z_{k+1}
        sc = wp.zeros(2 * steps + 1, dtype=scalar, device=dev)
        inner = wp.utils.array_inner
        wp.launch(_k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, z, q, one, 0], device=dev)
        wp.copy(p, z)
        inner(r, z, out=sc[0:1])
        zs = []
        fast = self._lanczos_launches(lev, r, z, p, q, sc) if steps > 1 else None
        if fast is not None:
            # The same kernels with the same arguments as the loop below
            # (the same scalars and vectors bit for bit), launched from
            # recorded commands: each step costs a few µs of host time
            # instead of ~0.3 ms (``bsr_mv``'s dispatch, the slices of sc,
            # ``wp.launch``'s argument packing).  The z_k for the Ritz vector
            # go into one buffer.
            mv, ipq, irz, axpy, dinv, pdir = fast
            if keep:
                zt = wp.to_torch(z)
                zbuf = torch.empty((steps,) + tuple(zt.shape), dtype=zt.dtype, device=zt.device)
            for k in range(steps):
                if keep:
                    zbuf[k].copy_(zt)
                    zs.append(zbuf[k])
                mv.launch()
                ipq(sc, 2 * k + 1)
                axpy.set_param_at_index(3, 2 * k)
                axpy.set_param_at_index(4, 2 * k + 1)
                axpy.launch()
                dinv()
                irz(sc, 2 * k + 2)
                if k + 1 < steps:
                    pdir.set_param_at_index(3, 2 * k + 2)
                    pdir.set_param_at_index(4, 2 * k)
                    pdir.launch()
        for k in range(steps if fast is None else 0):
            if keep:
                zs.append(wp.to_torch(z).clone())
            rz, pq, rz_n = sc[2 * k:2 * k + 1], sc[2 * k + 1:2 * k + 2], sc[2 * k + 2:2 * k + 3]
            bsr_mv(lev.A, p, q, alpha=1.0, beta=0.0)
            inner(p, q, out=pq)
            wp.launch(_k_axpy_dev, dim=lev.n, inputs=[r, q, rz, pq], device=dev)
            wp.launch(_k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, z, q, one, 0], device=dev)
            inner(r, z, out=rz_n)
            if k + 1 < steps:
                wp.launch(_k_pcg_dir_dev, dim=lev.n, inputs=[p, z, rz_n, rz], device=dev)
        s = [float(v) for v in sc.numpy()]
        # the recurrence's tests on the read-back scalars
        rz = s[0]
        alphas, betas, rzs = [], [], []
        for k in range(steps):
            if keep:
                rzs.append(rz)
            pq = s[2 * k + 1]
            if not (pq > 0.0) or not (rz > 0.0):
                if pq <= 0.0 and rz > 0.0:
                    raise RuntimeError(
                        f"GMG level {lev.level}: non-positive curvature in Lanczos (matrix not SPD)"
                    )
                if keep:
                    rzs.pop()
                break
            a = rz / pq
            alphas.append(a)
            rz_n = s[2 * k + 2]
            bta = rz_n / rz
            betas.append(bta)
            rz = rz_n
            if rz <= 0.0:
                break
        m = len(alphas)
        if m == 0:
            raise RuntimeError(f"GMG level {lev.level}: Lanczos broke down at its first step "
                               f"(r·D⁻¹r = {rz:.3e}); block Jacobi is not positive definite")
        T = np.zeros((m, m))
        for k in range(m):
            T[k, k] = 1.0 / alphas[k] + (betas[k - 1] / alphas[k - 1] if k > 0 else 0.0)
            if k + 1 < m:
                T[k, k + 1] = T[k + 1, k] = math.sqrt(max(betas[k], 0.0)) / alphas[k]
        ev, evec = np.linalg.eigh(T)
        if keep:
            # Lanczos vectors of D⁻¹A: v_k = (-1)^k z_k / sqrt(r_k·z_k)
            s_top = evec[:, -1]
            yt = torch.zeros(lev.n, 3, dtype=torch.float32, device=self.torch_device)
            for k in range(min(m, len(rzs))):
                c = ((-1.0) ** k) * s_top[k] / math.sqrt(rzs[k])
                yt.add_(zs[k].reshape(lev.n, 3).to(torch.float32), alpha=float(c))
            nrm = float(yt.norm())
            lev.ritz = yt / nrm if nrm > 0 and math.isfinite(nrm) else None
        return float(ev.max())

    def _setup_coarse(self, lev: _Level):
        """The coarsest level's Cholesky factor (``minv``) and, up to
        ``COARSE_INVERSE_MAX`` unknowns, its inverse (``_coarse_inverse``): ``_coarse_start``
        queues the factorization, ``_coarse_finish`` reads its status once and
        keeps the results."""
        self._coarse_finish(lev, self._coarse_start(lev))

    def _coarse_start(self, lev: _Level):
        """Queue the coarse factorization without reading anything back: the
        dense matrix, its Cholesky factor and status and, if the explicit
        inverse is wanted, the inverse and the bound of the condition number
        that decides its use, all of the unshifted matrix (kept unless the
        factorization failed; ``_coarse_finish``).

        On a GPU it runs on a side stream (``_coarse_side``) after the work
        queued so far: its kernels (milliseconds, latency-bound: cuSOLVER and
        cuBLAS on some 800 unknowns keep few multiprocessors busy) overlap the
        smoother set-up queued after it (the Lanczos estimates), whose
        read-backs then wait for their own kernels only.  ``_coarse_finish``
        reads its status on that stream; once read, all of it has run, and
        everything launched later sees its results.  Every use of the side
        stream starts after the main streams' work, so memory torch hands out
        to it again is never still in use."""
        side = None
        if self.device.is_cuda:
            side = self._coarse_side
            if side is None:
                side = self._coarse_side = torch.cuda.Stream(device=self.torch_device)
            side.wait_stream(torch.cuda.current_stream(self.torch_device))
            side.wait_stream(torch.cuda.ExternalStream(wp.get_stream(self.device).cuda_stream,
                                                       device=self.torch_device))
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            Ad = _bsr_dense(lev.A)
            Ad = 0.5 * (Ad + Ad.T)
            L, info = torch.linalg.cholesky_ex(Ad)
            inv = None
            if L.shape[0] <= self.COARSE_INVERSE_MAX and self._own_coarse_solve():
                inv = self._coarse_inverse(Ad, L)
        return Ad, L, info, inv, side

    @staticmethod
    def _coarse_inverse(Af: torch.Tensor, L: torch.Tensor):
        """The inverse of ``Af = L Lᵀ`` as ``Af⁻¹ = L⁻ᵀ L⁻¹`` (``_coarse_solve``:
        two triangular products), on the device: ``(C, bound, W, s)`` with ``C``
        holding ``L⁻¹`` on and below the diagonal and ``L⁻ᵀ`` above it (one
        matrix, coalesced rows for both products), ``bound`` an upper bound of
        κ₁ of ``D Af D``, ``D = diag(Af)^-1/2``, and ``W = (D L)⁻¹``, ``s =
        ‖D Af D‖₁`` for its exact value (``_coarse_cond_exact``).

        ``L⁻¹`` is one triangular solve with n right-hand sides (cuBLAS trsm):
        at B4's 800 unknowns (float64, A6000) 3.0 ms against 5.4 ms for
        ``cholesky_inverse``, which is two such solves.  The two products of a
        V-cycle read the same n² numbers as one with the full inverse.

        κ₁ of D A D: the errors of the Cholesky factor, its inverse and the
        products scale with D (van der Sluis), so they grow like this κ ε, not
        like the unscaled one: contact and barrier terms spread the diagonal
        over decades (sphere_roll: κ₁ 1e10 - 6e12, scaled 70 - 1.5e4).  Above
        the limit (a nearly singular coarse matrix, e.g. a trimmed cut's
        shifted one) the solve with the factor is kept.  The bound ``s ‖W‖₁
        ‖W‖∞ ≥ s ‖Wᵀ W‖₁`` (``(D A D)⁻¹ = Wᵀ W``) needs no product; only above
        the limit is the exact value formed (``_coarse_finish``), so the
        choice is the exact κ₁'s."""
        n = L.shape[0]
        Li = torch.tril(torch.linalg.solve_triangular(
            L, torch.eye(n, dtype=L.dtype, device=L.device), upper=False))
        C = Li + torch.triu(Li.T, 1)
        dg = torch.diagonal(Af).rsqrt()
        s = torch.linalg.matrix_norm(dg[:, None] * Af * dg[None, :], ord=1)
        W = Li / dg[None, :]
        bound = s * torch.linalg.matrix_norm(W, ord=1) * torch.linalg.matrix_norm(W, ord=float("inf"))
        return C, bound, W, s

    @staticmethod
    def _coarse_cond_exact(inv) -> float:
        """κ₁ of ``D Af D`` from ``_coarse_inverse``'s ``W`` and ``s``: ``s ‖Wᵀ W‖₁``."""
        _, _, W, s = inv
        return float(s * torch.linalg.matrix_norm(W.T @ W, ord=1))

    def _coarse_finish(self, lev: _Level, start):
        """Read the coarse factorization's status (and condition number) in
        one read-back; on failure factor shifted matrices (eagerly); keep the
        factor and the inverse (``_coarse_start``)."""
        scalar, vec, mat, tdt = _types(self._precision)
        Ad, L, info, inv, side = start
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            if inv is None:
                failed, cond = int(info) != 0, None
            else:
                v = torch.stack([info.to(torch.float64), inv[1].to(torch.float64)]).tolist()
                failed, cond = v[0] != 0.0, v[1]
                if not failed and not cond <= self.COARSE_INVERSE_COND_MAX:
                    cond = self._coarse_cond_exact(inv)  # the bound is above the limit: decide by the exact κ₁
        # On trimmed cuts the coarse matrix can be singular (positive
        # semi-definite): coarse nodes outside the fine mesh whose basis
        # functions reach the fine mesh only through the same few fine nodes
        # give linearly dependent columns of P.  The coarse system R r is then
        # still consistent and P kills the null space, so a tiny relative
        # diagonal shift is harmless.  A negative eigenvalue still fails.
        lev.coarse_shift = 0.0
        if failed:
            dg = torch.diagonal(Ad).clone()
            if bool((dg <= 0).any()):
                raise RuntimeError(f"GMG coarse matrix (level {lev.level}) has a non-positive diagonal")
            # Up to 1e-8 covers rounding; larger shifts (a float32 K of a weakly
            # supported part can be indefinite at the 1e-7 level) give an
            # approximate coarse correction, still SPD.
            for shift in (1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4):
                Af = Ad + torch.diag(shift * dg)
                L, info = torch.linalg.cholesky_ex(Af)
                if int(info) == 0:
                    lev.coarse_shift = shift
                    break
            else:
                raise RuntimeError(f"GMG coarse matrix (level {lev.level}) is not positive semi-definite")
            if inv is not None:
                inv = self._coarse_inverse(Af, L)
                cond = float(inv[1])
                if not cond <= self.COARSE_INVERSE_COND_MAX:
                    cond = self._coarse_cond_exact(inv)
        lev.minv = L
        lev.b_flat = wp.to_torch(_flat_view(lev.b, scalar))
        lev.x_flat = wp.to_torch(_flat_view(lev.x, scalar))
        lev.b_flat_wp = _flat_view(lev.b, scalar)
        lev.x_flat_wp = _flat_view(lev.x, scalar)
        # The inverse (``_coarse_solve``): formed once here, then two
        # triangular products per V-cycle instead of two triangular solves.
        # ``coarse_cond``: κ₁ of the scaled matrix, or an upper bound of it
        # when that is under the limit (``_coarse_inverse``).
        lev.coarse_inv = lev.coarse_inv_wp = lev.coarse_t64 = None
        lev.coarse_cond = None
        if inv is not None:
            lev.coarse_cond = cond
            if math.isfinite(cond) and cond <= self.COARSE_INVERSE_COND_MAX:
                lev.coarse_inv = inv[0].contiguous()
                lev.coarse_inv_wp = wp.from_torch(lev.coarse_inv, dtype=wp.float64)
                lev.coarse_t64 = wp.empty(lev.coarse_inv.shape[0], dtype=wp.float64, device=self.device)
        # float64 work vectors of the coarse solve.  cholesky_solve still
        # allocates (column-major copies of L and b), so the coarse solve stays
        # outside the V-cycle's CUDA graphs (``vcycle``).
        lev.b64 = torch.zeros(lev.b_flat.numel(), 1, dtype=torch.float64, device=L.device)
        lev.y64 = torch.zeros_like(lev.b64)

    def _torch_stream(self):
        """Run torch work on Warp's current stream (ordering without syncs)."""
        if not self.device.is_cuda:
            return contextlib.nullcontext()
        ws = wp.get_stream(self.device)
        if self._ext_stream is None or self._ext_stream[0] != ws.cuda_stream:
            ext = torch.cuda.ExternalStream(ws.cuda_stream, device=self.torch_device)
            self._ext_stream = (ws.cuda_stream, ext)
        return torch.cuda.stream(self._ext_stream[1])

    COARSE_INVERSE_MAX = 1200
    """Coarse unknowns up to which ``_setup_coarse`` forms the coarse matrix's
    inverse and ``_coarse_solve`` multiplies by it (``_k_tri_mv_lanes``)
    instead of solving with the Cholesky factor.  Measured with the explicit
    inverse (``cholesky_inverse``; its factored form now costs less): on the A6000 (float64) the
    inverse costs 5 / 12 / 28 / 61 ms once per full update at 753 / 1200 /
    1500 / 2187 unknowns, and saves 272 / 431 / 515 / 758 µs per V-cycle
    (cholesky_solve 281 / 453 / 557 / 825 µs against the product's 9 / 22 /
    42 / 67 µs in a graph): it pays off after 19 / 28 / 54 / 81 V-cycles.  A
    full update serves some 50 (sphere_float: 1,998 V-cycles over 39 full
    updates), so the limit stops where 30 would no longer do."""
    COARSE_INVERSE_COND_MAX = 1e10
    """Largest 1-norm condition number of the Jacobi-scaled coarse matrix
    (``diag(A)^-1/2 A diag(A)^-1/2``) for which the inverse is used
    (else the Cholesky solve)."""

    def _coarse_solve(self, lev: _Level):
        if getattr(lev, "coarse_inv_wp", None) is not None:
            # x = L⁻ᵀ (L⁻¹ b), the intermediate in float64
            L = _lanes(_DENSE_LANES, self.device)
            C = lev.coarse_inv_wp
            _launch(_k_tri_mv_lanes, dim=(C.shape[0], L), inputs=[C, lev.b_flat_wp, L, 0],
                   outputs=[lev.coarse_t64], block_dim=L, device=self.device)
            _launch(_k_tri_mv_lanes, dim=(C.shape[0], L), inputs=[C, lev.coarse_t64, L, 1],
                   outputs=[lev.x_flat_wp], block_dim=L, device=self.device)
            return
        with self._torch_stream():
            lev.b64.copy_(lev.b_flat.unsqueeze(1))
            # cholesky_solve: 1.7 ms at 4000 unknowns on the A6000, against
            # 16 ms for two solve_triangular calls (cuBLAS trsm, one column)
            torch.cholesky_solve(lev.b64, lev.minv, out=lev.y64)
            lev.x_flat.copy_(lev.y64.squeeze(1))

    # -- cycle --------------------------------------------------------------
    def _mv(self, A: BsrMatrix, x, y, alpha: float, beta: float):
        """y = alpha A x + beta y for the products with a level's matrix (the
        smoother's, the residual after a coarse correction, PCG's ``K p``):
        ``_k_bsr_mv_lanes``, Warp's ``bsr_mv`` with each block row's blocks
        spread over a thread block of ``_MV_LANES``.  On the A6000 (float64,
        ``tools/perf_scenes.py gmg`` of MechFoundry-IPC: a 5,753-node level,
        24 blocks a row) it takes 48 µs against Warp's 77 µs, on a 251-node
        coarse level 5 µs against 16 µs.  The restriction R too (``_down``;
        sphere_roll's R: 2,468 / 781 / 270 rows, 5 - 8 blocks a row, 7.0 /
        6.0 / 5.3 µs against Warp's 14.7 / 15.8 / 14.5 µs).  The prolongation
        P keeps Warp's kernel: 2 - 3 blocks a row, its fine level faster there
        (5.7 against 8.6 µs).  Same products up to rounding (another
        summation order).
        ``x`` and ``y`` must be distinct (else Warp's kernel).  From
        ``_MV_ROWS_MIN`` block rows on (GPU) ``_MV_ROWS`` rows share a thread
        block (``_k_bsr_mv_rows``, the same sums bit for bit).  On the A6000
        (float64, MechFoundry-IPC's sphere_roll_adaptive_2lvl and sphere_float
        levels): 6,457 rows 36 against 65 µs, 5,753 rows 31 against 53 µs,
        2,427 rows 9.8 against 22 µs, 797 rows 7.4 against 9.9 µs; at 251 -
        276 rows both take ~6 µs (one row per thread block slightly faster)."""
        if A.block_shape != (3, 3) or x.ptr == y.ptr:
            _bsr_mv(A, x, y, alpha=alpha, beta=beta)
            return
        sc = A.scalar_type
        if self.device.is_cuda and A.nrow >= _MV_ROWS_MIN:
            R = int(_MV_ROWS)
            _launch(_k_bsr_mv_rows, dim=((A.nrow + R - 1) // R, R * _MV_LANES),
                   inputs=[A.offsets, A.row_counts, A.columns, A.values, x, sc(alpha), sc(beta), A.nrow],
                   outputs=[y], block_dim=R * _MV_LANES, device=self.device)
            return
        L = _lanes(_MV_LANES, self.device)
        _launch(_k_bsr_mv_lanes, dim=(A.nrow, L),
               inputs=[A.offsets, A.row_counts, A.columns, A.values, x, sc(alpha), sc(beta), L],
               outputs=[y], block_dim=L, device=self.device)

    def _smooth(self, lev: _Level, x, r, zero_init: bool, final_residual: bool):
        dev = self.device
        c0, coeffs = lev.cheb
        d = lev.d
        _launch(_k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, x, d, c0, 0 if zero_init else 1], device=dev)
        for c1, c2 in coeffs:
            self._mv(lev.A, d, r, -1.0, 1.0)
            _launch(_k_cheb_step, dim=lev.n, inputs=[r, lev.dinv, x, d, c1, c2], device=dev)
        if final_residual:
            self._mv(lev.A, d, r, -1.0, 1.0)

    def _down(self):
        """First half of the V-cycle: pre-smoothing on each level and the
        restriction of its residual, from ``levels[0].b`` to the coarsest
        level's ``b``."""
        for i in range(len(self.levels) - 1):
            lev, c = self.levels[i], self.levels[i + 1]
            wp.copy(lev.r, lev.b)
            self._smooth(lev, lev.x, lev.r, zero_init=True, final_residual=True)
            self._mv(lev.R, lev.r, c.b, 1.0, 0.0)

    def _up(self):
        """Second half: prolongation of each coarse correction and
        post-smoothing, up to ``levels[0].x`` (fixed rows: block Jacobi)."""
        dev = self.device
        for i in range(len(self.levels) - 2, -1, -1):
            lev, c = self.levels[i], self.levels[i + 1]
            _bsr_mv(lev.P, c.x, lev.d, alpha=1.0, beta=0.0)
            _launch(_k_add_inplace, dim=lev.n, inputs=[lev.x, lev.d], device=dev)
            self._mv(lev.A, lev.d, lev.r, -1.0, 1.0)
            self._smooth(lev, lev.x, lev.r, zero_init=False, final_residual=False)
        lev0 = self.levels[0]
        if lev0.dinv is not None:
            _launch(
                _k_fixed_out, dim=lev0.n,
                inputs=[lev0.x, lev0.b, lev0.dinv, lev0.free_vec, lev0.fixed_vec], device=dev,
            )
        # a single-level hierarchy is a direct solve of K, fixed rows included

    def _own_coarse_solve(self) -> bool:
        """Whether ``_coarse_solve`` is this class's.  A subclass that replaces
        it gets no inverse from ``_setup_coarse`` and keeps the two
        captured halves of the V-cycle around its (eager) coarse solve."""
        return type(self)._coarse_solve is GMGHierarchy._coarse_solve

    def _coarse_in_graph(self) -> bool:
        """Whether the coarse solve is a Warp launch that a CUDA graph can hold
        (the inverse)."""
        return getattr(self.levels[-1], "coarse_inv_wp", None) is not None and self._own_coarse_solve()

    def _vcycle_body(self):
        """``levels[0].x = M⁻¹ levels[0].b``, launched op by op."""
        self._down()
        self._coarse_solve(self.levels[-1])
        self._up()

    def vcycle(self, r: wp.array, z: wp.array):
        """``z = M⁻¹ r`` with one V-cycle (``z`` and ``r`` may be f32 or f64)."""
        if not self._values_ready:
            raise RuntimeError("call update_values first")
        self._vcycle_in(r)
        self._vcycle_launch()
        self._vcycle_out(z)

    def _vcycle_in(self, r: wp.array):
        lev0 = self.levels[0]
        if r.dtype == lev0.b.dtype:
            wp.copy(lev0.b, r)
        else:
            _array_cast(r, lev0.b)

    def _vcycle_out(self, z: wp.array):
        lev0 = self.levels[0]
        if z.dtype == lev0.x.dtype:
            wp.copy(z, lev0.x)
        else:
            _array_cast(lev0.x, z)

    def _vcycle_launch(self):
        """The V-cycle on level 0's ``b`` and ``x``: its CUDA graph(s), else op by op."""
        dev = self.device
        if self.opts.cuda_graph and dev.is_cuda and self._graph is not False:
            if self._graph is None:
                # The V-cycle is some 15 small launches per level; on small
                # meshes their launch cost dominates, so it is captured once
                # per update_values (the Chebyshev coefficients are baked in)
                # and replayed.  Any capture failure falls back to launching.
                # With the coarse level's inverse (Warp launches,
                # ``_coarse_in_graph``) the whole cycle is one graph;
                # otherwise its two halves are captured.
                #
                # The coarse solve between the halves runs eagerly: it is torch's
                # cholesky_solve, which allocates column-major copies of the
                # factor and the right-hand side from torch's caching
                # allocator and frees after the call.  Captured, the graph
                # kept writing those copies (n² doubles) at addresses torch
                # had freed: into whatever tensor torch put there next, or,
                # once ``torch.cuda.empty_cache`` (an octree build of another
                # body) had returned them to the driver, into unmapped memory.
                # Two coupled systems stepped alternately crashed so (an
                # illegal address at the first V-cycle of the first system
                # after the second was built, reported by the next bsr_mm).
                try:
                    if self._coarse_in_graph():
                        with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                            self._vcycle_body()
                        self._graph = (cap.graph,)
                    else:
                        with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                            self._down()
                        g_down = cap.graph
                        with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                            self._up()
                        self._graph = (g_down, cap.graph)
                except Exception:  # noqa: BLE001
                    self._graph = False
            if self._graph is not False and len(self._graph) == 1:
                wp.capture_launch(self._graph[0])
            elif self._graph is not False:
                g_down, g_up = self._graph
                wp.capture_launch(g_down)
                self._coarse_solve(self.levels[-1])
                wp.capture_launch(g_up)
            else:
                self._vcycle_body()
        else:
            self._vcycle_body()

    def as_preconditioner(self, dtype=None):
        """The V-cycle as a ``warp.optim.linear.LinearOperator`` (``use_cuda_graph=False``)."""
        from warp.optim.linear import LinearOperator

        lev0 = self.levels[0]
        dtype = dtype or lev0.b.dtype
        tmp = wp.zeros(lev0.n, dtype=dtype, device=self.device)
        sc = _scalar_of(dtype)

        def matvec(x, y, z, alpha, beta):
            self.vcycle(x, tmp)
            if float(beta) == 0.0:
                _launch(_k_scale, dim=lev0.n, inputs=[z, tmp, sc(alpha)], device=self.device)
            else:
                _launch(_k_lincomb, dim=lev0.n, inputs=[z, tmp, y, sc(alpha), sc(beta)], device=self.device)

        return LinearOperator(shape=(3 * lev0.n, 3 * lev0.n), dtype=dtype, device=self.device, matvec=matvec)

    # -- reporting ----------------------------------------------------------
    def stats(self) -> dict:
        """Level sizes, operator complexity, cycle cost and λmax per level."""
        out = {"levels": [], "options": asdict(self.opts), "timings": dict(self._timings)}
        nnz0 = None
        oc = 0.0
        wu = 0.0
        deg = self.opts.cheb_degree
        for i, lev in enumerate(self.levels):
            nnz = int(lev.A.nnz) if lev.A is not None else None
            if nnz0 is None:
                nnz0 = nnz
            d = {
                "clamp_level": lev.level,
                "nodes": lev.n,
                "free_dofs": lev.n_free,
                "nnz_blocks": nnz,
                "lambda_max": lev.lam,
                "skipped_levels": list(lev.skipped),
                "coarsened_by": lev.coarsened_by,
                "coarse_shift": getattr(lev, "coarse_shift", None),
            }
            if i == len(self.levels) - 1:
                d["coarse_inverse"] = getattr(lev, "coarse_inv_wp", None) is not None
                d["coarse_cond_scaled_1"] = getattr(lev, "coarse_cond", None)
            if lev.P is not None:
                d["P_nnz_blocks"] = int(lev.P.nnz)
            out["levels"].append(d)
            if nnz is not None and nnz0:
                oc += nnz / nnz0
                if i < len(self.levels) - 1:
                    # 2*deg matvecs with A_l per V-cycle (+ R and P, not counted)
                    wu += (2 * deg) * nnz / nnz0
        out["operator_complexity"] = oc
        out["vcycle_fine_matvecs"] = wu
        free = [lv.n_free for lv in self.levels]
        out["free_ratios"] = [free[i + 1] / free[i] for i in range(len(free) - 1)]
        return out


# ---------------------------------------------------------------------------
# Krylov driver
# ---------------------------------------------------------------------------


def _pcg_work(n, vec, dev, rz: bool = False):
    """PCG's direction vectors and device scalars, zeroed: ``(z, p, q, rz, rz_old, pq, rr, st)``;
    with ``rz`` (the "rz" stopping test) ``st`` has a fourth entry (the test passed) and
    ``rzt = (tol, tol b·M⁻¹b, b·M⁻¹b or ≤ 0 for the first r·z, rz_cap² b·b or inf,
    passed)`` follows."""
    sc = _scalar_of(vec)
    z = wp.zeros(n, dtype=vec, device=dev)
    work = (z, wp.zeros_like(z), wp.zeros_like(z), wp.zeros(1, dtype=sc, device=dev),
            wp.zeros(1, dtype=sc, device=dev), wp.zeros(1, dtype=sc, device=dev),
            wp.zeros(1, dtype=sc, device=dev), wp.zeros(4 if rz else 3, dtype=wp.float64, device=dev))
    return work + (wp.zeros(5, dtype=sc, device=dev),) if rz else work


def _set_rz_test(work, r, tol: float, ref: Optional[float], rr_cap: float):
    """The "rz" test's ``rzt = (tol, ·, ref, rr_cap, 0)`` for the next solve
    (``_k_rz_target``, ``_k_rz_decide``) and r·r of its initial residual."""
    work[8].assign(np.array([tol, 0.0, -1.0 if ref is None else ref, rr_cap, 0.0],
                            dtype=wp.dtype_to_numpy(work[8].dtype)))
    wp.utils.array_inner(r, r, out=work[6])


def _pcg_rest(hierarchy, K, x, r, work, first: bool):
    """A PCG iteration's launches after the V-cycle (``z = M⁻¹ r``): direction,
    ``K p``, update; r·z, p·Kp and r·r gathered into ``st``.  With the "rz"
    test's work (``_pcg_work(rz=True)``) the first iteration sets its
    threshold, the update is skipped once the test passes (r·z, and r·r of
    the residual before the update, ``rr_d``, under ``rz_cap``), and ``st``
    also receives whether it passed."""
    z, p, q, rz_d, rz_old, pq_d, rr_d, st = work[:8]
    rzt = work[8] if len(work) > 8 else None
    dev = hierarchy.device
    n = K.nrow
    wp.utils.array_inner(r, z, out=rz_d)
    if rzt is not None:
        if first:
            _launch(_k_rz_target, dim=1, inputs=[rz_d, rzt], device=dev)
        _launch(_k_rz_decide, dim=1, inputs=[rz_d, rr_d, rzt], device=dev)
    if first:
        wp.copy(p, z)
    else:
        _launch(_k_pcg_dir_dev, dim=n, inputs=[p, z, rz_d, rz_old], device=dev)
    hierarchy._mv(K, p, q, 1.0, 0.0)
    wp.utils.array_inner(p, q, out=pq_d)
    if rzt is None:
        _launch(_k_pcg_update_dev, dim=n, inputs=[x, r, p, q, rz_d, pq_d], device=dev)
    else:
        _launch(_k_pcg_update_dev_rz, dim=n, inputs=[x, r, p, q, rz_d, pq_d, rzt], device=dev)
    wp.utils.array_inner(r, r, out=rr_d)
    wp.copy(rz_old, rz_d)
    if rzt is None:
        _launch(_k_gather3, dim=1, inputs=[rz_d, pq_d, rr_d, st], device=dev)
    else:
        _launch(_k_gather4, dim=1, inputs=[rz_d, pq_d, rr_d, rzt, st], device=dev)


def _pcg_iteration(hierarchy, K, x, r, work, first: bool):
    """One PCG iteration, op by op: the V-cycle, then ``_pcg_rest``."""
    hierarchy.vcycle(r, work[0])
    _pcg_rest(hierarchy, K, x, r, work, first)


def _pcg_raise(rz_v: float, pq_v: float):
    if not rz_v > 0.0:
        raise IndefinitePreconditioner(f"GMG preconditioner is not positive definite (r·z = {rz_v:.3e})")
    if not pq_v > 0.0:
        raise RuntimeError(f"K is not positive definite on the search direction (p·Kp = {pq_v:.3e})")


def _pcg_loop(step, st, target, maxiter, rnorm, bnorm, history):
    """PCG's iterations with the stopping test on the host, one read of
    ``st`` (r·z, p·Kp, r·r) per iteration; ``step(first)`` launches one
    iteration (``_pcg_iteration``, or the V-cycle and ``_PCGGraph``'s graph)."""
    it = 0
    while rnorm > target and it < maxiter:
        step(it == 0)
        rz_v, pq_v, rr_v = (float(v) for v in st.numpy())
        _pcg_raise(rz_v, pq_v)
        rnorm = math.sqrt(max(rr_v, 0.0))
        it += 1
        if history is not None:
            history.append(rnorm / bnorm)
    return it, rnorm


def _pcg_loop_rz(step, st, maxiter, rnorm, bnorm, history, ref=None):
    """``_pcg_loop`` with the "rz" test (``GMGOptions.stop``): ``st`` holds
    (r·z, p·Kp, r·r, the test passed).  The step that passes the test made no
    update (``_k_pcg_update_dev_rz``) and is not counted.  ``ref``: b·M⁻¹b of
    a warm-started solve (the reference is the smaller of it and the first
    r·z).  Returns ``(iterations, ‖r‖, converged, last r·z / reference)``."""
    it = 0
    conv = rnorm == 0.0
    rz_rel = 0.0 if conv else float("nan")
    rz0 = None
    while not conv and it < maxiter:
        step(it == 0)
        rz_v, pq_v, rr_v, passed = (float(v) for v in st.numpy())
        if it == 0:
            if not rz_v > 0.0:  # r ≠ 0 here: r·z = 0 (it passes |r·z| ≤ tol·0) is a breakdown too
                _pcg_raise(rz_v, pq_v)
            rz0 = rz_v if ref is None else min(rz_v, ref)  # as _k_rz_target
        rz_rel = rz_v / rz0
        if passed != 0.0:  # libuipc's |r·z| (a converged r·z can round below 0); ‖r‖ under rz_cap
            conv = True
            break
        _pcg_raise(rz_v, pq_v)
        rnorm = math.sqrt(max(rr_v, 0.0))
        it += 1
        conv = rnorm == 0.0  # an exact solve: r = 0, z = 0, nothing left to test
        if history is not None:
            history.append(rnorm / bnorm)
    return it, rnorm, conv, rz_rel


class _PCGGraph:
    """A PCG iteration's launches between two V-cycles as one CUDA graph, two
    of them (first iteration, later ones): the V-cycle's output copied out,
    direction, ``K p``, update, r·z, p·Kp and r·r (``_pcg_rest``), and the new
    residual copied in as the next V-cycle's right-hand side.  An iteration
    is then two graph launches, the V-cycle's (``_vcycle_launch``) and this,
    instead of every op, so the GPU waits less for the host after each
    iteration's read-back.  The same kernels on the same data in the same
    order (the residual is copied in at the end of an iteration instead of at
    the start of the next): the same iterates bit for bit.

    The read-back itself stays: a CUDA graph's conditional while node (the
    stopping test on the device, no read per iteration) cannot hold Warp's
    ``array_inner``, whose reduction allocates temporary memory inside the
    graph; a reduction without one sums in another order (round-off).

    The graphs hold ``K``'s arrays, level 0's ``b`` and ``x`` and their own
    vectors (``x`` and ``r`` are copied in, ``x`` back), not the V-cycle, so a
    full update (a new V-cycle graph) does not recapture them.  Kept on the
    hierarchy while those arrays and the vector type stay the same; captured
    at the second solve with the same arrays, so a ``K`` rebuilt for every
    solve never pays a capture.

    With ``rz`` (``GMGOptions.stop="rz"``) the graphs hold that test's
    launches (``_pcg_work(rz=True)``); a hierarchy keeps one graph, for the
    test of its last solve.
    """

    @classmethod
    def get(cls, hierarchy, K, vec, rz: bool = False):
        dev = hierarchy.device
        if not (hierarchy.opts.cuda_graph and dev.is_cuda) or dev.is_capturing:
            return None
        if getattr(hierarchy, "_pcg_graph_off", False):
            return None
        lev0 = hierarchy.levels[0]
        key = (K.offsets.ptr, K.columns.ptr, K.values.ptr, K.nrow, K.ncol, vec, lev0.b.ptr, lev0.x.ptr)
        if rz:
            key = key + ("rz",)
        g = getattr(hierarchy, "_pcg_graph", None)
        if g is not None and g.key == key:
            return g
        hierarchy._pcg_graph = None
        if getattr(hierarchy, "_pcg_key", None) != key:
            hierarchy._pcg_key = key  # first solve with these arrays: op by op
            return None
        try:
            g = cls(hierarchy, K, vec, key)
        except Exception as e:  # noqa: BLE001 - after a failed capture the iterations launch op by op
            hierarchy._pcg_graph_off = True
            hierarchy._timings["pcg_graph_error"] = f"{type(e).__name__}: {e}"[:300]
            return None
        hierarchy._pcg_graph = g
        t = hierarchy._timings
        t["pcg_graph_captures"] = t.get("pcg_graph_captures", 0) + 1
        return g

    def __init__(self, hierarchy, K, vec, key):
        dev = hierarchy.device
        lev0 = hierarchy.levels[0]
        # K and level 0's vectors kept alive: the graphs hold their pointers
        self.key, self.K, self.b0, self.x0 = key, K, lev0.b, lev0.x
        self.x = wp.zeros(K.nrow, dtype=vec, device=dev)
        self.r = wp.zeros_like(self.x)
        rz = key[-1] == "rz"
        self.work = _pcg_work(K.nrow, vec, dev, rz=rz)
        self.st = self.work[7]
        graphs = []
        for first in (True, False):
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                if first:
                    # fresh zeros, as the op-by-op loop's (z: the V-cycle's output); with the "rz"
                    # test not rr (work[6]): _set_rz_test writes the initial r·r there before the
                    # replays, and _k_rz_decide reads it at the first iteration
                    for i, a in enumerate(self.work[1:8], start=1):
                        if not (rz and i == 6):
                            a.zero_()
                hierarchy._vcycle_out(self.work[0])
                _pcg_rest(hierarchy, K, self.x, self.r, self.work, first)
                hierarchy._vcycle_in(self.r)
            graphs.append(cap.graph)
        self.g_first, self.g_next = graphs

    def solve(self, hierarchy, x, r, target, maxiter, rnorm, bnorm, history, ref=None, rr_cap=math.inf):
        """``_pcg_loop`` from ``x``, ``r`` (``x`` updated in place); with the
        "rz" test ``_pcg_loop_rz``, ``target`` its ``tol``, ``ref`` its b·M⁻¹b
        and ``rr_cap`` its bound on r·r."""
        if not hierarchy._values_ready:
            raise RuntimeError("call update_values first")
        wp.copy(self.x, x)
        wp.copy(self.r, r)
        hierarchy._vcycle_in(self.r)

        def step(first):
            hierarchy._vcycle_launch()
            wp.capture_launch(self.g_first if first else self.g_next)

        if len(self.work) > 8:
            _set_rz_test(self.work, self.r, target, ref, rr_cap)
            out = _pcg_loop_rz(step, self.st, maxiter, rnorm, bnorm, history, ref)
        else:
            out = _pcg_loop(step, self.st, target, maxiter, rnorm, bnorm, history)
        wp.copy(x, self.x)
        return out


def solve_gmg(
    K: BsrMatrix,
    b: wp.array,
    hierarchy: GMGHierarchy,
    tol: Optional[float] = None,
    maxiter: Optional[int] = None,
    x0: Optional[wp.array] = None,
    krylov: Optional[str] = None,
    history: Optional[list] = None,
    relative_to_initial: bool = False,
    info: Optional[dict] = None,
    stop: Optional[str] = None,
    rz_cap: Optional[float] = None,
):
    """PCG (or flexible CG) on ``K x = b`` preconditioned by one V-cycle.

    The hierarchy must already hold ``K``'s values (``update_values``).
    Iterates in ``K``'s precision.  Stops when ``‖r‖ ≤ tol ‖b‖`` (recursive
    residual), or ``‖r‖ ≤ tol ‖b − K x₀‖`` with ``relative_to_initial`` (AMGX's
    ``RELATIVE_INI``).  With ``stop="rz"`` (default ``opts.stop``) it stops
    when ``rᵀz ≤ tol r₀ᵀz₀`` instead (``GMGOptions.stop``; from a given
    ``x0`` at most tol bᵀM⁻¹b, the zero start's; ``relative_to_initial``
    does not apply), and with ``rz_cap`` (default ``opts.rz_cap``) also at
    ``‖r‖ ≤ rz_cap ‖b‖``.  Returns ``(x, iterations,
    true_relative_residual)``, the last relative to ``‖b‖``.  ``info`` (a
    dict) receives ``converged``, ``recursive_rel`` and ``target_rel``
    (``tol`` relative to r₀ᵀz₀ with ``"rz"``), and with ``"rz"`` also
    ``stop``, ``rz_rel`` (the last tested rᵀz / the reference) and ``rz_cap``.
    """
    opts = hierarchy.opts
    tol = opts.tol if tol is None else tol
    maxiter = opts.maxiter if maxiter is None else maxiter
    krylov = krylov or opts.krylov
    stop = stop or getattr(opts, "stop", "residual")
    if stop not in ("residual", "rz"):
        raise ValueError(f"stop must be 'residual' or 'rz', got {stop!r}")
    if stop == "rz":
        rz_cap = getattr(opts, "rz_cap", None) if rz_cap is None else rz_cap
        return _solve_gmg_rz(K, b, hierarchy, tol, maxiter, x0, krylov, history, info, rz_cap)
    dev = hierarchy.device
    n = K.nrow
    vec = b.dtype
    sc = _scalar_of(vec)
    x = wp.zeros(n, dtype=vec, device=dev) if x0 is None else wp.clone(x0)
    r = wp.clone(b)
    if x0 is not None:
        _bsr_mv(K, x, r, alpha=-1.0, beta=1.0)
    if krylov != "cg":
        z = wp.zeros_like(r)
        p = wp.zeros_like(r)
        q = wp.zeros_like(r)
    r_old = wp.zeros_like(r) if krylov == "fcg" else None
    bnorm = math.sqrt(float(wp.utils.array_inner(b, b)))
    if bnorm == 0.0:
        if info is not None:
            info.update(converged=True, recursive_rel=0.0, target_rel=tol)
        return x, 0, 0.0
    rnorm = math.sqrt(float(wp.utils.array_inner(r, r)))
    if history is not None:
        history.append(rnorm / bnorm)
    target = tol * (rnorm if (relative_to_initial and x0 is not None) else bnorm)
    it = 0
    rz = None
    if krylov == "cg" and rnorm > target and it < maxiter:
        # Scalars stay on the device; one host read per iteration (r·z, p·Kp
        # and r·r together) instead of three, which dominates on small
        # meshes.  An iteration's launches between V-cycles are one CUDA
        # graph (``_PCGGraph``) from the second solve with the same K on.
        g = _PCGGraph.get(hierarchy, K, vec)
        if g is not None:
            it, rnorm = g.solve(hierarchy, x, r, target, maxiter, rnorm, bnorm, history)
        else:
            work = _pcg_work(n, vec, dev)
            it, rnorm = _pcg_loop(lambda first: _pcg_iteration(hierarchy, K, x, r, work, first), work[-1],
                                  target, maxiter, rnorm, bnorm, history)
    while krylov != "cg" and rnorm > target and it < maxiter:
        hierarchy.vcycle(r, z)
        if krylov == "fcg" and rz is not None:
            _launch(_k_sub, dim=n, inputs=[q, r, r_old], device=dev)
            rz_new = float(wp.utils.array_inner(r, z))
            beta = float(wp.utils.array_inner(z, q)) / rz
        else:
            rz_new = float(wp.utils.array_inner(r, z))
            beta = 0.0 if rz is None else rz_new / rz
        if rz_new <= 0.0:
            raise IndefinitePreconditioner(f"GMG preconditioner is not positive definite (r·z = {rz_new:.3e})")
        if rz is None:
            wp.copy(p, z)
        else:
            _launch(_k_pcg_dir, dim=n, inputs=[p, z, sc(beta)], device=dev)
        rz = rz_new
        hierarchy._mv(K, p, q, 1.0, 0.0)
        pq = float(wp.utils.array_inner(p, q))
        if pq <= 0.0:
            raise RuntimeError(f"K is not positive definite on the search direction (p·Kp = {pq:.3e})")
        alpha = (float(wp.utils.array_inner(p, r)) if krylov == "fcg" else rz) / pq
        if r_old is not None:
            wp.copy(r_old, r)
        _launch(_k_pcg_update, dim=n, inputs=[x, r, p, q, sc(alpha)], device=dev)
        rnorm = math.sqrt(float(wp.utils.array_inner(r, r)))
        it += 1
        if history is not None:
            history.append(rnorm / bnorm)
    rt = wp.clone(b)
    _bsr_mv(K, x, rt, alpha=-1.0, beta=1.0)
    true_res = math.sqrt(float(wp.utils.array_inner(rt, rt))) / bnorm
    if info is not None:
        info.update(converged=bool(rnorm <= target), recursive_rel=rnorm / bnorm, target_rel=target / bnorm)
    return x, it, true_res


def _solve_gmg_rz(K, b, hierarchy, tol, maxiter, x0, krylov, history, info, rz_cap=None):
    """:func:`solve_gmg` with ``stop="rz"``: ``rᵀz ≤ tol r₀ᵀz₀`` (and ``‖r‖ ≤
    rz_cap ‖b‖``), tested after the V-cycle of each new residual
    (``GMGOptions.stop``)."""
    dev = hierarchy.device
    n = K.nrow
    vec = b.dtype
    sc = _scalar_of(vec)
    x = wp.zeros(n, dtype=vec, device=dev) if x0 is None else wp.clone(x0)
    r = wp.clone(b)
    if x0 is not None:
        _bsr_mv(K, x, r, alpha=-1.0, beta=1.0)
    bnorm = math.sqrt(float(wp.utils.array_inner(b, b)))
    if bnorm == 0.0:
        if info is not None:
            info.update(converged=True, recursive_rel=0.0, target_rel=tol, stop="rz", rz_rel=0.0, rz_cap=rz_cap)
        return x, 0, 0.0
    rr_cap = math.inf if rz_cap is None else (rz_cap * bnorm) ** 2
    rnorm = math.sqrt(float(wp.utils.array_inner(r, r)))
    if history is not None:
        history.append(rnorm / bnorm)
    ref = None
    if x0 is not None:
        # The reference is at most the zero start's r₀ᵀz₀ = bᵀM⁻¹b (libuipc
        # starts from x = 0): relative to a warm residual far from the solution
        # alone the test passes early (a stiff sphere: after 3 iterations at
        # ‖b − Kx‖ = 6.4 ‖b‖).  A good warm start keeps its own, smaller
        # reference (bᵀM⁻¹b alone: sphere_roll +25 % Newton iterations).  One
        # more V-cycle per warm-started solve.
        zb = wp.zeros_like(b)
        hierarchy.vcycle(b, zb)
        ref = float(wp.utils.array_inner(b, zb))
        if not ref > 0.0:
            raise IndefinitePreconditioner(f"GMG preconditioner is not positive definite (b·M⁻¹b = {ref:.3e})")
    if krylov == "cg":
        g = _PCGGraph.get(hierarchy, K, vec, rz=True)
        if g is not None:
            it, rnorm, conv, rz_rel = g.solve(hierarchy, x, r, tol, maxiter, rnorm, bnorm, history, ref, rr_cap)
        else:
            work = _pcg_work(n, vec, dev, rz=True)
            _set_rz_test(work, r, tol, ref, rr_cap)
            it, rnorm, conv, rz_rel = _pcg_loop_rz(
                lambda first: _pcg_iteration(hierarchy, K, x, r, work, first), work[7],
                maxiter, rnorm, bnorm, history, ref)
    else:  # flexible CG, the scalars on the host
        z, p, q, r_old = (wp.zeros_like(r) for _ in range(4))
        it, rz, rz0 = 0, None, None
        conv = rnorm == 0.0
        rz_rel = 0.0 if conv else float("nan")
        while not conv and it < maxiter:
            hierarchy.vcycle(r, z)
            rz_new = float(wp.utils.array_inner(r, z))
            if rz is None:
                if not rz_new > 0.0:
                    raise IndefinitePreconditioner(f"GMG preconditioner is not positive definite (r·z = {rz_new:.3e})")
                rz0 = rz_new if ref is None else min(rz_new, ref)
            rz_rel = rz_new / rz0
            if abs(rz_new) <= tol * rz0 and rnorm * rnorm <= rr_cap:
                conv = True
                break
            if not rz_new > 0.0:
                raise IndefinitePreconditioner(f"GMG preconditioner is not positive definite (r·z = {rz_new:.3e})")
            if rz is None:
                wp.copy(p, z)
            else:
                _launch(_k_sub, dim=n, inputs=[q, r, r_old], device=dev)
                beta = float(wp.utils.array_inner(z, q)) / rz
                _launch(_k_pcg_dir, dim=n, inputs=[p, z, sc(beta)], device=dev)
            rz = rz_new
            hierarchy._mv(K, p, q, 1.0, 0.0)
            pq = float(wp.utils.array_inner(p, q))
            if pq <= 0.0:
                raise RuntimeError(f"K is not positive definite on the search direction (p·Kp = {pq:.3e})")
            alpha = float(wp.utils.array_inner(p, r)) / pq
            wp.copy(r_old, r)
            _launch(_k_pcg_update, dim=n, inputs=[x, r, p, q, sc(alpha)], device=dev)
            rnorm = math.sqrt(float(wp.utils.array_inner(r, r)))
            it += 1
            conv = rnorm == 0.0
            if history is not None:
                history.append(rnorm / bnorm)
    rt = wp.clone(b)
    _bsr_mv(K, x, rt, alpha=-1.0, beta=1.0)
    true_res = math.sqrt(float(wp.utils.array_inner(rt, rt))) / bnorm
    if info is not None:
        info.update(converged=bool(conv), recursive_rel=rnorm / bnorm, target_rel=tol, stop="rz", rz_rel=rz_rel,
                    rz_cap=rz_cap)
    return x, it, true_res


# ===========================================================================
# MechFoundry glue (cg_backend_assembled="gmg")
# ===========================================================================


def make_cache(field):
    """An empty per-mesh GMG cache for ``field`` (no GPU work)."""
    p = field.params
    return {
        "field_ref": weakref.ref(field),
        "hierarchy": None,
        "options": dict(p.get("gmg_options", None) or {}),
        "tol": p.get("gmg_tol", None),
        "maxiter": p.get("gmg_maxiter", None),
        "fallback": str(p.get("gmg_fallback", "amgx")).lower(),
        "refresh_every": int(p.get("gmg_refresh_every", 8)),
        "disabled": None,  # reason string once GMG cannot be used on this mesh
        "update_count": 0,
        "K_outer": None,
        "timings": {},
        "last": {},
        "history": [],
        "light_retries": 0,  # light updates a solve had to redo fully
    }


# Text of GPU errors raised as plain RuntimeErrors: torch's ("CUDA error: an
# illegal memory access was encountered", "CUDA out of memory", cuBLAS's
# "CUDA error: CUBLAS_STATUS_ALLOC_FAILED ..."), Warp's allocators ("Failed to
# allocate N bytes on device 'cuda:0'") and ``wp.config.verify_cuda``'s check
# after each launch ("CUDA error detected: 2").
_GPU_ERROR_TEXT = ("CUDA error", "out of memory", "illegal memory access", "Failed to allocate")


def is_gpu_error(e: BaseException) -> bool:
    """Is ``e`` a GPU error (out of device memory, a CUDA error, a failed Warp
    allocation) rather than a failure of the multigrid itself (a Lanczos
    breakdown, a coarse matrix that is not positive definite, ...)?"""
    if isinstance(e, torch.OutOfMemoryError):
        return True
    accelerator_error = getattr(torch, "AcceleratorError", None)  # torch >= 2.8
    if accelerator_error is not None and isinstance(e, accelerator_error):
        return True
    return isinstance(e, RuntimeError) and any(t in str(e) for t in _GPU_ERROR_TEXT)


def _log(cache, msg):
    f = cache.get("field_ref")
    f = f() if f is not None else None
    if f is not None and hasattr(f, "log"):
        f.log(msg)


def _build(cache, K):
    """Topology set-up of the hierarchy (once per mesh)."""
    field = cache["field_ref"]()
    if field is None:
        raise RuntimeError("the field that owns this GMG cache is gone")
    octree = field.params.get("octree_mesh", None)
    if octree is None:
        raise RuntimeError("GMG needs an octree mesh (params.octree_mesh)")
    t0 = time.perf_counter()
    # The mesh's own cut when the dictionary carries it (a keyed dictionary,
    # ``CutSpec.apply_to``), else the keys and levels recovered from the
    # positions.
    cut = referenced_cut(octree)
    if cut is None:
        cut = OctreeCut.from_octree_dict(octree)
    if cut.n_nodes != K.nrow:
        raise RuntimeError(f"octree cut has {cut.n_nodes} nodes, K has {K.nrow} block rows")
    opts = GMGOptions(**cache["options"])
    h = GMGHierarchy(opts, device=field.device)
    groups = getattr(field, "_constraint_groups", None) or None
    h.setup_topology(cut, field.free_mask_wp, groups)
    wp.synchronize_device(field.device)
    cache["timings"]["setup_topology_s"] = time.perf_counter() - t0
    cache["hierarchy"] = h
    return h


def _want_light(cache) -> bool:
    """Reuse λmax and the coarse factor of the last full update?

    Yes while the solves after it stay cheap: at most ``gmg_refresh_every``
    (default 8) light updates in a row, and the last solve needed at most
    ``max(2, ¼)`` more iterations than the first one after the full update.
    """
    h = cache.get("hierarchy")
    every = int(cache.get("refresh_every", 8))
    if h is None or not h._values_ready or every <= 0 or cache.get("force_full"):
        return False
    first, last = cache.get("full_its"), cache.get("last_its")
    if first is None or last is None or cache.get("since_full", 0) >= every:
        return False
    return last <= first + max(2, first // 4)


def update(cache, K, full: bool = False, lanczos_steps: Optional[int] = None, raise_errors: bool = False):
    """New tangent values: build the hierarchy if needed, then ``update_values``.

    Light updates (``GMGHierarchy.update_values(light=True)``) are used while
    ``_want_light`` allows; ``full=True`` forces a full one, ``lanczos_steps``
    a full one with cold λmax estimates of that many steps.  A failure
    disables GMG for this mesh and the solves use the fallback backend; with
    ``raise_errors`` it is raised instead and the mesh keeps GMG (no float64
    retry), for a caller that counts it as the failure of one solve.  With
    ``lanczos_steps`` (and not ``raise_errors``: the retry after a failed
    solve of the caller's) an explicitly requested float32 hierarchy is
    rebuilt in float64 (module docstring, "Precision").
    """
    if cache is None or cache.get("disabled"):
        return False
    if lanczos_steps is not None and not raise_errors and _f32_requested(cache, built=True):
        # A cold λmax re-estimate asked for from outside is the retry after a
        # failed solve with this hierarchy in the caller's own Krylov loop
        # (a V-cycle used through ``GMGHierarchy.vcycle``): an explicitly
        # requested float32 hierarchy is rebuilt in float64 for it, as
        # ``solve`` does after its own failed solve.
        _log(cache, "[GMG] refresh after a failed solve with the float32 hierarchy; rebuilding it in float64")
        cache["f32_fallbacks"] = cache.get("f32_fallbacks", 0) + 1
        cache["hierarchy"].opts.precision = "f64"
        cache["options"]["precision"] = "f64"
    try:
        h = cache["hierarchy"] or _build(cache, K)
        t0 = time.perf_counter()
        light = (not full) and lanczos_steps is None and _want_light(cache)
        h.update_values(K, light=light, lanczos_steps=lanczos_steps)
        light = bool(h._timings.get("light"))
        cache["force_full"] = False
        if light:
            cache["since_full"] = cache.get("since_full", 0) + 1
        else:
            cache["since_full"] = 0
            cache["full_its"] = None
        cache["last_light"] = light
        cache["update_count"] += 1
        cache["values_of"] = cache["update_count"]
        cache["timings"]["update_values_s"] = time.perf_counter() - t0
        cache["timings"]["update_detail"] = dict(h._timings)
        return True
    except Exception as e:  # noqa: BLE001 - every GMG failure falls back
        if is_gpu_error(e):
            raise  # not a GMG failure: the fallback runs on the same device
        if raise_errors:
            cache["force_full"] = True
            raise
        h = cache.get("hierarchy")
        if h is not None and h._precision == "f32" and h.opts.precision in (None, "f32"):
            # A float32 Galerkin product can lose positive (semi-)definiteness
            # on nearly singular systems (weak supports: the jackhammer's
            # rigid-mode stiffness ratio is about 1e-4).  Retry once with a
            # float64 hierarchy before giving up on GMG for this mesh, also
            # when float32 was asked for explicitly (``precision="f32"``).
            _log(cache, f"[GMG] float32 hierarchy failed ({type(e).__name__}: {e}); "
                        "retrying in float64")
            if h.opts.precision == "f32":
                cache["f32_fallbacks"] = cache.get("f32_fallbacks", 0) + 1
            h.opts.precision = "f64"
            cache["options"]["precision"] = "f64"
            return update(cache, K, lanczos_steps=lanczos_steps)
        cache["disabled"] = f"{type(e).__name__}: {e}"
        _log(cache, f"[GMG] disabled on this mesh ({cache['disabled']}); "
                    f"solving with '{cache['fallback']}'")
        return False


def _outer_matrix(cache, K, scalar):
    """``K`` itself, or a cached copy of it in ``scalar`` precision."""
    if K.scalar_type == scalar:
        return K
    from warp.sparse import bsr_assign, bsr_copy

    Ko = cache.get("K_outer")
    key = (cache["update_count"], id(K))
    if Ko is not None and cache.get("K_outer_key") == key:
        return Ko
    if Ko is not None and Ko.nrow == K.nrow and Ko.scalar_type == scalar:
        bsr_assign(dest=Ko, src=K, structure_only=False)
    else:
        Ko = bsr_copy(K, scalar_type=scalar)
    cache["K_outer"] = Ko
    cache["K_outer_key"] = key
    return Ko


def _f32_requested(cache, built: bool = False) -> bool:
    """Was a float32 hierarchy asked for (``precision="f32"``, not a float32
    ``K`` followed) and not yet given up?  ``built``: and it exists."""
    if cache is None or (cache.get("options") or {}).get("precision") != "f32":
        return False
    h = cache.get("hierarchy")
    if h is None:
        return not built
    if h.opts.precision != "f32":
        return False
    return h._precision == "f32" or (h._precision is None and not built)


def solve(K, b, cache, use_mixed_precision=False, x0=None, debug_log=None):
    """GMG-preconditioned Krylov solve of ``K x = b``.

    Returns ``du`` (vector array in the outer precision) or ``None`` when GMG
    is unavailable or failed; the caller then uses the fallback backend.  GPU
    errors (:func:`is_gpu_error`) are raised.  With an explicitly requested
    float32 hierarchy a failed solve is redone once on a float64 rebuild of
    it first (module docstring, "Precision").
    """
    if cache is None or cache.get("disabled"):
        return None
    if not _f32_requested(cache):
        return _solve(K, b, cache, use_mixed_precision, x0, debug_log)
    x = _solve(K, b, cache, use_mixed_precision, x0, debug_log, then="a float64 hierarchy")
    if x is not None or cache.get("disabled") or not _f32_requested(cache, built=True):
        return x
    h = cache["hierarchy"]
    _log(cache, "[GMG] solve with the float32 hierarchy failed; rebuilding it in float64 and solving again")
    cache["f32_fallbacks"] = cache.get("f32_fallbacks", 0) + 1
    h.opts.precision = "f64"
    cache["options"]["precision"] = "f64"
    if not update(cache, K, full=True):
        return None
    return _solve(K, b, cache, use_mixed_precision, x0, debug_log)


def _solve(K, b, cache, use_mixed_precision=False, x0=None, debug_log=None, then=None):
    """:func:`solve` with the mesh's hierarchy as it is; ``then`` names what a
    failure is retried with (the logs), default the fallback backend."""
    then = then or f"'{cache['fallback']}'"
    h = cache.get("hierarchy")
    if h is None or not h._values_ready:
        if not update(cache, K):
            return None
        h = cache["hierarchy"]
    outer = wp.float64 if (use_mixed_precision or K.scalar_type == wp.float64) else wp.float32
    vec = wp.types.vector(length=3, dtype=outer)
    try:
        Ko = _outer_matrix(cache, K, outer)
        bb = b
        if b.dtype != vec:
            bb = wp.empty(len(b), dtype=vec, device=b.device)
            _array_cast(b, bb)
        xx = None
        if x0 is not None:
            xx = x0
            if x0.dtype != vec:
                xx = wp.empty(len(x0), dtype=vec, device=x0.device)
                _array_cast(x0, xx)
        tol = cache["tol"]
        if tol is None and h.opts.stop == "rz":
            tol = 1e-4  # rᵀz ≤ 1e-4 r₀ᵀz₀, libuipc's (GMGOptions.stop)
        elif tol is None:
            tol = 1e-6 if outer == wp.float64 else 5e-6
        t0 = time.perf_counter()
        escalated = False
        for attempt in (0, 1, 2):
            info = {}
            err = None
            try:
                x, its, true_res = solve_gmg(
                    Ko, bb, h, tol=float(tol), maxiter=cache["maxiter"], x0=xx,
                    relative_to_initial=True, info=info,
                )
            except RuntimeError as e:
                if is_gpu_error(e):
                    raise
                err = e
            if err is None and info.get("converged"):
                break
            if attempt == 0 and cache.get("last_light"):
                # a light update (stale λmax / coarse factor) did not do: refresh fully, retry
                _log(cache, "[GMG] light update insufficient; full update and retry")
                cache["light_retries"] = cache.get("light_retries", 0) + 1
                if not update(cache, K, full=True):
                    return None
                continue
            if isinstance(err, IndefinitePreconditioner) and not escalated:
                # If K is SPD, a Chebyshev interval missed λmax of D⁻¹A: the
                # Ritz value of a short Lanczos run fell short of it by more
                # than cheb_hi_factor.  Re-estimate with a converged run, retry.
                # If that run fails (K itself indefinite: non-positive
                # curvature), this solve fails with the original error, as
                # without the re-estimate; the mesh keeps GMG.
                escalated = True
                steps = 4 * h.opts.lanczos_steps
                _log(cache, f"[GMG] V-cycle not positive definite; re-estimating λmax "
                            f"with {steps} cold Lanczos steps and retrying")
                try:
                    update(cache, K, lanczos_steps=steps, raise_errors=True)
                except Exception as e2:  # noqa: BLE001
                    if is_gpu_error(e2):
                        raise
                    _log(cache, f"[GMG] λmax re-estimate failed ({type(e2).__name__}: {e2})")
                    break
                continue
            break
        if err is not None:
            raise err
        t_solve = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        if is_gpu_error(e):
            raise
        _log(cache, f"[GMG] solve failed ({type(e).__name__}: {e}); using {then}")
        cache["last"] = {"failed": str(e)}
        cache["history"].append(dict(cache["last"]))
        cache["force_full"] = True
        return None
    cache["last_its"] = its
    if cache.get("full_its") is None:
        cache["full_its"] = its
    cache["last"] = {"iterations": its, "true_rel": true_res, "solve_s": t_solve,
                     "light": bool(cache.get("last_light")), **info}
    cache["history"].append(dict(cache["last"]))
    if debug_log is not None:
        debug_log(f"[DEBUG] GMG PCG ({'float64' if outer == wp.float64 else 'float32'}): "
                  f"iters={its}, res={info.get('recursive_rel', float('nan')):.3e}")
    if not info.get("converged", False):
        _log(cache, f"[GMG] not converged in {its} iterations (rel {info.get('recursive_rel'):.2e}); "
                    f"using {then}")
        return None
    return x
