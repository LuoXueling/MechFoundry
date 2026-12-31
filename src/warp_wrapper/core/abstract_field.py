"""
Neo-Hookean Hyperelasticity Solver using NVIDIA Warp

This is a complete replacement of the FEniCS implementation with pure Warp code.
All functionality is self-contained with inlined methods from Warp modules.
"""

import dataclasses
import warp as wp
from .launch_cache import launch as _launch
import warp.fem as fem
import numpy as np
import torch
import json
import os
import importlib
import inspect
import shutil
import warnings
from functools import partial
from datetime import datetime
import pickle
import pandas as pd
import math
from typing import Union, Callable, List, Optional, Any
from .utils import (
    array_axpy as _array_axpy,
    array_cast as _array_cast,
    log,
    FlexibleBC,
    process_flexible_bc,
    build_bc_projector,
    _scale_inplace,
    masked_norm,
    check_finite,
    max_node_norm,
    _copy_masked,
    _matvec_bc_combine,
    _mask_inplace,
    _apply_bc_to_field,
    lump_boundary_tractions_2d,
    lump_boundary_tractions_3d,
    solve_linear_system,
    backtracking_line_search,
    FieldLog,
    _prolongate_edge_hanging,
    _prolongate_face_hanging,
    _restrict_edge_hanging,
    _restrict_face_hanging,
    _zero_slave_entries,
    _enforce_edge_hanging_3d,
    _enforce_face_hanging_3d,
    _gradient_descent_step,
    _clamp_inplace,
    _simp_projection_kernel,
    _axpy_f32,
)
from .default_config import params
from . import diagnostics as _prof
from .vtu_writer import (
    VTUWriter,
    extract_mesh_info_from_warp,
    compute_node_gradients,
    compute_strain_tensor,
    compute_stress_tensor,
)


# Options that no longer do anything.  Saved configs and workflows may still
# set them: they are dropped from ``params`` with one log line per process.
_RETIRED_PARAMS = {
    "update_beta_per_newton": (
        "beta does not depend on u, so recomputing it every Newton iteration "
        "gave the same value"
    ),
}
_retired_params_logged = set()


# config_override.pkl: the overrides of a run, one plain pickled dict.  Keys
# that cannot be stored are listed under this key with the reason, never
# dropped silently.
CONFIG_OVERRIDE_UNSAVED_KEY = "__unsaved__"
_CONFIG_OVERRIDE_MAX_BYTES = 64 * 1024 * 1024


def _override_not_stored(v):
    """Why an override value is left out by design, or ``None``.

    Tensors and arrays (``octree_mesh``) would make the file huge, and a bound
    method (a ``geometric_func`` override) would drag its object into the
    pickle.  Dict keys count, since BC dicts are keyed by their predicates."""
    if isinstance(v, (torch.Tensor, np.ndarray)):
        return "array data"
    if inspect.ismethod(v):
        return "bound method"
    if isinstance(v, dict):
        items = [x for kv in v.items() for x in kv]
    elif isinstance(v, (list, tuple, set, frozenset)):
        items = list(v)
    else:
        return None
    for x in items:
        why = _override_not_stored(x)
        if why is not None:
            return why
    return None


def _write_config_override(path, override_params, log=None):
    """Write ``override_params`` to ``path`` as one pickled dict.

    Each key is pickled on its own, so a value that cannot be pickled (a BC
    dict holding lambdas) costs only its own key.  Module-level functions
    pickle by reference and are kept, so they load back.  Every key left out
    is listed under ``CONFIG_OVERRIDE_UNSAVED_KEY`` as ``{key: reason}``;
    unpicklable ones also raise a warning.  Returns that listing.
    """
    saved, unsaved, failed = {}, {}, []
    for k, v in override_params.items():
        why = _override_not_stored(v)
        if why is None:
            try:
                blob = pickle.dumps(v)
            except Exception as e:  # PicklingError, AttributeError, TypeError, ...
                why = f"not picklable ({type(e).__name__}: {e})"
                failed.append(k)
            else:
                if len(blob) > _CONFIG_OVERRIDE_MAX_BYTES:
                    why = f"too large ({len(blob)} bytes pickled)"
                else:
                    saved[k] = v
        if k in failed:
            r = repr(v)
            unsaved[k] = f"{why}; value: {r[:300]}{'...' if len(r) > 300 else ''}"
        elif why is not None:
            unsaved[k] = f"{why}; value: {type(v).__name__}"
    if unsaved:
        saved[CONFIG_OVERRIDE_UNSAVED_KEY] = unsaved
    try:
        with open(path, "wb") as file:
            pickle.dump(saved, file)
    except Exception as e:
        msg = f"config_override.pkl could not be written: {type(e).__name__}: {e}"
        if log is not None:
            log(msg)
        warnings.warn(msg, stacklevel=3)
        return {k: "file not written" for k in override_params}
    if unsaved:
        msg = (f"config_override.pkl: {len(unsaved)} override(s) not saved, "
               f"listed under '{CONFIG_OVERRIDE_UNSAVED_KEY}': "
               + ", ".join(f"{k} ({unsaved[k].split(';')[0]})" for k in unsaved))
        if log is not None:
            log(msg)
        if failed:
            warnings.warn(msg, stacklevel=3)
    return unsaved


def _drop_retired_params(params, log):
    for key, why in _RETIRED_PARAMS.items():
        if key not in params:
            continue
        params.pop(key)
        if key not in _retired_params_logged:
            _retired_params_logged.add(key)
            log(f"Deprecated option '{key}' is ignored: {why}.")


def _residual_precision_name(R):
    """``"float32"`` or ``"float64"``: the scalar type of a residual array."""
    sc = getattr(R.dtype, "_wp_scalar_type_", R.dtype)
    return "float64" if sc == wp.float64 else "float32"


class _LazyMeshCache(dict):
    """The per-mesh solver cache, with entries built at their first access.

    ``lazy(key, build)`` registers an entry; indexing and ``get`` build it
    (``build(cache)``: the builder gets the cache, so it need not close over
    it -- a builder that did would make the cache a reference cycle, freed
    with its mesh's arrays only by Python's full collection), ``in`` counts it
    as present.  ``lazy_entry(mc, key)`` returns an entry only if it is built
    (else None), for arguments that are passed but not used."""

    def lazy(self, key, build):
        dict.pop(self, key, None)
        self.__dict__.setdefault("_pending", {})[key] = build

    def _build(self, key):
        value = self.__dict__["_pending"].pop(key)(self)
        dict.__setitem__(self, key, value)
        return value

    def _pending_has(self, key):
        return key in self.__dict__.get("_pending", {})

    def __getitem__(self, key):
        if self._pending_has(key):
            return self._build(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        if self._pending_has(key):
            return self._build(key)
        return dict.get(self, key, default)

    def __contains__(self, key):
        return self._pending_has(key) or dict.__contains__(self, key)

    def __setitem__(self, key, value):
        self.__dict__.get("_pending", {}).pop(key, None)
        dict.__setitem__(self, key, value)


def lazy_entry(mc, key):
    """``mc[key]`` if it is built already, else None (no build)."""
    if isinstance(mc, _LazyMeshCache) and mc._pending_has(key):
        return None
    return mc.get(key)


@dataclasses.dataclass
class NewtonLineSearch:
    """What step() hands its ``_line_search`` hook for one Newton update.

    ``apply(alpha)`` moves u by alpha*du and returns (residual norm, relative
    residual); ``revert(alpha)`` undoes it; ``move(alpha)`` only moves;
    ``evaluate()`` returns the residual norms at the current u.  ``R`` is the
    condensed residual at the starting u (overwritten by the first
    evaluation) and ``du`` the full update.  ``can_redo``: a failed search
    is not fatal, step() redoes the iteration with the Gauss-Newton tangent
    (otherwise it raises), so a custom search may give up early.
    """

    residual_norm: float
    relative_residual: float
    abs_tol: float
    residual_norm_0: float
    R: Any
    du: Any
    apply: Callable
    revert: Callable
    move: Callable
    evaluate: Callable
    debug_log: Optional[Callable] = None
    # True when step() can redo this iteration with the Gauss-Newton tangent
    # if the line search fails (the update came from the exact tangent).
    can_redo: bool = False


class AbstractField:
    """
    Abstract field class using NVIDIA Warp

    Completely self-contained implementation with:
    - Mesh generation inlined from geometry_warp
    - Function spaces inlined from function_space_warp
    - Material model inlined from material_warp
    - Boundary conditions inlined from boundary_conditions_warp
    - Newton solver inlined from solver_warp
    - VTK export for ParaView visualization
    """

    def __init__(self, config_path, override_params=None):
        """
        Initialize AbstractField

        Args:
            config_path: Path to configuration file (without .py)
            override_params: Dictionary of parameters to override
        """
        # Warp init + config is done in src/__init__.py at import time

        # Normalize config module path (supports dotted or file-style inputs)
        module_path = config_path.replace("/", ".")
        if module_path.endswith(".py"):
            module_path = module_path[:-3]

        config_module = importlib.import_module(module_path)
        params_updated = config_module.params
        self.params = params.copy()
        self.params.update(params_updated)
        if override_params is not None:
            self.params.update(override_params)
        if self.params.get("profile_phases", False):
            _prof.enable()

        # Device selection (after params loaded)
        self.device = str(self.params.get("device", "cuda"))
        if self.device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported device: {self.device}")
        try:
            wp.set_device(self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to set Warp device '{self.device}': {e}")

        # Initialize output directory
        self.path = os.path.join(
            self.params.output_root,
            f"{self.params.project_name}-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}",
        )
        os.makedirs(self.path, exist_ok=True)
        self.log = FieldLog(os.path.join(self.path, "log.txt"))
        _drop_retired_params(self.params, self.log)
        config_file_src = getattr(config_module, "__file__", None)
        if config_file_src is None:
            raise FileNotFoundError(
                f"Could not locate config file for module {module_path}"
            )
        shutil.copy2(config_file_src, os.path.join(self.path, "config.py"))

        if override_params is not None:
            _write_config_override(
                os.path.join(self.path, "config_override.pkl"),
                override_params, self.log,
            )

        # Dimension and dtype
        self.dim = self.params.dim
        self.use_mixed_precision = bool(self.params.get("use_mixed_precision", False))
        _mixed = self.use_mixed_precision
        if self.dim == 2:
            self.dtype = wp.vec2d if _mixed else wp.vec2
        elif self.dim == 3:
            self.dtype = wp.vec3d if _mixed else wp.vec3
        else:
            raise ValueError(f"Unsupported dimension: {self.dim}")

        if 1 <= self._design_dim <= 4:
            self.design_dtype = {1: float, 2: wp.vec2, 3: wp.vec3, 4: wp.vec4}[
                self._design_dim
            ]
        else:
            raise ValueError(f"Unsupported design dimension: {self._design_dim}")
        # In mixed precision, density DOF is float64 so all FEM fields on the
        # float64 geometry share the same scalar type (avoids weight/DOF mismatches).
        if _mixed and self.dim in (2, 3) and self._design_dim == 1:
            self.design_dtype = wp.float64

        # Material parameters
        self._has_spatial_material = bool(self.params.get("material_artifact", None))
        self.mu = float(self.params.E / (2.0 * (1.0 + self.params.nu)))
        self.lmbda = float(
            self.params.E
            * self.params.nu
            / ((1.0 + self.params.nu) * (1.0 - 2.0 * self.params.nu))
        )
        self.kappa = float(self.params.E / (3.0 * (1.0 - 2.0 * self.params.nu)))

        # Per-unit-E Lame parameters (for future spatially-varying E via self.e)
        self.mu_per_E = float(1.0 / (2.0 * (1.0 + self.params.nu)))
        self.kappa_per_E = float(1.0 / (3.0 * (1.0 - 2.0 * self.params.nu)))

        # Prebuild integrands specialized to dimension
        _scalar_dtype = wp.float64 if _mixed else wp.float32
        self._integrand_scalar_dtype = _scalar_dtype
        _material_factory_args = (
            {"spatial_material": True} if self._has_spatial_material else {}
        )
        self._stress_integrand = self._make_stress_integrand(
            self.dim, scalar_dtype=_scalar_dtype, **_material_factory_args
        )
        try:
            self._tangent_integrand = self._make_tangent_integrand(
                self.dim, scalar_dtype=_scalar_dtype,
                **_material_factory_args,
            )
        except NotImplementedError:
            self._tangent_integrand = None
        _body_kwargs = {}
        if self._has_spatial_material:
            _body_kwargs = {
                "spatial_material": True,
                "acceleration": tuple(self.params.get("material_acceleration", (0.0,) * self.dim)),
            }
        self._body_force_integrand = self._make_body_force_integrand(
            self.dim,
            tuple(self.params.get("B", (0.0,) * (3 if self.dim == 3 else 2))),
            scalar_dtype=_scalar_dtype, **_body_kwargs,
        )

        self.records = pd.DataFrame()
        self.records.index.name = "Step"

        # Build all mesh-dependent state
        self._build_mesh_state()

        self.log(f"Finish initialization")

    def _build_mesh_state(self):
        """(Re)build all mesh-dependent state from current self.params.

        Creates geometry, function space, displacement field, boundary
        conditions, VTU writer, and resets solver tracking state.
        Called from __init__.
        """
        scalar_type = wp.float64 if self.use_mixed_precision else wp.float32
        if self.dim == 2:
            vec_type = wp.vec2d if self.use_mixed_precision else wp.vec2
            self.geo = fem.Grid2D(
                res=wp.vec2i(self.params.nx, self.params.ny),
                bounds_lo=vec_type(0.0, 0.0),
                bounds_hi=vec_type(self.params.width, self.params.height),
                scalar_type=scalar_type,
            )
        elif self.dim == 3:
            vec_type = wp.vec3d if self.use_mixed_precision else wp.vec3
            self.geo = fem.Grid3D(
                res=wp.vec3i(self.params.nx, self.params.ny, self.params.nz),
                bounds_lo=vec_type(0.0, 0.0, 0.0),
                bounds_hi=vec_type(
                    self.params.width, self.params.height, self.params.depth
                ),
                scalar_type=scalar_type,
            )

        self.space = fem.make_polynomial_space(
            geo=self.geo, degree=self.params.elem_order, dtype=self.dtype
        )
        self.u = self.space.make_field()

        # Scalar optimization field (same geometry/degree, scalar dtype)
        self.e_space = fem.make_polynomial_space(
            geo=self.geo, degree=1, dtype=self.design_dtype
        )
        self.e = self.e_space.make_field()
        self._init_e_field()
        self._build_e_fixed_mask()
        if self._has_spatial_material:
            self._init_material_field()

        self.dirichlet_bcs = []
        self.neumann_bcs = []
        self.affine_constraints = []
        self.load_boundary_conditions()

        mesh_info = extract_mesh_info_from_warp(self.geo, self.space, self.dim)
        async_io = getattr(self.params, "async_io", False)
        self.vtu_writer = VTUWriter(
            self.path, mesh_info, async_io=async_io, log=self.log
        )
        self._mesh_cache = {}

        self.residual_history = []
        self.relative_residual_history = []
        self.newton_iterations = 0
        self.initial_residual = None
        self.final_residual = None
        self.final_relative_residual = None
        self.line_search_alphas = []
        self.current_load_scale = 1.0

        # Initialize solver cache into _mesh_cache
        self._init_solver_cache()

    def _init_solver_cache(self):
        """Initialize solver infrastructure into ``_mesh_cache``.

        Called from _build_mesh_state(). Safe to call multiple times (idempotent).
        Adds solver keys to the existing ``_mesh_cache`` dict (which may already
        contain "points"/"cells" set by the subclass).
        """
        n_nodes = self.space.node_count()
        _scalar = wp.float64 if self.use_mixed_precision else wp.float32
        vecd_type = wp.types.vector(length=self.dim, dtype=_scalar)
        mc = self._mesh_cache

        # Domains and test/trial functions.  The boundary side domain and its
        # test/trial functions are built at their first use (_LazyMeshCache):
        # the residual and the tangent never integrate over the boundary
        # sides (Neumann loads are lumped to nodes), and every mesh build
        # paid for them.
        if not isinstance(mc, _LazyMeshCache):
            mc = self._mesh_cache = _LazyMeshCache(mc)
        mc["domain"] = fem.Cells(geometry=self.geo)
        mc["test"] = fem.make_test(space=self.space, domain=mc["domain"])
        mc["trial"] = fem.make_trial(space=self.space, domain=mc["domain"])
        mc.lazy("boundary", lambda c: fem.BoundarySides(self.geo))
        mc.lazy("bd_test", lambda c: fem.make_test(space=self.space, domain=c["boundary"]))
        mc.lazy("bd_trial", lambda c: fem.make_trial(space=self.space, domain=c["boundary"]))

        # Solver config
        mc["solver_type"] = str(self.params.get("linear_solver", "cg")).lower()
        mc["cg_backend"] = str(self.params.get("cg_backend_assembled", "gmg")).lower()
        if mc["cg_backend"] == "gmg" and (
            self.params.get("octree_mesh", None) is None or self.dim != 3
        ):
            # GMG needs an octree cut (3-D): grid meshes and 2-D problems use
            # AMGX.  A capability check, not a user option.
            mc["cg_backend"] = "amgx"
        if mc["solver_type"] == "matrix_free_cg":
            from .diagnostics import matrix_free_guard

            matrix_free_guard(self)

        # Common reusable buffers
        mc["du_update"] = wp.zeros(n_nodes, dtype=self.dtype, device=self.device)
        mc["scalar_buf"] = wp.zeros(1, dtype=wp.float64, device=self.device)

        # Solver-specific buffers
        if mc["solver_type"] == "matrix_free_cg":
            mc["du_scratch"] = self.space.make_field()
            mc["x_masked_buf"] = wp.zeros(n_nodes, dtype=vecd_type, device=self.device)
            mc["Kx_buf"] = wp.zeros(n_nodes, dtype=vecd_type, device=self.device)
            mc["tmp_store"] = fem.TemporaryStore()

        # Scratch buffers for constraint restriction / RHS masking
        mc["R_restrict_buf"] = wp.zeros(n_nodes, dtype=vecd_type, device=self.device)
        mc["b_fixed_buf"] = wp.zeros(n_nodes, dtype=vecd_type, device=self.device)

        # Krylov scratch (solution and preconditioner buffers) and the tangent's
        # Warp temporaries, kept for every load/time step on this mesh instead
        # of being created again by each step().  The per-step flags that the
        # former fresh dict reset are cleared at the start of each step().
        mc["step_solve_cache"] = {}
        mc["tangent_tmp_store"] = fem.TemporaryStore()

        # BSR matrix infrastructure (topology-dependent, reused across load steps)
        mc["K"] = None
        mc["K_extended"] = None
        mc["scatter_mapping"] = None
        mc["actual_nnz_std"] = 0
        mc["extended_differs"] = False
        # Values-only tangent state (core/fast_assembly.py): pattern + slot map
        # into the K above, so it is dropped whenever K is.
        mc["tangent_pattern"] = None
        mc["values_only_tangent"] = None
        mc["tangent_pattern_error"] = None
        mc["projection_state"] = None
        mc["K_solved"] = None
        # Unlike the per-step scratch cache, this survives load/time steps on
        # the same mesh.  JAX-AMG needs it to retain the expanded scalar-CSR
        # pattern and its hierarchy; pyamgx deliberately continues to use the
        # per-step cache below.
        # A matching pattern may already exist in JAX-AMG's process-global
        # cache from a different field/problem.  Reset it once with this
        # problem's coefficients; genuine pattern misses are cold setups
        # already, so the flag adds no work after a topology-changing remesh.
        mc["jaxamg_solve_cache"] = {"jaxamg_force_rebuild": True}
        # GMG (cg_backend_assembled="gmg", stage C5b): per-mesh hierarchy,
        # created lazily by _gmg_cache() at the first solve on this mesh.
        mc["gmg_cache"] = None

        # Constraint condensation state
        mc["has_cond"] = self._has_affine_constraints
        if mc["has_cond"]:
            mc["cond_buf_a"] = wp.zeros(n_nodes, dtype=vecd_type, device=self.device)
        else:
            mc["cond_buf_a"] = None

        # Assemble external loads (constant across load steps;
        # scaled by current_load_scale at use-time in _evaluate_residual).
        if len(self.neumann_bcs) > 0:
            mc["neumann"] = self._assemble_neumann_bcs()
        else:
            mc["neumann"] = None
        self._refresh_body_force_cache()

        # _step_cache is populated fresh in step(); just ensure attr exists.
        self._step_cache = {}

    def _gmg_cache(self):
        """The per-mesh GMG cache (``gmg.make_cache``), created on first use."""
        mc = self._mesh_cache
        cache = mc.get("gmg_cache")
        if cache is None:
            from . import gmg

            cache = gmg.make_cache(self)
            fb = cache["fallback"]
            jaxamg_cache, step_cache = mc["jaxamg_solve_cache"], mc["step_solve_cache"]

            def fallback_cache():
                # Resolved when the fallback first runs (``solve_linear_system``):
                # deciding between JAX-AMG and pyamgx imports JAX (about 1 s,
                # and JAX's GPU client), which a run that never falls back
                # does not need.  It holds the two solve caches, not ``mc``
                # (``mc`` -> gmg_cache -> this function -> ``mc`` would be a
                # reference cycle keeping a replaced mesh alive until Python's
                # full collection).
                from .jax_amg_solver import resolve_amgx_backend

                if fb in {"amgx", "jaxamg"} and resolve_amgx_backend(fb) == "jaxamg":
                    return jaxamg_cache
                return step_cache

            cache["fallback_cache"] = fallback_cache
            mc["gmg_cache"] = cache
        return cache

    def _body_force_cache_ready(self):
        """Whether all fields/quadratures needed by body assembly are current.

        The base discretization is complete when ``_init_solver_cache`` runs.
        Derived formulations whose load depends on later-built mesh state can
        override this hook and refresh the cache once that state is ready.
        """
        return True

    def _refresh_body_force_cache(self):
        """Assemble the constant forward body load from current mesh objects."""
        mc = self._mesh_cache
        has_body = (
            hasattr(self.params, "B")
            and self.params.B is not None
            and any(b != 0.0 for b in self.params.B)
        ) or (
            self._has_spatial_material
            and any(a != 0.0 for a in self.params.get("material_acceleration", ()))
        )
        if has_body and self._body_force_cache_ready():
            mc["body"] = self._assemble_body_forces(mc["domain"], mc["test"])
        else:
            # Never retain a vector assembled on an earlier mesh while a
            # derived class is rebuilding its design-dependent load state.
            mc["body"] = None

    def load_boundary_conditions(self):
        """
        Load boundary conditions from configuration

        INLINE from boundary_conditions_warp and geometry_warp

        Supports lambda function boundaries only:
        - Function predicates: lambda x, y: x < 0.1
        - BC values:
          - Scalars: 0.0 (applies to all components)
          - Tuples: (0.0, 1.0) for component-wise values
          - Direction + value: ([0], 1.0) constrains only x-component
          - Functions: lambda x, y: x**2 for spatially varying BCs
          - Tuple of functions: (lambda x,y: 0, lambda x,y: x**2)
        """

        # Process Dirichlet BCs from dict
        # Keys MUST be lambda functions (boundary predicates)
        # Values can be: scalars, tuples, OR lambda functions
        node_positions = (
            self._node_positions_torch()
        )  # zero-copy GPU torch tensor, reused across BCs
        if (
            hasattr(self.params, "dirichlet_bcs_dict")
            and self.params.dirichlet_bcs_dict
        ):
            for boundary_spec, value in self.params.dirichlet_bcs_dict.items():
                # Boundary must be a callable (lambda function)
                if not callable(boundary_spec):
                    raise ValueError(
                        f"Boundary key must be a callable (lambda function). "
                        f"Got: {type(boundary_spec).__name__}. "
                        f"Use lambda functions like: lambda x, y: x < 0.1"
                    )

                # Use add_flexible_bc for all boundaries
                self.add_flexible_bc(
                    boundary_spec,
                    value,
                    bc_type="dirichlet",
                    _node_positions=node_positions,
                )

        # Process Neumann BCs
        if hasattr(self.params, "neumann_bcs_dict") and self.params.neumann_bcs_dict:
            for boundary_spec, traction in self.params.neumann_bcs_dict.items():
                # Boundary must be a callable (lambda function)
                if not callable(boundary_spec):
                    raise ValueError(
                        f"Neumann boundary key must be a callable (lambda function). "
                        f"Got: {type(boundary_spec).__name__}"
                    )

                # Traction can be: tuple of scalars or tuple of functions
                # Type check
                if isinstance(traction, tuple):
                    # Check length matches dimension
                    if len(traction) != self.dim:
                        raise ValueError(
                            f"Neumann traction tuple length {len(traction)} must match dimension {self.dim}"
                        )
                    # All elements must be either scalars or functions
                    if all(isinstance(t, (int, float)) for t in traction):
                        # Tuple of scalars - supported
                        pass
                    elif all(callable(t) for t in traction):
                        # Tuple of functions - supported
                        pass
                    else:
                        raise ValueError(
                            f"Neumann traction tuple must contain all scalars or all functions, got mixed types"
                        )
                else:
                    raise ValueError(
                        f"Neumann traction must be a tuple. Got: {type(traction)}"
                    )

                # Use add_flexible_bc for Neumann BCs
                self.add_flexible_bc(
                    boundary_spec,
                    traction,
                    bc_type="neumann",
                    _node_positions=node_positions,
                )

        # Pre-compute GPU BC arrays (reused by forward() and load_octree_mesh)
        bc_mask, bc_values = self._get_bc_mask_and_values()  # torch on GPU
        n_nodes = self.space.node_count()

        self.bc_mask = bc_mask  # torch.BoolTensor on GPU
        self._bc_values_full = bc_values.clone()  # torch.float64 on GPU

        _scalar = getattr(self.dtype, "_wp_scalar_type_", self.dtype)
        _torch_dtype = torch.float64 if _scalar == wp.float64 else torch.float32
        self.bc_values_f32 = wp.from_torch(
            bc_values.to(dtype=_torch_dtype).contiguous(), dtype=self.dtype
        )

        _mask_vec_dtype = self.dtype
        bc_float = bc_mask.to(dtype=_torch_dtype)
        free_float = 1.0 - bc_float
        self.free_mask_wp = wp.from_torch(
            free_float.contiguous(), dtype=_mask_vec_dtype
        )
        self.bc_mask_wp = wp.from_torch(bc_float.contiguous(), dtype=_mask_vec_dtype)

        self.free_mask_f32 = wp.zeros(n_nodes, dtype=self.dtype, device=self.device)
        self.bc_mask_f32 = wp.zeros(n_nodes, dtype=self.dtype, device=self.device)
        wp.utils.array_cast(in_array=self.free_mask_wp, out_array=self.free_mask_f32)
        wp.utils.array_cast(in_array=self.bc_mask_wp, out_array=self.bc_mask_f32)

        # bd_matrix must match K's scalar type for project_system_matrix.
        _k_scalar = self._tangent_accumulate_dtype()
        self.bd_matrix = build_bc_projector(
            self.space, self.bc_mask, self.device, scalar_type=_k_scalar
        )

        # Build Dirichlet-only mask (excludes hanging node slaves).
        # Used by the adjoint tape pass to mask only Dirichlet BC DOFs.
        dirichlet_only_mask = torch.zeros(
            n_nodes, self.dim, dtype=torch.bool, device=self.device
        )
        for nodes, value, components in self.dirichlet_bcs:
            if components is None:
                dirichlet_only_mask[nodes, :] = True
            else:
                for comp in components:
                    dirichlet_only_mask[nodes, comp] = True
        dirichlet_free_float = 1.0 - dirichlet_only_mask.to(dtype=_torch_dtype)
        self.dirichlet_free_mask_wp = wp.from_torch(
            dirichlet_free_float.contiguous(), dtype=_mask_vec_dtype
        )

        self._build_affine_constraint_gpu_data()

    def add_flexible_bc(
        self,
        boundary_spec: Callable,
        value_spec: Union[float, tuple, Callable, List],
        components: Optional[List[int]] = None,
        bc_type: str = "dirichlet",
        _node_positions=None,
    ):
        """
        Add a flexible boundary condition

        Args:
            boundary_spec: Function predicate (lambda) defining the boundary
                          Example: lambda x, y: x**2 + y**2 < 1.0
            value_spec: BC value specification:
                       - Scalar: 0.0 (all components)
                       - Tuple: (1.0, 0.0) for component values
                       - Direction + value: ([0], 1.0) for x-component only
                       - Function: lambda x, y: x**2
                       - Tuple of functions: (lambda x,y: 0, lambda x,y: x**2)
            components: Optional list of components to constrain
            bc_type: "dirichlet" or "neumann"

        Examples:
            # Fixed left edge
            solver.add_flexible_bc(lambda x, y: x < 0.01, 0.0)

            # Circular region with parabolic BC
            solver.add_flexible_bc(
                lambda x, y: x**2 + y**2 < 0.5**2,
                lambda x, y: x**2
            )

            # Constrain only x-component on top
            h = solver.params.height
            solver.add_flexible_bc(lambda x, y: y > h - 0.01, ([0], 0.1))

            # Spatially varying BC
            w = solver.params.width
            solver.add_flexible_bc(
                lambda x, y: x > w - 0.01,
                (lambda x, y: 0.01*y, lambda x, y: 0)
            )
        """
        if not callable(boundary_spec):
            raise TypeError(
                f"boundary_spec must be callable (lambda function), got {type(boundary_spec).__name__}"
            )
        node_positions = (
            _node_positions
            if _node_positions is not None
            else self._node_positions_torch()
        )
        if bc_type.lower() == "dirichlet":
            # Process the flexible BC
            nodes, values, comp_list = process_flexible_bc(
                FlexibleBC(boundary_spec, value_spec, components),
                self.dim,
                self.params,
                node_positions,
            )

            # Add to dirichlet_bcs list
            # Store values per node
            self.dirichlet_bcs.append((nodes, values, comp_list))

            self.log(
                f"Added flexible Dirichlet BC: {len(nodes)} nodes, "
                f"components={comp_list if comp_list else 'all'}"
            )

        elif bc_type.lower() == "neumann":
            # For Neumann BCs, value_spec should be traction tuple
            # value_spec can be: tuple of scalars or tuple of functions

            # Process the flexible BC to identify nodes and evaluate traction values
            nodes, traction_values, comp_list = process_flexible_bc(
                FlexibleBC(boundary_spec, value_spec, components),
                self.dim,
                self.params,
                node_positions,
            )

            # Store as (nodes, traction_values) tuple
            # Note: Unlike Dirichlet BCs, Neumann BCs don't constrain specific components
            # The traction is applied to the boundary
            self.neumann_bcs.append((nodes, traction_values))
            self.log(
                f"Added flexible Neumann BC: {len(nodes)} nodes, "
                f"traction shape={traction_values.shape}"
            )

        else:
            raise ValueError(
                f"Unknown bc_type: {bc_type}. Use 'dirichlet' or 'neumann'."
            )

    def _initialize_fields(self):
        """Reset displacement field"""
        self.u = self.space.make_field()

    def _node_positions_torch(self):
        """Return node positions as (N, dim) torch tensor on GPU (zero-copy from warp)."""
        _geo_positions = getattr(self.geo, "positions", None)
        _pos_dtype_name = getattr(
            getattr(_geo_positions, "dtype", None), "__name__", ""
        )
        if _geo_positions is not None and _pos_dtype_name in ("vec2d", "vec3d"):
            return wp.to_torch(_geo_positions).to(dtype=torch.float64)
        pos_wp = self.space.node_positions()
        return wp.to_torch(pos_wp).to(dtype=torch.float64)

    @property
    def _design_dim(self):
        return 1  # Design variable dimension (scalar field e)

    def _init_e_field(self):
        """Initialize optimization field e with params.e_init."""
        e_init = self.params.get("e_init", None)
        if e_init is None:
            e_init = 1.0
        n = self.e_space.node_count()
        if self.design_dtype == wp.float64:
            e_np = np.full(n, e_init, dtype=np.float64)
            self.e.dof_values = wp.array(e_np, dtype=wp.float64, device=self.device)
        else:
            e_np = np.full(n, e_init, dtype=np.float32)
            self.e.dof_values = wp.array(e_np, dtype=wp.float32, device=self.device)

    def _init_material_field(self):
        """Sample a VoMP grid onto mesh nodes in one batched device gather."""
        from .material_field import sample_material_artifact

        positions = self._node_positions_torch()
        sampled = sample_material_artifact(self.params.material_artifact, positions)
        material_dtype = self.dtype
        torch_dtype = torch.float64 if self.use_mixed_precision else torch.float32
        values = sampled.values.to(dtype=torch_dtype).contiguous()
        self.material_space = fem.make_polynomial_space(
            geo=self.geo, degree=1, dtype=material_dtype
        )
        self.material_field = self.material_space.make_field()
        self.material_field.dof_values = wp.from_torch(values, dtype=material_dtype)
        self._material_values_torch = sampled.values
        self._material_manifest = sampled.manifest

    def _build_e_fixed_mask(self):
        """Build mask for fixed region of optimization field e.

        Nodes where e_fixed_region(x, y[, z]) is True have their value
        frozen and gradients zeroed during optimization.
        """
        n_e = self.e_space.node_count()
        fixed_fn = self.params.get("e_fixed_region", None)
        if fixed_fn is not None and callable(fixed_fn):
            node_positions = self._node_positions_torch()
            try:
                if self.dim == 2:
                    mask = fixed_fn(node_positions[:n_e, 0], node_positions[:n_e, 1])
                else:
                    mask = fixed_fn(
                        node_positions[:n_e, 0],
                        node_positions[:n_e, 1],
                        node_positions[:n_e, 2],
                    )
                if not isinstance(mask, torch.Tensor):
                    mask = torch.tensor(mask, device=node_positions.device)
                fixed_mask = mask.bool().view(-1)[:n_e]
            except Exception:
                pos_np = node_positions[:n_e].cpu().numpy()
                mask_np = np.zeros(n_e, dtype=bool)
                for i in range(n_e):
                    pos = pos_np[i]
                    if self.dim == 2:
                        mask_np[i] = bool(fixed_fn(pos[0], pos[1]))
                    else:
                        mask_np[i] = bool(fixed_fn(pos[0], pos[1], pos[2]))
                fixed_mask = torch.from_numpy(mask_np).to(node_positions.device)
            _design_scalar = (
                self.design_dtype._wp_scalar_type_
                if hasattr(self.design_dtype, "_wp_scalar_type_")
                else self.design_dtype
            )
            _design_torch = (
                torch.float64 if _design_scalar == wp.float64 else torch.float32
            )
            _design_vec = wp.types.vector(length=self._design_dim, dtype=_design_scalar)
            e_free = (~fixed_mask).to(dtype=_design_torch).unsqueeze(-1)
            self._e_free_mask = wp.from_torch(
                e_free.contiguous(),
                dtype=_design_vec,
            )
        else:
            _design_scalar = (
                self.design_dtype._wp_scalar_type_
                if hasattr(self.design_dtype, "_wp_scalar_type_")
                else self.design_dtype
            )
            self._e_free_mask = wp.ones(
                n_e,
                dtype=wp.types.vector(length=self._design_dim, dtype=_design_scalar),
                device=self.device,
            )

    def _get_bc_mask_and_values(self):
        """Get BC mask and values as torch tensors on GPU."""
        n_nodes = self.space.node_count()
        bc_mask = torch.zeros(n_nodes, self.dim, dtype=torch.bool, device=self.device)
        bc_values = torch.zeros(
            n_nodes, self.dim, dtype=torch.float64, device=self.device
        )

        for nodes, value, components in self.dirichlet_bcs:
            if components is None:
                bc_mask[nodes, :] = True
                if isinstance(value, (int, float)):
                    bc_values[nodes, :] = value
                elif isinstance(value, torch.Tensor):
                    if value.shape[0] == nodes.shape[0]:
                        bc_values[nodes, :] = value
                    else:
                        raise ValueError(
                            f"Value tensor size mismatch: {value.shape} vs {nodes.shape[0]} nodes"
                        )
                elif isinstance(value, (tuple, list)):
                    if len(value) == self.dim:
                        bc_values[nodes, :] = torch.tensor(
                            value, dtype=torch.float64, device=self.device
                        )
                    else:
                        raise ValueError(
                            f"Value tuple length {len(value)} != dim {self.dim}"
                        )
                else:
                    bc_values[nodes, :] = value
            else:
                for comp in components:
                    bc_mask[nodes, comp] = True
                    if isinstance(value, (int, float)):
                        bc_values[nodes, comp] = value
                    elif isinstance(value, torch.Tensor):
                        if value.shape[0] == nodes.shape[0]:
                            bc_values[nodes, comp] = value[:, comp]
                        else:
                            raise ValueError(f"Value tensor size mismatch")
                    elif isinstance(value, (tuple, list)):
                        bc_values[nodes, comp] = value[comp]
                    else:
                        bc_values[nodes, comp] = value

        # Mark slave DOFs from affine constraints as constrained
        for slaves, masters, weight in self.affine_constraints:
            if slaves.shape[0] > 0:
                bc_mask[slaves.long(), :] = True

        return bc_mask, bc_values

    def _scale_dirichlet_bc_values(self, scale):
        """Write the Dirichlet values scaled by `scale` into bc_values_f32.

        In place, by one kernel on Warp's stream: the array built with the
        mesh is reused for every load and time step instead of being
        allocated again by each step().
        """
        from .fast_assembly import scale_bc_values

        full = self._bc_values_full
        out = self.bc_values_f32
        key = (full.data_ptr(), out.ptr, out.shape[0])
        views = getattr(self, "_bc_scale_views", None)
        if views is None or views[0] != key:
            _scalar = getattr(self.dtype, "_wp_scalar_type_", self.dtype)
            full_flat = wp.from_torch(full.reshape(-1), dtype=wp.float64)
            out_flat = wp.array(
                ptr=out.ptr,
                dtype=_scalar,
                shape=(out.shape[0] * self.dim,),
                device=out.device,
                copy=False,
            )
            views = (key, full_flat, out_flat)
            self._bc_scale_views = views
        scale_bc_values(views[1], float(scale), views[2], self.device)

    def _build_affine_constraint_gpu_data(self):
        """Convert affine_constraints list to GPU arrays and select kernels.

        Populates self._constraint_groups, self._all_slaves_wp, self._n_all_slaves.
        """
        self._constraint_groups = []
        all_slave_parts = []
        for slaves_t, masters_t, weight in self.affine_constraints:
            n = slaves_t.shape[0]
            if n == 0:
                continue
            k = masters_t.shape[1]
            slaves_wp = wp.from_torch(
                slaves_t.to(dtype=torch.int32).contiguous(), dtype=wp.int32
            )
            master_arrays = [
                wp.from_torch(
                    masters_t[:, col].to(dtype=torch.int32).contiguous(), dtype=wp.int32
                )
                for col in range(k)
            ]
            if k == 2:
                ek = _enforce_edge_hanging_3d
                pk = _prolongate_edge_hanging
                rk = _restrict_edge_hanging
            elif k == 4:
                ek = _enforce_face_hanging_3d
                pk = _prolongate_face_hanging
                rk = _restrict_face_hanging
            else:
                raise ValueError(f"Unsupported master count {k} in affine_constraints")
            self._constraint_groups.append(
                {
                    "n": n,
                    "k": k,
                    "weight": weight,
                    "slave": slaves_wp,
                    "masters": master_arrays,
                    "enforce_kernel": ek,
                    "prolong_kernel": pk,
                    "restrict_kernel": rk,
                }
            )
            all_slave_parts.append(slaves_t.to(dtype=torch.int32))
        if all_slave_parts:
            all_t = torch.cat(all_slave_parts)
            self._all_slaves_wp = wp.from_torch(all_t.contiguous(), dtype=wp.int32)
            self._n_all_slaves = all_t.shape[0]
        else:
            self._all_slaves_wp = None
            self._n_all_slaves = 0

    @property
    def _has_affine_constraints(self):
        """Whether affine constraints (e.g. hanging nodes) are active."""
        return len(self._constraint_groups) > 0

    def _enforce_affine_constraints(self, bc_values_f32):
        """Set u[slave] = sum(w * u[master]) and bc_vals[slave] likewise."""
        _u_scalar = (
            self.u.dof_values.dtype._wp_scalar_type_
            if hasattr(self.u.dof_values.dtype, "_wp_scalar_type_")
            else self.u.dof_values.dtype
        )
        for g in self._constraint_groups:
            inputs = (
                [self.u.dof_values, bc_values_f32, g["slave"]]
                + g["masters"]
                + [_u_scalar(g["weight"])]
            )
            _launch(
                g["enforce_kernel"], dim=g["n"], inputs=inputs, device=self.device
            )

    def _prolongate_vector(self, v):
        """C*v: set v[slave] = sum(w * v[master]) for each constraint group."""
        # Weight scalar must match v's scalar type (v may be float32 or float64).
        _v_scalar = (
            v.dtype._wp_scalar_type_
            if hasattr(v.dtype, "_wp_scalar_type_")
            else v.dtype
        )
        for g in self._constraint_groups:
            inputs = [v, g["slave"]] + g["masters"] + [_v_scalar(g["weight"])]
            _launch(
                g["prolong_kernel"], dim=g["n"], inputs=inputs, device=self.device
            )

    def _restrict_into(self, v_in, v_out):
        """C^T*v: distribute slave to masters, zero slaves. v_out pre-copied from v_in."""
        _v_scalar = (
            v_in.dtype._wp_scalar_type_
            if hasattr(v_in.dtype, "_wp_scalar_type_")
            else v_in.dtype
        )
        for g in self._constraint_groups:
            inputs = [v_in, v_out, g["slave"]] + g["masters"] + [_v_scalar(g["weight"])]
            _launch(
                g["restrict_kernel"], dim=g["n"], inputs=inputs, device=self.device
            )
        if self._all_slaves_wp is not None:
            _launch(
                _zero_slave_entries,
                dim=self._n_all_slaves,
                inputs=[v_out, self._all_slaves_wp],
                device=self.device,
            )

    # Removed unused BC projector and normal-weight helpers to reduce clutter

    # _create_bc_value_dict removed (unused)

    # Detailed debug snapshot removed to simplify logs

    def _preprocess_optimized(self, tape=None):
        """Preprocess self.e into a ready-to-use field.

        Default: identity (return self.e unchanged).
        Subclasses (e.g. TopoOpt) override to apply filtering + projection.
        When *tape* is not None, the preprocessing must be recorded so that
        gradients flow back through the chain.
        """
        return self.e

    @_prof.timed("newton_solve")
    def step(self, tape=None):
        """Perform one Newton-Raphson solve at the current self.current_load_scale.

        See ``_newton_step`` for the solve.  The per-iteration log lines are
        printed as they come but reach the log file in one write per step
        (``utils.FieldLog``), also when the step raises.
        """
        try:
            return self._newton_step(tape)
        finally:
            _flush = getattr(self.log, "flush", None)
            if _flush is not None:
                _ptok = _prof.start("newton_log")
                _flush()
                _prof.stop(_ptok)

    def _newton_step(self, tape=None):
        """The Newton loop of ``step()``.

        Can be called standalone after initialization. Updates tracking variables
        (residual_history, newton_iterations, etc.) cumulatively.

        When *tape* is not None (a wp.Tape), a single post-convergence tape pass
        records the implicit function for adjoint differentiation:
        p -> fem.integrate(stress) -> R_tape (on tape), then K assembly + solve
        (off tape, reusing existing solver branch), and tape.record_func to
        register the adjoint that maps dL/du -> dR/dp via K^{-1}.

        Raises RuntimeError if Newton solver does not converge.
        """
        mc = self._mesh_cache
        self._newton_setup(tape)
        sc = self._step_cache
        n_nodes = self.space.node_count()
        _step_residual_norm_0 = None
        step_converged = False

        # Per-iteration lines: printed now, written to the log file with the
        # rest of the step's lines (one file write per step, not per line).
        _log_iter = getattr(self.log, "defer", self.log)
        _ew_prev_residual_norm = None
        _ew_prev_eta = None
        # apply_step() evaluates the residual at the accepted updated state.
        # Carry that vector into the next Newton iteration instead of assembling
        # the identical residual again at the top of the loop.
        _cached_residual = None

        self.newton_stopped_early = False
        # Set when the step ends at the residual's precision floor
        # (_newton_at_precision_floor) instead of at relative_tol.
        self.newton_stalled_at_floor = False
        _floor_hist0 = len(self.relative_residual_history)
        # Hybrid tangent (C9): a redo repeats the current iteration with the
        # Gauss-Newton tangent after the exact one was rejected
        # (_hybrid_tangent_rejected); it re-evaluates the residual at the same
        # u but records, logs and tests nothing twice.
        self.newton_tangent_redos = 0
        _redo_gauss_newton = False
        _cg_atol_last = None
        iteration = 0
        while iteration < self.params.max_iter:
            # Feedback for the hooks below: the Newton iteration within this
            # load step, and whether this pass is the converged (tape) pass,
            # which assembles K for the adjoint but solves nothing.
            self.newton_iteration = iteration
            self.newton_converged_pass = False
            # Hook for per-iteration pre-processing (e.g., Nitsche beta recompute)
            if not _redo_gauss_newton:
                self._pre_newton_iteration(iteration)
            # Enforce constraints before residual evaluation
            if mc["has_cond"]:
                self._enforce_affine_constraints(self.bc_values_f32)
            residual_is_condensed = False
            if _cached_residual is None:
                R = self._evaluate_residual(
                    mc["domain"],
                    mc["test"],
                    lazy_entry(mc, "boundary"),
                    lazy_entry(mc, "bd_test"),
                    neumann_load=mc["neumann"],
                    body_force=mc["body"],
                )
            else:
                R, residual_is_condensed = _cached_residual
                _cached_residual = None

            # Condense RHS for affine constraints: R <- C^T * R
            # (needed for convergence check and for b = -R in solver paths)
            if mc["has_cond"] and not residual_is_condensed:
                R_raw = R
                wp.copy(src=R_raw, dest=mc["R_restrict_buf"])
                R = mc["R_restrict_buf"]
                self._restrict_into(R_raw, R)

            # GPU masked norm (single scalar transfer)
            residual_norm = masked_norm(
                R,
                self.free_mask_wp,
                n_nodes,
                self.device,
                result_buf=mc["scalar_buf"],
            )

            if _step_residual_norm_0 is None:
                if self.initial_residual is None:
                    self.initial_residual = residual_norm
                _step_residual_norm_0 = residual_norm if residual_norm > 0.0 else 1.0
                relative_residual = 1.0 if residual_norm > 0.0 else 0.0
            else:
                relative_residual = (
                    residual_norm / _step_residual_norm_0
                    if _step_residual_norm_0 > 0.0
                    else 0.0
                )

            abs_tol = self.params.get("absolute_tol", 1e-8)
            if not _redo_gauss_newton:
                _ptok = _prof.start("newton_log")
                _log_iter(
                    f"  scale={self.current_load_scale:.4f} Iter {iteration}: "
                    f"||R|| = {residual_norm:.3e}, rel = {relative_residual:.3e}"
                )
                _prof.stop(_ptok)
                self.residual_history.append(residual_norm)
                self.relative_residual_history.append(relative_residual)

            if math.isnan(residual_norm):
                raise RuntimeError(
                    f"Newton solver: NaN residual at iteration {iteration} "
                    f"(load scale {self.current_load_scale:.4f}). "
                )

            converged_now = (not _redo_gauss_newton) and iteration > 0 and (
                residual_norm < abs_tol or relative_residual < self.params.relative_tol
            )
            if not converged_now and not _redo_gauss_newton and self._newton_stop_early(
                iteration, residual_norm, relative_residual
            ):
                # Accept the current iterate as the step's answer.  The residual
                # just recorded is the one after the last update, so the final
                # residual below is that one; with a tape, the adjoint pass
                # follows as for a converged step.
                self.newton_stopped_early = True
                converged_now = True
            if not converged_now and not _redo_gauss_newton and self._newton_at_precision_floor(
                self.relative_residual_history[_floor_hist0:], R
            ):
                # relative_tol lies below what the residual's precision
                # resolves: accept the iterate (as converged) with a warning
                # instead of iterating to max_iter and raising.
                self.newton_stalled_at_floor = True
                converged_now = True
                self.log(
                    f"WARNING: Newton stalled at the precision floor at iteration "
                    f"{iteration} (load scale {self.current_load_scale:.4f}): the "
                    f"relative residual {relative_residual:.3e} has not decreased for "
                    f"{self._PRECISION_FLOOR_WINDOW} iterations near the rounding floor "
                    f"of the {_residual_precision_name(R)} residual (below sqrt(eps)), "
                    f"so relative_tol={self.params.relative_tol:.1e} is out of reach.  "
                    f"Accepting this iterate; use_mixed_precision=True gives a float64 "
                    f"residual."
                )
            if converged_now:
                step_converged = True
                self.newton_converged_pass = True
                self.newton_iterations += iteration + 1
                self.final_residual = residual_norm
                self.final_relative_residual = relative_residual
                if tape is None:
                    break
                # ---- Tape pass: re-evaluate R on tape, then fall through ----
                self._pre_tape_residual(tape)
                if mc["has_cond"]:
                    self._enforce_affine_constraints(self.bc_values_f32)
                R_tape = self._evaluate_residual(
                    mc["domain"],
                    mc["test"],
                    lazy_entry(mc, "boundary"),
                    lazy_entry(mc, "bd_test"),
                    neumann_load=mc["neumann"],
                    body_force=mc["body"],
                    tape=tape,
                )
                if mc["has_cond"]:
                    R_raw = R_tape
                    wp.copy(src=R_raw, dest=mc["R_restrict_buf"])
                    R = mc["R_restrict_buf"]
                    self._restrict_into(R_raw, R)
                else:
                    R = R_tape
                # Falls through to K/matvec assembly (for adjoint); solve is skipped.

            if _redo_gauss_newton:
                # Same residual, same Krylov tolerance as the rejected attempt.
                cg_atol = _cg_atol_last
            elif not step_converged:
                # Eisenstat-Walker adaptive CG tolerance.
                # Active for wp_cg paths (matrix-free and native assembled).
                # AMGX backends use their own fixed, backend-specific tolerance.
                uses_wp_cg = mc["solver_type"] != "cg" or mc["cg_backend"] == "native"
                ew_enabled = bool(self.params.get("ew_enabled", True))
                if ew_enabled and uses_wp_cg:
                    ew_eta_max = float(self.params.get("ew_eta_max", 0.9))
                    if (
                        _ew_prev_residual_norm is not None
                        and _ew_prev_residual_norm > 0.0
                    ):
                        ew_gamma = float(self.params.get("ew_gamma", 0.9))
                        ew_alpha = float(self.params.get("ew_alpha", 1.618))
                        eta = (
                            ew_gamma
                            * (residual_norm / _ew_prev_residual_norm) ** ew_alpha
                        )
                        if _ew_prev_eta is not None:
                            eta = max(eta, ew_gamma * _ew_prev_eta**ew_alpha)
                        eta = min(eta, ew_eta_max)
                        _ew_prev_eta = eta
                    else:
                        eta = ew_eta_max
                        _ew_prev_eta = eta
                    _ew_prev_residual_norm = residual_norm
                    rel_tol = float(self.params.relative_tol)
                    eta = min(
                        eta,
                        max(
                            rel_tol * relative_residual,
                            abs_tol / max(residual_norm, 1e-30),
                        ),
                    )
                    cg_atol = eta * residual_norm
                    _ptok = _prof.start("newton_log")
                    _log_iter(f"  EW: eta = {eta:.3e}, atol = {cg_atol:.3e}")
                    _prof.stop(_ptok)
                else:
                    cg_atol = None
            else:
                cg_atol = None
            _cg_atol_last = cg_atol

            # Hybrid Nitsche tangent (C9), the one place the choice is made:
            # Gauss-Newton (no d2P term, SPD) on each load step's first update
            # and on a redo, the exact Hessian otherwise -- always on the
            # converged (tape) pass, whose K the adjoint reuses.  Read by
            # NitscheNeoHookean._add_to_tangent; the energy section of the
            # nitsche_rules docstring has the evidence and why the exact
            # tangent alone fails (indefinite at a Dirichlet gap of order h).
            self._tangent_skip_d2P = (not step_converged) and (
                iteration == 0 or _redo_gauss_newton
            )
            _can_redo = (
                not self._tangent_skip_d2P
                and mc["solver_type"] == "cg"
                and self._hybrid_nitsche_tangent()
            )

            if mc["solver_type"] == "matrix_free_cg":
                tangent_int = self._tangent_integrand

                # Define matvec closure (needed by adjoint even when converged)
                def matvec(x, y, z, alpha, beta):
                    _x_scalar = getattr(x.dtype, "_wp_scalar_type_", x.dtype)
                    alpha = _x_scalar(alpha)
                    beta = _x_scalar(beta)
                    if mc["has_cond"]:
                        wp.copy(src=x, dest=mc["x_masked_buf"])
                        self._prolongate_vector(mc["x_masked_buf"])
                    else:
                        # Mask constrained DOFs (float64)
                        _launch(
                            _copy_masked,
                            dim=n_nodes,
                            inputs=[
                                x,
                                mc["x_masked_buf"],
                                self.free_mask_wp,
                            ],
                            device=self.device,
                        )
                    # Cast float64 -> float32 into scratch field
                    wp.utils.array_cast(
                        in_array=mc["x_masked_buf"],
                        out_array=mc["du_scratch"].dof_values,
                    )
                    # JVP: du is now the seed of CG instead of trial function
                    mc["Kx_buf"].zero_()
                    _mf_values = {
                        "mu": self._integrand_scalar_dtype(self.mu),
                        "kappa": self._integrand_scalar_dtype(self.kappa),
                    }
                    _mf_values.update(self._extra_integrate_values())
                    _mf_kwargs = dict(
                        fields={
                            "u": self.u,
                            "du": mc["du_scratch"],
                            "v": mc["test"],
                            "e": self._current_preprocessed_e,
                            **({"material": self.material_field}
                               if self._has_spatial_material else {}),
                        },
                        values=_mf_values,
                        output=mc["Kx_buf"],
                        temporary_store=mc["tmp_store"],
                        accumulate_dtype=(
                            wp.float64 if self.use_mixed_precision else wp.float32
                        ),
                    )
                    _mf_kwargs.update(self._extra_integrate_kwargs())
                    fem.integrate(tangent_int, **_mf_kwargs)
                    if mc["has_cond"]:
                        wp.copy(src=mc["Kx_buf"], dest=mc["cond_buf_a"])
                        self._restrict_into(mc["Kx_buf"], mc["cond_buf_a"])
                        _launch(
                            _matvec_bc_combine,
                            dim=n_nodes,
                            inputs=[
                                mc["cond_buf_a"],
                                x,
                                y,
                                z,
                                self.free_mask_wp,
                                self.bc_mask_wp,
                                alpha,
                                beta,
                            ],
                            device=self.device,
                        )
                    else:
                        # BC combine: free -> Kx, constrained -> identity
                        _launch(
                            _matvec_bc_combine,
                            dim=n_nodes,
                            inputs=[
                                mc["Kx_buf"],
                                x,
                                y,
                                z,
                                self.free_mask_wp,
                                self.bc_mask_wp,
                                alpha,
                                beta,
                            ],
                            device=self.device,
                        )

                if not step_converged:
                    b = -R
                    try:
                        wp.copy(src=b, dest=mc["b_fixed_buf"])
                        b_fixed = mc["b_fixed_buf"]
                        _launch(
                            _mask_inplace,
                            dim=n_nodes,
                            inputs=[b_fixed, self.free_mask_wp],
                            device=self.device,
                        )

                        du = solve_linear_system(
                            K=None,
                            b=b_fixed,
                            method="cg",
                            cg_atol=cg_atol,
                            device=self.device,
                            dim=self.dim,
                            mv_routine=matvec,
                            _cache=sc["solve_cache"],
                            x0=self._masked_initial_guess(iteration),
                        )
                    except Exception as e:
                        self.log(
                            f"ERROR: Matrix-free CG failed at iteration {iteration}: {e}"
                        )
                        from .gmg import is_gpu_error

                        if is_gpu_error(e):
                            raise
                        raise RuntimeError(
                            f"Matrix-free CG failed at Newton iteration {iteration}: {e}"
                        )

            else:
                # Assembled path: tangent matrix → AMGX full solve
                b = -R
                K = self._assemble_tangent()
                _ptok = _prof.start("projection")
                _launch(
                    _mask_inplace,
                    dim=n_nodes,
                    inputs=[b, self.free_mask_wp],
                    device=self.device,
                )
                _prof.stop(_ptok)
                if self.params.get("debug_dump_linear_system", False):
                    from .diagnostics import dump_linear_system

                    dump_linear_system(self, K, b, iteration, tape_pass=step_converged)

                if mc["cg_backend"] == "gmg" and not step_converged:
                    # New tangent values for the multigrid hierarchy.  The tape
                    # pass defers this to the adjoint solve (if one happens).
                    from . import gmg

                    _ptok = _prof.start("gmg_update")
                    gmg.update(self._gmg_cache(), K)
                    _prof.stop(_ptok)

                if not step_converged:
                    try:
                        solve_cache = sc["solve_cache"]
                        if mc["cg_backend"] == "gmg":
                            solve_cache = self._gmg_cache()
                        elif mc["cg_backend"] in {"amgx", "jaxamg"}:
                            from .jax_amg_solver import resolve_amgx_backend

                            if resolve_amgx_backend(mc["cg_backend"]) == "jaxamg":
                                solve_cache = mc["jaxamg_solve_cache"]
                        du = solve_linear_system(
                            K,
                            b,
                            method="cg",
                            cg_atol=cg_atol,
                            device=self.device,
                            dim=self.dim,
                            cg_backend=mc["cg_backend"],
                            _cache=solve_cache,
                            amgx_rebuild_every_iter=bool(
                                self.params.get("amgx_rebuild_every_iter", False)
                            ),
                            use_mixed_precision=self.use_mixed_precision,
                            scale_system_to_unit_diagonal=self.params.get(
                                "scale_system_to_unit_diagonal", False
                            ),
                            jaxamg_max_iters=self.params.get("jaxamg_max_iters", None),
                            x0=self._masked_initial_guess(iteration),
                        )
                    except Exception as e:
                        from .gmg import is_gpu_error

                        if is_gpu_error(e):
                            # Out of memory or a CUDA error: a redo with the
                            # Gauss-Newton tangent would meet it again (or a
                            # broken context), so end with the original error.
                            self.log(
                                f"ERROR: Linear solver failed at iteration {iteration}: {e}"
                            )
                            raise
                        if _can_redo:
                            _redo_gauss_newton = True
                            _cached_residual = None
                            self._hybrid_tangent_rejected(
                                iteration, f"linear solve failed: {e}", _log_iter
                            )
                            continue
                        self.log(
                            f"ERROR: Linear solver failed at iteration {iteration}: {e}"
                        )
                        raise RuntimeError(
                            f"Linear solver failed at Newton iteration {iteration}: {e}"
                        )

            # Recover slave du from master updates (C * du)
            if not step_converged and mc["has_cond"]:
                self._prolongate_vector(du)

            # ---- Tape: register adjoint and exit loop ----
            if step_converged:
                vecd_type = self.dtype
                free_mask = self.dirichlet_free_mask_wp
                u_dof = self.u.dof_values
                solve_cache = sc["solve_cache"]
                device = self.device
                dim = self.dim
                use_mixed_precision = self.use_mixed_precision

                # Build adjoint solver closure (captures K or matvec from above)
                if mc["solver_type"] == "matrix_free_cg":
                    _adj_matvec = matvec  # defined in solver branch above

                    def _adjoint_solve(b):
                        return solve_linear_system(
                            K=None,
                            b=b,
                            method="cg",
                            device=device,
                            dim=dim,
                            mv_routine=_adj_matvec,
                            _cache=solve_cache,
                        )

                else:
                    # The converged pass assembles with the exact tangent
                    # (_tangent_skip_d2P is False there), so the adjoint
                    # solves with dR/du and the gradient is exact.
                    _adj_K = K  # defined in solver branch above
                    # GMG keeps its hierarchy in the per-mesh cache, not in the
                    # per-step solve cache: hand it to the adjoint explicitly,
                    # with the tape pass's values loaded on first use.
                    _adj_cache = solve_cache
                    _adj_gmg = None
                    if mc["cg_backend"] == "gmg":
                        _adj_gmg = self._gmg_cache()
                        _adj_cache = _adj_gmg
                        _adj_gmg["adjoint_values_of"] = None

                    def _adjoint_solve(b):
                        self.log(f"Solving adjoint system")
                        if _adj_gmg is not None and (
                            _adj_gmg.get("adjoint_values_of") is None
                            or _adj_gmg.get("values_of") != _adj_gmg["adjoint_values_of"]
                        ):
                            from . import gmg

                            gmg.update(_adj_gmg, _adj_K)
                            _adj_gmg["adjoint_values_of"] = _adj_gmg.get("values_of")
                        return solve_linear_system(
                            _adj_K,
                            b,
                            method="cg",
                            device=device,
                            dim=dim,
                            cg_backend=mc["cg_backend"],
                            _cache=_adj_cache,
                            use_mixed_precision=use_mixed_precision,
                            scale_system_to_unit_diagonal=self.params.get(
                                "scale_system_to_unit_diagonal", False
                            ),
                            jaxamg_max_iters=self.params.get("jaxamg_max_iters", None),
                        )

                def adjoint_fn():
                    nn = n_nodes
                    # 1) Cast dL/du to solver scalar type
                    adj_b = wp.zeros(nn, dtype=vecd_type, device=device)
                    wp.utils.array_cast(in_array=u_dof.grad, out_array=adj_b)
                    # 2) Negate: solve K·x = -(dL/du) so x = -λ = R.grad
                    _launch(
                        _scale_inplace,
                        dim=nn,
                        inputs=[
                            adj_b,
                            getattr(vecd_type, "_wp_scalar_type_", wp.float32)(-1.0),
                        ],
                        device=device,
                    )
                    # 3) Condense RHS (mirrors forward restrict)
                    if mc["has_cond"]:
                        adj_b_raw = adj_b
                        adj_b = wp.zeros(nn, dtype=vecd_type, device=device)
                        wp.copy(src=adj_b_raw, dest=adj_b)
                        self._restrict_into(adj_b_raw, adj_b)
                    # 4) Mask Dirichlet BCs only (NOT hanging nodes)
                    _launch(
                        _mask_inplace,
                        dim=nn,
                        inputs=[adj_b, free_mask],
                        device=device,
                    )
                    # 5) Solve adjoint system
                    lam = _adjoint_solve(adj_b)
                    # 6) Prolongate (mirrors forward)
                    if mc["has_cond"]:
                        self._prolongate_vector(lam)
                    # 7) Write to R_tape.grad (cast if lam dtype differs, e.g. f64→f32)
                    wp.utils.array_cast(in_array=lam, out_array=R_tape.grad)
                    # 8) Mask Dirichlet in R_tape.grad
                    _launch(
                        _mask_inplace,
                        dim=nn,
                        inputs=[R_tape.grad, free_mask],
                        device=device,
                    )
                    # 9) Zero u.grad (u is implicit, not an input)
                    u_dof.grad.zero_()

                self._tape_residual = R_tape
                tape.record_func(adjoint_fn, arrays=[R_tape, self.u.dof_values])
                break

            mc["scalar_buf"].zero_()
            if not check_finite(du, n_nodes, self.device, result_buf=mc["scalar_buf"]):
                if _can_redo:
                    _redo_gauss_newton = True
                    _cached_residual = None
                    self._hybrid_tangent_rejected(
                        iteration, "linear solve gave NaN/Inf", _log_iter
                    )
                    continue
                self.log(
                    f"ERROR: Linear solver produced NaN/Inf at iteration {iteration}"
                )
                raise RuntimeError(
                    f"Linear solver produced invalid solution at iteration {iteration}. "
                    f"Check for singular matrix or ill-conditioning."
                )

            # Damping (GPU, single scalar transfer for max norm)
            damping_limit = float(self.params.get("update_damping_limit", 0.0))
            if damping_limit > 0.0:
                max_du = max_node_norm(
                    du, n_nodes, self.device, result_buf=mc["scalar_buf"]
                )
                if max_du > damping_limit and max_du > 0.0:
                    scale = damping_limit / max_du
                    if self.params.get("debug_line_search", False):
                        self.log(
                            f"    damping update: max ||du||={max_du:.3e}, applying scale {scale:.3e}"
                        )
                    _du_scalar = (
                        du.dtype._wp_scalar_type_
                        if hasattr(du.dtype, "_wp_scalar_type_")
                        else du.dtype
                    )
                    _launch(
                        _scale_inplace,
                        dim=n_nodes,
                        inputs=[du, _du_scalar(scale)],
                        device=self.device,
                    )

            # Cast solver dtype → float32 for field update (stays on GPU)
            _array_cast(du, mc["du_update"])

            # Negative curvature of the exact tangent.  Neither backend reports
            # it: JAX-AMG/AMGX PCG returns only a status and Warp's CG only an
            # iteration count and residual.  The test used instead is the
            # descent condition -R.du > 0 (b = -R on the free DOFs), one dot
            # product: K_GN is SPD, so its update always passes, and an update
            # that fails it proves K^-1 is not positive on R, i.e. K is
            # indefinite there.  A failed solve, a NaN update or a line search
            # that cannot reduce its merit (below) also count as rejection.
            if _can_redo and self._residual_is_energy_gradient():
                from .fast_assembly import masked_dot

                if not masked_dot(
                    b, mc["du_update"], self.free_mask_wp, self.device,
                    result_buf=mc["scalar_buf"],
                ) > 0.0:
                    _redo_gauss_newton = True
                    _cached_residual = None
                    self._hybrid_tangent_rejected(
                        iteration, "not a descent direction (negative curvature)",
                        _log_iter,
                    )
                    continue

            debug_fn = self.log if self.params.get("debug_line_search", False) else None

            def move_step(alpha_trial):
                _array_axpy(
                    x=mc["du_update"],
                    y=self.u.dof_values,
                    alpha=alpha_trial,
                )
                if mc["has_cond"]:
                    self._enforce_affine_constraints(self.bc_values_f32)

            def apply_step(alpha_trial):
                move_step(alpha_trial)
                return evaluate_step()

            def evaluate_step():
                nonlocal _cached_residual
                R_trial = self._evaluate_residual(
                    mc["domain"],
                    mc["test"],
                    lazy_entry(mc, "boundary"),
                    lazy_entry(mc, "bd_test"),
                    neumann_load=mc["neumann"],
                    body_force=mc["body"],
                )
                if mc["has_cond"]:
                    R_trial_raw = R_trial
                    wp.copy(
                        src=R_trial_raw,
                        dest=mc["R_restrict_buf"],
                    )
                    R_trial = mc["R_restrict_buf"]
                    self._restrict_into(R_trial_raw, R_trial)
                    _cached_residual = (R_trial, True)
                else:
                    _cached_residual = (R_trial, False)
                # GPU masked norm (single scalar transfer)
                residual_trial = masked_norm(
                    R_trial,
                    self.free_mask_wp,
                    n_nodes,
                    self.device,
                    result_buf=mc["scalar_buf"],
                )
                relative_trial = (
                    residual_trial / _step_residual_norm_0
                    if _step_residual_norm_0 > 0.0
                    else residual_trial
                )
                return residual_trial, relative_trial

            def revert_step(alpha_trial):
                _array_axpy(
                    x=mc["du_update"],
                    y=self.u.dof_values,
                    alpha=-alpha_trial,
                )
                if mc["has_cond"]:
                    self._enforce_affine_constraints(self.bc_values_f32)

            (
                accepted,
                residual_after_step,
                relative_after_step,
                alpha_used,
            ) = self._line_search(
                NewtonLineSearch(
                    residual_norm=residual_norm,
                    relative_residual=relative_residual,
                    abs_tol=abs_tol,
                    residual_norm_0=_step_residual_norm_0,
                    R=R,
                    du=mc["du_update"],
                    apply=apply_step,
                    revert=revert_step,
                    move=move_step,
                    evaluate=evaluate_step,
                    debug_log=debug_fn,
                    can_redo=_can_redo,
                )
            )
            if not accepted:
                if _can_redo:
                    # The line search left u where the iteration started.
                    _redo_gauss_newton = True
                    _cached_residual = None
                    self._hybrid_tangent_rejected(
                        iteration, "line search failed", _log_iter
                    )
                    continue
                raise RuntimeError(
                    "Line search failed to reduce residual; Newton step rejected."
                )
            residual_norm = residual_after_step
            relative_residual = relative_after_step

            self.line_search_alphas.append(float(alpha_used))
            _redo_gauss_newton = False
            iteration += 1

        if not step_converged:
            raise RuntimeError(
                f"Newton solver did not converge in {self.params.max_iter} iterations. "
                f"Final residual: {residual_norm:.3e}"
            )

        _k_solved = mc.get("K_solved")
        self._last_K = mc["K"] if _k_solved is None else _k_solved

        # Snapshot mutable GPU arrays immediately after Newton convergence,
        # for a save() that follows a tape.backward().  At this point the GPU
        # has no pending work beyond the forward solve; each .numpy() call
        # here is a ~1 ms device-to-host copy, vs ~730 ms if deferred to
        # save() where they would sync the entire constraint backward pass
        # (tape replay of hundreds of Helmholtz CG kernel launches).  Without
        # a tape no backward pass sits between this step and a save(), whose
        # own .numpy() then waits for nothing, so the copies (three host
        # transfers per step, each a device synchronisation) are skipped.
        _ptok = _prof.start("step_snapshot")
        if tape is not None:
            self._u_snapshot_np = self.u.dof_values.numpy().copy()
            self._e_snapshot_np = self.e.dof_values.numpy().copy()
            _pre = getattr(self, "_current_preprocessed_e", None)
            if _pre is not None and _pre is not self.e:
                self._pre_snapshot_np = _pre.dof_values.numpy().copy()
            else:
                self._pre_snapshot_np = None
        else:
            # Drop any older snapshot: save() must not show a previous state.
            self._u_snapshot_np = None
            self._e_snapshot_np = None
            self._pre_snapshot_np = None
        _prof.stop(_ptok)

    def _newton_setup(self, tape=None):
        """Per-solve setup of ``step()``: the step's solve caches, the
        preprocessed design field, the load-scaled Dirichlet values applied to
        u and the affine (hanging-node) constraints enforced.  A subclass that
        drives its own Newton loop calls it once per step, before its first
        ``_assemble_tangent``."""
        mc = self._mesh_cache
        _ptok_setup = _prof.start("step_setup")
        if "step_solve_cache" not in mc:
            # A mesh cache built before these keys existed (or by hand).
            mc["step_solve_cache"] = {}
            mc["tangent_tmp_store"] = fem.TemporaryStore()
        # Once-per-step requests that a fresh per-step dict used to drop:
        # pyamgx rebuilds its hierarchy on a step's first solve ("amgx_fresh"
        # absent), and a JAX-AMG rebuild request raised by a slow solve here
        # applies within the step only.
        mc["step_solve_cache"].pop("amgx_fresh", None)
        mc["step_solve_cache"].pop("jaxamg_force_rebuild", None)
        self._step_cache = {
            "solve_cache": mc["step_solve_cache"],
            "tangent_tmp_store": mc["tangent_tmp_store"],
        }

        if tape is not None:
            self.u.dof_values.requires_grad = True
            self.e.dof_values.requires_grad = True

        # Preprocess optimization field (identity by default; filtering+projection in TopoOpt)
        self._current_preprocessed_e = self._preprocess_optimized(tape=tape)

        # Scale Dirichlet BCs by current load
        self._scale_dirichlet_bc_values(self.current_load_scale)

        _launch(
            _apply_bc_to_field,
            dim=self.space.node_count(),
            inputs=[
                self.u.dof_values,
                self.bc_values_f32,
                self.free_mask_f32,
                self.bc_mask_f32,
            ],
            device=self.device,
        )
        if mc["has_cond"]:
            self._enforce_affine_constraints(self.bc_values_f32)
        _prof.stop(_ptok_setup)

    def _assemble_tangent(self):
        """The assembled path's tangent at the current u: the element tangent
        (values-only or ``fem.integrate``, into the hanging-node pattern when it
        differs), ``_add_to_tangent``, ``_add_diagonal_tangent`` and
        ``_finish_tangent``, then condensed (Cᵀ K C) and Dirichlet-projected.
        Returns the matrix ``step()`` solves (also kept as ``K_solved``).
        Reads ``_tangent_skip_d2P`` and the step's ``_step_cache``
        (``_newton_setup``); used by ``step()``, and by a subclass that drives
        its own Newton loop.
        """
        mc = self._mesh_cache
        sc = self._step_cache
        tangent_int = self._tangent_integrand

        # Warp propagates geometry precision through dispatch assembly.
        _k_integrate_kwargs = {
            "accumulate_dtype": self._tangent_accumulate_dtype(),
            "output_dtype": self._tangent_accumulate_dtype(),
            "quadrature": self._default_quadrature(),
            # Keep exact-zero blocks: the scatter mapping into
            # K_extended assumes K's pattern never changes on a mesh.
            "bsr_options": {"prune_numerical_zeros": False},
        }

        # Build common tangent integrate kwargs with extra values
        _sd = self._integrand_scalar_dtype
        _tangent_values = {"mu": _sd(self.mu), "kappa": _sd(self.kappa)}
        _tangent_values.update(self._extra_integrate_values())
        _tangent_fields = {
            "u": self.u,
            "du": mc["trial"],
            "v": mc["test"],
            "e": self._current_preprocessed_e,
        }
        if self._has_spatial_material:
            _tangent_fields["material"] = self.material_field
        _tangent_common = dict(
            fields=_tangent_fields,
            values=_tangent_values,
            temporary_store=sc["tangent_tmp_store"],
            **_k_integrate_kwargs,
        )
        _tangent_common.update(self._extra_integrate_kwargs())

        _ptok = _prof.start("tangent_assembly")
        # Values-only assembly (core/fast_assembly.py) for the supported
        # configurations (the Nitsche hex field, the plain neo-Hookean
        # field on P1 tets): writes the tangent straight into the fixed
        # pattern, with this iteration's hybrid-tangent choice (C9).
        # None -> fem.integrate below.
        from .fast_assembly import values_only_tangent

        _vo_tangent = values_only_tangent(self)
        if _vo_tangent is not None:
            K = _vo_tangent.assemble(self, skip_d2P=self._tangent_skip_d2P)
        elif mc["K_extended"] is not None and mc["extended_differs"]:
            # (The hanging-node extension, or a pattern grown by
            # _finish_tangent.)
            # Subsequent iterations: assemble into original K,
            # then scatter values into the extended BSR.
            mc["K"].values.zero_()
            K_std = fem.integrate(
                tangent_int,
                output=mc["K"],
                **_tangent_common,
            )
            mc["K"] = K_std
            K_std = self._post_tangent_assembly(K_std)
            from .condensation import scatter_to_extended

            scatter_to_extended(
                K_std,
                mc["K_extended"],
                mc["scatter_mapping"],
                mc["actual_nnz_std"],
                self.device,
            )
            K = mc["K_extended"]
        else:
            # First iteration (or no extension needed)
            if mc["K"] is not None:
                mc["K"].values.zero_()
            K = fem.integrate(
                tangent_int,
                output=mc["K"],
                **_tangent_common,
            )
            mc["K"] = K
            K = self._post_tangent_assembly(K)

            if mc["has_cond"] and mc["K_extended"] is None:
                _block_type = K.values.dtype
                from .condensation import extend_bsr_pattern

                (
                    mc["K_extended"],
                    mc["scatter_mapping"],
                    mc["actual_nnz_std"],
                ) = extend_bsr_pattern(
                    K,
                    self._constraint_groups,
                    _block_type,
                    self.device,
                )
                mc["extended_differs"] = mc["scatter_mapping"] is not None
                if mc["extended_differs"]:
                    K = mc["K_extended"]

        _prof.stop(_ptok)
        # Hook for auxiliary tangent contributions (e.g. Nitsche boundary)
        if _vo_tangent is None:
            self._add_to_tangent(K)
        self._add_diagonal_tangent(K)
        K = self._finish_tangent(K)

        if mc["has_cond"]:
            from .condensation import condense_bsr_inplace

            condense_bsr_inplace(K, self._constraint_groups, self.device)

        # K and projector must share scalar type. b is float64 —
        # project_linear_system would call bsr_mv(K, b_f64) → type mismatch
        # if K is float32. Split into matrix projection and manual RHS masking.
        _ptok = _prof.start("projection")
        fem.normalize_dirichlet_projector(self.bd_matrix)
        # Same result as fem.project_system_matrix, written per block on
        # K's fixed pattern instead of rebuilding it (core/fast_assembly.py).
        from .fast_assembly import project_system_matrix_values_only

        project_system_matrix_values_only(K, self.bd_matrix, mc)
        # The matrix actually solved (K_extended when the hanging-node
        # pattern differs; mc["K"] then only holds the standard pattern).
        mc["K_solved"] = K
        _prof.stop(_ptok)
        return K

    def forward(self, tape=None, on_load_step=None):
        """Solve nonlinear elasticity problem using Newton-Raphson with load stepping.

        Thin wrapper that resets tracking variables, iterates through load steps
        setting current_load_scale, and calls step() for each.

        When *tape* is not None, it is passed to the **last** load step only,
        recording the implicit function for adjoint differentiation.

        *on_load_step*, when given, is called as ``(index, total)`` after each
        step has converged.  A ramp otherwise leaves nothing behind but its end
        state, so there is no way to look at how the part got there.
        """
        self.log("Initializing forward solve")

        load_steps = max(1, int(self.params.get("load_steps", 1)))

        # Reset all tracking variables
        self.residual_history = []
        self.relative_residual_history = []
        self.newton_iterations = 0
        self.initial_residual = None
        self.final_residual = None
        self.final_relative_residual = None
        self.line_search_alphas = []
        self.current_load_scale = 1.0

        try:
            for load_step_idx in range(load_steps):
                self.current_load_scale = float(load_step_idx + 1) / float(load_steps)
                if load_steps > 1:
                    self.log(
                        f"===== Load step {load_step_idx + 1}/{load_steps}: "
                        f"scale={self.current_load_scale:.6f} ====="
                    )
                step_tape = tape if (load_step_idx == load_steps - 1) else None
                self.step(tape=step_tape)
                if on_load_step is not None:
                    on_load_step(load_step_idx, load_steps)
        finally:
            # Outside a ramp the load is whole, so a run that stops partway does
            # not leave a later solve quietly under-loaded.
            self.current_load_scale = 1.0

        mc = self._mesh_cache
        _k_solved = mc.get("K_solved")
        self._last_K = mc["K"] if _k_solved is None else _k_solved
        return

    def _normalized_scalar(self, value, name):
        if getattr(self, "_initial_objective_values", None) is None:
            self._initial_objective_values = {}
        if name not in self._initial_objective_values.keys():
            # Evaluate as a Python float so the division is NOT recorded on
            # the tape.  Computing  scale = 1.0 / value  on tape
            # creates  normalized = value * (1/value)  ≡ 1,  whose derivative
            # w.r.t. value is identically 0 — killing the objective gradient
            # at iteration 0.
            val = float(value.numpy()[0])
            self._initial_objective_values[name] = wp.array(
                [1.0 / val],
                dtype=value.dtype,
                device=value.device,
                requires_grad=False,
            )
        normalized_scalar = value * self._initial_objective_values[name]
        return normalized_scalar

    def optimize(self):
        """Run multi-iteration optimization loop.

        Supports two optimizer backends controlled by
        ``self.params.get("optimizer", "mma")``:

        - ``"mma"`` (default): GCMMA / CCSA-MMA with explicit constraints.
        - ``"gd"``: Gradient descent for unconstrained problems where
          constraints are baked into the objective as soft penalties.

        Each iteration: J and dJ/de (``_evaluate_design``: forward solve with
        tape -> objective + backward) -> [constraint eval + backward (MMA
        only)] -> update (``_gd_update`` + ``_post_optimizer_step``,
        or the MMA step) -> clamp.

        Convergence criteria (both backends):
        - Skip checking in the first 20 iterations.
        - Skip when relative reduction is increasing.
        - Converge when relative reduction < tol for last 2 iterations.
        - Converge if >500 iters with no improvement in last 50.
        """
        optimizer_type = self.params.get("optimizer", "mma")
        lo, hi = self._bounds()
        max_iters = int(self.params.get("max_optimize_iters", 1000))
        rel_tol = float(self.params.get("optimize_relative_tol", 1e-4))
        n_e = self.e_space.node_count()
        save_freq = int(self.params.get("output_per_optimize_step", 1))

        if optimizer_type == "gd":
            self.log("Using gradient descent optimizer (unconstrained)")
            gd_lr = wp.float64(self.params.get("gd_lr", 1e-3))
            gd_lr_auto = self._gd_lr_auto_setup()
        else:
            from .mma_solver import CCSAMMASolver

            constraint_fns = self._constraints()
            n_constraints = len(constraint_fns)

            gcmma_enabled = bool(self.params.get("gcmma_enabled", True))
            max_inner = int(self.params.get("gcmma_max_inner", 15))

            mma = CCSAMMASolver(
                n_vars=n_e,
                n_constraints=n_constraints,
                xmin=lo,
                xmax=hi,
                move_limit=float(self.params.get("mma_move_limit", 0.2)),
                rel_tolerance=rel_tol,
                max_inner=max_inner,
                device=self.device,
                dtype=wp.float64 if self.use_mixed_precision else wp.float32,
                gpu_dual=bool(self.params.get("mma_gpu_dual", False)),
            )

            # Build eval_func callback for GCMMA conservatism loop
            if gcmma_enabled:
                e_backup = wp.zeros_like(self.e.dof_values)
                u_backup = wp.zeros_like(self.u.dof_values)

                def eval_func(x_trial):
                    wp.copy(src=self.e.dof_values, dest=e_backup)
                    wp.copy(src=self.u.dof_values, dest=u_backup)

                    wp.copy(src=x_trial, dest=self.e.dof_values)
                    try:
                        self.step(tape=None)
                    except RuntimeError:
                        wp.copy(src=e_backup, dest=self.e.dof_values)
                        wp.copy(src=u_backup, dest=self.u.dof_values)
                        return float("inf"), [float("inf")] * n_constraints

                    obj_val = float(self._objective_function(None).numpy()[0])
                    c_vals = [float(cfn(None).numpy()[0]) for cfn in constraint_fns]

                    self.log(
                        f"    GCMMA eval_func: obj={obj_val:.6e}, "
                        f"constraints={[f'{v:.3e}' for v in c_vals]}"
                    )

                    wp.copy(src=e_backup, dest=self.e.dof_values)
                    wp.copy(src=u_backup, dest=self.u.dof_values)
                    return obj_val, c_vals

            else:
                eval_func = None

        obj_history = []
        best_obj = float("inf")
        best_obj_iter = 0

        # Where the loop has got to, for a caller handed an exception: the
        # iteration in progress, and whether its own solve failed -- in which
        # case the save below writes that failed state as the newest output.
        # The workflow (run_forward) reads these to keep its viewer on the last
        # iteration that solved; nothing in the loop depends on them.
        self._optimize_iteration = None
        self._optimize_failed_iteration = None
        # The size of each gradient-descent step, for the same caller: the
        # largest |dJ/ds| over the free design nodes (the masked gradient the
        # step is taken along) and gd_lr times it, the largest nodal SDF move.
        # run_forward sizes the learning rate it recommends after a failure
        # from these.  Bookkeeping only; the step itself is unchanged.
        self._optimize_steps = []
        # What gd_lr_auto chose at each update (None while off, or before its
        # first update): see _gd_lr_auto_choose.  Read by run_forward for its
        # status file.
        self._gd_lr_auto = None
        for it in range(max_iters):
            self._optimize_iteration = it
            self.log(f"===== Optimization Iteration {it} =====")
            # 1-3. J and dJ/de for the current design (forward + tape +
            # backward by default; see _evaluate_design).
            obj_val, tape = self._evaluate_design(it)
            # Refresh node counts AFTER the evaluation in case a deferred
            # remesh swapped in a different-sized mesh at its start
            # (e.g. ShapeOptTrimmed adaptive remeshing).
            # No-op for fixed-topology subclasses.
            n_e = self.e_space.node_count()
            obj_grad = wp.clone(self.e.dof_values.grad)

            if optimizer_type == "gd":
                gd_lr = self._gd_update(it, obj_grad, gd_lr, gd_lr_auto)
                self._post_optimizer_step(it)
            else:
                # MMA path: also backward for constraints
                if constraint_fns and tape is None:
                    raise ValueError(
                        "optimizer='mma' records its constraints on the tape of "
                        "the design evaluation; this evaluation returned none")
                c_vals = []
                c_grads = []
                for i, c_fn in enumerate(constraint_fns):
                    tape.zero()
                    self.e.dof_values.grad.zero_()
                    self.log(f"Backward for constraint {i}")
                    with tape:
                        c_val = c_fn(tape)
                    tape.backward(loss=c_val)
                    c_vals.append(float(c_val.numpy()[0]))
                    c_grads.append(wp.clone(self.e.dof_values.grad))

                # Mask gradients by _e_free_mask
                self._mask_design_gradient(obj_grad)
                for cg in c_grads:
                    self._mask_design_gradient(cg)

                # MMA step
                self.log("Performing MMA step")
                x_new = mma.step(
                    x=self.e.dof_values,
                    f0=obj_val,
                    grad_f0=obj_grad,
                    f_i=c_vals if c_vals else None,
                    grad_f_i=c_grads if c_grads else None,
                    eval_func=eval_func,
                )
                wp.copy(src=x_new, dest=self.e.dof_values)

            # 5. Clamp by bounds
            _bounds_dtype = (
                wp.float64 if self.design_dtype == wp.float64 else wp.float32
            )
            _launch(
                _clamp_inplace,
                dim=n_e,
                inputs=[self.e.dof_values, _bounds_dtype(lo), _bounds_dtype(hi)],
                device=self.device,
            )

            # 6. Save if requested
            if save_freq > 0 and it % save_freq == 0:
                self.log("Start saving outputs")
                self.save(time=it)

            # 7. Convergence check
            obj_history.append(obj_val)
            if obj_val < best_obj:
                best_obj = obj_val
                best_obj_iter = it

            if optimizer_type == "mma":
                c_str = ", ".join(f"{v:.3e}" for v in c_vals) if c_vals else "none"
            else:
                c_str = "none (gd)"

            verdict = self._check_convergence(
                it,
                obj_history,
                best_obj_iter,
                rel_tol,
                constraint_str=c_str,
            )
            if verdict == "skip":
                continue
            if verdict == "converged":
                break
        else:
            self.log(f"  Did not converge in {max_iters} iterations")

        self.finalize()

        self._optimize_history = obj_history

    @staticmethod
    def _make_stress_integrand(n: int, scalar_dtype=wp.float32,
                               spatial_material: bool = False):
        raise NotImplementedError()

    @staticmethod
    def _make_tangent_integrand(n: int, scalar_dtype=wp.float32,
                                spatial_material: bool = False):
        raise NotImplementedError()

    @staticmethod
    def _make_body_force_integrand(
        n: int, B_vals: tuple[float, ...], scalar_dtype=wp.float32,
        spatial_material: bool = False,
        acceleration: tuple[float, ...] = (),
    ):
        """b . v, with the body force baked in as a Warp constant.

        A plain Python tuple cannot be closed over here: Warp's codegen resolves
        names referenced inside an integrand and rejects anything that is not
        one of its own types, so indexing a tuple raised "Invalid external
        reference type: <class 'tuple'>" the first time a nonzero body force
        reached this.  Zero body forces never assemble -- see `has_body` -- so
        the failure waited for the first run that actually used one.

        The constant is built in the field's own scalar type, the way every
        other integrand here builds its own -- scalars through `scalar_dtype`,
        matrices through `wp.identity(dtype=scalar_dtype)`.  Spelling it
        `wp.vec3` instead pins it to float32, and a run in double precision then
        failed to compile with "Input types must be exactly the same, got
        ['vec3d', 'vec3f']".  `use_mixed_precision` selects float64 here, so
        that is the setting's on position, not its off one.
        """
        components = [float(B_vals[i]) if i < len(B_vals) else 0.0 for i in range(n)]
        vec_type = wp.types.vector(length=n, dtype=scalar_dtype)
        B_const = wp.constant(vec_type(*components))

        if spatial_material:
            a_components = [
                float(acceleration[i]) if i < len(acceleration) else 0.0
                for i in range(n)
            ]
            a_const = wp.constant(vec_type(*a_components))

            @fem.integrand
            def body_force(s: fem.Sample, v: fem.Field, material: fem.Field):
                rho = scalar_dtype(fem.inner(material, s)[2])
                return wp.dot(v(s), B_const + rho * a_const)
        else:
            @fem.integrand
            def body_force(s: fem.Sample, v: fem.Field):
                return wp.dot(v(s), B_const)

        return body_force

    def _assemble_neumann_bcs(self):
        """Assemble Neumann (traction) boundary loads as a nodal vector.

        High-level: assemble t·v on boundary and lump to nodes consistently.
        Uses edge/face segment lumping to avoid spill across partial boundaries
        and to preserve the resultant for piecewise-constant tractions.
        All operations stay on GPU except scipy.Delaunay (tiny CPU detour).
        """
        _scalar = wp.float64 if self.use_mixed_precision else wp.float32
        _torch_dtype = torch.float64 if self.use_mixed_precision else torch.float32
        _vecd = wp.types.vector(length=self.dim, dtype=_scalar)
        if not self.neumann_bcs:
            return wp.zeros(self.space.node_count(), dtype=_vecd, device=self.device)

        n_nodes = self.space.node_count()
        traction = torch.zeros(
            n_nodes, self.dim, dtype=_torch_dtype, device=self.device
        )
        node_positions = self._node_positions_torch()

        for nodes_t, traction_values_t in self.neumann_bcs:
            if nodes_t.shape[0] == 0:
                continue

            coords = node_positions[nodes_t.long()].to(dtype=_torch_dtype)
            values = traction_values_t.to(dtype=_torch_dtype)

            if self.dim == 2:
                lump_boundary_tractions_2d(traction, nodes_t, coords, values)
            else:
                # PCA + Delaunay triangulation for 3D boundary
                centered = coords - coords.mean(dim=0)
                _, _, vh = torch.linalg.svd(centered, full_matrices=False)
                coords_2d = centered @ vh[:2].T

                # Delaunay: tiny CPU detour (boundary nodes only)
                from scipy.spatial import Delaunay as _Delaunay

                tri = _Delaunay(coords_2d.cpu().numpy())
                global_tri = nodes_t[torch.from_numpy(tri.simplices).to(nodes_t.device)]
                lump_boundary_tractions_3d(
                    traction,
                    nodes_t,
                    node_positions.to(dtype=_torch_dtype),
                    values,
                    global_tri,
                )

        if not traction.any():
            return wp.zeros(self.space.node_count(), dtype=_vecd, device=self.device)

        return wp.from_torch(traction.contiguous(), dtype=_vecd)

    # traction integrands removed (unused); Neumann loads handled via nodal lumping

    def _body_force_depends_on_design(self):
        """Whether a tape pass must rebuild the body load for its design VJP."""
        return False

    def _assemble_body_forces(self, domain, test, tape=None):
        """Assemble body force contributions using a dimension-generic integrand."""
        result = fem.integrate(
            self._body_force_integrand,
            fields={
                "v": test,
                **({"material": self.material_field} if self._has_spatial_material else {}),
            },
            domain=domain,
            output_dtype=self.dtype,
        )
        return result

    def save(self, main_field=None, time=0):
        """
        Save displacement and computed fields.

        When async_io is enabled the heavy field computation (gradient, strain, stress,
        energy) runs on the VTUWriter background thread.  Only cheap GPU→CPU copies
        of the mutable DOF arrays are done on the main thread before queuing.
        """
        u = main_field if main_field is not None else self.u

        # --- Snapshot mutable GPU arrays cheaply on the main thread ---
        # .numpy() syncs the CUDA stream for just this array, which is much cheaper
        # than the full gradient/stress/strain computation done previously here.
        u_snap = getattr(self, "_u_snapshot_np", None)
        if u_snap is not None and main_field is None:
            u_np = u_snap  # already synced in step() — essentially free
            self._u_snapshot_np = None  # consume; re-captured on next step()
        else:
            u_np = u.dof_values.numpy().copy()  # (n_nodes, dim) float64

        preprocessed_e = getattr(self, "_current_preprocessed_e", None)
        include_raw = preprocessed_e is not None and preprocessed_e is not self.e
        if include_raw:
            e_snap = getattr(self, "_e_snapshot_np", None)
            pre_snap = getattr(self, "_pre_snapshot_np", None)
            if e_snap is not None and main_field is None:
                e_np = e_snap
                pre_np = pre_snap
                self._e_snapshot_np = None
                self._pre_snapshot_np = None
            else:
                e_np = self.e.dof_values.numpy().copy()
                pre_np = preprocessed_e.dof_values.numpy().copy()
        else:
            e_np = None
            pre_np = None

        # --- Snapshot any subclass GPU arrays on the main thread ---
        extra_snap = self._snapshot_extra()

        # --- Snapshot CPU mesh tensors NOW, on the main thread ---
        # Close over the snapshot tuple only, not self._mesh_cache.  This keeps
        # the closure decoupled from any later ``self._mesh_cache`` reassignment
        # (e.g. ShapeOptTrimmed remeshing) and frees the large warp arrays in
        # the old mesh_cache as soon as the main thread moves on.
        mesh_cache = self._mesh_cache
        if "points_cpu" not in mesh_cache:
            pts = mesh_cache.get("points")
            if pts is not None:
                mesh_cache["points_cpu"] = pts.cpu()
                mesh_cache["cells_cpu"] = mesh_cache["cells"].cpu()
            else:
                mesh_info_init = extract_mesh_info_from_warp(
                    self.geo, self.space, self.dim
                )
                import torch as _torch

                mesh_cache["points_cpu"] = _torch.as_tensor(
                    np.asarray(mesh_info_init["points"], dtype=np.float64),
                    dtype=_torch.float64,
                )
                mesh_cache["cells_cpu"] = _torch.as_tensor(
                    np.asarray(mesh_info_init["cells"], dtype=np.int64),
                    dtype=_torch.long,
                )
        points_cpu_snap = mesh_cache["points_cpu"]
        cells_cpu_snap = mesh_cache["cells_cpu"]

        # --- Capture immutable references (safe to close over) ---
        dim = self.dim
        mu = self.mu
        kappa = self.kappa
        material_np = None
        if self._has_spatial_material:
            material_np = np.column_stack((
                extra_snap["material_E"], extra_snap["material_nu"],
                extra_snap["material_rho"],
            ))
        energy_fn = (
            self._strain_energy_density
        )  # bound method; uses self.mu/kappa/dim only

        # Capture geo/space for first-call mesh-cache population (read-only refs).
        geo = self.geo
        space = self.space

        # Capture extension hooks as bound method refs (avoids self access on bg thread)
        get_point_data = self._get_point_data
        get_cell_data = self._get_cell_data

        def _fields_fn(
            u_np=u_np,
            e_np=e_np,
            pre_np=pre_np,
            dim=dim,
            mu=mu,
            kappa=kappa,
            points_cpu=points_cpu_snap,
            cells_cpu=cells_cpu_snap,
            energy_fn=energy_fn,
            geo=geo,
            space=space,
            extra_snap=extra_snap,
            get_point_data=get_point_data,
            get_cell_data=get_cell_data,
            material_np=material_np,
        ):
            import torch

            # Snapshotted CPU mesh tensors — no dependency on any live
            # mesh_cache dict, so save() decouples cleanly from remeshing.
            cpu_cache = {"points": points_cpu, "cells": cells_cpu}
            u_t = torch.from_numpy(u_np).to(dtype=torch.float64)  # CPU tensor

            gradients = compute_node_gradients(
                None, geo, space, dim, mesh_cache=cpu_cache, disp_tensor=u_t
            )
            strain = compute_strain_tensor(None, None, None, dim, gradients=gradients)
            if material_np is None:
                stress_mu, stress_kappa = mu, kappa
            else:
                material_t = torch.from_numpy(material_np).to(
                    device=gradients.device, dtype=gradients.dtype
                )
                stress_mu = material_t[:, 0] / (2.0 * (1.0 + material_t[:, 1]))
                stress_kappa = material_t[:, 0] / (3.0 * (1.0 - 2.0 * material_t[:, 1]))
            stress = compute_stress_tensor(
                None, None, None, dim, stress_mu, stress_kappa, gradients=gradients
            )
            energy = energy_fn(gradients=gradients, material_values=material_np)

            if dim == 2:
                displacement_field = np.column_stack(
                    (u_np, np.zeros((u_np.shape[0], 1), dtype=u_np.dtype))
                )
            else:
                displacement_field = u_np

            point_data = {
                "displacement": displacement_field,
                "strain": strain,
                "stress": stress,
                "strain_energy_density": energy.detach().cpu().numpy(),
            }
            if include_raw:
                point_data["Raw_optimized"] = e_np.copy()
                point_data["Preprocessed_optimized"] = pre_np.copy()

            cells_t = cpu_cache["cells"]
            cell_energy = energy[cells_t].detach().mean(dim=1).cpu().numpy()
            cell_data = {"strain_energy_density": cell_energy}

            point_data = get_point_data(point_data, extra_snap)
            cell_data = get_cell_data(cell_data, extra_snap)

            return point_data, cell_data

        self.vtu_writer.save_timestep(time, _fields_fn)

    def _save_numpy(self, main_field, time):
        """Fallback: Save raw numpy arrays"""
        np.save(
            os.path.join(self.path, f"displacement_t{time}.npy"),
            main_field.dof_values.numpy(),
        )
        self.log(f"Saved numpy: displacement_t{time}.npy")

    @_prof.timed("residual")
    def _evaluate_residual(
        self,
        domain,
        test,
        boundary,
        bd_test,
        neumann_load=None,
        body_force=None,
        tape=None,
    ):
        """Assemble internal residual vector for the current displacement.

        *neumann_load* and *body_force* are optional pre-computed GPU vectors
        that avoid recomputing constant external loads every Newton iteration.

        When *tape* is not None, pre-allocates R with requires_grad=True and
        wraps the stress fem.integrate inside ``with tape:`` so the computation
        graph from optimized fields to R is recorded.  Constant external loads
        stay outside the tape; a design-dependent body load is reassembled and
        subtracted on tape in both cached and uncached call modes.
        """
        stress_int = self._stress_integrand
        e_field = getattr(self, "_current_preprocessed_e", self.e)
        _scalar_dtype = wp.float64 if self.use_mixed_precision else wp.float32
        vecd_type = wp.types.vector(length=self.dim, dtype=_scalar_dtype)
        _assembly = None  # auto-detect (dispatch when possible)
        _accum_dtype = _scalar_dtype
        # Explicit quadrature ensures R and K use the same integration rule.
        # Without this, dispatch auto-selects quadrature order from field
        # degrees: R has 3 fields (order=3) and K has 4 (order=4), which
        # breaks Newton consistency (K != dR/du) and causes linear convergence.
        _quadrature = self._default_quadrature()
        _sd = self._integrand_scalar_dtype
        _values = {"mu": _sd(self.mu), "kappa": _sd(self.kappa)}
        _values.update(self._extra_integrate_values())
        _integrate_kwargs = dict(
            fields={"u": self.u, "v": test, "e": e_field},
            values=_values,
            assembly=_assembly,
            accumulate_dtype=_accum_dtype,
        )
        if self._has_spatial_material:
            _integrate_kwargs["fields"]["material"] = self.material_field
        if _quadrature is not None:
            _integrate_kwargs["quadrature"] = _quadrature
        _integrate_kwargs.update(self._extra_integrate_kwargs())
        # Values-only residual (core/fast_assembly.py, stages C8b and B1): the
        # volume (and Nitsche) terms in one deterministic pass for supported
        # configurations; None -> fem.integrate below and in
        # _add_to_residual.  A tape pass always takes fem.integrate, whose
        # kernels the adjoint differentiates.
        _vo_residual = None
        if tape is None:
            from .fast_assembly import values_only_residual

            _vo_residual = values_only_residual(self)
        if _vo_residual is not None:
            R = _vo_residual.assemble(self)
        elif tape is not None:
            R = wp.zeros(
                self.space.node_count(),
                dtype=vecd_type,
                requires_grad=True,
                device=self.device,
            )
            with tape:
                fem.integrate(stress_int, output=R, **_integrate_kwargs)
        else:
            R = fem.integrate(stress_int, output_dtype=vecd_type, **_integrate_kwargs)

        if neumann_load is not None:
            fem.linalg.array_axpy(x=neumann_load, y=R, alpha=-self.current_load_scale)
        elif len(self.neumann_bcs) > 0:
            R_neumann = self._assemble_neumann_bcs()
            fem.linalg.array_axpy(x=R_neumann, y=R, alpha=-self.current_load_scale)

        has_configured_body = (
            hasattr(self.params, "B")
            and self.params.B is not None
            and any(b != 0.0 for b in self.params.B)
        ) or (
            self._has_spatial_material
            and any(a != 0.0 for a in self.params.get("material_acceleration", ()))
        )
        if body_force is not None or has_configured_body:
            # A cached load is valid for the ordinary forward solve.  A
            # design-dependent tape pass must reassemble it on tape even when
            # the caller omitted the optional cache, otherwise the body-load
            # VJP silently disappears on the uncached helper path.
            if tape is not None and self._body_force_depends_on_design():
                R_body = self._assemble_body_forces(domain, test, tape=tape)
                with tape:
                    fem.linalg.array_axpy(
                        x=R_body, y=R, alpha=-self.current_load_scale
                    )
            else:
                R_body = body_force
                if R_body is None:
                    R_body = self._assemble_body_forces(domain, test)
                fem.linalg.array_axpy(
                    x=R_body, y=R, alpha=-self.current_load_scale
                )

        # Hook for additional residual contributions (e.g. Nitsche boundary
        # terms); the values-only residual already holds them.
        if _vo_residual is None:
            self._add_to_residual(R, tape=tape)
        self._add_nodal_residual(R)

        return R

    def _strain_energy_density(self, gradients=None, material_values=None):
        raise NotImplementedError()

    def _bounds(self):
        """Return (lower, upper) bounds for e.dof_values.

        Both are scalars or numpy arrays of shape (n_e,).
        """
        raise NotImplementedError

    def _objective_function(self, tape):
        """Compute scalar objective from self.e and self.u on tape.

        Must be called inside ``with tape:`` context.
        Returns a wp.array of shape (1,) with requires_grad=True.
        """
        raise NotImplementedError

    def _constraints(self):
        """Return list of constraint callables.

        Each callable takes (tape) as argument, is called inside ``with tape:``,
        and returns a wp.array of shape (1,) with requires_grad=True.
        """
        raise NotImplementedError

    # _potential_energy removed (unused)

    def _snapshot_extra(self) -> dict:
        """Main-thread hook: snapshot any extra GPU arrays needed for VTU output.

        Called by ``save()`` on the main thread before the background worker is
        queued.  Subclasses should override this to copy GPU arrays to numpy so
        they can be safely consumed by ``_get_point_data`` / ``_get_cell_data``
        on the background thread.

        Returns:
            dict mapping field names (or arbitrary keys) to numpy arrays.
        """
        if not self._has_spatial_material:
            return {}
        material = self._material_values_torch.detach().cpu().numpy()
        return {
            "material_E": material[:, 0],
            "material_nu": material[:, 1],
            "material_rho": material[:, 2],
            "material_mu": material[:, 0] / (2.0 * (1.0 + material[:, 1])),
            "material_kappa": material[:, 0] / (3.0 * (1.0 - 2.0 * material[:, 1])),
        }

    def _get_point_data(self, point_data: dict, extra: dict) -> dict:
        """Background-thread hook: add extra point-based VTU fields.

        Called after the standard fields (displacement, strain, stress,
        strain_energy_density, Raw_optimized, Preprocessed_optimized) have been
        assembled into *point_data*.  Subclasses may mutate *point_data* in-place
        or return a new dict.

        Args:
            point_data: dict already containing the standard point fields.
            extra: dict returned by ``_snapshot_extra()`` on the main thread.

        Returns:
            Updated *point_data* dict.
        """
        for source, target in (
            ("material_E", "youngs_modulus"),
            ("material_nu", "poisson_ratio"),
            ("material_rho", "density"),
            ("material_mu", "mu"),
            ("material_kappa", "kappa"),
        ):
            if source in extra:
                point_data[target] = extra[source]
        return point_data

    def _get_cell_data(self, cell_data: dict, extra: dict) -> dict:
        """Background-thread hook: add extra cell-based VTU fields.

        Args:
            cell_data: dict already containing ``strain_energy_density``.
            extra: dict returned by ``_snapshot_extra()`` on the main thread.

        Returns:
            Updated *cell_data* dict.
        """
        return cell_data

    def _extra_integrate_values(self):
        """Extra entries for the ``values`` dict passed to fem.integrate.

        Subclasses (e.g. NitscheNeoHookean) override this to inject
        additional per-QP arrays (phi, grad_phi, beta, ...) into the
        stress and tangent integrands.
        """
        return {}

    def _extra_integrate_kwargs(self):
        """Extra keyword arguments for fem.integrate calls.

        Subclasses override to inject quadrature, assembly mode, etc.
        """
        return {}

    def _default_quadrature(self):
        """Return the quadrature for R/K integration.

        For mixed precision (float64), ensures both residual and tangent use
        the same quadrature rule — essential for Newton consistency (K = dR/du).
        Without this, dispatch auto-selects order from field degrees: R has 3
        fields (order=3) and K has 4 (order=4), breaking consistency.

        For non-mixed (float32), returns None to let dispatch auto-select.
        The quadrature mismatch is masked by float32 precision.
        """
        if self.use_mixed_precision:
            mc = self._mesh_cache
            return fem.RegularQuadrature(mc["domain"], order=2)
        return None

    def _tangent_accumulate_dtype(self):
        """Return the accumulate_dtype for tangent assembly.

        Default: wp.float32 (standard). Subclasses (e.g. NitscheNeoHookean)
        may override to use wp.float64 for precision, then cast back in
        _post_tangent_assembly.
        """
        return wp.float32

    def _post_tangent_assembly(self, K):
        """Hook called after tangent K assembly, before condensation/solve.

        Subclasses may override to cast K block types or modify entries.
        Must return the K to use for the rest of the pipeline.
        """
        return K

    def _pre_optimizer_step(self, iteration):
        """Hook: called before the optimizer update in optimize().

        Subclasses can override to save state needed for post-step processing
        (e.g. snapshot of design variables for monotonicity constraints).
        """
        pass

    def _post_optimizer_step(self, iteration):
        """Hook: called after the optimizer update in optimize().

        Subclasses can override to apply constraints on the design variable
        update (e.g. monotonic SDF increase for compliance optimization).
        """
        pass

    def _pre_tape_residual(self, tape):
        """Hook: called before the tape-recorded residual evaluation in step().

        Subclasses can override to perform tape-recorded computations that
        must precede the residual evaluation (e.g. recomputing phi/grad_phi
        on tape so backward flows to design variables).
        """
        pass

    def _post_tape_backward(self):
        """Hook: called after tape.backward() in optimize().

        Subclasses can override to accumulate additional gradients that are
        not captured by the tape (e.g. scattering child SDF gradients to
        parent nodes when geometric_func provides QP SDF directly).
        """
        pass

    def _evaluate_design(self, iteration):
        """Hook of ``optimize()``: J and dJ/de for the current design.

        Returns ``(J, tape)``: the objective as a float, with dJ/de left in
        ``self.e.dof_values.grad`` (unmasked; ``optimize()`` applies
        ``_e_free_mask``).  ``tape`` is the Warp tape the MMA path records its
        constraints on.  An evaluation without a tape returns ``None``: MMA
        with constraints refuses it, and GCMMA's inner evaluations re-run
        ``step()`` and ``_objective_function`` rather than this hook, so such an
        evaluation should drive gradient descent only.

        Default: the forward solve recorded on a tape (``step``), the objective
        on the same tape (``_objective_function``), ``tape.backward`` and the
        ``_post_tape_backward`` hook.  A failed solve saves the state that
        failed, finalizes the outputs and re-raises.  Override to obtain J and
        its gradient another way.
        """
        tape = wp.Tape()
        self.e.dof_values.requires_grad = True
        try:
            self.step(tape=tape)
        except Exception as e:
            self._abort_optimize_iteration(iteration, e)

        with tape:
            obj = self._objective_function(tape)

        self.log(f"Backward for objective")
        tape.zero()
        self.e.dof_values.grad.zero_()
        tape.backward(loss=obj)
        self._post_tape_backward()
        return float(obj.numpy()[0]), tape

    def _abort_optimize_iteration(self, iteration, exc):
        """Save the state an optimization iteration failed in, finalize, re-raise.

        Always re-raises ``exc``, the original failure.  An error in ``save()``
        or ``finalize()`` on the way is logged, not raised, so that it cannot
        hide the original one.
        """
        self._optimize_failed_iteration = iteration
        for what, write in (
            ("save", lambda: self.save(time=iteration)),
            ("finalize", self.finalize),
        ):
            try:
                write()
            except Exception as err:
                self.log(
                    f"Optimization iteration {iteration} failed ({exc!r}); "
                    f"{what}() then failed too: {err!r}"
                )
        import time

        time.sleep(1)
        raise exc

    def _mask_design_gradient(self, grad):
        """Zero ``grad`` (in place) at the design nodes ``_e_free_mask`` freezes."""
        _design_scalar = (
            self.design_dtype._wp_scalar_type_
            if hasattr(self.design_dtype, "_wp_scalar_type_")
            else self.design_dtype
        )
        vecd_type = wp.types.vector(length=self._design_dim, dtype=_design_scalar)
        _grad = wp.zeros(self.space.node_count(), dtype=vecd_type, device=self.device)
        wp.utils.array_cast(in_array=grad, out_array=_grad)
        _launch(
            _mask_inplace,
            dim=self.e_space.node_count(),
            inputs=[_grad, self._e_free_mask],
            device=self.device,
        )
        wp.utils.array_cast(in_array=_grad, out_array=grad)

    def _gd_update(self, iteration, grad, gd_lr, gd_lr_auto):
        """One gradient-descent update of the design: ``e -= gd_lr * grad``.

        ``grad`` (dJ/de) is masked in place by ``_e_free_mask``; with
        ``gd_lr_auto`` (the setup from ``_gd_lr_auto_setup``) the rate is sized
        from its largest entry (``_gd_lr_auto_choose``).  The step is recorded
        in ``_optimize_steps`` and bracketed by the ``_pre_optimizer_step``
        hook; ``_post_optimizer_step`` (re-initialization, remeshing) is the
        caller's next call.  Returns the rate used (a ``wp.float64``).
        """
        n_e = self.e_space.node_count()
        self._mask_design_gradient(grad)
        max_abs_grad = float(wp.to_torch(grad).abs().max()) if n_e else 0.0
        if gd_lr_auto is not None:
            # Every update: the rate is sized from this iteration's
            # gradient (the previous rate is the fallback).
            gd_lr = wp.float64(self._gd_lr_auto_choose(
                iteration, float(gd_lr), max_abs_grad, gd_lr_auto))
        self._optimize_steps.append({
            "iteration": iteration, "max_abs_grad": max_abs_grad,
            "max_move": float(gd_lr) * max_abs_grad,
            # The rate is only worth recording when it can change.
            **({"gd_lr": float(gd_lr)} if gd_lr_auto is not None else {}),
        })

        self._pre_optimizer_step(iteration)

        # Simple gradient descent: e -= lr * grad
        fem.linalg.array_axpy(x=grad, y=self.e.dof_values, alpha=-float(gd_lr))
        return gd_lr

    def _gd_lr_auto_setup(self):
        """``(fraction, length, length_name)`` when gd_lr_auto is on, else None.

        The reference length is ``gd_lr_auto_length`` when given, else the
        diffuse width epsilon (``self._epsilon``, set from phase_field_epsilon by
        the Nitsche fields; the workflow derives it as the epsilon factor times
        the analysis leaf).  Checked before the first solve, so a bad setting
        fails at once instead of after an iteration's work.
        """
        if not bool(self.params.get("gd_lr_auto", False)):
            return None
        fraction = float(self.params.get("gd_lr_auto_fraction", 0.5))
        length = self.params.get("gd_lr_auto_length", None)
        name = "gd_lr_auto_length"
        if length is None:
            length, name = getattr(self, "_epsilon", None), "epsilon"
        if length is None:
            raise ValueError("gd_lr_auto needs gd_lr_auto_length: this field has no "
                             "phase-field epsilon to scale the first step to")
        length = float(length)
        if not (np.isfinite(fraction) and fraction > 0):
            raise ValueError(f"gd_lr_auto_fraction must be positive, got {fraction}")
        if not (np.isfinite(length) and length > 0):
            raise ValueError(f"gd_lr_auto reference length must be positive, got {length}")
        return fraction, length, name

    def _gd_lr_auto_choose(self, iteration, gd_lr, max_abs_grad, setup):
        """The rate gd_lr_auto steps at this iteration: fraction * length / max|g|.

        Called at every gradient-descent update.  ``max_abs_grad`` is this
        iteration's largest |dJ/ds| over the free design nodes (the masked
        gradient the step is taken along, the same number ``_optimize_steps``
        records), so every step's largest nodal move is exactly
        ``fraction * length``.  That makes it normalized gradient descent: the
        step no longer shrinks as the gradient does, so near an optimum the
        design keeps moving by that much and the objective oscillates rather
        than settling; ``optimize_relative_tol`` may then never trigger and the
        run ends at ``max_optimize_iters`` (see default_config).  The rule is
        the geometry clean-up's (experiments/geometry_cleanup/run.py), which
        applied it once, at iteration 0, with h for epsilon, and the one
        run_forward's failure advice sizes its recommended gd_lr by.

        A zero or non-finite gradient has nothing to scale: ``gd_lr`` (the
        previous iteration's rate, or the configured one at the first update)
        is kept and logged.  Every choice is appended to
        ``self._gd_lr_auto["steps"]``; the record's top level holds the latest.
        """
        fraction, length, name = setup
        record = self._gd_lr_auto
        if record is None:
            record = self._gd_lr_auto = {
                "gd_lr_configured": float(gd_lr), "fraction": fraction,
                "length": length, "length_name": name, "steps": []}
        applied = bool(np.isfinite(max_abs_grad) and max_abs_grad > 0)
        rate = fraction * length / max_abs_grad if applied else float(gd_lr)
        step = {"iteration": int(iteration), "max_abs_grad": float(max_abs_grad),
                "gd_lr": rate, "applied": applied}
        record["steps"].append(step)
        record.update(iteration=step["iteration"], max_abs_grad=step["max_abs_grad"],
                      gd_lr_effective=rate, applied=applied)
        if applied:
            self.log(f"gd_lr_auto: iteration {iteration}: gd_lr {rate:.4e} = {fraction:g} * "
                     f"{name} {length:.4e} / max|dJ/ds| {max_abs_grad:.4e}")
        else:
            self.log(f"gd_lr_auto: iteration {iteration}: max|dJ/ds| is {max_abs_grad:g}; "
                     f"nothing to scale, keeping gd_lr {rate:g}")
        return rate

    def _check_convergence(
        self, it, obj_history, best_obj_iter, rel_tol, constraint_str="none"
    ):
        """Check convergence criteria for the optimization loop.

        Returns ``"converged"`` if the loop should break, ``"skip"`` if
        convergence checking should be skipped this iteration, or
        ``"continue"`` otherwise.
        """
        obj_val = obj_history[-1]
        if it > 0:
            rel_reduction = (1 - obj_history[-1] / obj_history[-2]) * np.sign(
                obj_history[-1]
            )
        else:
            rel_reduction = float("inf")

        self.log(
            f"  Opt iter {it}: obj={obj_val:.6e}, "
            f"constraints=[{constraint_str}], rel_red={rel_reduction:.6e}"
        )

        if it < 20:
            return "skip"

        if it >= 2:
            prev_rel = (1 - obj_history[-2] / obj_history[-3]) * np.sign(
                obj_history[-2]
            )
            if rel_reduction > prev_rel > 0:
                self.log("Reduction increases. Ignoring convergence criterion.")
                return "skip"

        if it >= 2:
            prev_rel = (1 - obj_history[-2] / obj_history[-3]) * np.sign(
                obj_history[-2]
            )
            if 0 < rel_reduction < rel_tol and 0 < prev_rel < rel_tol:
                self.log("  Converged: rel_reduction < tol for last 2 iterations")
                return "converged"

        if it > 500 and (it - best_obj_iter) > 50:
            self.log(
                f"  Converged: no improvement in last 50 iters "
                f"(best at iter {best_obj_iter})"
            )
            return "converged"

        return "continue"

    def _add_to_residual(self, R, tape=None):
        """Hook: add extra contributions to the residual vector in-place.

        Called after the standard residual integration and Neumann/body forces.
        Override to add auxiliary integrations (e.g. Nitsche boundary terms).

        When *tape* is not None, subclasses should wrap their fem.integrate
        calls inside ``with tape:`` so the computation graph is recorded for
        backward differentiation.
        """
        pass

    def _add_nodal_residual(self, R):
        """Hook: add per-node residual terms (e.g. a lumped-mass inertia) in-place.

        Called last in ``_evaluate_residual``, after either residual assembly
        (values-only, or ``fem.integrate`` plus ``_add_to_residual``) and the
        external loads.  Overriding it, unlike ``_add_to_residual``, keeps the
        values-only residual (core/fast_assembly.py); it is the residual
        counterpart of ``_add_diagonal_tangent``.
        """
        pass

    def _add_to_tangent(self, K):
        """Hook: add extra contributions to the tangent BSR matrix in-place.

        Called after the standard tangent integration but before condensation.
        Override for auxiliary tangent terms (e.g. Nitsche boundary stiffness).
        """
        pass

    def _add_diagonal_tangent(self, K):
        """Hook: add diagonal-block tangent terms (e.g. a lumped mass) in-place.

        Called after either tangent assembly (values-only, or ``fem.integrate``
        plus ``_add_to_tangent``), before condensation.  Overriding it, unlike
        ``_add_to_tangent``, keeps the values-only tangent (core/fast_assembly.py).
        """
        pass

    def _finish_tangent(self, K):
        """Hook: last tangent terms before condensation; returns the matrix to solve.

        Called after ``_add_diagonal_tangent`` on both tangent paths
        (values-only, or ``fem.integrate`` plus ``_add_to_tangent``).  Unlike
        the hooks above it may need blocks outside K's pattern (couplings
        between nodes that share no element): it returns K itself, or a matrix
        on a larger pattern that holds K's values plus its terms.  A larger
        matrix must also be recorded in the mesh cache as the extended pattern
        (``K_extended``; ``scatter_mapping`` and ``actual_nnz_std`` from
        ``condensation._build_scatter_mapping(mc["K"], K_extended)``;
        ``extended_differs = True``), so that later iterations assemble into
        it, with or without hanging-node constraints.  Default: K unchanged.
        """
        return K

    def _pre_newton_iteration(self, iteration):
        """Hook called at the start of each Newton iteration in step().

        Override for per-iteration pre-processing (e.g. Nitsche beta recompute).
        ``self.newton_iteration`` (the same index) and
        ``self.newton_converged_pass`` are readable from every hook that
        step() calls during the iteration.
        """
        pass

    def _hybrid_nitsche_tangent(self):
        """Whether ``_add_to_tangent`` has a Gauss-Newton variant (C9).

        True for fields whose tangent drops a gap-weighted term on request
        (``NitscheNeoHookean``, through ``_tangent_skip_d2P``); step() then
        redoes an iteration whose exact tangent was rejected.
        """
        return False

    def _residual_is_energy_gradient(self):
        """Whether R is the gradient of an energy, so -R.du > 0 means descent."""
        return False

    def _hybrid_tangent_rejected(self, iteration, reason, log_fn):
        """Book-keep one redo of a Newton iteration with the Gauss-Newton tangent."""
        self.newton_tangent_redos += 1
        log_fn(
            f"  Newton iteration {iteration}: exact tangent rejected ({reason}); "
            f"redoing it with the Gauss-Newton tangent"
        )

    # Precision-floor stall (batch-2 fix 2): at least this many Newton
    # iterations in a row without lowering the step's best relative residual
    # by 10 %, with that best below sqrt(machine epsilon) of the residual.
    _PRECISION_FLOOR_WINDOW = 3

    def _newton_at_precision_floor(self, rel_history, R):
        """True when the load step's residual stalls at its rounding floor.

        ``rel_history`` holds the step's relative residuals, the current one
        last.  Stalled means: the last ``_PRECISION_FLOOR_WINDOW`` values never
        went below 0.9 times the best value before them, and that best is
        below ``sqrt(eps)`` of the residual's precision (3.5e-4 in float32,
        1.5e-8 in float64).  Newton converges quadratically there, so one more
        exact step would reach rounding; iterations that cannot lower the
        residual then only show it (the f32 sphere at relative_tol=1e-8 sat
        at 3e-6 to 5e-5 while every later step was rejected or useless).  A
        slow but real decrease (by 10 % per window) is never called a stall.
        """
        k = self._PRECISION_FLOOR_WINDOW
        if len(rel_history) <= k:
            return False
        best_before = min(rel_history[:-k])
        eps = 1.1920929e-07 if _residual_precision_name(R) == "float32" else 2.220446e-16
        if not best_before < math.sqrt(eps):
            return False
        return min(rel_history[-k:]) >= 0.9 * best_before

    def _newton_stop_early(self, iteration, residual_norm, relative_residual):
        """Hook: end the load step now and accept the current iterate.

        Called once per Newton iteration that has not converged, after the
        residual of the current iterate (the one after the last update) is
        recorded and before any tangent is assembled.  Returning True ends
        the step as if it had converged: the bookkeeping (``final_residual``,
        ``newton_iterations``) is the converged step's, the tape pass follows
        when a tape is given, and ``self.newton_stopped_early`` is set.  A
        Newton budget, for example, returns ``iteration >= budget``.
        """
        return False

    def _linear_solve_initial_guess(self, iteration):
        """Hook: initial guess for this iteration's linear solve, or None (zero).

        Returns an array like the update ``du`` (the field's vector dtype, one
        entry per node) in the solver's unknowns: its values on Dirichlet DOFs
        and hanging-node slaves are ignored (step() masks them to zero, which
        is where the solution of the projected, condensed system lies).  The
        guess changes only where the Krylov solve starts, not the system.  The
        native and matrix-free CG paths stop on an absolute tolerance, so a
        good guess saves iterations there.  JAX-AMG (AMGX PCG with
        ``RELATIVE_INI``) stops on the residual relative to the *initial* one,
        ``||b - K x0||``, so a good guess tightens its target in absolute
        terms instead: a more accurate update at about the same iteration
        count.  The AMGX configuration is left as it is.
        """
        return None

    def _masked_initial_guess(self, iteration):
        """The hook's guess, copied and masked to the free DOFs (or None)."""
        x0 = self._linear_solve_initial_guess(iteration)
        if x0 is None:
            return None
        mc = self._mesh_cache
        buf = mc.get("x0_buf")
        if buf is None or buf.shape[0] != x0.shape[0] or buf.dtype != x0.dtype:
            buf = wp.empty_like(x0)
            mc["x0_buf"] = buf
        wp.copy(dest=buf, src=x0)
        _launch(
            _mask_inplace,
            dim=buf.shape[0],
            inputs=[buf, self.free_mask_wp],
            device=self.device,
        )
        return buf

    def _line_search(self, ls):
        """Hook: choose the step length along this iteration's Newton update.

        *ls* is a ``NewtonLineSearch``.  ``ls.apply(alpha)`` moves u by
        alpha*du and returns the new (residual norm, relative residual);
        ``ls.revert(alpha)`` undoes such a move.  ``ls.move(alpha)`` moves
        without evaluating anything and ``ls.evaluate()`` evaluates the
        residual at the current u.  The residual evaluated last is reused by
        the next Newton iteration, so the hook must finish with an evaluation
        at the accepted u (``apply`` or ``evaluate``).  ``ls.R`` is the
        condensed residual at the starting u and ``ls.du`` the full update;
        ``ls.R`` is overwritten by the first evaluation.

        Returns (accepted, residual norm, relative residual, alpha).  The
        default is the residual backtracking of ``utils.backtracking_line_search``,
        or the full step when ``line_search_enabled`` is False.  A full step
        whose residual is not finite (an element inverted at a quadrature
        point, where log J is undefined) is never taken: it is halved until
        the residual is finite, down to ``line_search_min_alpha``, and the
        search fails below that.  A finite full step is taken as before.
        """
        if bool(self.params.get("line_search_enabled", True)):
            return backtracking_line_search(
                ls.residual_norm,
                ls.relative_residual,
                ls.abs_tol,
                self.params,
                ls.apply,
                ls.revert,
                ls.residual_norm_0,
                debug_log=ls.debug_log,
            )
        alpha = 1.0
        min_alpha = float(self.params.get("line_search_min_alpha", 1e-6))
        residual_norm, relative_residual = ls.apply(alpha)
        while not math.isfinite(residual_norm):
            ls.revert(alpha)
            alpha *= 0.5
            if alpha < min_alpha:
                return False, ls.residual_norm, ls.relative_residual, 0.0
            if ls.debug_log is not None:
                ls.debug_log(f"      full step not finite; trying alpha={alpha:.3e}")
            residual_norm, relative_residual = ls.apply(alpha)
        if alpha < 1.0 and callable(getattr(self, "log", None)):
            self.log(f"    full step not finite: halved to alpha={alpha:.3e}")
        return True, residual_norm, relative_residual, alpha

    def compute_traction_dirichlet(self, type="PK1"):
        """
        Compute reaction forces at Dirichlet boundaries

        Placeholder - requires boundary integration
        """
        if type != "PK1":
            self.log(
                f"Warning: traction type {type} not supported; using PK1 reactions"
            )

        domain = fem.Cells(self.geo)
        boundary = fem.BoundarySides(self.geo)
        test = fem.make_test(space=self.space, domain=domain)
        bd_test = fem.make_test(space=self.space, domain=boundary)

        residual = self._evaluate_residual(domain, test, boundary, bd_test)
        residual_np = residual.numpy().reshape(-1, self.dim)
        bc_mask_np = (
            self.bc_mask.cpu().numpy()
        )  # small one-time copy for reaction computation

        reactions = {}
        for idx, (nodes, _, components) in enumerate(self.dirichlet_bcs):
            key = f"dirichlet_{idx}"
            nodes_np = nodes.cpu().numpy() if isinstance(nodes, torch.Tensor) else nodes
            reaction = -residual_np[nodes_np].copy()
            if components is not None:
                mask = np.zeros_like(reaction)
                for comp in components:
                    mask[:, comp] = 1.0
                reaction *= mask
            else:
                mask = bc_mask_np[nodes_np]
                reaction *= mask
            reactions[key] = reaction

        return reactions

    def record_traction_dirichlet(self, type="PK1", step=0):
        """Record traction at Dirichlet boundaries"""
        tractions = self.compute_traction_dirichlet(type=type)
        dirs = ["x", "y"] + (["z"] if self.dim == 3 else [])
        for name, values in tractions.items():
            summed = np.sum(values, axis=0)
            for comp, dir_label in enumerate(dirs):
                self.records.loc[step, f"{name}_{dir_label}"] = summed[comp]

    def save_records(self):
        self.records.to_csv(os.path.join(self.path, "records.csv"), index=False)

    def finalize(self):
        """
        Finalize simulation - write PVD collection file

        Call this at the end of your simulation to create the ParaView
        collection file linking all timesteps.
        """
        pvd_path = self.vtu_writer.write_pvd()
        self.vtu_writer.shutdown()
        self.log(f"Simulation finalized. Open {pvd_path} in ParaView to view results.")
        self._write_phase_timings()

    def _write_phase_timings(self):
        """Log and save the phase timer's report (``profile_phases`` only)."""
        _timer = _prof.get_timer()
        if _timer is not None:
            self.log(_timer.format())
            _timer.save(os.path.join(self.path, "phase_timings.json"))

    def get_displacement(self):
        """Get displacement field as numpy array (N, dim)."""
        return self.u.dof_values.numpy().copy()


def _octree_mesh_info(nodes_t, elements_t):
    """``VTUWriter`` mesh info of an octree hex mesh (host copies)."""
    return {
        "dim": 3,
        "points": nodes_t.cpu(),
        "cells": elements_t.cpu(),
        "cell_types": np.full(elements_t.shape[0], 12, dtype=np.uint8),
    }


class OctreeField(AbstractField):
    """AbstractField subclass for octree hex meshes with hanging nodes.

    Accepts octree mesh data (nodes, elements, edge/face hanging
    constraints) from sdf2octree and populates affine_constraints
    for the base class to handle constraint enforcement.
    """

    @property
    def vtu_writer(self):
        """The VTU writer, re-initialised for the current mesh.

        A mesh rebuild only records the new mesh; the writer takes it here,
        at its first use after the rebuild (a save, or a read of its mesh),
        so a run that rebuilds the mesh often copies the mesh to
        the host once per save instead of once per rebuild.
        """
        d = self.__dict__
        if "_vtu_writer" not in d:
            raise AttributeError("vtu_writer")
        pending = d.get("_vtu_pending")
        if pending is not None:
            d["_vtu_pending"] = None
            d["_vtu_writer"].reinit(_octree_mesh_info(*pending))
        return d["_vtu_writer"]

    @vtu_writer.setter
    def vtu_writer(self, writer):
        self.__dict__["_vtu_pending"] = None
        self.__dict__["_vtu_writer"] = writer

    @_prof.timed("octree_mesh_state")
    def _build_mesh_state(self):
        """Build mesh from octree_mesh param, or fall back to grid."""
        octree = self.params.get("octree_mesh", None)
        if octree is not None:
            # --- Octree hex mesh path ---
            # Accept torch tensors directly from sdf2octree; keep on GPU.
            nodes_t = torch.as_tensor(
                octree["nodes"], dtype=torch.float32, device=self.device
            )
            elements_t = torch.as_tensor(
                octree["elements"], dtype=torch.int32, device=self.device
            ).contiguous()

            hex_indices = wp.from_torch(elements_t, dtype=wp.int32)

            if self.use_mixed_precision:
                # Exact float64 positions from the lattice keys when the mesh
                # carries its frame; otherwise the stored positions, widened.
                from .octree_cut import exact_node_positions

                nodes_f64_t = exact_node_positions(octree)
                if nodes_f64_t is None:
                    nodes_f64_t = nodes_t.to(dtype=torch.float64)
                nodes_f64_t = nodes_f64_t.to(self.device).contiguous()
                positions_f64 = wp.from_torch(nodes_f64_t, dtype=wp.vec3d)
                self.geo = fem.Hexmesh(
                    hex_vertex_indices=hex_indices,
                    positions=positions_f64,
                )
            else:
                positions = wp.from_torch(nodes_t, dtype=wp.vec3)
                self.geo = fem.Hexmesh(
                    hex_vertex_indices=hex_indices,
                    positions=positions,
                )

            # Populate affine_constraints from hanging node data (torch int32
            # on the solver's device, without a round trip through the host)
            self.affine_constraints = []
            edge_h = octree.get("edge_hanging", None)
            if edge_h is not None and len(edge_h) > 0:
                edge_data = torch.as_tensor(edge_h).to(device=self.device, dtype=torch.int32)  # (H_e, 3)
                self.affine_constraints.append((edge_data[:, 0], edge_data[:, 1:], 0.5))
            face_h = octree.get("face_hanging", None)
            if face_h is not None and len(face_h) > 0:
                face_data = torch.as_tensor(face_h).to(device=self.device, dtype=torch.int32)  # (H_f, 5)
                self.affine_constraints.append(
                    (face_data[:, 0], face_data[:, 1:], 0.25)
                )
            _inv_mode = self.params.get("check_octree_invariants", "warn")
            if str(_inv_mode).lower() != "off":
                from .octree_cut import check_field_mesh

                check_field_mesh(self, edge_h, face_h, elements_t, nodes_t, _inv_mode)

            # Create function space and field
            self.space = fem.make_polynomial_space(
                geo=self.geo, degree=self.params.elem_order, dtype=self.dtype
            )
            self.u = self.space.make_field()

            # Scalar optimization field
            self.e_space = fem.make_polynomial_space(
                geo=self.geo, degree=self.params.elem_order, dtype=self.design_dtype
            )
            self.e = self.e_space.make_field()
            self._init_e_field()
            self._build_e_fixed_mask()
            if self._has_spatial_material:
                self._init_material_field()

            # Load boundary conditions (also builds GPU constraint data)
            self.dirichlet_bcs = []
            self.neumann_bcs = []
            self.load_boundary_conditions()

            # VTU writer (bypass extract_mesh_info_from_warp which only handles
            # grids).  An existing writer takes the new mesh at its next use
            # (the ``vtu_writer`` property), not here.
            if self.__dict__.get("_vtu_writer") is not None:
                self._vtu_pending = (nodes_t, elements_t)
            else:
                async_io = getattr(self.params, "async_io", False)
                self.vtu_writer = VTUWriter(
                    self.path, _octree_mesh_info(nodes_t, elements_t),
                    async_io=async_io, log=self.log
                )

            # Pre-populate mesh_cache so compute_node_gradients works
            self._mesh_cache = {
                "points": nodes_t.to(dtype=torch.float64),
                "cells": elements_t.to(dtype=torch.long),
            }

            # Store nodes/elements as GPU tensors for interpolation in load_octree_mesh
            self._prev_octree_nodes = nodes_t
            self._prev_octree_elements = elements_t
            lat = _lattice_extent(octree, nodes_t)
            if lat is not None:
                (self._prev_octree_npa, self._domain_lo, self._domain_span,
                 self._domain_span_host) = lat
            else:
                self._prev_octree_npa = self._infer_full_grid_size(nodes_t)
                self._domain_lo = nodes_t.min(dim=0).values
                self._domain_span = nodes_t.max(dim=0).values - self._domain_lo
                self._domain_span_host = None

            # Reset solver tracking state (matches parent _build_mesh_state)
            self.residual_history = []
            self.relative_residual_history = []
            self.newton_iterations = 0
            self.initial_residual = None
            self.final_residual = None
            self.final_relative_residual = None
            self.line_search_alphas = []
            # Initialised here, never reset.  This is the load ramp's position,
            # owned by whoever drives it, not state derived from the mesh: step()
            # rebuilds this mesh, so overwriting it put every load step back at
            # full load before it solved.  Dropping the line outright is not the
            # answer either -- objects that reach here before any ramp then have
            # no attribute at all.
            self.current_load_scale = getattr(self, "current_load_scale", 1.0)
            self._initial_objective_values = {}

            # Initialize solver cache into _mesh_cache
            self._init_solver_cache()
        else:
            # Fall back to grid-based parent (no affine constraints)
            self.affine_constraints = []
            super()._build_mesh_state()

    def _min_element_size_from_span(self):
        """``min(span / (npa - 1))`` in float32, as a Python float (the finest
        leaf edge of the mesh; ``NitscheNeoHookean`` sets
        ``_min_element_size`` from it).  On the host when the span came from
        the lattice (``_lattice_extent``): the same float32 operations."""
        npa = list(self._prev_octree_npa)
        host = getattr(self, "_domain_span_host", None)
        if host is not None:
            q = host / np.maximum(np.asarray(npa, dtype=np.float32) - np.float32(1), np.float32(1))
            return float(q.min())
        span = self._domain_span
        npa_t = torch.tensor(npa, dtype=span.dtype, device=span.device)
        return float((span / (npa_t - 1).clamp(min=1)).min())

    @staticmethod
    def _infer_full_grid_size(nodes_t):
        """Infer per-axis full grid dimensions from (possibly sparse) node coords.

        For octree meshes, only active element corners are present (a subset of
        the full (2^depth+1)^3 grid).  We recover the full grid size by finding
        the minimum nonzero spacing along each axis.

        Returns (npa_x, npa_y, npa_z) as a Python tuple of ints.
        """
        lo = nodes_t.min(dim=0).values
        hi = nodes_t.max(dim=0).values
        span = hi - lo
        npas = []
        for ax in range(3):
            ux = torch.unique(nodes_t[:, ax])
            if len(ux) < 2:
                npas.append(2)
                continue
            diffs = ux[1:] - ux[:-1]
            min_sp = diffs.min()
            npas.append(torch.round(span[ax] / min_sp).long().item() + 1)
        return tuple(npas)

    @_prof.timed("warm_start_interp")
    def _interpolate_displacement(self, old_mesh, old_disp):
        """Transfer the displacement from an old octree mesh onto the current one.

        ``old_mesh`` is a ``transfer.field_mesh(self)`` snapshot taken before
        the rebuild, ``old_disp`` the ``(V_old, D)`` displacement on it.  The
        keyed ``TransferOp`` (stage C2) copies values at shared nodes bit for
        bit, evaluates the old finite-element field at new nodes inside the
        old mesh (exact for refinement), copies the nearest assigned node to
        nodes outside it (today's rule), and ties hanging nodes.  It replaced
        a position match and a dense (V_rem x M_old) element-box test.
        Dirichlet BCs and hanging constraints are then re-applied.
        """
        from .transfer import transfer_to_field

        try:
            new_u, op = transfer_to_field(self, old_mesh, old_disp)
        except ValueError as exc:  # meshes that are not on one octree lattice
            self.log(f"  Displacement warm-start skipped: {exc}")
            return
        self.log(f"  Displacement warm-start: {op.summary()}")

        # Write to warp field and apply constraints.  ``new_u`` is a scratch
        # buffer assembled from indexed copies and is non-leaf; detach so
        # ``wp.from_torch`` does not trigger the ".grad on non-leaf" warning.
        _scalar = getattr(self.dtype, "_wp_scalar_type_", self.dtype)
        _torch_dtype = torch.float64 if _scalar == wp.float64 else torch.float32
        self.u.dof_values = wp.from_torch(
            new_u.detach().to(dtype=_torch_dtype).contiguous(),
            dtype=self.dtype,
        )

        n_nodes = self.space.node_count()
        _launch(
            _apply_bc_to_field,
            dim=n_nodes,
            inputs=[
                self.u.dof_values,
                self.bc_values_f32,
                self.free_mask_f32,
                self.bc_mask_f32,
            ],
            device=self.device,
        )
        if self._has_affine_constraints:
            self._enforce_affine_constraints(self.bc_values_f32)

    def load_octree_mesh(
        self,
        nodes,
        elements,
        edge_hanging=None,
        face_hanging=None,
        interpolate=True,
    ):
        """Load an octree hex mesh and rebuild solver state.

        Args:
            nodes: (V, 3) node coordinates on a regular cubic grid
                with shape (2**depth+1)^3 dividing the domain.
            elements: (M, 8) hex element connectivity.
            edge_hanging: (H_e, 3) [slave, m1, m2] constraints.
            face_hanging: (H_f, 5) [slave, m1, m2, m3, m4] constraints.
            interpolate: If True and a previous octree mesh exists, interpolate
                the current displacement onto the new mesh as initial guess.
        """
        # Ensure nodes is a GPU torch tensor
        nodes_t = torch.as_tensor(nodes, dtype=torch.float32, device=self.device)

        # Capture old state before rebuild (for interpolation)
        old_state = None
        if (
            interpolate
            and getattr(self, "_prev_octree_nodes", None) is not None
            and getattr(self, "_prev_octree_elements", None) is not None
            and hasattr(self, "u")
        ):
            from .transfer import field_mesh

            old_disp = wp.to_torch(self.u.dof_values).clone()  # (V_old, 3) f32
            old_state = (field_mesh(self), old_disp)

        octree_mesh = {
            "nodes": nodes_t,
            "elements": elements,
        }
        if edge_hanging is not None:
            octree_mesh["edge_hanging"] = edge_hanging
        if face_hanging is not None:
            octree_mesh["face_hanging"] = face_hanging
        self.params.update({"octree_mesh": octree_mesh})
        self._build_mesh_state()

        if old_state is not None:
            self._interpolate_displacement(*old_state)


def _lattice_extent(octree, nodes_t):
    """``(npa, domain_lo, domain_span, span_host)`` of a mesh dictionary from
    its referenced cut's integer lattice, with one host read, or None (no
    referenced cut: the caller uses ``_infer_full_grid_size`` and the node
    extremes, which read every node coordinate back).

    The values equal those formulas bit for bit: ``nodes.min/max`` along an
    axis is the float32 position of the extreme lattice coordinate (positions
    rise with the coordinate and rounding to float32 is monotone), computed
    with the frame's float64 arithmetic and rounded once; the smallest
    spacing between distinct coordinates is the smallest leaf (every corner
    lies on the lattice of the smallest leaf size, and the smallest leaf
    spans one such step), so ``npa = (i_max - i_min) / s_min + 1`` (2 for a
    flat axis).  ``domain_lo`` / ``domain_span`` stay the device reductions;
    ``span_host`` holds the same float32 values on the host.  The node
    extremes come back in the same read and must equal the lattice's, else
    the cut does not describe the nodes (they were moved) and None.
    """
    from .octree_cut import referenced_cut

    c = referenced_cut(octree)
    if c is None or c.n_nodes == 0 or c.n_elems == 0 or nodes_t.dtype != torch.float32:
        return None
    ijk = c.node_ijk
    lo_t = nodes_t.min(dim=0).values
    hi_t = nodes_t.max(dim=0).values
    info = torch.cat([ijk.amin(dim=0).double(), ijk.amax(dim=0).double(),
                      c.elem_level.max().reshape(1).double(), lo_t.double(), hi_t.double()]).tolist()
    lo_i, hi_i, lmax = [int(v) for v in info[:3]], [int(v) for v in info[3:6]], int(info[6])
    s_min = 1 << (c.depth - lmax)
    npa = tuple(2 if a == b else (b - a) // s_min + 1 for a, b in zip(lo_i, hi_i))
    fr = c.frame
    lo = np.array([o + float(i) * h for o, i, h in zip(fr.origin, lo_i, fr.spacing)], dtype=np.float32)
    hi = np.array([o + float(i) * h for o, i, h in zip(fr.origin, hi_i, fr.spacing)], dtype=np.float32)
    if (np.array(info[7:10], dtype=np.float32) != lo).any() or (np.array(info[10:13], dtype=np.float32) != hi).any():
        return None
    return (npa, lo_t, hi_t - lo_t, hi - lo)

