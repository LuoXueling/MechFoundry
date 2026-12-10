"""Non-fatal guards for solver configurations that silently change the answer.

``linear_solver="matrix_free_cg"`` applies only the bulk tangent integrand in
its matvec (abstract_field.py, the matrix-free branch of ``step``).  It never
calls ``_add_to_tangent``, so on a field that adds tangent terms there -- the
diffuse Nitsche boundary terms of ``NitscheNeoHookean`` -- the Krylov solve
uses a different operator from the residual it is meant to reduce.  Newton
then converges slowly or not at all, and the adjoint (which reuses the same
matvec) is wrong.  Today nothing says so.  ``nitsche_matrix_free_guard``
decides what happens: "warn" (default) logs once per class, "raise" refuses,
"off" is silent.
"""

from __future__ import annotations

import warnings

_WARNED_CLASSES = set()


def _adds_tangent_terms(field) -> bool:
    from .abstract_field import AbstractField

    return type(field)._add_to_tangent is not AbstractField._add_to_tangent


def matrix_free_guard(field):
    mode = str(field.params.get("nitsche_matrix_free_guard", "warn")).lower()
    if mode == "off" or not _adds_tangent_terms(field):
        return
    if mode not in ("warn", "raise"):
        raise ValueError(
            f"nitsche_matrix_free_guard must be 'warn', 'raise' or 'off', got {mode!r}"
        )
    cls = type(field).__name__
    msg = (
        f"linear_solver='matrix_free_cg' on {cls}: the matrix-free matvec omits "
        f"the _add_to_tangent terms (the Nitsche boundary tangent), so Newton "
        f"and the adjoint use the wrong operator.  Use linear_solver='cg'."
    )
    if mode == "raise":
        raise RuntimeError(msg)
    if cls in _WARNED_CLASSES:
        return
    _WARNED_CLASSES.add(cls)
    log = getattr(field, "log", None)
    if callable(log):
        log("WARNING: " + msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
