"""Small kernels for ``AbstractField.step()``'s per-step and per-iteration work.

They live in their own module (plan rule: new kernels go into new modules) so
that adding them leaves the kernel caches of ``abstract_field.py`` and
``utils.py`` valid.  The module is imported lazily, inside ``step()``.
"""

from __future__ import annotations

from typing import Any

import warp as wp


@wp.kernel(enable_backward=False)
def _scale_bc_values_f64(
    full: wp.array(dtype=wp.float64),
    scale: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    out[i] = full[i] * scale


@wp.kernel(enable_backward=False)
def _scale_bc_values_f32(
    full: wp.array(dtype=wp.float64),
    scale: wp.float64,
    out: wp.array(dtype=wp.float32),
):
    # The product in float64, then one rounding: what the former
    # ``(full * scale).to(torch.float32)`` computed, bit for bit.
    i = wp.tid()
    out[i] = wp.float32(full[i] * scale)


def scale_bc_values(full_flat, scale, out_flat, device):
    """out = full * scale on Warp's stream, with float64 ``full``.

    ``full_flat`` and ``out_flat`` are flat scalar views (n_nodes * dim).
    Writing in place on Warp's own stream orders the update after every
    kernel that read the previous values, which a torch write would not.
    """
    kernel = _scale_bc_values_f64 if out_flat.dtype == wp.float64 else _scale_bc_values_f32
    wp.launch(
        kernel,
        dim=out_flat.shape[0],
        inputs=[full_flat, wp.float64(scale), out_flat],
        device=device,
    )


@wp.kernel(enable_backward=False)
def _masked_dot(
    a: wp.array(dtype=Any),
    b: wp.array(dtype=Any),
    mask: wp.array(dtype=Any),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    wp.atomic_add(result, 0, wp.float64(wp.dot(wp.cw_mul(a[i], mask[i]), b[i])))


def masked_dot(a, b, mask, device, result_buf=None):
    """sum_i (a_i * mask_i) . b_i in float64, as a Python float (one transfer).

    ``a``, ``b`` and ``mask`` share one vector dtype.  The atomic sum is not
    bit-reproducible; the callers use only its sign or compare it with a
    tolerance.
    """
    if result_buf is None:
        result_buf = wp.zeros(1, dtype=wp.float64, device=device)
    else:
        result_buf.zero_()
    wp.launch(_masked_dot, dim=a.shape[0], inputs=[a, b, mask, result_buf], device=device)
    return float(result_buf.numpy()[0])
