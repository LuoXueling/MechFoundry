"""Total potential energy of the diffuse-Nitsche neo-Hookean body.

``NitscheNeoHookean`` solves R(u) = 0, with R assembled by
``_evaluate_residual``.  For the default symmetric Nitsche form
(``symmetry_sign = +1``), R is exactly the gradient of

    Pi(u) = sum_std  w_q W(F)                               (standard quadrature,
                                                              phi_weight baked in)
          + sum_band w_q [ phi_w W(F) - s_b phi_w b.u
                           + chi_D ( (P(F) grad_phi) . psi_D(u - u_bar)
                                     + beta/2 |grad_phi| |psi_D(u - u_bar)|^2 )
                           - chi_N  t_bar.u max(0, -grad_phi.n_face) ]
          - s_b f_body . u - s_b f_neumann . u              (cached load vectors)

with W the strain energy of ``neoHookean.py``, chi_D / chi_N the per-point
gates of the Nitsche integrand (``psi > 0.5`` and ``phi > threshold``; they
depend on phi, not on u, so Pi is smooth in u) and s_b the current load scale.
The exact Hessian of Pi is the tangent with ``skip_d2P=False``.  The
derivation is in ``nitsche_energy.md`` next to this module.

Pi uses the same quadratures, per-point arrays (phi, grad phi, beta, u_bar,
psi_D, t_bar), material floor and gates as the residual, and accumulates in
float64.  The non-symmetric (``sym_neg``) and no-symmetry (``no_sym``) forms
are not gradients of any functional, so ``total_energy`` refuses them.

The module is imported lazily; its integrands are built on first use and
cached on the field, so importing it compiles nothing.
"""

from __future__ import annotations

import warp as wp
import warp.fem as fem


# ---------------------------------------------------------------------------
# Integrand factories
# ---------------------------------------------------------------------------
def _make_volume_energy_integrand(scalar_dtype, spatial_material: bool):
    """W(F) of ``NeoHookean`` (3-D); the quadrature weights carry phi_weight."""
    _neg_two_thirds = scalar_dtype(-2.0 / 3.0)
    _half = scalar_dtype(0.5)
    _three = scalar_dtype(3.0)

    if spatial_material:

        @fem.integrand
        def volume_energy_spatial(
            s: fem.Sample, u: fem.Field, material: fem.Field,
            mu: scalar_dtype, kappa: scalar_dtype,
        ):
            props = fem.inner(material, s)
            E_qp = scalar_dtype(props[0])
            nu_qp = scalar_dtype(props[1])
            mu_qp = E_qp / (scalar_dtype(2.0) * (scalar_dtype(1.0) + nu_qp))
            kappa_qp = E_qp / (
                scalar_dtype(3.0) * (scalar_dtype(1.0) - scalar_dtype(2.0) * nu_qp)
            )
            F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
            J = wp.determinant(F)
            lnJ = wp.log(J)
            I1 = wp.ddot(F, F)
            return _half * mu_qp * (wp.pow(J, _neg_two_thirds) * I1 - _three) + (
                _half * kappa_qp * lnJ * lnJ
            )

        return volume_energy_spatial

    @fem.integrand
    def volume_energy(
        s: fem.Sample, u: fem.Field, mu: scalar_dtype, kappa: scalar_dtype,
    ):
        F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
        J = wp.determinant(F)
        lnJ = wp.log(J)
        I1 = wp.ddot(F, F)
        return _half * mu * (wp.pow(J, _neg_two_thirds) * I1 - _three) + (
            _half * kappa * lnJ * lnJ
        )

    return volume_energy


def _make_nitsche_energy_integrand(
    B_vals,
    scalar_dtype,
    phi_floor: float,
    sharp_volumetric: bool,
    nitsche_phi_threshold: float,
    spatial_material: bool,
    acceleration,
):
    """Band energy whose first variation is ``_make_nitsche_stress`` (sign +1).

    Line for line the counterpart of ``NitscheNeoHookean._make_nitsche_stress``
    with ``correction=False`` and ``symmetry_sign=+1``: same per-point arrays,
    phi weight, floor, gates and body/Neumann terms.
    """
    _neg_two_thirds = scalar_dtype(-2.0 / 3.0)
    _one_third = scalar_dtype(1.0 / 3.0)
    _phi_floor = scalar_dtype(phi_floor)
    _one_minus_floor = scalar_dtype(1.0 - phi_floor)
    _half = scalar_dtype(0.5)
    _one = scalar_dtype(1.0)
    _three = scalar_dtype(3.0)
    _sharp_k = scalar_dtype(100.0)
    _sharp_vol = sharp_volumetric
    _phi_thr = scalar_dtype(nitsche_phi_threshold)
    _spatial_material = spatial_material
    vec3_t = wp.types.vector(length=3, dtype=scalar_dtype)
    body_const = wp.constant(
        vec3_t(*[float(B_vals[i]) if i < len(B_vals) else 0.0 for i in range(3)])
    )
    acceleration_const = wp.constant(
        vec3_t(
            *[
                float(acceleration[i]) if i < len(acceleration) else 0.0
                for i in range(3)
            ]
        )
    )

    @fem.integrand
    def nitsche_energy(
        s: fem.Sample,
        u: fem.Field,
        material: fem.Field,
        mu: scalar_dtype,
        kappa: scalar_dtype,
        phi_arr: wp.array(dtype=wp.float32),
        grad_phi_arr: wp.array(dtype=wp.vec3),
        grad_phi_mag_arr: wp.array(dtype=wp.float32),
        beta_arr: wp.array(dtype=wp.float32),
        u_bar_arr: wp.array(dtype=wp.vec3),
        t_bar_arr: wp.array(dtype=wp.vec3),
        psi_D_arr: wp.array(dtype=wp.vec3),
        psi_N_arr: wp.array(dtype=wp.float32),
        n_face_arr: wp.array(dtype=wp.vec3),
        qp_active_arr: wp.array(dtype=wp.int32),
        body_load_scale: scalar_dtype,
    ):
        qp = s.qp_index
        if qp_active_arr[qp] == 0:
            return scalar_dtype(0.0)

        phi = scalar_dtype(phi_arr[qp])
        gp_raw = grad_phi_arr[qp]
        gp = vec3_t(
            scalar_dtype(gp_raw[0]), scalar_dtype(gp_raw[1]), scalar_dtype(gp_raw[2])
        )
        grad_phi_mag = scalar_dtype(grad_phi_mag_arr[qp])
        beta = scalar_dtype(beta_arr[qp])
        if _spatial_material:
            material_qp = fem.inner(material, s)
            E_qp = scalar_dtype(material_qp[0])
            nu_qp = scalar_dtype(material_qp[1])
            mu = E_qp / (scalar_dtype(2.0) * (scalar_dtype(1.0) + nu_qp))
            kappa = E_qp / (
                scalar_dtype(3.0) * (scalar_dtype(1.0) - scalar_dtype(2.0) * nu_qp)
            )

        F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
        J = wp.determinant(F)
        lnJ = wp.log(J)
        J_m23 = wp.pow(J, _neg_two_thirds)
        I1 = wp.ddot(F, F)
        W = _half * mu * (J_m23 * I1 - _three) + _half * kappa * lnJ * lnJ

        if _sharp_vol:
            _hs = _half * (_one + wp.tanh(_sharp_k * (phi - _half)))
            phi_weight = _one_minus_floor * _hs * phi + _phi_floor
        else:
            phi_weight = _one_minus_floor * phi + _phi_floor
        u_at_qp = fem.inner(u, s)
        local_body = body_const
        if _spatial_material:
            local_body = local_body + scalar_dtype(material_qp[2]) * acceleration_const
        result = phi_weight * W - body_load_scale * phi_weight * wp.dot(
            u_at_qp, local_body
        )

        psi_D_raw = psi_D_arr[qp]
        psi_D = vec3_t(
            scalar_dtype(psi_D_raw[0]),
            scalar_dtype(psi_D_raw[1]),
            scalar_dtype(psi_D_raw[2]),
        )
        if psi_D[0] > 0.5 or psi_D[1] > 0.5 or psi_D[2] > 0.5:
            if phi > _phi_thr:
                ub_raw = u_bar_arr[qp]
                u_bar_v = vec3_t(
                    scalar_dtype(ub_raw[0]),
                    scalar_dtype(ub_raw[1]),
                    scalar_dtype(ub_raw[2]),
                )
                gap_D = wp.cw_mul(psi_D, u_at_qp - u_bar_v)
                F_inv_T = wp.transpose(wp.inverse(F))
                iso = mu * J_m23
                P = iso * F + (kappa * lnJ - iso * I1 * _one_third) * F_inv_T
                # Its variation is consistency + symmetry of the residual.
                result = result + wp.dot(P * gp, gap_D)
                result = result + _half * beta * grad_phi_mag * wp.dot(gap_D, gap_D)

        psi_N = psi_N_arr[qp]
        if psi_N > 0.5:
            if phi > _phi_thr:
                tb_raw = t_bar_arr[qp]
                t_bar_v = vec3_t(
                    scalar_dtype(tb_raw[0]),
                    scalar_dtype(tb_raw[1]),
                    scalar_dtype(tb_raw[2]),
                )
                nf_raw = n_face_arr[qp]
                nf = vec3_t(
                    scalar_dtype(nf_raw[0]),
                    scalar_dtype(nf_raw[1]),
                    scalar_dtype(nf_raw[2]),
                )
                dphi_dn = wp.max(scalar_dtype(0.0), -wp.dot(gp, nf))
                result = result - wp.dot(t_bar_v, u_at_qp) * dphi_dn

        return result

    return nitsche_energy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _symmetry_sign(field) -> float:
    mode = field.params.get("_symmetry_sign_mode", "default")
    return {"default": 1.0, "sym_neg": -1.0, "no_sym": 0.0}.get(mode, 1.0)


def _check_supported(field):
    if field.dim != 3:
        raise NotImplementedError("total_energy: the Nitsche body is 3-D only")
    if _symmetry_sign(field) != 1.0:
        raise ValueError(
            "total_energy: only the symmetric Nitsche form (symmetry_sign=+1) is "
            "the gradient of an energy; 'sym_neg' and 'no_sym' have none "
            "(see core/nitsche_energy.md)"
        )
    use_hidden_phi = getattr(field, "_use_phase_field_design", None)
    if use_hidden_phi is not None and use_hidden_phi():
        raise NotImplementedError("total_energy: hidden-phi designs are not supported")


def _integrands(field):
    """Build (once per field and configuration) the two energy integrands."""
    sd = field._integrand_scalar_dtype
    pf = float(field._phi_floor)
    key = (
        sd,
        pf,
        bool(field.params.get("sharp_volumetric", False)),
        float(field.params.get("nitsche_phi_threshold", pf)),
        bool(field._has_spatial_material),
        tuple(float(b) for b in field.params.get("B", (0.0,) * 3)),
        tuple(float(a) for a in field.params.get("material_acceleration", (0.0,) * 3)),
    )
    cache = getattr(field, "_energy_integrands", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    vol = _make_volume_energy_integrand(sd, key[4])
    band = _make_nitsche_energy_integrand(
        key[5], sd, key[1], key[2], key[3], key[4], key[6]
    )
    field._energy_integrands = (key, vol, band)
    return vol, band


def _scalar_integral(integrand, fields, values, quadrature, device):
    out = wp.zeros(1, dtype=wp.float64, device=device)
    fem.integrate(
        integrand,
        fields=fields,
        values=values,
        quadrature=quadrature,
        accumulate_dtype=wp.float64,
        output=out,
    )
    return float(out.numpy()[0])


def _dot_f64(a, b) -> float:
    ta = wp.to_torch(a).double().reshape(-1)
    tb = wp.to_torch(b).double().reshape(-1)
    return float((ta * tb).sum())


def _with_dofs(field, u):
    """A discrete field on ``field.space`` holding the dof values ``u``."""
    if u is None:
        return field.u
    uf = field.space.make_field()
    wp.copy(dest=uf.dof_values, src=u)
    return uf


def _external_loads(field):
    """Load vectors that ``_evaluate_residual`` subtracts (times load scale)."""
    mc = field._mesh_cache
    loads = []
    if mc.get("neumann") is not None:
        loads.append(mc["neumann"])
    elif len(getattr(field, "neumann_bcs", ())) > 0:
        loads.append(field._assemble_neumann_bcs())
    has_configured_body = (
        getattr(field.params, "B", None) is not None
        and any(b != 0.0 for b in field.params.B)
    ) or (
        field._has_spatial_material
        and any(a != 0.0 for a in field.params.get("material_acceleration", ()))
    )
    body = mc.get("body")
    if body is None and has_configured_body:
        body = field._assemble_body_forces(mc["domain"], mc["test"])
    if body is not None:
        loads.append(body)
    return loads


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def total_energy(field, u=None) -> float:
    """Potential energy Pi(u) whose gradient is ``field``'s raw residual.

    Args:
        field: a built ``NitscheNeoHookean`` (symmetric Nitsche, frozen beta).
        u: optional dof array (same dtype and length as ``field.u.dof_values``);
           defaults to the current ``field.u``.

    Returns:
        Pi as a Python float, accumulated in float64.  It is evaluated at the
        field's current Nitsche data (u_bar and t_bar as scaled by the last
        ``_scale_nitsche_bc_fields``) and at ``field.current_load_scale``, the
        state that ``_evaluate_residual`` uses.  Hard (projected) Dirichlet and
        hanging-node constraints are not part of Pi; they restrict its domain.
    """
    _check_supported(field)
    vol, band = _integrands(field)
    uf = _with_dofs(field, u)
    sd = field._integrand_scalar_dtype
    device = field.device
    mat = getattr(field, "material_field", field.e)

    # Standard path: phi_weight is baked into the quadrature weights.
    std_fields = {"u": uf}
    if field._has_spatial_material:
        std_fields["material"] = field.material_field
    energy = _scalar_integral(
        vol,
        std_fields,
        {"mu": sd(field.mu), "kappa": sd(field.kappa)},
        field._default_quadrature(),
        device,
    )

    # Nitsche band, per chunk or flat, with the residual's own arrays.
    if getattr(field, "_nitsche_chunks", None):
        parts = [(field._nitsche_values(c), c.quadrature) for c in field._nitsche_chunks]
    else:
        parts = [(field._nitsche_values(), field._correction_quadrature)]
    for values, quadrature in parts:
        energy += _scalar_integral(
            band, {"u": uf, "material": mat}, values, quadrature, device
        )

    scale = float(field.current_load_scale)
    for load in _external_loads(field):
        energy -= scale * _dot_f64(load, uf.dof_values)
    return energy


def residual(field, u=None):
    """Raw residual R = dPi/du (before condensation and projection)."""
    if u is not None:
        saved = wp.clone(field.u.dof_values)
        wp.copy(dest=field.u.dof_values, src=u)
    try:
        mc = field._mesh_cache
        if getattr(field, "_current_preprocessed_e", None) is None:
            field._current_preprocessed_e = field.e
        return field._evaluate_residual(
            mc["domain"], mc["test"], mc["boundary"], mc["bd_test"],
            neumann_load=mc["neumann"], body_force=mc["body"],
        )
    finally:
        if u is not None:
            wp.copy(dest=field.u.dof_values, src=saved)


def tangent(field, u=None, exact: bool = True):
    """Raw tangent K = dR/du as a fresh BSR (before condensation and projection).

    ``exact=True`` includes the d2P block of the symmetry term, so K is the
    Hessian of ``total_energy``; ``exact=False`` drops it (``skip_d2P=True``).
    The matrix uses the field's tangent accumulation type
    (float64 when ``tangent_f64``).
    """
    if u is not None:
        saved = wp.clone(field.u.dof_values)
        wp.copy(dest=field.u.dof_values, src=u)
    try:
        mc = field._mesh_cache
        if getattr(field, "_current_preprocessed_e", None) is None:
            field._current_preprocessed_e = field.e
        sd = field._integrand_scalar_dtype
        values = {"mu": sd(field.mu), "kappa": sd(field.kappa)}
        values.update(field._extra_integrate_values())
        fields = {
            "u": field.u, "du": mc["trial"], "v": mc["test"],
            "e": field._current_preprocessed_e,
        }
        if field._has_spatial_material:
            fields["material"] = field.material_field
        acc = field._tangent_accumulate_dtype()
        K = fem.integrate(
            field._tangent_integrand,
            fields=fields,
            values=values,
            quadrature=field._default_quadrature(),
            accumulate_dtype=acc,
            output_dtype=acc,
            **field._extra_integrate_kwargs(),
        )
        K = field._post_tangent_assembly(K)
        field._add_to_tangent(K, skip_d2P=not exact)
        field._add_diagonal_tangent(K)
        return K
    finally:
        if u is not None:
            wp.copy(dest=field.u.dof_values, src=saved)
