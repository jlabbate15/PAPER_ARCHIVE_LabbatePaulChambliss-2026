"""Modified fast ion confinement proxy: Gamma_c evaluated at fixed B_crit = 1/λ.

Duplicate of ``_fast_ion.py``. The original Gamma_c integrates over the inverse
pitch 1/λ ∈ [min |B|, max |B|]. Here the integral is removed and the integrand is
evaluated at user-specified values 1/λ = B_crit, so that the result can be summed
over ρ and compared with Σ_ρ Δ_res(ρ; B_crit).

This module is NOT imported by ``desc.compute.__init__``. To register it::

    import desc.compute
    import desc.compute._fast_ion_GammaCmod
    desc.compute._build_data_index()
"""

from functools import partial

from desc.backend import jit, jnp

from ..batching import batch_map
from ..integrals.bounce_integral import Bounce2D, BounceOptions
from ..utils import cross, dot, parse_argname_change, safediv
from .data_index import register_compute_fun

# We rewrite equivalents of Nemov et al.'s expressions (21, 22) to resolve
# the indeterminate form of the limit and use single-valued maps of physical
# coordinates. This avoids the computational issues of multivalued maps.
# The derivative (∂/∂ψ)|ϑ,ϕ belongs to flux coordinates which satisfy
# α = ϑ − χ(ψ) ϕ where α is the poloidal label of ψ,α Clebsch coordinates.
# Choosing χ = ι implies ϑ, ϕ are PEST angles.
# ∂G/∂((λB₀)⁻¹) =     λ²B₀  ∫ dℓ (1 − λ|B|/2) / √(1 − λ|B|) ∂|B|/∂ψ / |B|
# ∂V/∂((λB₀)⁻¹) = 3/2 λ²B₀  ∫ dℓ √(1 − λ|B|) R / |B|
# ∂g/∂((λB₀)⁻¹) =     λ²B₀² ∫ dℓ (1 − λ|B|/2) / √(1 − λ|B|) |∇ψ| κ_g / |B|
# K ≝ R dψ/dρ
# tan(π/2 γ_c) =
#              ∫ dℓ (1 − λ|B|/2) / √(1 − λ|B|) |∇ψ| κ_g / |B|
#              ----------------------------------------------
# (|∇ρ| ‖e_α|ρ,ϕ‖)ᵢ ∫ dℓ [ (1 − λ|B|/2)/√(1 − λ|B|) ∂|B|/∂ρ + √(1 − λ|B|) K ] / |B|


def _gamma_c_data(data):
    # The grid has to be dense enough to avoid aliasing error on |B| anyway,
    # so we might as well interplate anything smoother than |B| with one
    # Fourier series rather than transforming each term. Last term in K
    # behaves as ∂log(|B|²/(R₀B₀B^ϕ))/∂ρ |B| where R₀B₀ is a constant with
    # units Tesla meters. Smoothness is determined by positive lower bound of
    # log argument, and hence behaves as ∂log(|B|/B₀)/∂ρ |B| = ∂|B|/∂ρ.
    return {
        "|grad(psi)|*kappa_g": data["|grad(psi)|"] * data["kappa_g"],
        "|grad(rho)|*|e_alpha|r,p|": data["|grad(rho)|"] * data["|e_alpha|r,p|"],
        "|B|_r|v,p": data["|B|_r|v,p"],
        "K": data["iota_r"]
        * dot(cross(data["grad(psi)"], data["b"]), data["grad(phi)"])
        - (2 * data["|B|_r|v,p"] - data["|B|"] * data["B^phi_r|v,p"] / data["B^phi"]),
    }


def _v_tau(data, B, pitch):
    # Note v τ = 4λ⁻²B₀⁻¹ ∂I/∂((λB₀)⁻¹) where v is the particle velocity,
    # τ is the bounce time, and I is defined in Nemov et al. eq. 36.
    return safediv(2.0, jnp.sqrt(jnp.abs(1 - pitch * B)))


def _radial_drift_1(data, B, pitch):
    return (
        safediv(1 - 0.5 * pitch * B, jnp.sqrt(jnp.abs(1 - pitch * B)))
        * data["|grad(psi)|*kappa_g"]
        / B
    )


def _poloidal_drift_periodic(data, B, pitch):
    return (
        safediv(1 - 0.5 * pitch * B, jnp.sqrt(jnp.abs(1 - pitch * B)))
        * data["|B|_r|v,p"]
        + jnp.sqrt(jnp.abs(1 - pitch * B)) * data["K"]
    ) / B


def _radial_drift_2(data, B, pitch):
    return safediv(
        data["cvdrift0"] * (1 - 0.5 * pitch * B),
        jnp.sqrt(jnp.abs(1 - pitch * B)),
    )


def _poloidal_drift_secular(data, B, pitch):
    # TODO (#465), multiply by (omega + zeta) instead of zeta
    return safediv(
        (data["gbdrift (periodic)"] + data["gbdrift (secular)/phi"] * data["zeta"])
        * (1 - 0.5 * pitch * B),
        jnp.sqrt(jnp.abs(1 - pitch * B)),
    )


_B_crit_doc = {
    "B_crit": """float or jnp.ndarray :
            Shape (num B_crit, ).
            Values of the inverse pitch 1/λ = B_crit (Tesla) at which to evaluate
            the integrand of Γ_c, instead of integrating over 1/λ.
            """,
}


@register_compute_fun(
    name="Gamma_c(B_crit)",
    label=(
        # dΓ_c/d(1/λ) at 1/λ = B_crit
        "\\frac{\\partial \\Gamma_c}{\\partial \\lambda^{-1}}"
        "\\vert_{\\lambda^{-1} = B_{\\mathrm{crit}}}"
    ),
    units="T^{-1}",
    units_long="inverse Tesla",
    description="Integrand of the fast ion confinement proxy Gamma_c with respect "
    "to the inverse pitch 1/λ, evaluated at 1/λ = B_crit. Shape (num nodes, "
    "num B_crit).",
    dim=1,
    params=[],
    transforms={"grid": []},
    profiles=[],
    coordinates="r",
    data=[
        "min_tz |B|",
        "max_tz |B|",
        "B^phi",
        "B^phi_r|v,p",
        "|B|_r|v,p",
        "b",
        "grad(phi)",
        "grad(psi)",
        "|grad(psi)|",
        "|grad(rho)|",
        "|e_alpha|r,p|",
        "kappa_g",
        "iota_r",
        "V_psi",
    ]
    + Bounce2D.required_names,
    resolution_requirement="tz",
    grid_requirement={"can_fft2": True},
    **BounceOptions._doc,
    **_B_crit_doc,
)
@partial(jit, static_argnames=BounceOptions._static_argnames)
def _Gamma_c_B_crit(params, transforms, profiles, data, **kwargs):
    """Γ_c integrand at fixed 1/λ = B_crit (no integral over 1/λ).

    Identical to ``desc.compute._fast_ion._Gamma_c`` except that the quadrature
    over the inverse pitch is removed. Γ_c in ``_fast_ion.py`` is

        Γ_c = ∫ d(1/λ) λ² F(1/λ) / (V_ψ · transits/NFP · √2)

    with F(1/λ) = ⟨ ∑_wells v τ (π/2 γ_c)² ⟩_α. This returns

        λ² F(1/λ) / (V_ψ · transits/NFP · √2)   at 1/λ = B_crit,

    so that ∑ₖ wₖ Gamma_c(B_crit=xₖ) reproduces Γ_c for the quadrature (xₖ, wₖ)
    from ``Bounce2D.pitch_quad``. Values of B_crit outside [min |B|, max |B|]
    on a surface give zero (no wells).
    """
    # noqa: unused dependency
    angle = parse_argname_change(
        kwargs.get("angle", kwargs.get("theta", None)), kwargs, "theta", "angle"
    )
    B_crit = jnp.atleast_1d(jnp.asarray(kwargs["B_crit"], dtype=float))
    grid = transforms["grid"]
    opts = BounceOptions.guess(-2, grid, **kwargs)

    def Gamma_c(data):
        bounce = Bounce2D(grid, data, data["angle"], **opts)

        def fun(pitch_inv):
            points = bounce.points(pitch_inv, opts.num_well)
            v_tau, radial_drift, poloidal_drift = bounce.integrate(
                [_v_tau, _radial_drift_1, _poloidal_drift_periodic],
                pitch_inv,
                data,
                ["|grad(psi)|*kappa_g", "|B|_r|v,p", "K"],
                points,
            )
            gamma_c_pi_over_2 = jnp.arctan(
                safediv(
                    radial_drift,
                    poloidal_drift
                    * bounce.interp_to_argmin(
                        data["|grad(rho)|*|e_alpha|r,p|"], points
                    ),
                )
            )
            return (v_tau * gamma_c_pi_over_2**2).sum(-1).mean(-2)

        # No quadrature weight: evaluate the integrand at 1/λ = B_crit.
        return batch_map(fun, B_crit, opts.pitch_batch_size) / B_crit**2

    out = Bounce2D.batch(
        Gamma_c,
        _gamma_c_data(data),
        data,
        angle,
        grid,
        surf_batch_size=opts.surf_batch_size,
    )
    assert out.ndim == 2  # (num rho, num B_crit)
    data["Gamma_c(B_crit)"] = (
        grid.expand(out)
        / data["V_psi"][:, None]
        / (opts.field_period_transits / grid.NFP * 2**0.5)
    )
    return data


@register_compute_fun(
    name="<gamma_c^2>(B_crit)",
    label=(
        "\\langle (\\gamma_c^*)^2 \\rangle_{\\alpha, w}"
        "\\vert_{\\lambda^{-1} = B_{\\mathrm{crit}}}"
    ),
    units="~",
    units_long="None",
    description="Pitch-local fast ion drift measure: (gamma_c^*)^2 at 1/λ = B_crit, "
    "averaged over all existing wells on all field lines of a surface (no v tau "
    "phase-space weight, no integral over 1/λ). Wells that do not exist at this "
    "pitch are excluded from the average; surfaces with no wells give 0. "
    "Shape (num nodes, num B_crit).",
    dim=1,
    params=[],
    transforms={"grid": []},
    profiles=[],
    coordinates="r",
    data=[
        "min_tz |B|",
        "max_tz |B|",
        "B^phi",
        "B^phi_r|v,p",
        "|B|_r|v,p",
        "b",
        "grad(phi)",
        "grad(psi)",
        "|grad(psi)|",
        "|grad(rho)|",
        "|e_alpha|r,p|",
        "kappa_g",
        "iota_r",
    ]
    + Bounce2D.required_names,
    resolution_requirement="tz",
    grid_requirement={"can_fft2": True},
    **BounceOptions._doc,
    **_B_crit_doc,
)
@partial(jit, static_argnames=BounceOptions._static_argnames)
def _gamma_c_sq_B_crit(params, transforms, profiles, data, **kwargs):
    """Mean of (γ_c*)² over existing wells at fixed 1/λ = B_crit.

    Pitch-local counterpart of Σ_ρ Δ_res(ρ; B_crit) as reduced in
    ``compute_delta_res_Bcrit.py`` (Σ_{ρ,q} res_weight · Δs⁴, no v τ weight and
    no pitch integral). For each surface and B_crit this returns

        (1/N_valid) Σ_{α, w valid} (γ_c*)²,   γ_c* = (2/π) arctan(radial/poloidal),

    where a well is valid if its bounce points satisfy z1 < z2. ``Bounce2D`` pads
    missing wells with z1 = z2 = 0; those are excluded from both the sum and the
    count, so they do not dilute the mean. If no well exists on a surface at this
    B_crit (N_valid = 0), the result is 0, matching Δ_res = 0 when there is no
    resonance. Summing over ρ is left to the caller.
    """
    # noqa: unused dependency
    angle = parse_argname_change(
        kwargs.get("angle", kwargs.get("theta", None)), kwargs, "theta", "angle"
    )
    B_crit = jnp.atleast_1d(jnp.asarray(kwargs["B_crit"], dtype=float))
    grid = transforms["grid"]
    opts = BounceOptions.guess(-2, grid, **kwargs)

    def gamma_c_sq(data):
        bounce = Bounce2D(grid, data, data["angle"], **opts)

        def fun(pitch_inv):
            points = bounce.points(pitch_inv, opts.num_well)
            radial_drift, poloidal_drift = bounce.integrate(
                [_radial_drift_1, _poloidal_drift_periodic],
                pitch_inv,
                data,
                ["|grad(psi)|*kappa_g", "|B|_r|v,p", "K"],
                points,
            )
            gamma_c = (2 / jnp.pi) * jnp.arctan(
                safediv(
                    radial_drift,
                    poloidal_drift
                    * bounce.interp_to_argmin(
                        data["|grad(rho)|*|e_alpha|r,p|"], points
                    ),
                )
            )
            # Shape (ρ, α, pitch, well). Padded (absent) wells have z1 = z2.
            valid = points[0] < points[1]
            total = jnp.where(valid, gamma_c**2, 0.0).sum(-1).sum(-2)
            count = valid.sum(-1).sum(-2)
            return safediv(total, count)  # 0 where count == 0

        return batch_map(fun, B_crit, opts.pitch_batch_size)

    out = Bounce2D.batch(
        gamma_c_sq,
        _gamma_c_data(data),
        data,
        angle,
        grid,
        surf_batch_size=opts.surf_batch_size,
    )
    assert out.ndim == 2  # (num rho, num B_crit)
    data["<gamma_c^2>(B_crit)"] = grid.expand(out)
    return data
