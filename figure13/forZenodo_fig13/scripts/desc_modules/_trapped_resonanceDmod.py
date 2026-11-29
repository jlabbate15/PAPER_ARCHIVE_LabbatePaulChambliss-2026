"""Modified trapped EP resonance: Delta_res integrand at fixed B_crit = 1/λ.

Duplicate of ``_trapped_resonance.py`` (``"trapped EP resonance"``). The original
phase-space average (paper eq. 3.11)

    Δ_res(s) = Σ_w ∫dα ∫dλ vτ_b δ_res / (2 ∫dα ∫dl/B)

integrates over the pitch. Here the integral over 1/λ is removed and the
integrand is evaluated at user-specified 1/λ = B_crit (``pitch_invs``):

    D_res(ρ, B_crit) = ∂Δ_res/∂(1/λ) = Σ_w Σ_α vτ_b δ_res / (B_crit² · 2 N_α ⟨∫dl/B⟩_α)

in 1/T, the counterpart of ``"Gamma_c(B_crit)"`` in DESC's
``_fast_ion_GammaCmod.py``. δ_res = Σ_q res_weight · Δs_q⁴ is the pitch-local
quantity that ``compute_delta_res_Bcrit.py`` sums over ρ; D_res weights it by the
phase-space measure vτ_b.

This module is NOT imported by ``desc.compute.__init__``. To use it::

    import desc.compute
    import desc.compute._trapped_resonanceDmod
    desc.compute._build_data_index()
    from desc.compute._trapped_resonanceDmod import TrappedResonanceBcrit

``TrappedResonanceBcrit`` takes the same arguments as ``TrappedResonance`` and
``pitch_invs`` is required; its ``compute`` returns the dict above.
"""

from desc.backend import jnp

from ..integrals.bounce_integral import Bounce1D
from ..objectives._trapped_resonance import TrappedResonance
from ._trapped_resonance import (
    _bounce1D_doc,
    _build_eta_grid,
    _compute1D,
    _is_valid_value,
    _masked_sum,
    _resonance_physics,
    _alpha_drift_integrand,
    _s_drift_integrand,
    _v_tau,
)
from ..utils import safediv
from .data_index import register_compute_fun


def _phase_space_density(
    vtau_out, f_res, pitch_inv, fl_length, num_alpha=None, fill_value=jnp.nan
):
    """Per-pitch integrand of ``_phase_space_average`` (no pitch quadrature weight).

    D(ρ, p) = Σ_w Σ_α vτ_b f_res / p² / (2 N_α ⟨∫dl/B⟩_α).
    Masking and order of sums follow ``_phase_space_average``.

    Returns
    -------
    D : jnp.ndarray, shape (rho, pitch)
    """
    if num_alpha is None:
        num_alpha = vtau_out.shape[1]
    f_res_clean = jnp.where(
        _is_valid_value(f_res, fill_value), f_res, jnp.zeros_like(f_res)
    )
    integrand = vtau_out * f_res_clean[:, jnp.newaxis, :, :]
    pitch_inv_4d = pitch_inv[:, jnp.newaxis, :, jnp.newaxis]
    pitch_mask = _is_valid_value(pitch_inv_4d, fill_value)
    integrand_mask = _is_valid_value(vtau_out, fill_value) & pitch_mask
    safe_pitch_inv = jnp.where(pitch_mask, pitch_inv_4d, jnp.ones_like(pitch_inv_4d))
    per_pitch = jnp.where(
        integrand_mask, integrand / safe_pitch_inv**2, 0.0
    )  # (rho, alpha, pitch, well)
    alpha_summed = per_pitch.sum(axis=1)  # (rho, pitch, well)
    numerator = _masked_sum(
        alpha_summed, mask=_is_valid_value(alpha_summed, fill_value), axis=-1
    )  # (rho, pitch)
    return safediv(numerator, 2 * num_alpha * fl_length[:, jnp.newaxis])


@register_compute_fun(
    name="trapped EP resonance(B_crit)",
    label=(
        "\\frac{\\partial \\Delta_{\\mathrm{res}}}{\\partial \\lambda^{-1}}"
        "\\vert_{\\lambda^{-1} = B_{\\mathrm{crit}}}"
    ),
    units="T^{-1}",
    units_long="inverse Tesla",
    description="Integrand of the phase-space-averaged trapped EP resonance "
    "penalty Delta_res with respect to the inverse pitch 1/λ, evaluated at "
    "1/λ = B_crit (no integral over 1/λ). Returned as a dict; key 'D_res' has "
    "shape (num rho, num B_crit).",
    dim=1,
    params=[],
    transforms={"grid": []},
    profiles=[],
    coordinates="r",
    data=["iota", "min_tz |B|", "max_tz |B|", "Psi"],
    grid_requirement={"is_meshgrid": True},
    public=False,
    **_bounce1D_doc,
)
def _trapped_EP_resonance_B_crit(params, transforms, profiles, data, **kwargs):
    """Trapped particle resonance penalty integrand at fixed 1/λ = B_crit.

    Identical to ``_trapped_EP_resonance`` in stages 0-2. Stage 3 keeps the
    phase-space average of eq. (3.11) but removes the quadrature over 1/λ:

        D_res(ρ, B_crit) = Σ_w Σ_α vτ_b δ_res / (B_crit² · 2 N_α ⟨∫dl/B⟩_α)

    so that Σ_k w_k D_res(ρ, p_k) reproduces the objective for the pitch
    quadrature (p_k, w_k). Requires ``pitch_invs`` (the B_crit values).

    Three stages:
      0. Construct 3D eta and PSA grids; evaluate field data on them.
      1. Bounce integrals  (per-surface, via ``_compute1D`` / ``batch_map``)
      2. Resonance physics  (cross-surface, via ``_resonance_physics``)
      3. Phase-space average (via ``_phase_space_average``)
    """
    from quadax import simpson

    from .utils import _compute as compute_fun
    from .utils import _parse_parameterization, get_profiles, get_transforms

    num_pitch = kwargs.get("num_pitch", None)
    num_well = 1
    M = kwargs.get("M", 1)
    N = kwargs.get("N", 1)
    nfp = kwargs.get("nfp", None)
    KE_frac = kwargs.get("KE_frac", None)
    pitch_invs = kwargs.get("pitch_invs", None)
    if pitch_invs is None:
        raise ValueError("trapped EP resonance(B_crit) requires pitch_invs (B_crit).")
    rho_res = kwargs.get("rho_res", None)
    eta_res = kwargs.get("eta_res", None)
    res_arr = kwargs.get("res_arr", None)
    p_arr = kwargs.get("p_arr", None)
    q_arr = kwargs.get("q_arr", None)
    quad = kwargs.get("quad", None)
    surf_batch_size = kwargs.get("surf_batch_size", 1)
    num_eta = kwargs.get("num_eta", None)
    weight_method = kwargs.get("weight_method", "linear")
    Delta_Omega = kwargs.get("Delta_Omega", None)
    wd_blur = kwargs.get("wd_blur", 1.25)
    fill_value = kwargs.get("fill_value", 11)
    eq = kwargs.get("eq", None)
    zeta = kwargs.get("zeta", None)
    stab_sacrifice = kwargs.get("stab_sacrifice", False)
    bt_filter_flag = kwargs.get("bt_filter_flag", False)
    cropping_DOmega = kwargs.get("cropping_DOmega", False)

    # --- 0. Build 3D grids and evaluate field data on them ---
    base_grid = transforms["grid"]
    iotas = base_grid.compress(data["iota"])
    rhos = base_grid.compress(base_grid.nodes[:, 0])

    eta_vals = jnp.linspace(0, 2 * jnp.pi, num_eta, endpoint=False)
    ft_denom = N * nfp - iotas * M
    alpha_per_rho = eta_vals[None, :] * ft_denom[:, None] / nfp

    eta_desc_grid = _build_eta_grid(eq, rhos, alpha_per_rho, zeta, iotas, params)
    eta_grid = eta_desc_grid.source_grid

    alpha_psa = jnp.linspace(0, 2 * jnp.pi, num_eta, endpoint=False)
    psa_desc_grid = eq._get_rtz_grid(
        rhos,
        alpha_psa,
        zeta,
        coordinates="raz",
        iota=iotas,
        params=params,
    )
    psa_grid = psa_desc_grid.source_grid

    eta_data_keys = list(Bounce1D.required_names) + [
        "cvdrift0",
        "gbdrift (periodic)",
        "cvdrift (periodic)",
        "iota",
        "min_tz |B|",
        "max_tz |B|",
    ]
    psa_bounce_keys = list(Bounce1D.required_names) + [
        "min_tz |B|",
        "max_tz |B|",
        "|B|",
    ]
    all_needed_keys = list(set(eta_data_keys + psa_bounce_keys))

    # Pre-compute all transitive dependencies on the base grid (which has
    # spacing for surface integrals).  This gives us 1D intermediates like
    # iota_den, iota_num, Psi, etc. that the 3D grids cannot compute.
    internal_profiles = get_profiles(all_needed_keys, eq)
    base_data = compute_fun(
        eq,
        all_needed_keys,
        params,
        get_transforms(all_needed_keys, eq, base_grid, jitable=True),
        internal_profiles,
        data=data,
    )

    # Seed only per-surface (coordinates="r") quantities onto the 3D grids.
    # 3D quantities will be recomputed with proper angular resolution.
    from .data_index import data_index as _data_index

    _p = _parse_parameterization(eq)
    seed_1d = {}
    for key, val in base_data.items():
        entry = _data_index.get(_p, {}).get(key, None)
        if entry is not None and entry.get("coordinates", "") == "r":
            seed_1d[key] = val

    eta_seed = {
        key: eta_desc_grid.copy_data_from_other(val, base_grid)
        for key, val in seed_1d.items()
    }
    data_eta = compute_fun(
        eq,
        eta_data_keys,
        params,
        get_transforms(eta_data_keys, eq, eta_desc_grid, jitable=True),
        internal_profiles,
        data=eta_seed,
    )

    psa_seed = {
        key: psa_desc_grid.copy_data_from_other(val, base_grid)
        for key, val in seed_1d.items()
    }
    data_psa = compute_fun(
        eq,
        psa_bounce_keys,
        params,
        get_transforms(psa_bounce_keys, eq, psa_desc_grid, jitable=True),
        internal_profiles,
        data=psa_seed,
    )

    # --- 1. Bounce integrals on the eta grid ---
    # Build a global pitch grid from the base grid's min/max |B|, which is
    # computed from the equilibrium's full Fourier resolution and is independent
    # of num_transit.  This avoids the pitch grid shifting with num_transit
    # when the eta-grid field lines sample more of the surface at higher nt.
    # Use Bounce1D.get_pitch_inv_quad with simp=True (genuine Simpson quadrature)
    # so the returned weight is paired correctly with the pitch values, rather
    # than discarding the quadrature weight and re-deriving a uniform one.
    # Note simpson2 rounds num_pitch to an odd count and adds 2 boundary points,
    # so the actual pitch count may differ slightly from num_pitch.
    if pitch_invs is None:
        B_min_base = base_grid.compress(base_data["min_tz |B|"])  # (num_rho,)
        B_max_base = base_grid.compress(base_data["max_tz |B|"])  # (num_rho,)
        B_min_scalar = jnp.min(B_min_base)
        B_max_scalar = jnp.max(B_max_base)
        p_global, w_global = Bounce1D.get_pitch_inv_quad(
            jnp.array([B_min_scalar]), jnp.array([B_max_scalar]), num_pitch, simp=True
        )
        pitch_invs_use = p_global[0]
        pitch_inv_weight_use = w_global[0]
    else:
        pitch_invs_use = pitch_invs
        pitch_inv_weight_use = None

    def drifts(data_in):
        bounce = Bounce1D(eta_grid, data_in, quad, is_reshaped=True)
        points = bounce.points(data_in["pitch_inv"], num_well=num_well)
        v_tau, _alpha_drift, _s_drift = bounce.integrate(
            [_v_tau, _alpha_drift_integrand, _s_drift_integrand],
            data_in["pitch_inv"],
            data_in,
            ["cvdrift0", "gbdrift (periodic)", "cvdrift (periodic)"],
            num_well=num_well,
        )
        _alpha_drift = safediv(_alpha_drift, v_tau)
        _s_drift = safediv(_s_drift, v_tau)
        return _alpha_drift, _s_drift, points, v_tau, data_in

    alpha_drift_out, s_drift_out, points, vtau_out, _data = _compute1D(
        drifts,
        {
            "cvdrift0": data_eta["cvdrift0"],
            "gbdrift (periodic)": data_eta["gbdrift (periodic)"],
            "cvdrift (periodic)": data_eta["cvdrift (periodic)"],
        },
        data_eta,
        eta_grid,
        num_pitch,
        surf_batch_size,
        pitch_invs=pitch_invs_use,
        pitch_inv_weight=pitch_inv_weight_use,
    )

    # --- 1b. Barely-trapped filter ---
    # Zero out wells whose poloidal bounce width delta_chi > 2.5*pi.
    if bt_filter_flag:
        points_0 = points[0]  # zeta at bounce start, shape (rho, alpha, pitch, well)
        points_1 = points[1]  # zeta at bounce end
        iotas_bc = jnp.broadcast_to(
            iotas[..., None, None, None],
            (iotas.shape[0], points_0.shape[1], points_0.shape[2], points_0.shape[3]),
        )
        delta_chi = jnp.abs(jnp.abs(points_0 - points_1) * (M * iotas_bc - N * nfp))
        s_drift_out = jnp.where(delta_chi < float(2 * jnp.pi), s_drift_out, fill_value)

    # --- 2. Resonance physics (cross-surface) ---
    res = _resonance_physics(
        alpha_drift_out,
        s_drift_out,
        vtau_out,
        iotas,
        rhos,
        rho_res,
        KE_frac,
        nfp,
        M,
        N,
        res_arr,
        q_arr,
        eta_vals,
        eta_res,
        weight_method,
        Delta_Omega,
        wd_blur,
        fill_value,
        stab_sacrifice,
        cropping_DOmega,
    )

    # --- 3. Phase-space average on the PSA grid, per pitch (no 1/λ quadrature) ---
    if True:
        num_alpha_psa = psa_grid.num_poloidal

        def drifts_vtau(data_local):
            bounce = Bounce1D(psa_grid, data_local, quad, is_reshaped=True)
            v_tau = bounce.integrate(
                [_v_tau],
                data_local["pitch_inv"],
                data_local,
                [],
                num_well=num_well,
            )[0]
            return v_tau, data_local

        vtau_psa, _data_psa = _compute1D(
            drifts_vtau,
            {},
            data_psa,
            psa_grid,
            num_pitch,
            surf_batch_size,
            pitch_invs=pitch_invs_use,
            pitch_inv_weight=pitch_inv_weight_use,
        )
        num_rho_psa = psa_grid.num_rho
        if vtau_psa.ndim == 3 and vtau_psa.shape[0] == num_rho_psa * num_alpha_psa:
            vtau_psa = vtau_psa.reshape(
                num_rho_psa, num_alpha_psa, vtau_psa.shape[1], vtau_psa.shape[2]
            )

        # Field-line length ∫dl/B = ∫dζ/B^ζ, matching both the
        # registered "fieldline length" quantity (_geometry.py) and the dl/dζ
        # Jacobian Bounce1D.integrate applies internally. Integrate over the
        # full multi-transit ζ domain and mean over α
        Bzeta_psa = Bounce1D.reshape(psa_grid, data_psa["B^zeta"])
        num_transit = kwargs.get("num_transit", 1)
        n_1t = len(zeta) // num_transit
        # Normalize by length of single toroidal transit.
        fl_length = jnp.abs(
            simpson(1 / Bzeta_psa[..., :n_1t], x=zeta[:n_1t], axis=-1).mean(axis=1)
        )

        D_res = _phase_space_density(
            vtau_psa,
            res["f_res"],
            _data_psa["pitch_inv"],
            fl_length,
            num_alpha=num_alpha_psa,
            fill_value=fill_value,
        )
        data["trapped EP resonance(B_crit)"] = {
            **res,
            "D_res": D_res,  # (rho, pitch)
            "vtau_psa": vtau_psa,  # (rho, alpha, pitch, well)
            "fl_length": fl_length,  # (rho,)
            "pitch_inv": _data["pitch_inv"],
            "res_arr": res_arr,
            "p_arr": p_arr,
            "q_arr": q_arr,
            "rhos": rhos,
        }

    return data


class TrappedResonanceBcrit(TrappedResonance):
    """``TrappedResonance`` returning D_res(ρ, B_crit) instead of the pitch average.

    Same arguments as ``TrappedResonance``; ``pitch_invs`` (B_crit values) is
    required. ``compute`` returns the dict of ``"trapped EP resonance(B_crit)"``.
    """

    def __init__(self, eq, *args, pitch_invs=None, **kwargs):
        if pitch_invs is None:
            raise ValueError("TrappedResonanceBcrit requires pitch_invs (B_crit).")
        super().__init__(eq, *args, pitch_invs=pitch_invs, **kwargs)
        self._key = "trapped EP resonance(B_crit)"
