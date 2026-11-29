#!/usr/bin/env python3
"""Run one proximal-lsq-exact optimization with all knobs as CLI args.

Mirrors ``trappedres_objopt_proximal_lsq.ipynb`` exactly but is invokable
from a SLURM job. Writes ``manifest.json`` with all hyperparameters and final
metrics (max/mean TrappedResonance penalty, |f_C|/B^3 stats, mean iota,
aspect ratio, mirror ratio, |F|/F_scale, constraint-violation magnitudes).

Usage (single run):

    python proximal_lsq_scan_run.py \
        --reference wout_new_QA_aScaling_desc.h5 \
        --output-dir scan_runs/job_001 \
        --target-aspect-ratio 6.0 --target-nfp 4 \
        --helicity-m 1 --helicity-n 1 \
        --iota-bounds-low -inf --iota-bounds-high -0.42 \
        --aspect-ratio-bounds-low 4.0 --aspect-ratio-bounds-high 7.0 \
        --qs-max-norm 0.005 \
        --continuation-stages 0.30 0.20 0.10 0.05 0.025 0.01 0.005 \
        --solve-ftol 5e-3 --perturb-order 2 --initial-trust-radius 1.0 \
        --k-max 6

Constraints used by the aggregator (defaults match the user's targets):

    QS:    max |f_C|/scales['B']^3  <=  --constraint-qs-max  (default 0.005)
    iota:  |mean(iota)|             >=  --constraint-iota-min (default 0.42)
    AR:    aspect_ratio             <=  --constraint-aspect-max (default 7.0)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

# --- ``set_device`` MUST come before any other ``desc`` import.
# We delay parsing args slightly so we can honor --device.
def _peek_device(argv: list[str]) -> str:
    for i, a in enumerate(argv):
        if a == "--device" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--device="):
            return a.split("=", 1)[1]
    return "gpu"


_DEVICE = _peek_device(sys.argv[1:])
from desc import set_device  # noqa: E402

set_device(_DEVICE)

import numpy as np  # noqa: E402

import desc.objectives  # noqa: F401, E402  (avoid circular import via desc.equilibrium)
from desc.continuation import solve_continuation_automatic  # noqa: E402
from desc.equilibrium import EquilibriaFamily, Equilibrium  # noqa: E402
from desc.geometry import FourierRZToroidalSurface  # noqa: E402
from desc.grid import ConcentricGrid, LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402
from desc.objectives import (  # noqa: E402
    AspectRatio,
    FixBoundaryR,
    FixBoundaryZ,
    FixCurrent,
    FixPressure,
    FixPsi,
    ForceBalance,
    MirrorRatio,
    ObjectiveFunction,
    QuasisymmetryBoozer,
    QuasisymmetryTwoTerm,
    QuasisymmetryTwoTermNormalized,
    RotationalTransform,
    TrappedResonance,
)
from desc.objectives.normalization import compute_scaling_factors  # noqa: E402
from desc.optimize import Optimizer  # noqa: E402
from desc.vmec import VMECIO  # noqa: E402
import jax.numpy as jnp  # noqa: E402


class LogTrappedResonance(TrappedResonance):
    """TrappedResonance with element-wise log(1+|r|) applied to residuals.

    Overrides compute() so the transform is seen by compute_scaled,
    compute_scaled_error, and compute_unscaled — all of which call
    self.compute() internally. The Jacobian is automatically transformed
    via JAX autodiff through the log1p.
    """

    def compute(self, params, constants=None):
        r = super().compute(params, constants)
        return jnp.log1p(jnp.abs(r))


# ----------------------------- helpers ---------------------------------------


def _reference_equilibrium(path: str) -> Equilibrium:
    ref = load(path)
    return ref[-1] if isinstance(ref, EquilibriaFamily) else ref


def _profile_kwargs(eq_ref: Equilibrium) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if eq_ref.electron_temperature is not None:
        kw["electron_temperature"] = eq_ref.electron_temperature
        kw["electron_density"] = eq_ref.electron_density
        kw["ion_temperature"] = eq_ref.ion_temperature
        kw["atomic_number"] = eq_ref.atomic_number
    else:
        kw["pressure"] = eq_ref.pressure
    if eq_ref.anisotropy is not None:
        kw["anisotropy"] = eq_ref.anisotropy
    if eq_ref.iota is not None:
        kw["iota"] = eq_ref.iota
    else:
        kw["current"] = eq_ref.current
    return kw


def build_cold_start_axisymmetric_equilibrium(
    reference_path: str,
    aspect_ratio: float | None,
    nfp: int | None,
    continuation_verbose: int = 2,
) -> tuple[Equilibrium, Equilibrium, dict[str, float]]:
    """Returns (cold_eq, eq_ref, info_dict)."""
    eq_ref = _reference_equilibrium(reference_path)
    data = eq_ref.compute(["V", "R0/a", "<|B|>_vol"])
    V_t = float(data["V"])
    ref_kappa = float(data["R0/a"])
    B_vol_ref = float(data["<|B|>_vol"])
    nfp_out = int(nfp) if nfp is not None else int(eq_ref.NFP)
    kappa = float(aspect_ratio) if aspect_ratio is not None else ref_kappa
    a = (V_t / (2 * np.pi**2 * kappa)) ** (1.0 / 3.0)
    R0 = kappa * a
    Psi_new = 2 * np.pi * B_vol_ref * R0 * (R0 - np.sqrt(R0**2 - a**2))
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, a],
        modes_R=np.array([[0, 0], [1, 0]]),
        Z_lmn=[0.0, -a],
        modes_Z=np.array([[0, 0], [-1, 0]]),
        NFP=nfp_out,
        sym=eq_ref.sym,
    )
    prof = _profile_kwargs(eq_ref)
    eq = Equilibrium(
        L=eq_ref.L, M=eq_ref.M, N=eq_ref.N,
        L_grid=eq_ref.L_grid, M_grid=eq_ref.M_grid, N_grid=eq_ref.N_grid,
        Psi=Psi_new, NFP=nfp_out, sym=eq_ref.sym,
        surface=surf, spectral_indexing=eq_ref.spectral_indexing,
        **prof,
    )
    eqfam = solve_continuation_automatic(eq, verbose=continuation_verbose)
    eq_out = eqfam[-1]
    chk = eq_out.compute(["V", "R0/a", "<|B|>_vol"])
    B_vol_new = float(chk["<|B|>_vol"])
    info = {
        "V_ref": V_t, "V_after": float(chk["V"]),
        "R0_over_a_ref": ref_kappa, "R0_over_a_requested": kappa,
        "R0_over_a_after": float(chk["R0/a"]),
        "Psi_ref": float(eq_ref.Psi), "Psi_new": Psi_new,
        "B_vol_ref": B_vol_ref, "B_vol_after": B_vol_new,
        "B_vol_rel_error": (B_vol_new - B_vol_ref) / B_vol_ref,
        "NFP_ref": int(eq_ref.NFP), "NFP_new": nfp_out,
    }
    print(
        f"Cold-start: NFP={nfp_out}, AR_req={kappa:.4f}, AR_after={info['R0_over_a_after']:.4f}, "
        f"<|B|>_vol_ref={B_vol_ref:.4f} T -> achieved={B_vol_new:.4f} T "
        f"({info['B_vol_rel_error']:+.3%})"
    )
    return eq_out, eq_ref, info


def _seed_3d_from_reference(
    eq_cold: Equilibrium, eq_ref: Equilibrium, scale: float, solve_verbose: int = 2,
) -> tuple[Equilibrium, dict[str, Any]]:
    """Inject scale*ref_3d_modes into cold-start, then re-solve onto GS manifold."""
    info: dict[str, Any] = {"scale": scale}
    if scale == 0:
        return eq_cold, info
    for basis_attr, lmn_attr in (("R_basis", "R_lmn"), ("Z_basis", "Z_lmn")):
        cold_modes = np.asarray(getattr(eq_cold.surface, basis_attr).modes)
        ref_modes = np.asarray(getattr(eq_ref.surface, basis_attr).modes)
        ref_lmn = np.asarray(getattr(eq_ref.surface, lmn_attr))
        new_lmn = np.asarray(getattr(eq_cold.surface, lmn_attr)).copy()
        n_seeded = 0
        for i, m in enumerate(cold_modes):
            if m[2] == 0:
                continue
            j = np.where((ref_modes == m).all(axis=1))[0]
            if j.size == 1 and ref_lmn[j[0]] != 0.0:
                new_lmn[i] = scale * ref_lmn[j[0]]
                n_seeded += 1
        setattr(eq_cold.surface, lmn_attr, new_lmn)
        seeded = np.asarray(getattr(eq_cold.surface, lmn_attr))
        mask = cold_modes[:, 2] != 0
        l2 = float(np.linalg.norm(seeded[mask])) if mask.any() else 0.0
        mx = float(np.max(np.abs(seeded[mask]))) if mask.any() else 0.0
        info[f"{lmn_attr}_n_seeded"] = n_seeded
        info[f"{lmn_attr}_l2"] = l2
        info[f"{lmn_attr}_max"] = mx
        print(
            f"  Seeded {n_seeded} 3D bdry {lmn_attr} modes from reference at "
            f"scale {scale}: ||{lmn_attr}_3D||2={l2:.3e}, max|.|={mx:.3e}"
        )
    print("  Re-solving seeded equilibrium back onto GS manifold ...")
    eq_cold.solve(verbose=solve_verbose)
    return eq_cold, info


def _3d_content(modes, coeffs):
    modes = np.asarray(modes)
    coeffs = np.asarray(coeffs)
    if modes.size == 0:
        return 0.0, 0.0, 0
    mask = modes[:, 2] != 0
    sel = coeffs[mask]
    n = int(mask.sum())
    if sel.size == 0:
        return 0.0, 0.0, 0
    return (
        float(np.linalg.norm(sel)),
        float(np.max(np.abs(sel))),
        n,
    )


def diagnostics(
    eq_work: Equilibrium,
    *,
    qs_rho_grid: np.ndarray,
    iota_bounds: tuple[float, float] | None,
    iota_target: float | None,
    mirror_bounds: tuple[float, float] | None,
    label: str,
    verbose: bool = True,
) -> dict[str, Any]:
    scales = compute_scaling_factors(eq_work)
    F_scale = scales["f"]
    B_scale = scales["B"]
    fb_grid = ConcentricGrid(
        L=eq_work.L_grid, M=eq_work.M_grid, N=eq_work.N_grid,
        NFP=eq_work.NFP, sym=eq_work.sym,
    )
    F_abs = np.asarray(eq_work.compute(["|F|"], grid=fb_grid)["|F|"])
    max_F_norm = float(np.max(F_abs)) / F_scale
    mean_F_norm = float(np.mean(F_abs)) / F_scale
    iota_grid = LinearGrid(
        L=eq_work.L_grid, M=eq_work.M_grid, N=eq_work.N_grid,
        NFP=eq_work.NFP, sym=eq_work.sym,
    )
    iota_arr = np.asarray(eq_work.compute(["iota"], grid=iota_grid)["iota"])
    iota = float(np.mean(iota_arr))
    bR_l2, bR_mx, bR_n = _3d_content(eq_work.surface.R_basis.modes, eq_work.surface.R_lmn)
    bZ_l2, bZ_mx, bZ_n = _3d_content(eq_work.surface.Z_basis.modes, eq_work.surface.Z_lmn)
    iR_l2, iR_mx, iR_n = _3d_content(eq_work.R_basis.modes, eq_work.R_lmn)
    iZ_l2, iZ_mx, iZ_n = _3d_content(eq_work.Z_basis.modes, eq_work.Z_lmn)

    qs_grid = LinearGrid(
        rho=qs_rho_grid, M=eq_work.M_grid, N=eq_work.N_grid,
        NFP=eq_work.NFP, sym=eq_work.sym,
    )
    qs_data = eq_work.compute(["f_C", "|B|"], grid=qs_grid)
    f_C = np.asarray(qs_data["f_C"])
    qs_norm = np.abs(f_C) / (B_scale ** 3)
    rho_nodes = qs_grid.nodes[:, 0]
    per_rho_max = []
    per_rho_mirror = []
    B_abs = np.asarray(qs_data["|B|"])
    for rho in qs_rho_grid:
        m = np.isclose(rho_nodes, rho)
        per_rho_max.append(float(np.max(qs_norm[m])) if m.any() else float("nan"))
        if m.any():
            Bmx, Bmn = float(np.max(B_abs[m])), float(np.min(B_abs[m]))
            per_rho_mirror.append((Bmx - Bmn) / (Bmx + Bmn))
        else:
            per_rho_mirror.append(float("nan"))
    qs_global_max = float(np.max(qs_norm))
    mirror_global_max = (
        float(np.nanmax(np.asarray(per_rho_mirror)))
        if len(per_rho_mirror) else float("nan")
    )
    aspect_ratio = float(eq_work.compute(["R0/a"])["R0/a"])
    out = {
        "label": label,
        "F_scale": float(F_scale), "B_scale": float(B_scale),
        "max_F_norm": max_F_norm, "mean_F_norm": mean_F_norm,
        "mean_iota": iota,
        "aspect_ratio": aspect_ratio,
        "qs_max_per_rho": per_rho_max, "qs_max_global": qs_global_max,
        "mirror_per_rho": per_rho_mirror, "mirror_max": mirror_global_max,
        "bdry_3d": {
            "R_l2": bR_l2, "R_max": bR_mx, "R_n": bR_n,
            "Z_l2": bZ_l2, "Z_max": bZ_mx, "Z_n": bZ_n,
        },
        "intr_3d": {
            "R_l2": iR_l2, "R_max": iR_mx, "R_n": iR_n,
            "Z_l2": iZ_l2, "Z_max": iZ_mx, "Z_n": iZ_n,
        },
    }
    if not verbose:
        return out
    print(f"    [{label}]")
    print(
        f"      |F|/F_scale  max={max_F_norm:.3e}  mean={mean_F_norm:.3e}"
    )
    if iota_bounds is not None:
        lo, hi = iota_bounds
        viol = max(lo - iota, iota - hi, 0.0)
        in_band = lo <= iota <= hi
        print(
            f"      mean(iota)   = {iota:+.6f}   bounds=({lo:+.4f}, {hi:+.4f})  "
            f"{'IN_BAND' if in_band else f'VIOL={viol:.3e}'}"
        )
    elif iota_target is not None:
        print(f"      mean(iota)   = {iota:+.6f}   (target {iota_target:+.6f})")
    print(f"      aspect_ratio = {aspect_ratio:.4f}")
    rho_str = "  ".join(
        f"rho={r:.2f}:{m:.3e}" for r, m in zip(qs_rho_grid, per_rho_max)
    )
    print(f"      max|f_C|/B^3 per surface  {rho_str}   global={qs_global_max:.3e}")
    mirror_str = "  ".join(
        f"rho={r:.2f}:{m:.3f}" for r, m in zip(qs_rho_grid, per_rho_mirror)
    )
    if mirror_bounds is not None:
        lo, hi = mirror_bounds
        in_band = all((lo <= m <= hi) for m in per_rho_mirror if not math.isnan(m))
        flag = "IN_BAND" if in_band else f"VIOL_max={mirror_global_max:.3f}"
        print(
            f"      mirror per surface  {mirror_str}   global_max={mirror_global_max:.3f}"
            f"   bounds=({lo:.2f},{hi:.2f}) {flag}"
        )
    else:
        print(
            f"      mirror per surface  {mirror_str}   global_max={mirror_global_max:.3f}"
        )
    return out


# ---------------- Trapped resonance metric (the optimization target) ---------


def trapped_resonance_metric(
    eq: Equilibrium, *, helicity_m: int, helicity_n: int,
    num_transit: int = 4,
    num_rho: int = 10, num_eta: int = 10, num_pitch: int = 10,
    num_quad: int = 24, knots_per_transit: int = 40,
    jac_chunk_size: int | None = None,
    p_max: int = 10, q_max: int = 10,
    weight_method: str = "linear",
    delta_omega: float = 0.25,
) -> dict[str, Any]:
    """Compute max / mean / per-surface TR penalty on ``eq``.

    Builds a fresh ``TrappedResonance`` objective with the same numerical settings
    used during optimization, evaluates its residual vector on ``eq.params_dict``,
    and reports max/mean/per-surface aggregates. Penalty is in TR's normalized
    units (the ``~`` units in the ObjectiveFunction print summary), matching what
    the optimizer sees — uses ``compute_scaled`` with ``weight=1``.
    """
    tr = TrappedResonance(
        eq,
        num_rho=num_rho, num_eta=num_eta, KE_frac=1, num_transit=num_transit, num_quad=num_quad,
        num_pitch=num_pitch, knots_per_transit=knots_per_transit,
        N=int(helicity_n), M=int(helicity_m),
        p_max=p_max, q_max=q_max, res_range_min=-3, res_range_max=3,
        weight_method=weight_method,
        Delta_Omega=delta_omega, fill_value=11, stab_sacrifice=False, weight=1.0,
    )
    of = ObjectiveFunction((tr,), deriv_mode="batched", jac_chunk_size=jac_chunk_size)
    of.build(verbose=0)
    x = of.x(eq)
    # compute_scaled with weight=1 gives residual/normalization, matching the
    # ``~`` / "(normalized)" values printed by the optimizer.
    res = np.array(of.compute_scaled(x), copy=True)
    res_abs = np.abs(res)
    tr_max = float(np.max(res_abs))
    tr_mean = float(np.mean(res_abs))
    tr_sumsq = float(np.sum(res_abs ** 2))
    return {
        "tr_max": tr_max, "tr_mean": tr_mean,
        "tr_sum_squares": tr_sumsq,
        "tr_per_node": res_abs.tolist(),
    }


# ----------------------------- main run --------------------------------------


def run_one_optimization(args: argparse.Namespace) -> dict[str, Any]:
    """Build cold-start, run multigrid + continuation, return the manifest."""
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    qs_rho_grid = np.array(args.qs_rho_grid, dtype=float)
    iota_bounds: tuple[float, float] | None = (
        (float(args.iota_bounds_low), float(args.iota_bounds_high))
        if args.iota_bounds_low is not None else None
    )
    iota_target: float | None = (
        float(args.iota_target) if args.iota_target is not None else None
    )
    if iota_bounds is None and iota_target is None:
        # Fall back to reference mean iota (legacy)
        iota_target = None  # set later, after eq_ref is loaded
    if args.aspect_ratio_bounds_low is None and args.aspect_ratio_bounds_high is None:
        aspect_ratio_bounds = None  # AspectRatio LSQ disabled
    else:
        aspect_ratio_bounds = (
            float(args.aspect_ratio_bounds_low),
            float(args.aspect_ratio_bounds_high),
        )
    mirror_bounds: tuple[float, float] | None = None
    if args.mirror_bounds_low is not None:
        mirror_bounds = (
            float(args.mirror_bounds_low), float(args.mirror_bounds_high),
        )
    continuation_stages = list(args.continuation_stages)

    # Resolve TR continuation bounds: pad/truncate to match QS stage count.
    # None entries mean no TR bound at that stage (current behaviour).
    tr_raw = list(args.tr_continuation_stages) if args.tr_continuation_stages else []
    if tr_raw:
        while len(tr_raw) < len(continuation_stages):
            tr_raw.append(tr_raw[-1])
        tr_stage_bounds: list[float | None] = [float(x) for x in tr_raw[:len(continuation_stages)]]
    else:
        tr_stage_bounds = [None] * len(continuation_stages)

    # Resolve TR resolution schedules (num_transit / num_well per stage).
    # If not provided, all stages use the fixed --tr-num-transit / --tr-num-well values.
    def _resolve_int_schedule(raw, default_val, n_stages):
        if raw:
            sched = list(raw)
            while len(sched) < n_stages:
                sched.append(sched[-1])
            return [int(x) for x in sched[:n_stages]]
        return [int(default_val)] * n_stages

    n_stages = len(continuation_stages)
    tr_transit_schedule = _resolve_int_schedule(
        args.tr_transit_schedule, args.tr_num_transit, n_stages)
    tr_well_schedule = _resolve_int_schedule(
        args.tr_well_schedule, args.tr_num_well, n_stages)

    # Resolve TR weight schedule (float per stage; pad with last value).
    tr_weight_raw = list(args.tr_weight_schedule) if args.tr_weight_schedule else []
    if tr_weight_raw:
        while len(tr_weight_raw) < n_stages:
            tr_weight_raw.append(tr_weight_raw[-1])
        tr_weight_schedule: list[float] = [float(x) for x in tr_weight_raw[:n_stages]]
    else:
        tr_weight_schedule = [float(args.trapped_res_weight)] * n_stages

    t0 = time.time()
    if getattr(args, "checkpoint", None):
        # Skip cold-start: resume from a saved checkpoint equilibrium.
        print(f"Loading checkpoint: {args.checkpoint}")
        eq_cold = load(args.checkpoint)
        nfp = int(eq_cold.NFP)
        cold_info = {"checkpoint": args.checkpoint}
        seed_info: dict[str, Any] = {"scale": 0.0, "checkpoint": args.checkpoint}
        print(f"  NFP={nfp}  L={eq_cold.L}  M={eq_cold.M}  N={eq_cold.N}")
        if iota_target is None and iota_bounds is None:
            raise ValueError("--iota-target or --iota-bounds-low/high required with --checkpoint")
    else:
        eq_cold, eq_ref, cold_info = build_cold_start_axisymmetric_equilibrium(
            args.reference,
            aspect_ratio=args.target_aspect_ratio,
            nfp=args.target_nfp,
            continuation_verbose=args.continuation_verbose,
        )
        nfp = int(eq_cold.NFP)
        if iota_bounds is None and iota_target is None:
            iota_grid = LinearGrid(
                L=eq_ref.L_grid, M=eq_ref.M_grid, N=eq_ref.N_grid,
                NFP=eq_ref.NFP, sym=eq_ref.sym, axis=False,
            )
            iota_target = float(
                np.mean(np.asarray(eq_ref.compute("iota", grid=iota_grid)["iota"]))
            )
            print(f"Iota target fell back to reference mean = {iota_target:+.6f}")

    # Resolve QS helicity (literal N for QuasisymmetryTwoTerm)
    qs_helicity = (int(args.helicity_m), int(args.helicity_n) * nfp)
    qs_kind = (
        "QA" if qs_helicity == (1, 0)
        else "QH" if (qs_helicity[0] == 1 and qs_helicity[1] == nfp)
        else "QP" if (qs_helicity[0] == 0 and qs_helicity[1] == nfp)
        else "custom"
    )
    print(
        f"NFP={nfp}; QS helicity (M, N_full) = {qs_helicity} "
        f"(HELICITY_M={args.helicity_m}, HELICITY_N={args.helicity_n} per-FP; {qs_kind})"
    )

    if not getattr(args, "checkpoint", None):
        # 3D seed (skipped when resuming from checkpoint)
        seed_info: dict[str, Any] = {"scale": float(args.seed_3d_scale)}
        if args.seed_3d_scale > 0:
            eq_cold, seed_info = _seed_3d_from_reference(
                eq_cold, eq_ref, scale=float(args.seed_3d_scale),
                solve_verbose=args.continuation_verbose,
            )

    diag_initial = diagnostics(
        eq_cold, qs_rho_grid=qs_rho_grid, iota_bounds=iota_bounds,
        iota_target=iota_target, mirror_bounds=mirror_bounds, label="initial cold-start",
    )

    # ----- Per-stage / per-k optimization -----
    optimizer = Optimizer("proximal-lsq-exact")
    eq_work = eq_cold
    history: list[dict[str, Any]] = []

    k_start = int(getattr(args, "k_start", 1))
    for k in range(k_start, args.k_max + 1):
        if args.qs_continuation_k1_only and k > 1:
            # Fix objective at the tightest QS bound for all higher multigrid steps.
            k_stages = list(zip(
                [continuation_stages[-1]],
                [tr_stage_bounds[-1]],
                [tr_transit_schedule[-1]],
                [tr_well_schedule[-1]],
            ))
        else:
            k_stages = list(zip(
                continuation_stages, tr_stage_bounds,
                tr_transit_schedule, tr_well_schedule,
            ))
        for stage_idx, (qs_max_norm, tr_max_norm, stage_transit, stage_well) in enumerate(
            k_stages
        ):
            tr_label = f" tr_bound={tr_max_norm}" if tr_max_norm is not None else ""
            label = (
                f"k={k} stage {stage_idx+1}/{len(continuation_stages)}"
                f" qs_bound={qs_max_norm}{tr_label}"
                f" tr_res={stage_transit}/{stage_well}"
            )
            print(f"\n--- Multigrid {label}, helicity={qs_helicity} ({qs_kind}) ---")
            objective = build_objective(
                eq_work, qs_max_norm=qs_max_norm,
                qs_rho_grid=qs_rho_grid, qs_helicity=qs_helicity,
                iota_target=iota_target, iota_bounds=iota_bounds,
                aspect_ratio_bounds=aspect_ratio_bounds,
                target_aspect_ratio=args.target_aspect_ratio,
                mirror_bounds=mirror_bounds,
                helicity_m=args.helicity_m, helicity_n=args.helicity_n,
                iota_weight=args.iota_weight, qs_weight=args.qs_weight,
                aspect_ratio_weight=args.aspect_ratio_weight,
                mirror_ratio_weight=args.mirror_ratio_weight,
                trapped_res_weight=args.trapped_res_weight,
                tr_num_transit=stage_transit,
                tr_num_well=stage_well,
                tr_num_rho=args.tr_num_rho,
                tr_num_eta=args.tr_num_eta,
                tr_num_pitch=args.tr_num_pitch,
                tr_weight_method=args.tr_weight_method,
                tr_delta_omega=args.tr_delta_omega,
                tr_stab_sacrifice=args.tr_stab_sacrifice,
                tr_num_quad=args.tr_num_quad,
                tr_knots_per_transit=args.tr_knots_per_transit,
                tr_jac_chunk_size=args.tr_jac_chunk_size,
                tr_max_norm=tr_max_norm,
                tr_log_transform=args.tr_log_transform,
                tr_p_max=args.tr_p_max,
                tr_q_max=args.tr_q_max,
                qs_norm_psi_r=args.qs_norm_psi_r,
                qs_boozer=args.qs_boozer,
                bmin_variance_weight=args.bmin_variance_weight,
                bmin_num_field_lines=args.bmin_num_field_lines,
                bmin_num_transit=args.bmin_num_transit,
                bmin_num_zeta=args.bmin_num_zeta,
                bmin_use_softmin=args.bmin_use_softmin,
                bmin_softmin_alpha=args.bmin_softmin_alpha,
            )
            constraints = build_constraints(eq_work, k=k)
            opt_options = {
                "perturb_options": {
                    "order": args.perturb_order, "verbose": 0,
                },
                "solve_options": {
                    "ftol": args.solve_ftol, "xtol": args.solve_xtol,
                    "gtol": args.solve_gtol, "verbose": 0,
                },
                "initial_trust_radius": args.initial_trust_radius,
            }
            if args.x_scale == "ess":
                opt_options["ess_alpha"] = args.ess_alpha
                opt_options["ess_order"] = args.ess_order
                opt_options["ess_min_value"] = args.ess_min_value
            try:
                eq_work, _ = eq_work.optimize(
                    objective=objective,
                    constraints=constraints,
                    optimizer=optimizer,
                    ftol=args.outer_ftol, xtol=args.outer_xtol, gtol=args.outer_gtol,
                    maxiter=(args.outer_maxiter_final if (k == args.k_max and args.outer_maxiter_final is not None) else args.outer_maxiter),
                    x_scale=args.x_scale,
                    verbose=3,
                    copy=True,
                    options=opt_options,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR during optimize at {label}: {exc!r}")
                history.append({"label": label, "error": repr(exc)})
                # Stop further multigrid steps; manifest will note the failure.
                break
            diag = diagnostics(
                eq_work, qs_rho_grid=qs_rho_grid, iota_bounds=iota_bounds,
                iota_target=iota_target, mirror_bounds=mirror_bounds, label=f"after {label}",
            )
            history.append({"label": label, "diag": diag})
        else:
            # save per-k checkpoint
            ckpt = out_dir / f"after_k_{k}.h5"
            eq_work.save(str(ckpt))
            try:
                wout = out_dir / f"wout_after_k_{k}.nc"
                VMECIO.save(eq_work, str(wout), verbose=0)
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: VMECIO.save failed for k={k}: {exc!r}")
            continue
        # We hit a `break` in the inner loop; bail out of multigrid.
        break

    wall_seconds = time.time() - t0

    # Final saved files
    final_h5 = out_dir / "final.h5"
    eq_work.save(str(final_h5))
    final_wout = out_dir / "final.nc"
    try:
        VMECIO.save(eq_work, str(final_wout), verbose=0)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: VMECIO.save failed for final: {exc!r}")

    # Final-state metrics
    diag_final = diagnostics(
        eq_work, qs_rho_grid=qs_rho_grid, iota_bounds=iota_bounds,
        iota_target=iota_target, mirror_bounds=mirror_bounds, label="FINAL",
    )
    diag_num_transit = args.diag_tr_num_transit if args.diag_tr_num_transit is not None else args.tr_num_transit
    tr_metric = trapped_resonance_metric(
        eq_work, helicity_m=args.helicity_m, helicity_n=args.helicity_n,
        num_transit=diag_num_transit,
        num_rho=args.tr_num_rho, num_eta=args.tr_num_eta, num_pitch=args.tr_num_pitch,
        num_quad=args.tr_num_quad, knots_per_transit=args.tr_knots_per_transit,
        jac_chunk_size=args.tr_jac_chunk_size,
        p_max=args.tr_p_max, q_max=args.tr_q_max,
        weight_method=args.tr_weight_method, delta_omega=args.tr_delta_omega,
    )
    print(
        f"\nFINAL TR (max={tr_metric['tr_max']:.3e}, mean={tr_metric['tr_mean']:.3e}, "
        f"sumsq={tr_metric['tr_sum_squares']:.3e})"
    )

    # Constraint check
    qs_violation = max(0.0, diag_final["qs_max_global"] - args.constraint_qs_max)
    iota_abs = abs(diag_final["mean_iota"])
    iota_violation = max(0.0, args.constraint_iota_min - iota_abs)
    aspect_violation = max(0.0, diag_final["aspect_ratio"] - args.constraint_aspect_max)
    constraint = {
        "qs_max_target":       float(args.constraint_qs_max),
        "qs_max_actual":       float(diag_final["qs_max_global"]),
        "qs_satisfied":        bool(qs_violation == 0.0),
        "qs_violation":        float(qs_violation),
        "iota_min_target":     float(args.constraint_iota_min),
        "iota_abs_actual":     float(iota_abs),
        "iota_satisfied":      bool(iota_violation == 0.0),
        "iota_violation":      float(iota_violation),
        "aspect_max_target":   float(args.constraint_aspect_max),
        "aspect_actual":       float(diag_final["aspect_ratio"]),
        "aspect_satisfied":    bool(aspect_violation == 0.0),
        "aspect_violation":    float(aspect_violation),
        "all_satisfied":       bool(
            qs_violation == 0.0 and iota_violation == 0.0 and aspect_violation == 0.0
        ),
    }

    manifest = {
        "schema_version": 1,
        "run_id": args.run_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_seconds": wall_seconds,
        "device": _DEVICE,
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "node": os.environ.get("SLURMD_NODENAME"),
        },
        "args": vars(args),
        "cold_start": cold_info,
        "seed_3d": seed_info,
        "qs_helicity": {
            "M": qs_helicity[0], "N_full": qs_helicity[1],
            "kind": qs_kind, "nfp": nfp,
            "trapped_resonance_M": int(args.helicity_m),
            "trapped_resonance_N_per_FP": int(args.helicity_n),
        },
        "diag_initial": diag_initial,
        "diag_final": diag_final,
        "tr_metric": tr_metric,
        "constraints": constraint,
        "history": history,
    }
    manifest_path = out_dir / "manifest.json"
    try:
        with open(manifest_path, "w") as f:
            json.dump(_jsonify(manifest), f, indent=2)
        print(f"\nWrote manifest: {manifest_path}")
    except Exception as exc:  # noqa: BLE001
        # Manifest serialization failed (e.g. unrecognized array-like). Don't
        # take down the whole job -- the equilibrium files are already saved
        # and ``scan_postprocess.py`` can rebuild the manifest from them.
        print(
            f"\nWARNING: failed to write manifest.json: {exc!r}\n"
            f"final.h5 / final.nc are still saved at {out_dir}; rerun "
            f"scan_postprocess.py to regenerate the manifest."
        )
    return manifest


def build_objective(
    eq_work: Equilibrium, *,
    qs_max_norm: float,
    qs_rho_grid: np.ndarray, qs_helicity: tuple[int, int],
    iota_target: float | None, iota_bounds: tuple[float, float] | None,
    aspect_ratio_bounds: tuple[float, float] | None,
    target_aspect_ratio: float | None = None,
    mirror_bounds: tuple[float, float] | None,
    helicity_m: int, helicity_n: int,
    iota_weight: float, qs_weight: float,
    aspect_ratio_weight: float, mirror_ratio_weight: float,
    trapped_res_weight: float,
    tr_num_transit: int = 4,
    tr_num_well: int = 1,
    tr_num_rho: int = 10,
    tr_num_eta: int = 10,
    tr_num_pitch: int = 10,
    tr_weight_method: str = "linear",
    tr_delta_omega: float = 0.25,
    tr_stab_sacrifice: bool = False,
    tr_num_quad: int = 24,
    tr_knots_per_transit: int = 40,
    tr_jac_chunk_size: int | None = None,
    tr_max_norm: float | None = None,
    tr_log_transform: bool = False,
    tr_p_max: int = 10,
    tr_q_max: int = 10,
    qs_norm_psi_r: bool = False,
    qs_boozer: bool = False,
    bmin_variance_weight: float = 0.0,
    bmin_num_field_lines: int = 16,
    bmin_num_transit: int = 2,
    bmin_num_zeta: int = 100,
    bmin_use_softmin: bool = True,
    bmin_softmin_alpha: float = 50.0,
) -> ObjectiveFunction:
    """Build the multi-objective function for one continuation stage.

    ``tr_max_norm``: if not None, adds a deadzone bound ``(0, tr_max_norm)``
    to ``TrappedResonance`` so that TR residuals below the bound are free and
    only the excess above it is penalised — analogous to how ``qs_max_norm``
    bounds ``QuasisymmetryTwoTerm``.

    ``qs_norm_psi_r``: if True, uses ``QuasisymmetryTwoTermNormalized`` (f_C/psi_r)
    instead of ``QuasisymmetryTwoTerm``, removing the psi_r∝rho bias.

    ``qs_boozer``: if True, uses ``QuasisymmetryBoozer`` — symmetry-breaking Boozer
    harmonics of |B| normalized by mean B. qs_max_norm is then |B_mn|/B ceiling.
    Mutually exclusive with qs_norm_psi_r.

    ``bmin_variance_weight``: if > 0, adds a ``BminVariance`` term penalizing
    variation of min(|B|) across field lines on each flux surface.
    """
    # QuasisymmetryBoozer requires sym=False; two-term variants use eq.sym
    if qs_boozer:
        qs_grid = LinearGrid(
            rho=qs_rho_grid, M=eq_work.M_grid, N=eq_work.N_grid,
            NFP=eq_work.NFP, sym=False,
        )
    else:
        qs_grid = LinearGrid(
            rho=qs_rho_grid, M=eq_work.M_grid, N=eq_work.N_grid,
            NFP=eq_work.NFP, sym=eq_work.sym,
        )
    rho_grid = LinearGrid(
        rho=qs_rho_grid, M=eq_work.M_grid, N=eq_work.N_grid,
        NFP=eq_work.NFP, sym=eq_work.sym,
    )
    tr_bounds_kw: dict = (
        {"bounds": (0.0, float(tr_max_norm))} if tr_max_norm is not None else {}
    )
    TR_cls = LogTrappedResonance if tr_log_transform else TrappedResonance
    if qs_boozer:
        qs_obj = QuasisymmetryBoozer(
            eq=eq_work, helicity=qs_helicity, grid=qs_grid,
            bounds=(-qs_max_norm, qs_max_norm),
            normalize=True, normalize_target=False, weight=qs_weight,
        )
    elif qs_norm_psi_r:
        qs_obj = QuasisymmetryTwoTermNormalized(
            eq=eq_work, helicity=qs_helicity, grid=qs_grid,
            bounds=(-qs_max_norm, qs_max_norm),
            normalize=True, normalize_target=False, weight=qs_weight,
        )
    else:
        qs_obj = QuasisymmetryTwoTerm(
            eq=eq_work, helicity=qs_helicity, grid=qs_grid,
            bounds=(-qs_max_norm, qs_max_norm),
            normalize=True, normalize_target=False, weight=qs_weight,
        )
    objs = []
    if trapped_res_weight > 0:
        objs.append(TR_cls(
            eq_work,
            num_rho=tr_num_rho, num_eta=tr_num_eta, KE_frac=1, num_transit=tr_num_transit, num_quad=tr_num_quad,
            num_pitch=tr_num_pitch, knots_per_transit=tr_knots_per_transit,
            N=int(helicity_n), M=int(helicity_m),
            p_max=tr_p_max, q_max=tr_q_max, res_range_min=-3, res_range_max=3,
            weight_method=tr_weight_method,
            Delta_Omega=tr_delta_omega, stab_sacrifice=tr_stab_sacrifice,
            fill_value=11, weight=trapped_res_weight,
            **tr_bounds_kw,
        ))
    objs += [
        RotationalTransform(
            eq=eq_work, target=iota_target, bounds=iota_bounds,
            grid=rho_grid, weight=iota_weight,
        ),
        qs_obj,
    ]
    # AspectRatio is optional.
    # - target_aspect_ratio set, aspect_ratio_bounds=None  →  equality (LSQ target)
    # - aspect_ratio_bounds set, target_aspect_ratio=None  →  soft box constraint
    # - both set                                           →  equality + box (unusual)
    # - neither set                                        →  AR free (only post-hoc check)
    if target_aspect_ratio is not None or aspect_ratio_bounds is not None:
        objs.append(
            AspectRatio(
                eq=eq_work,
                target=target_aspect_ratio if aspect_ratio_bounds is None else None,
                bounds=aspect_ratio_bounds,
                weight=aspect_ratio_weight,
            )
        )
    if mirror_bounds is not None:
        objs.append(
            MirrorRatio(
                eq=eq_work, grid=rho_grid,
                bounds=tuple(float(x) for x in mirror_bounds),
                weight=mirror_ratio_weight,
            )
        )
    return ObjectiveFunction(tuple(objs), deriv_mode="batched", jac_chunk_size=tr_jac_chunk_size)


def build_constraints(eq_work: Equilibrium, *, k: int) -> tuple:
    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq_work.surface.R_basis.modes[
                np.max(np.abs(eq_work.surface.R_basis.modes), 1) > k, :
            ],
        )
    )
    Z_modes = eq_work.surface.Z_basis.modes[
        np.max(np.abs(eq_work.surface.Z_basis.modes), 1) > k, :
    ]
    return (
        ForceBalance(eq=eq_work, normalize=True),
        FixBoundaryR(eq=eq_work, modes=R_modes),
        FixBoundaryZ(eq=eq_work, modes=Z_modes),
        FixPressure(eq=eq_work),
        FixCurrent(eq=eq_work),
        FixPsi(eq=eq_work),
    )


def _jsonify(obj: Any) -> Any:
    """Recursively convert numpy / JAX / Path types to JSON-compatible primitives."""
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    # JAX arrays (jax.Array / ArrayImpl) and other __array__-implementing
    # types: convert to numpy first, then recurse so nested NaN -> None gets
    # applied per element. Important: this branch must come AFTER np.ndarray
    # since ndarray itself implements __array__ but we want the fast path.
    if hasattr(obj, "__array__"):
        return _jsonify(np.asarray(obj).tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) else v
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    return obj


# ----------------------------- argparse --------------------------------------


def _maybe_inf(s: str) -> float:
    if s.lower() in ("inf", "+inf", "infinity"):
        return math.inf
    if s.lower() in ("-inf", "-infinity"):
        return -math.inf
    return float(s)


def _maybe_optional_float(s: str) -> float | None:
    if s.lower() in ("none", "null"):
        return None
    return _maybe_inf(s)


def _maybe_optional_int(s: str) -> int | None:
    if s.lower() in ("none", "null"):
        return None
    return int(s)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-id", type=str, default="run",
                   help="Identifier echoed in manifest.json")
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--reference", type=str, required=False, default=None,
                   help="Path to reference wout/eq .h5 (not required when --checkpoint is given)")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Resume from this saved .h5 instead of doing a cold start")
    p.add_argument("--k-start", type=int, default=1,
                   help="First k index to run (use with --checkpoint to skip earlier stages)")
    p.add_argument("--continuation-verbose", type=int, default=2)

    # Cold-start geometry
    p.add_argument("--target-aspect-ratio", type=_maybe_optional_float, default=6.0)
    p.add_argument("--target-nfp", type=_maybe_optional_int, default=None)
    p.add_argument("--seed-3d-scale", type=float, default=0.01)

    # Iota constraint
    p.add_argument("--iota-target", type=_maybe_optional_float, default=None,
                   help="Equality target for iota. Mutually exclusive with bounds.")
    p.add_argument("--iota-bounds-low", type=_maybe_optional_float, default=None,
                   help="Lower bound for iota (use -inf for one-sided). Set with --iota-bounds-high.")
    p.add_argument("--iota-bounds-high", type=_maybe_optional_float, default=None)

    # Aspect ratio bounds (LSQ box). Pass both as ``none`` to disable the
    # AspectRatio LSQ term entirely (only the constraint_aspect_max post-hoc
    # check then applies).
    p.add_argument("--aspect-ratio-bounds-low", type=_maybe_optional_float, default=4.0)
    p.add_argument("--aspect-ratio-bounds-high", type=_maybe_optional_float, default=7.0)

    # Mirror ratio bounds (optional)
    p.add_argument("--mirror-bounds-low", type=_maybe_optional_float, default=None)
    p.add_argument("--mirror-bounds-high", type=_maybe_optional_float, default=None)

    # QS
    p.add_argument("--qs-max-norm", type=float, default=0.005)
    p.add_argument("--qs-rho-grid", type=float, nargs="+",
                   default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--qs-norm-psi-r",
                   type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=False,
                   help="Use QuasisymmetryTwoTermNormalized (f_C/psi_r) instead of "
                        "QuasisymmetryTwoTerm, removing the psi_r∝rho bias that "
                        "preferentially optimizes outer flux surfaces.")
    p.add_argument("--qs-boozer",
                   type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=False,
                   help="Use QuasisymmetryBoozer (symmetry-breaking Boozer harmonics "
                        "of |B|, normalized by mean B) instead of QuasisymmetryTwoTerm. "
                        "qs_max_norm is then interpreted as max |B_mn|/B. "
                        "Mutually exclusive with --qs-norm-psi-r.")
    # Bmin variance
    p.add_argument("--bmin-variance-weight", type=float, default=0.0,
                   help="Weight for BminVariance objective (0 = disabled). "
                        "Penalizes variation of min(|B|) across field lines on each surface.")
    p.add_argument("--bmin-num-field-lines", type=int, default=16,
                   help="Number of field lines sampled per surface for BminVariance.")
    p.add_argument("--bmin-num-transit", type=int, default=2,
                   help="Number of toroidal transits per field line for BminVariance.")
    p.add_argument("--bmin-num-zeta", type=int, default=100,
                   help="Number of zeta points per transit for BminVariance.")
    p.add_argument("--bmin-use-softmin",
                   type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=True,
                   help="Use soft-minimum for BminVariance (default True). "
                        "Avoids non-smooth kinks that break trust-region Jacobian.")
    p.add_argument("--bmin-softmin-alpha", type=float, default=50.0,
                   help="Sharpness of soft-minimum (larger → closer to hard min). "
                        "Default 50.0.")

    p.add_argument("--continuation-stages", type=float, nargs="+",
                   default=[0.30, 0.20, 0.10, 0.05, 0.025, 0.01, 0.005])
    p.add_argument("--qs-continuation-k1-only",
                   type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=False,
                   help="Run QS continuation stages only at k=1; for k>=2 use only the "
                        "final (tightest) QS bound. Keeps the objective fixed during "
                        "higher multigrid steps.")

    # Exponential Spectral Scaling (ESS) for DOF rescaling
    p.add_argument("--x-scale", type=str, default="auto",
                   help="DOF scaling for optimizer: 'auto' (default DESC behavior), "
                        "'ess' (exponential spectral scaling), or 'jac'.")
    p.add_argument("--ess-alpha", type=float, default=1.2,
                   help="ESS decay rate: higher = stronger suppression of high modes (default: 1.2).")
    p.add_argument("--ess-order", type=lambda x: float("inf") if float(x) == 0 else float(x),
                   default=float("inf"),
                   help="ESS norm order for mode level L: 0 or inf=max(|l|,|m|,|n|), 1=diamond, 2=circular (default: inf).")
    p.add_argument("--ess-min-value", type=float, default=1e-7,
                   help="ESS floor value for the scale (default: 1e-7).")

    # Helicity (in units of NFP for HELICITY_N)
    p.add_argument("--helicity-m", type=int, default=1)
    p.add_argument("--helicity-n", type=int, default=0)

    # Weights
    p.add_argument("--iota-weight", type=float, default=50.0)
    p.add_argument("--qs-weight", type=float, default=5.0)
    p.add_argument("--aspect-ratio-weight", type=float, default=50.0)
    p.add_argument("--mirror-ratio-weight", type=float, default=5.0)
    p.add_argument("--trapped-res-weight", type=float, default=1.0)

    # Optimizer (outer)
    p.add_argument("--outer-ftol", type=float, default=1e-10)
    p.add_argument("--outer-xtol", type=float, default=1e-10)
    p.add_argument("--outer-gtol", type=float, default=1e-8)
    p.add_argument("--outer-maxiter", type=int, default=100)
    p.add_argument("--outer-maxiter-final", type=int, default=None,
                   help="maxiter for the last multigrid step (k=k_max). "
                        "Defaults to --outer-maxiter if not set.")
    p.add_argument("--initial-trust-radius", type=float, default=1.0)

    # Inner (proximal projection's eq.solve)
    p.add_argument("--solve-ftol", type=float, default=5e-3)
    p.add_argument("--solve-xtol", type=float, default=1e-6)
    p.add_argument("--solve-gtol", type=float, default=1e-6)
    p.add_argument("--perturb-order", type=int, default=2)

    # Multigrid
    p.add_argument("--k-max", type=int, default=6)

    # Aggregator constraints (target values)
    p.add_argument("--constraint-qs-max", type=float, default=0.005,
                   help="Max allowed |f_C|/B^3 (manifest constraint check)")
    p.add_argument("--constraint-iota-min", type=float, default=0.42,
                   help="Min allowed |mean(iota)|")
    p.add_argument("--constraint-aspect-max", type=float, default=7.0,
                   help="Max allowed aspect ratio")
    p.add_argument("--tr-num-transit", type=int, default=4,
                   help="num_transit for TR optimizer objective (default: 4)")
    p.add_argument("--tr-num-well", type=int, default=1,
                   help="num_well for TR optimizer objective (default: 1)")
    p.add_argument("--diag-tr-num-transit", type=int, default=None,
                   help="num_transit for final TR diagnostic metric (default: same as --tr-num-transit)")
    p.add_argument("--diag-tr-num-well", type=int, default=None,
                   help="num_well for final TR diagnostic metric (default: same as --tr-num-well)")
    p.add_argument("--tr-weight-method", type=str, default="linear",
                   choices=["linear", "bump"],
                   help="weight_method for TrappedResonance (default: linear)")
    p.add_argument("--tr-delta-omega", type=float, default=0.25,
                   help="Delta_Omega for bump weight_method (default: 0.25)")
    p.add_argument("--tr-stab-sacrifice", type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=False,
                   help="Enable stab_sacrifice in TrappedResonance (default: False)")
    p.add_argument("--tr-num-rho", type=int, default=10,
                   help="num_rho (nrho) for TR objective — radial grid points (default: 10)")
    p.add_argument("--tr-num-eta", type=int, default=10,
                   help="num_eta (nalpha) for TR objective — field-line angles (default: 10)")
    p.add_argument("--tr-num-pitch", type=int, default=10,
                   help="num_pitch (nbcrit) for TR objective — pitch angle values (default: 10)")
    p.add_argument("--tr-num-quad", type=int, default=24,
                   help="Gauss-Legendre quadrature points for bounce integrals (default: 24)")
    p.add_argument("--tr-knots-per-transit", type=int, default=40,
                   help="Spline knots per transit for field-line discretization (default: 40; source default: 100)")
    p.add_argument("--tr-jac-chunk-size", type=int, default=None,
                   help="Jacobian chunk size for TrappedResonance (default: None=full; set 1 to reduce memory)")
    p.add_argument("--tr-log-transform", type=lambda x: x.lower() in ("true", "1", "yes"),
                   default=False,
                   help="Apply element-wise log(1+|r|) to TR residuals to reduce nonlinearity at large step sizes (default: False)")
    p.add_argument("--tr-p-max", type=int, default=10,
                   help="p_max for TrappedResonance: max numerator of resonant iota rationals p/q (default: 10)")
    p.add_argument("--tr-q-max", type=int, default=10,
                   help="q_max for TrappedResonance: max denominator of resonant iota rationals p/q (default: 10)")
    p.add_argument("--tr-weight-schedule", type=float, nargs="*", default=[],
                   help="Per-stage TR weight schedule (one per QS continuation stage). "
                        "Pads last value if shorter. Default: fixed --trapped-res-weight for all stages.")
    p.add_argument("--tr-transit-schedule", type=int, nargs="*", default=[],
                   help="Per-stage num_transit schedule (one per QS continuation stage). "
                        "Pads last value if shorter than stage count. "
                        "Default: fixed --tr-num-transit for all stages.")
    p.add_argument("--tr-well-schedule", type=int, nargs="*", default=[],
                   help="Per-stage num_well schedule (one per QS continuation stage). "
                        "Pads last value if shorter than stage count. "
                        "Default: fixed --tr-num-well for all stages.")
    p.add_argument("--tr-continuation-stages", type=float, nargs="*", default=[],
                   help="TR max-norm continuation schedule, one value per QS stage "
                        "(same indexing as --continuation-stages). Values are tightened "
                        "bounds on the TR residual: residuals below the bound are free; "
                        "excess above the bound is penalised. Shorter lists are padded "
                        "with the last value; empty list (default) = no TR bound.")
    p.add_argument("--dry-run", action="store_true",
                   help="Parse args and exit before any optimization (smoke test)")

    args = p.parse_args(argv)

    # Validate iota
    has_target = args.iota_target is not None
    has_bounds = (
        args.iota_bounds_low is not None and args.iota_bounds_high is not None
    )
    if has_target and has_bounds:
        p.error("Pass either --iota-target OR --iota-bounds-{low,high}, not both.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"Args: {vars(args)}")
    if args.dry_run:
        print("[--dry-run] Args parsed successfully; exiting before optimization.")
        return 0
    run_one_optimization(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
