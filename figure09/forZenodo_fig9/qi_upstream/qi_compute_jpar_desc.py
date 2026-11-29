"""
compute_jpar_desc.py -- J_parallel on the firm3d trapped-map section from DESC Bounce2D, for the
Fig. 9 overlay.  Bounce integration uses Bounce2D.integrate with sqrt|1 - lambda B|,
J = int sqrt(1 - |B|/Bcrit) dl in m, energy-normalized.

    python compute_jpar_desc.py CASE_DIR EQ_H5

Every well found on the (rho, alpha) lines is placed on the section by its bounce point:
z2 (|B| rising along the line, "plus") or z1 ("minus").  The point (rho, theta_PEST = alpha + iota z,
phi = z) goes to Boozer angles with DESC (theta_B = theta_PEST + iota nu, zeta_B = phi + nu), then to
eta = Mp theta_B - Np zeta_B with the helicities of CASE_DIR/poincare_data.npz.  The DESC -> wout orientation flip is chosen by
|B| = Bcrit in the firm3d field, and points are split into the "plus"/"minus" sections by the sign of
d|B|/dl along the firm3d field line.  J is interpolated in
eta per surface onto a uniform grid.  Checks: firm3d |B| at the mapped points (should be Bcrit), and
J along the firm3d orbits.

At fixed (eta, s) a bounce-point type can occur twice when the |B| = Bcrit contour closes on the
surface (scan62), so J is gridded per sheet: sign of d|B|/dl along the line x sign of d|B|/dchi at fixed
eta.  Punctures and the starred launch point are classified the same way.

Writes CASE_DIR/jpar_desc_sheets.npz.

----------------------------------------------------------------------------------------------------
Archived copy of compute_jpar_desc_v2.py. Step 1 of the QI contour chain for Figure 9:

    qi_compute_jpar_desc.py          -> CASE_DIR/jpar_desc_sheets.npz  (J grid, not distributed)
    qi_export_fig9_contour_paths.py  -> qi_fig9_contour_paths.json     (archived in ../inputs/)

For the QI row, CASE_DIR was "conv_june" (run 2026-10-12). It contained:
  * poincare_data.npz  QI trapped-map data at Bcrit = 6.24 T (339 x 3001 returns; arrays
                       s_all, chis_all, etas_all, t_all, modBcrit, helicity_M/N/Mp/Np). Only
                       Bcrit, the helicities and the sheet/diagnostic checks use it; the J grid
                       does not depend on the puncture data.
  * traj_init.npz      launch point s0 = 0.2, eta0 = 0, chi0 (+ theta0, zeta0).
  * boozmn.nc          booz_xform file of the QI equilibrium.
and EQ_H5 was the DESC file of the same QI equilibrium. The equilibrium files and
jpar_desc_sheets.npz are not distributed.
The QI row uses the "plus_chiminus" sheet (the sheet of the launch point), gridded on
s = linspace(0.005, 0.995, 96) x 512 values of eta.

Changes from the original, for archiving: a reference to a local working directory was
removed from this docstring and this note added, and jpar_desc_sheets.npz no longer
stores the EQ_H5 file path (the original saved it as eq_file). The computation is
unchanged and was not re-run while archiving. Requires DESC (Bounce2D) and FIRM3D; note the FIRM3D import path
firm3d.trajectory_helpers._utils of the FIRM3D version used at the time.
"""

import sys
import time
from pathlib import Path

import numpy as np

from desc.objectives import GammaC  # noqa: F401  (import order: avoids a circular import in desc.compute)
from desc.backend import jnp
from desc.grid import Grid, LinearGrid
from desc.integrals import Bounce2D
from desc.integrals.quad_utils import chebgauss2
from desc.io import load

from firm3d.field.boozermagneticfield import BoozerRadialInterpolant, InterpolatedBoozerField
from firm3d.trajectory_helpers._utils import chi_eta_to_theta_zeta

NUM_RHO = 96
NUM_ALPHA = 96
NUM_TRANSIT = 8
NUM_QUAD = 48
THETA_X, THETA_Y = 32, 64
RHO_BATCH = 16
NETA = 512
GAP = 0.15            # largest eta gap (rad) bridged by the per-surface interpolation
RESOLUTION = 48


def sheets(line_slope, chi_slope):
    """Sections by sign of d|B|/dl along the line and of d|B|/dchi at fixed eta."""
    return {f"{'plus' if a > 0 else 'minus'}_chi{'plus' if b > 0 else 'minus'}":
            (np.sign(line_slope) == a) & (np.sign(chi_slope) == b) for a in (1, -1) for b in (1, -1)}


def jpar_integrand(data, B, pitch):
    return jnp.sqrt(jnp.abs(1.0 - pitch * B))


def bounce_jpar(eq, rho, alpha, bcrit, num_well):
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)
    data = eq.compute(Bounce2D.required_names, grid=grid)
    X = max(THETA_X, 2 ** int(np.floor(np.log2(max(eq.M_grid, 8)))))
    Y = max(THETA_Y, 2 ** int(np.floor(np.log2(max(eq.N_grid * eq.NFP, 32)))))
    theta = Bounce2D.compute_theta(eq, X=X, Y=Y, rho=rho)
    bounce = Bounce2D(grid, data, theta, alpha=alpha, num_transit=NUM_TRANSIT,
                      quad=chebgauss2(NUM_QUAD), spline=True)
    pitch_inv = np.full((len(rho), 1), bcrit)
    z1, z2 = bounce.points(pitch_inv, num_well=num_well)
    J = bounce.integrate(jpar_integrand, pitch_inv, points=(z1, z2), num_well=num_well)
    iota = np.asarray(grid.compress(data["iota"]))
    return np.asarray(z1)[:, :, 0], np.asarray(z2)[:, :, 0], np.asarray(J)[:, :, 0], iota


def nu_tables(eq, rho):
    grid = LinearGrid(rho=rho, M=2 * eq.M_grid, N=2 * eq.N_grid, NFP=eq.NFP, sym=False)
    d = eq.compute(["nu"], grid=grid, M_booz=2 * eq.M, N_booz=2 * eq.N)
    nu = np.asarray(grid.meshgrid_reshape(d["nu"], "rtz"))  # (rho, theta, zeta in one period)
    return np.fft.fft2(nu, axes=(1, 2)) / (nu.shape[1] * nu.shape[2])


def eval_fourier(c, theta, zeta, nfp):
    nt, nz = c.shape
    m = np.fft.fftfreq(nt) * nt
    k = np.fft.fftfreq(nz) * nz
    keep = np.abs(c) > 1e-10 * np.abs(c).max()
    mm, kk = np.meshgrid(m, k, indexing="ij")
    phase = np.outer(theta, mm[keep]) + np.outer(zeta * nfp, kk[keep])
    return np.real(np.exp(1j * phase) @ c[keep])


def to_boozer(eq, rho_pts, alpha_pts, z_pts, iota_pts, cnu, irho):
    th_pest = alpha_pts + iota_pts * z_pts
    coords = np.column_stack([rho_pts, th_pest, z_pts])
    nodes = np.asarray(eq.map_coordinates(coords, inbasis=("rho", "theta_PEST", "zeta"),
                                          outbasis=("rho", "theta", "zeta"), tol=1e-10, maxiter=80))
    nu = np.empty(len(rho_pts))
    for j in np.unique(irho):
        m = irho == j
        nu[m] = eval_fourier(cnu[j], nodes[m, 1], nodes[m, 2], eq.NFP)
    return th_pest + iota_pts * nu, z_pts + nu, int(np.isnan(nodes).any(1).sum())


def main(case_dir, eq_file):
    case_dir = Path(case_dir)
    t0 = time.time()
    z = np.load(case_dir / "poincare_data.npz", allow_pickle=True)
    M, N, Mp, Np = (int(z[k]) for k in ("helicity_M", "helicity_N", "helicity_Mp", "helicity_Np"))
    bcrit = float(z["modBcrit"])

    eq = load(str(eq_file))
    if not hasattr(eq, "compute"):
        eq = eq[-1]
    nfp = int(eq.NFP)
    rho = np.sqrt(np.linspace(0.005, 0.995, NUM_RHO))
    alpha = np.linspace(0, 2 * np.pi, NUM_ALPHA, endpoint=False)
    num_well = (2 * nfp + 4) * NUM_TRANSIT if M == 0 else 4 * NUM_TRANSIT

    Z1, Z2, J, iota = [], [], [], []
    for i0 in range(0, NUM_RHO, RHO_BATCH):
        a, b, c, d = bounce_jpar(eq, rho[i0:i0 + RHO_BATCH], alpha, bcrit, num_well)
        Z1.append(a), Z2.append(b), J.append(c), iota.append(d)
        print(f"  rho [{i0}:{i0 + RHO_BATCH}) done, {time.time() - t0:.0f} s", flush=True)
    Z1, Z2, J, iota = (np.concatenate(x) for x in (Z1, Z2, J, iota))
    valid = (Z2 > Z1) & np.isfinite(J) & (J > 0)
    nwell = valid.sum(-1)
    print(f"{case_dir.name}: Bcrit {bcrit} T, DESC iota [{iota.min():.4f}, {iota.max():.4f}]; wells per line "
          f"median {np.median(nwell):.0f}, max {nwell.max()} (num_well {num_well}); lines without wells "
          f"{100 * (nwell == 0).mean():.1f}%", flush=True)

    cnu = nu_tables(eq, rho)
    ir, ia, iw = np.nonzero(valid)
    s = rho[ir] ** 2
    Jw = J[ir, ia, iw]

    bri = BoozerRadialInterpolant(str(case_dir / "boozmn.nc"), 3, no_K=True)
    field = InterpolatedBoozerField(bri, 3, ns_interp=RESOLUTION, ntheta_interp=RESOLUTION,
                                    nzeta_interp=RESOLUTION)
    field.set_points(np.ascontiguousarray(np.column_stack([s[:3], 0 * s[:3], 0 * s[:3]])))
    iota_f = field.iota()[:3, 0]
    print(f"  iota firm3d {iota_f} vs DESC {iota[ir[:3]]}", flush=True)

    def modB_f(ss, th, ze):
        field.set_points(np.ascontiguousarray(np.column_stack([ss, th, ze])))
        return field.modB()[:, 0].copy()

    # DESC and the wout it wrote differ in orientation (iota changes sign); pick the flip of the Boozer
    # angles that puts the mapped bounce points on |B| = Bcrit in the firm3d field.
    s2 = np.concatenate([s, s])
    J2 = np.concatenate([Jw, Jw])
    ir2 = np.concatenate([ir, ir])
    thB, zeB, nbad = [], [], 0
    for Zt in (Z1, Z2):
        a, b, n = to_boozer(eq, rho[ir], alpha[ia], Zt[ir, ia, iw], iota[ir], cnu, ir)
        thB.append(a), zeB.append(b)
        nbad += n
    thB, zeB = np.concatenate(thB), np.concatenate(zeB)
    flips = {"none": (1, 1), "theta": (-1, 1), "zeta": (1, -1)}
    mis = {k: np.median(np.abs(modB_f(s2, f[0] * thB, f[1] * zeB) / bcrit - 1)) for k, f in flips.items()}
    flip = min(mis, key=mis.get)
    thB, zeB = flips[flip][0] * thB, flips[flip][1] * zeB
    Bf = modB_f(s2, thB, zeB)
    print(f"  {len(s2)} bounce points, map_coordinates failures {nbad}; median ||B|/Bcrit - 1| by flip "
          + ", ".join(f"{k} {v:.1e}" for k, v in mis.items()) + f" -> {flip}; 99th pct "
          f"{np.percentile(np.abs(Bf / bcrit - 1), 99):.1e}", flush=True)
    field.set_points(np.ascontiguousarray(np.column_stack([s2, 0 * s2, 0 * s2])))
    io_f = field.iota()[:, 0].copy()
    h = 1e-4
    slope = modB_f(s2, thB + io_f * h, zeB + h) - modB_f(s2, thB - io_f * h, zeB - h)
    eta = np.mod(Mp * thB - Np * zeB, 2 * np.pi)
    chi = M * thB - N * zeB
    t1, z1 = chi_eta_to_theta_zeta(chi + h, Mp * thB - Np * zeB, M, N, Mp, Np)
    t2, z2 = chi_eta_to_theta_zeta(chi - h, Mp * thB - Np * zeB, M, N, Mp, Np)
    chi_slope = modB_f(s2, t1, z1) - modB_f(s2, t2, z2)
    eta_g = np.linspace(0, 2 * np.pi, NETA, endpoint=False)
    out = {}
    for key, sel in sheets(slope, chi_slope).items():
        Jg = np.full((NUM_RHO, NETA), np.nan)
        for j in range(NUM_RHO):
            m = sel & (ir2 == j)
            if m.sum() < 4:
                continue
            o = np.argsort(eta[m])
            e, v = eta[m][o], J2[m][o]
            ee = np.concatenate([e[-1:] - 2 * np.pi, e, e[:1] + 2 * np.pi])
            vv = np.concatenate([v[-1:], v, v[:1]])
            Jg[j] = np.interp(eta_g, ee, vv)
            k = np.clip(np.searchsorted(ee, eta_g), 1, len(ee) - 1)
            Jg[j, (ee[k] - ee[k - 1]) > GAP] = np.nan
        out[key] = dict(eta_pts=eta[sel], s_pts=s2[sel], J_pts=J2[sel], thetaB_pts=thB[sel],
                        zetaB_pts=zeB[sel], modB_firm3d_pts=Bf[sel], J_grid=Jg)
        print(f"  {key}: {sel.sum()} bounce points, grid {100 * np.isfinite(Jg).mean():.1f}% defined", flush=True)

    # Punctures and the starred launch point, classified the same way.
    Sp = np.concatenate([np.asarray(v, float)[1:] for v in z["s_all"]])
    Cp = np.concatenate([np.asarray(v, float)[1:] for v in z["chis_all"]])
    Ep = np.concatenate([np.asarray(v, float)[1:] for v in z["etas_all"]])
    orb = np.concatenate([np.full(len(v) - 1, i) for i, v in enumerate(z["s_all"])])
    init = np.load(case_dir / "traj_init.npz")
    Sp = np.append(Sp, float(init["s0"]))
    Cp = np.append(Cp, float(init["chi0"]))
    Ep = np.append(Ep, float(init["eta0"]))
    thp, zep = chi_eta_to_theta_zeta(Cp, Ep, M, N, Mp, Np)
    field.set_points(np.ascontiguousarray(np.column_stack([Sp, 0 * Sp, 0 * Sp])))
    iop = field.iota()[:, 0].copy()
    lp = modB_f(Sp, thp + iop * h, zep + h) - modB_f(Sp, thp - iop * h, zep - h)
    a1, b1 = chi_eta_to_theta_zeta(Cp + h, Ep, M, N, Mp, Np)
    a2, b2 = chi_eta_to_theta_zeta(Cp - h, Ep, M, N, Mp, Np)
    cp = modB_f(Sp, a1, b1) - modB_f(Sp, a2, b2)
    punct_sheet = np.full(len(Sp), "", dtype=object)
    for key, sel in sheets(lp, cp).items():
        punct_sheet[sel] = key
    star_sheet = punct_sheet[-1]
    punct_sheet = punct_sheet[:-1].astype(str)
    counts = {k: int((punct_sheet == k).sum()) for k in out}
    orbit_sheets = [set(punct_sheet[orb == i]) for i in range(len(z["s_all"]))]
    n_mixed = sum(len(o) > 1 for o in orbit_sheets)
    print(f"  punctures per sheet {counts}; orbits visiting >1 sheet {n_mixed}/{len(orbit_sheets)}; "
          f"star on {star_sheet}", flush=True)

    S_all = [np.asarray(v, float)[1:] for v in z["s_all"]]
    E_all = [np.asarray(v, float)[1:] for v in z["etas_all"]]
    s_g = rho ** 2
    dJ = []
    for key in (star_sheet,):
        from scipy.interpolate import RegularGridInterpolator
        eg = np.concatenate([eta_g, [2 * np.pi]])
        Jg = out[key]["J_grid"]
        itp = RegularGridInterpolator((s_g, eg), np.concatenate([Jg, Jg[:, :1]], 1), bounds_error=False)
        span = np.nanmax(Jg) - np.nanmin(Jg)
        for S, E in zip(S_all, E_all):
            v = itp(np.column_stack([S, np.mod(E, 2 * np.pi)]))
            v = v[np.isfinite(v)]
            dJ.append((v.max() - v.min()) / span if v.size > 2 else np.nan)
    dJ = np.array(dJ)
    print(f"  per-orbit (max - min) J / J range on the {star_sheet} sheet (all orbits): median {np.nanmedian(dJ):.2e}, "
          f"25-75th pct {np.nanpercentile(dJ, 25):.2e}-{np.nanpercentile(dJ, 75):.2e}; {time.time() - t0:.0f} s",
          flush=True)

    np.savez(case_dir / "jpar_desc_sheets.npz", star_sheet=star_sheet, punct_sheet=punct_sheet, s=s_g, rho=rho, eta=eta_g, alpha=alpha, bcrit=bcrit,
             helicity=(M, N, Mp, Np), iota_desc=iota, z1=Z1, z2=Z2, J=J, dJ_orbit_plus=dJ,
             **{f"{k}_{key}": v for key, d in out.items() for k, v in d.items()},
             flip=flip, num_transit=NUM_TRANSIT, num_quad=NUM_QUAD, num_well=num_well,
             theta_XY=(THETA_X, THETA_Y), gap=GAP)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
