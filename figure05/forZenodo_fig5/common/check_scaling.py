"""Check how the precise QA / QH equilibria used in this archive were scaled.

Written 2026-11-28 to test scale_vmec_input.py. No VMEC build was available, so the
rescaling is applied directly. For zero pressure and zero net current (true for both
equilibria), the rescaling is exact without re-solving: multiply all lengths by L,
multiply the toroidal flux by L^2 * b, and |B| becomes b * |B|. Steps:

  1. Apply the scaling of scale_vmec_input.py (match volume V_t and <B> = B_t) to the
     unscaled DESC equilibria, plus an alternative that matches the minor radius a_t.
     Re-solve one step to confirm force balance still holds.
  2. Measure V, a, sqrt<B^2> and <|B|> in the files that were actually used:
     the FIRM3D booz_xform inputs (boozmn*.nc) and the DESC equilibria (desc_eq*.h5).

Run from the archive root (forZenodo_fig5/) with the DESC fork and netCDF4 installed:
    python common/check_scaling.py
"""
import numpy as np
from netCDF4 import Dataset

from desc import set_device

set_device("cpu")
from desc.equilibrium import Equilibrium  # noqa: E402
from desc.vmec import VMECIO  # noqa: E402

# ARIES-CS targets
V_T = 444.385920765916  # m^3, from scale_vmec_input.py
B_T = 5.86461234641553  # T, from scale_vmec_input.py (VMEC volavgB = sqrt<B^2>)
A_T = 1.70442  # m, ARIES-CS minor radius (Aminor_p)

# unscaled VMEC wouts (exported from DESC's precise QA/QH examples; NOT the exact
# parents of the scaled files, whose VMEC runs used ns = 201 and are not archived)
UNSCALED = {
    "QA": "precise_QA/equilibrium_unscaled/wout_precise_QA_desc.nc",
    "QH": "precise_QH/equilibrium_unscaled/wout_precise_QH_output.nc",
}
USED = {
    "QA": ("precise_QA/firm3d/boozmn6_wout_precise_QA.nc", "precise_QA/desc/desc_eq6_wout_precise_QA.h5"),
    "QH": ("precise_QH/firm3d/boozmn_wout_precise_QH.nc", "precise_QH/desc/desc_eq2_wout_precise_QH.h5"),
}


def boozmn_volume_B(fname):
    """V, sqrt<B^2>, <|B|>, Phi_edge, aspect from a booz_xform file.
    gmn_b is the Jacobian w.r.t. (psi, theta_B, zeta_B) with psi = Phi/(2 pi)."""
    b = Dataset(fname)
    b.set_auto_mask(False)
    nfp, ns = int(b["nfp_b"][...]), int(b["ns_b"][...])
    xm, xn = np.asarray(b["ixm_b"][:], float), np.asarray(b["ixn_b"][:], float)
    g, B = np.asarray(b["gmn_b"][:]), np.asarray(b["bmnc_b"][:])
    phi_edge = float(b["phi_b"][-1])
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ze = np.linspace(0, 2 * np.pi / nfp, 64, endpoint=False)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    c = np.cos(xm[:, None, None] * TH - xn[:, None, None] * ZE)
    dV = B1 = B2 = 0.0
    for k in range(g.shape[0]):  # half-grid surfaces, midpoint rule in s
        gk, Bk = np.abs(np.tensordot(g[k], c, 1)), np.tensordot(B[k], c, 1)
        dV += gk.mean()
        B1 += (gk * Bk).mean()
        B2 += (gk * Bk**2).mean()
    fac = (2 * np.pi) ** 2 / (ns - 1) * abs(phi_edge) / (2 * np.pi)
    V = fac * dV
    aspect = float(b["aspect_b"][...])
    return dict(V=V, Brms=np.sqrt(fac * B2 / V), Babs=fac * B1 / V, Phi=phi_edge, aspect=aspect,
                a=(V / (2 * np.pi**2 * aspect)) ** (1 / 3))


def desc_summary(eq):
    from desc.grid import QuadratureGrid

    v = eq.compute(["V", "a", "R0", "<|B|>_vol"])
    grid = QuadratureGrid(L=2 * eq.L, M=2 * eq.M, N=2 * eq.N, NFP=eq.NFP)
    d = eq.compute(["|B|", "sqrt(g)"], grid=grid)
    w = np.asarray(d["sqrt(g)"]) * np.asarray(grid.weights)
    Brms = np.sqrt(np.sum(w * np.asarray(d["|B|"]) ** 2) / np.sum(w))
    return dict(V=float(v["V"]), a=float(v["a"]), R0=float(v["R0"]), Babs=float(v["<|B|>_vol"]),
                Brms=float(Brms), Phi=float(eq.Psi))


def force_error(eq):
    f = eq.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"])
    return float(f["<|F|>_vol"] / f["<|grad(|B|^2)|/2mu0>_vol"])


def rescale(eq, L, b):
    """Copy of eq with lengths * L and B * b (Phi * L^2 b): what scale_vmec_input.py does."""
    e = eq.copy()
    e.R_lmn = eq.R_lmn * L
    e.Z_lmn = eq.Z_lmn * L
    e.Rb_lmn = eq.Rb_lmn * L
    e.Zb_lmn = eq.Zb_lmn * L
    e.Psi = float(eq.Psi) * L**2 * b
    return e


def fmt(d):
    return ", ".join(f"{k}={d[k]:.4f}" for k in ("V", "a", "Brms", "Babs", "Phi") if k in d)


for name in ("QA", "QH"):
    print(f"\n==================== precise {name} ====================")
    w = Dataset(UNSCALED[name])
    Vc, Bc = float(w["volume_p"][...]), float(w["volavgB"][...])
    ac, phic = float(w["Aminor_p"][...]), float(w["phi"][-1])
    print(f"unscaled wout: V={Vc:.5f}, a={ac:.5f}, volavgB={Bc:.5f}, Phi={phic:.5f}")

    eq0 = VMECIO.load(UNSCALED[name])
    s0 = desc_summary(eq0)
    for label, L in (("scale_vmec_input.py (match V_t)", (V_T / Vc) ** (1 / 3)),
                     ("alternative (match a_t)", A_T / ac)):
        b = B_T / Bc
        e = rescale(eq0, L, b)
        s = desc_summary(e)
        print(f"\n  {label}: L = {L:.5f}, b = Bt/Bc = {b:.5f}")
        print(f"    rescaled: {fmt(s)}")
        print(f"    expected: V={Vc*L**3:.4f}, a={ac*L:.4f}, Brms={B_T:.4f}, Phi={phic*L**2*b:.4f}")
        print(f"    normalized force error: unscaled {force_error(eq0):.3e}, rescaled {force_error(e):.3e}")

    bf, hf = USED[name]
    sb = boozmn_volume_B(bf)
    sd = desc_summary(Equilibrium.load(hf))
    print(f"\n  USED by FIRM3D  ({bf.split('/')[-1]}): {fmt(sb)}")
    print(f"  USED by DESC    ({hf.split('/')[-1]}): {fmt(sd)}")
    print(f"  targets: V_t={V_T:.4f}, a_t={A_T:.5f}, B_t={B_T:.4f}")
    print(f"  -> used V / V_t = {sb['V']/V_T:.4f};  used a / a_t = {sb['a']/A_T:.5f};  used sqrt<B^2> / B_t = {sb['Brms']/B_T:.5f}")
