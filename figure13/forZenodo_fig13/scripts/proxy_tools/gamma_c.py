"""Gamma_c side of the proxy comparison (desc-env).

Two quantities from DESC's desc/compute/_fast_ion_GammaCmod.py, on every surface rho and
at each 1/lambda = B_crit:
  "Gamma_c(B_crit)"      dGamma_c/d(1/lambda), the pitch integrand of Gamma_c   [1/T]
  "<gamma_c^2>(B_crit)"  mean of gamma_c*^2 over the wells that exist         [unitless]

Call setup() before importing anything else from desc (it selects the CPU and registers
the two quantities).
"""
import os
import sys

import numpy as np

DESC_PATH = "<DESC_DIR>"

# Bounce-integral options shared by every notebook
X, Y = 32, 64                 # resolution of the field-line angle map
FIELD_PERIOD_TRANSITS = 20    # DESC default
NUM_WELL = 80                 # max wells per pitch per field line

_KEYS = ("Gamma_c_Bcrit", "gamma_c_sq_Bcrit", "min_B", "max_B")


def setup():
    """Use DESC_PATH on CPU and register "Gamma_c(B_crit)" / "<gamma_c^2>(B_crit)"."""
    if DESC_PATH not in sys.path:
        sys.path.insert(0, DESC_PATH)
    from desc import set_device

    set_device("cpu")
    import desc.compute
    import desc.compute._fast_ion_GammaCmod  # noqa: F401  (registers the quantities)

    desc.compute._build_data_index()
    idx = desc.compute.data_index["desc.equilibrium.equilibrium.Equilibrium"]
    assert "Gamma_c(B_crit)" in idx and "<gamma_c^2>(B_crit)" in idx


def field_lines(num_alpha):
    """num_alpha starting field-line labels evenly spaced in [0, 2pi).

    Same labels as TrappedResonance's num_eta field lines
    (alpha = linspace(0, 2pi, num_eta, endpoint=False)).
    """
    return np.linspace(0, 2 * np.pi, num_alpha, endpoint=False)


def compute(eq, rho, Bcrit, alpha=None):
    """Both Gamma_c quantities for an Equilibrium (or .h5 path), shape (rho, Bcrit) each.

    alpha: starting field-line labels, shape (num alpha,). None = DESC default, a single
    field line at alpha = 0. Each line is followed for FIELD_PERIOD_TRANSITS field periods
    and the result is averaged over the lines.
    """
    from desc.equilibrium import Equilibrium
    from desc.grid import LinearGrid
    from desc.integrals import Bounce2D

    if isinstance(eq, (str, os.PathLike)):
        eq = Equilibrium.load(eq)
    rho, Bcrit = np.asarray(rho), np.asarray(Bcrit)
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)
    data = eq.compute(
        ["Gamma_c(B_crit)", "<gamma_c^2>(B_crit)", "min_tz |B|", "max_tz |B|"],
        grid,
        B_crit=Bcrit,
        angle=Bounce2D.angle(eq, X=X, Y=Y, rho=rho),
        Y_B=grid.num_zeta,
        field_period_transits=FIELD_PERIOD_TRANSITS,
        num_well=NUM_WELL,
        alpha=None if alpha is None else np.asarray(alpha, dtype=float),
    )
    return {
        "Gamma_c_Bcrit": np.asarray(grid.compress(data["Gamma_c(B_crit)"])),
        "gamma_c_sq_Bcrit": np.asarray(grid.compress(data["<gamma_c^2>(B_crit)"])),
        "min_B": np.asarray(grid.compress(data["min_tz |B|"])),
        "max_B": np.asarray(grid.compress(data["max_tz |B|"])),
    }


def load_or_compute(cache, eq, rho, Bcrit, recompute=False, alpha=None):
    """compute() with an .npz cache; recomputes if the cache is missing, stale or incomplete.

    alpha is passed to compute() and stored in the cache; a cache made with other field
    lines is recomputed (a cache without "alpha" is the single line alpha = 0).

    Returns a dict with rho, Bcrit, the arrays of compute(), and the rho sums
    sum_Gamma_c [1/T] and sum_gamma_c_sq [unitless], each shape (Bcrit,).
    """
    rho, Bcrit = np.asarray(rho), np.asarray(Bcrit)
    alpha_arr = np.zeros(1) if alpha is None else np.atleast_1d(np.asarray(alpha, dtype=float))
    res = None
    if os.path.isfile(cache) and not recompute:
        d = np.load(cache)
        if (all(k in d for k in _KEYS) and d["Bcrit"].shape == Bcrit.shape
                and np.allclose(d["Bcrit"], Bcrit) and d["rho"].shape == rho.shape
                and np.allclose(d["rho"], rho)
                and np.array_equal(np.round(d["alpha"] if "alpha" in d else np.zeros(1), 12),
                                   np.round(alpha_arr, 12))):
            res = {k: d[k] for k in _KEYS}
    if res is None:
        res = compute(eq, rho, Bcrit, alpha=alpha)
        np.savez(cache, rho=rho, Bcrit=Bcrit, alpha=alpha_arr, **res)
    res.update(rho=rho, Bcrit=Bcrit, alpha=alpha_arr,
               sum_Gamma_c=res["Gamma_c_Bcrit"].sum(axis=0),
               sum_gamma_c_sq=res["gamma_c_sq_Bcrit"].sum(axis=0))
    return res
