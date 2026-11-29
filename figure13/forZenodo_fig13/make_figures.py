"""Rebuild the three Fig. 13 overlay PDFs from the archived data (numpy + matplotlib only).

    python make_figures.py            # writes into figures/
    python make_figures.py <outdir>   # writes into <outdir>/

Each figure: EP loss fraction (blue, left axis), sum_rho dGamma_c/dB_crit (green) and
sum_rho dDelta_res/dB_crit (orange), the "v*tau_b-weighted" proxies, in 1/T. The plotting
calls are the ones in scripts/notebooks/*.ipynb; plotting.py is proxy_tools/plotting.py.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True  # keep the archive free of __pycache__
sys.path.insert(0, HERE)
import plotting  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures")
XLAB_B = r"$B_\mathrm{crit}$ [T]"


def qa_vs_Bcrit():
    """QA (Dres_optimized) equilibrium, beta = 0: vs B_crit, 40 points from global min|B| to max|B|."""
    d = os.path.join(DATA, "QA_Dres_optimized")
    loss = np.loadtxt(os.path.join(d, "loss_fraction_vs_Bcrit.txt"))  # Bcrit, loss_fraction
    gc = np.load(os.path.join(d, "Gamma_c_Bcrit_alpha20.npz"))
    dr = np.load(os.path.join(d, "delta_res_Bcrit_linear.npz"))  # weighting shown in the figure
    assert np.allclose(gc["Bcrit"], dr["Bcrit"])
    plotting.overlay(loss[:, 0], loss[:, 1], gc["Bcrit"], gc["Gamma_c_Bcrit"].sum(axis=0),
                     dr["D_res"].sum(axis=0), plotting.WEIGHTED_LABELS, XLAB_B,
                     os.path.join(OUT, "loss_fraction_dgamma_c_ddelta_res_vs_Bcrit.pdf"),
                     "QA (Dres_optimized)", (gc["min_B"].min(), gc["max_B"].max()),
                     xticks=(4.5, 5.0, 5.5, 6.0))


def qi_beta0_vs_Bcrit():
    """QI equilibrium, beta = 0: vs B_crit, 40 points from global min|B| to max|B|."""
    d = os.path.join(DATA, "QI_beta_0_vs_Bcrit")
    loss = np.loadtxt(os.path.join(d, "loss_fraction_vs_Bcrit_beta_0.txt"))
    p = np.load(os.path.join(d, "proxies_sum_rho_vs_Bcrit_beta_0.npz"))
    plotting.overlay(loss[:, 0], loss[:, 1], p["Bcrit"], p["sum_rho_dGamma_c_dBcrit"],
                     p["sum_rho_dDelta_res_dBcrit"], plotting.WEIGHTED_LABELS, XLAB_B,
                     os.path.join(OUT, "loss_fraction_dgamma_c_ddelta_res_vs_Bcrit_beta_0.pdf"),
                     r"QI, $\beta = 0$", (float(p["global_min_B"]), float(p["global_max_B"])))


def qi_vs_beta():
    """QI beta scan at B_crit = 6.24 T (loss) / 6.2368 T (proxies)."""
    d = os.path.join(DATA, "QI_vs_beta")
    loss = np.loadtxt(os.path.join(d, "loss_fraction_vs_beta.txt"))  # beta, loss_fraction
    p = np.load(os.path.join(d, "proxies_sum_rho_vs_beta.npz"))
    assert np.allclose(loss[:, 0], p["beta"])
    beta_pct = 100 * p["beta"]
    plotting.overlay(beta_pct, loss[:, 1], beta_pct, p["sum_rho_dGamma_c_dBcrit"],
                     p["sum_rho_dDelta_res_dBcrit"], plotting.WEIGHTED_LABELS, r"$\beta$ [%]",
                     os.path.join(OUT, "loss_fraction_dgamma_c_ddelta_res_vs_beta.pdf"),
                     r"QI, $B_\mathrm{crit} = 6.24$ T")


if __name__ == "__main__":
    plotting.use_times_style()
    qa_vs_Bcrit()
    qi_beta0_vs_Bcrit()
    qi_vs_beta()
    print("wrote 3 PDFs to", OUT)
