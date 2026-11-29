"""Rebuild data/loss_fraction_vs_Bcrit_beta_0.txt from the 40 per-B_crit FIRM3D outputs.

This is the step done by bscan40_loss() + bcrit_scan_overlays() in
notebook/GammaC_sum_rho_vs_Bcrit_beta.ipynb (cell "Overlay on Fig. 13(a)"), without the parts of
that notebook that need the equilibrium. Each input file
data/loss_fraction_per_Bcrit/Bcrit_<x>_loss_fraction_vs_Bcrit.txt is the one-row table
(Bcrit, loss_count, loss_fraction) written by firm3d_loss_fraction/fusion_distribution_classification_fig6a.py.

Run:  python collect_loss_fraction.py   (writes data/loss_fraction_vs_Bcrit_beta_0_rebuilt.txt)
"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
files = glob.glob(os.path.join(HERE, "data", "loss_fraction_per_Bcrit", "Bcrit_*_loss_fraction_vs_Bcrit.txt"))
rows = np.concatenate([np.atleast_2d(np.loadtxt(f)) for f in files])[:, [0, 2]]  # (Bcrit, loss fraction)
rows = rows[np.argsort(rows[:, 0])]
out = os.path.join(HERE, "data", "loss_fraction_vs_Bcrit_beta_0_rebuilt.txt")
np.savetxt(out, rows, header="Bcrit  EP loss fraction (NaN: particle initialization failed)")
ref = np.loadtxt(os.path.join(HERE, "data", "loss_fraction_vs_Bcrit_beta_0.txt"))
same = np.allclose(rows, ref, equal_nan=True, rtol=0, atol=1e-12)
print(f"{len(rows)} B_crit values -> {out}; identical to archived table: {same}")
