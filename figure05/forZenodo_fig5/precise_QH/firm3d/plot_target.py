"""
Stage-2 plot: zoomed trapped Poincare section (eta mod 2pi vs s) for a
target .npz, colored by WBA digit accuracy, with the p/q resonance marked.

  python plot_target.py out/E1_B6.4_target_q5.npz [--smin .. --smax ..] [--pq 1/5]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("--smin", type=float, default=None)
p.add_argument("--smax", type=float, default=None)
p.add_argument("--pq", default=None, help="label of the resonance, e.g. 2/7")
p.add_argument("--DAmax", type=float, default=7)
a = p.parse_args()

d = np.load(a.npz, allow_pickle=True)
s_all, e_all, DA = d["s_all"], d["etas_all"], d["DA"]
cmap = plt.get_cmap("viridis")

fig, axs = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 1]})
ax = axs[0]
for i in range(len(s_all)):
    c = cmap(np.clip(DA[i] / a.DAmax, 0, 1)) if len(DA) and np.isfinite(DA[i]) else "0.5"
    ax.scatter(np.mod(e_all[i], 2 * np.pi), s_all[i], s=0.3, color=c, edgecolors="none")
smin = a.smin if a.smin is not None else min(np.min(x) for x in s_all)
smax = a.smax if a.smax is not None else max(np.max(x) for x in s_all)
ax.set_xlim(0, 2 * np.pi)
ax.set_ylim(smin, smax)
ax.set_xlabel(r"$\eta = n_{fp}\zeta$ (mod $2\pi$)")
ax.set_ylabel("s")
title = os.path.basename(a.npz).replace(".npz", "")
ax.set_title(title + (f"   (resonance {a.pq})" if a.pq else ""))
sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, a.DAmax), cmap=cmap)
fig.colorbar(sm, ax=ax, label="WBA digit accuracy")

# rotation number vs initial s (plateau = island)
ax = axs[1]
ax.plot(d["iota_b"], d["s_init"], ".", ms=2)
if a.pq:
    pp, q = map(int, a.pq.split("/"))
    ax.axvline(pp / q, color="r", lw=0.8)
ax.set_ylim(smin, smax)
ax.set_xlabel(r"$\iota_b$")
ax.set_ylabel("s (initial)")
fig.tight_layout()
out = a.npz.replace(".npz", ".png")
fig.savefig(out, dpi=200)
print(out)
