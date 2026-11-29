"""Loss fraction vs B_crit and trapped-particle Poincare maps for the beta=0 low-shear SQuID.

Rebuilds, from saved data only, three separate figures in the style of the paper's Fig. 6:
  figures/loss_fraction_vs_Bcrit_beta_0_marked.pdf   loss fraction (40 B_crit, global min|B| .. max|B|),
                                                     with the two Poincare-map B_crit as solid diamonds
  figures/poincare_Bcrit_6.1205.pdf                  trapped map at the loss peak (red)
  figures/poincare_Bcrit_5.1089.pdf                  trapped map at a zero-loss B_crit (teal)

Inputs (all in this archive):
  data/loss_fraction_vs_Bcrit_beta_0.txt                       (written by notebook/GammaC_sum_rho_vs_Bcrit_beta.ipynb;
                                                                 rebuild with collect_loss_fraction.py)
  firm3d_trapped_maps/Bcrit_<x>/outputs/*_s.npy, *_etas.npy    (written by firm3d_trapped_maps/Bcrit_<x>/trapped_map_QI.py)

Archive copy of trapped_maps_beta_0/make_figures.py; only the input/output paths changed.
Run:  python make_figures.py            (needs numpy + matplotlib; writes into figures/)
      python make_figures.py <outdir>   (write somewhere else, e.g. to compare with figures/)
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plotting  # noqa: E402  (copy of proxy_tools/plotting.py)
MAP_DIR = os.path.join(HERE, "firm3d_trapped_maps")

plotting.use_times_style()  # Times New Roman if installed, else Liberation Serif; STIX math
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
DPI = 600

# (B_crit folder, color) for the two Poincare maps; colors as in the paper's Fig. 6
MAPS = [("Bcrit_6.1205", "#c9423f"),  # loss peak
        ("Bcrit_5.1089", "#4f9e91")]  # zero loss


def load_map(folder):
    s = np.load(glob.glob(os.path.join(MAP_DIR, folder, "outputs", "*_s.npy"))[0], allow_pickle=True)
    e = np.load(glob.glob(os.path.join(MAP_DIR, folder, "outputs", "*_etas.npy"))[0], allow_pickle=True)
    bcrit = float(glob.glob(os.path.join(MAP_DIR, folder, "outputs", "*_s.npy"))[0].split("Bcrit")[-1][:-6])
    return bcrit, s, e


# ---------- (a) loss fraction vs B_crit ----------
loss = np.loadtxt(os.path.join(HERE, "data", "loss_fraction_vs_Bcrit_beta_0.txt"))  # (Bcrit, loss fraction)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(loss[:, 0], loss[:, 1], "-", color="tab:blue", lw=2, zorder=1)
ax.plot(loss[:, 0], loss[:, 1], "o", ms=7, color="tab:blue", alpha=0.45, mec="none", zorder=2)
for folder, color in MAPS:
    bcrit, _, _ = load_map(folder)
    i = int(np.argmin(np.abs(loss[:, 0] - bcrit)))
    assert abs(loss[i, 0] - bcrit) < 1e-6, (folder, loss[i, 0], bcrit)
    ax.plot(loss[i, 0], loss[i, 1], "D", ms=13, color=color, mec=color, zorder=3, clip_on=False)
ax.set_ylabel("EP Loss Fraction", color="tab:blue")
ax.tick_params(axis="y", labelcolor="tab:blue")
ax.set_xlabel(r"$B_\mathrm{crit}$ [T]")
ax.grid(alpha=0.3)
top = plotting.TOP * np.nanmax(loss[:, 1])
ax.set_ylim(-0.04 * top, top)  # room below 0 so markers at zero loss are not cut off (as in Fig. 6a)
plotting.set_font_sizes(fig, plotting.LABEL_SIZE, plotting.TICK_SIZE)
fig.savefig(os.path.join(OUT, "loss_fraction_vs_Bcrit_beta_0_marked.pdf"), dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ---------- (b), (c) trapped-particle Poincare maps ----------
for folder, color in MAPS:
    bcrit, s_all, e_all = load_map(folder)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for s, e in zip(s_all, e_all):
        ax.scatter(np.mod(np.asarray(e, float), 2 * np.pi), np.asarray(s, float), s=0.3, marker="o",
                   color=color, edgecolors="none", rasterized=True)
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(5) * np.pi / 2)
    ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$s$")
    plotting.set_font_sizes(fig, plotting.LABEL_SIZE, plotting.TICK_SIZE)
    fig.savefig(os.path.join(OUT, f"poincare_{folder}.pdf"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"poincare_{folder}_preview.png"), dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"{folder}: B_crit = {bcrit:.4f} T, {len(s_all)} orbits")
print("wrote", sorted(os.listdir(OUT)))
