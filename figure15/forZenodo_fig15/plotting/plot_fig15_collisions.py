"""
Fig. 15 of Labbate, Paul & Chambliss (arXiv:2609.01890), collisions version:
alpha loss fraction vs time, energy loss fraction vs time, and loss fraction
vs normalized B_crit, for scan60 (with Delta_res) and scan62 (without).
Collisional runs are solid lines; the collisionless runs from the same
initial conditions are dashed.

Same code as plot_fig15_collisions.ipynb, as a script. Writes
fig15_collisions_{loss,energy,bcrit}{suffix}.{pdf,png} to --outdir.

Usage (from this folder):
    python plot_fig15_collisions.py                       # archived data in ../data
    python plot_fig15_collisions.py --data-dir ../simulation/output --suffix ""
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="../data")
parser.add_argument("--suffix", default="_new", help='npz suffix: "_new" for archived data, "" for fresh runs')
parser.add_argument("--outdir", default="figures_regenerated")
args = parser.parse_args()

LABEL_FS = 25   # axis labels
TICK_FS = 21    # tick labels
LEGEND_FS = 15  # legend text
FIGSIZE = (6, 5)  # loss and energy figures

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "legend.fontsize": LEGEND_FS,
})

NBINS = 32
MIN_COUNT = 10
VLINES = (0.258, 0.290, 0.581, 0.742)
configs = [
    ("scan62", r"Without $\Delta_{\mathrm{res}}$", "tab:red"),
    ("scan60", r"With $\Delta_{\mathrm{res}}$", "tab:blue"),
]
runs = [("coll", "-", "collisional"), ("cless", "--", "collisionless")]

data = {tag: dict(np.load(os.path.join(args.data_dir, f"fig15_collisions_{tag}{args.suffix}.npz")))
        for tag, _, _ in configs}

# (a) Loss fraction vs time
fig_a, ax_a = plt.subplots(figsize=FIGSIZE)
for tag, label, color in configs:
    d = data[tag]
    times = np.logspace(-5, np.log10(float(d["tmax"])), 300)
    for key, ls, rlabel in runs:
        if f"t_end_{key}" not in d:
            continue
        t_end, lost = d[f"t_end_{key}"], d[f"lost_{key}"]
        frac = np.array([(lost & (t_end <= t)).mean() for t in times])
        ax_a.loglog(times * 1e3, frac * 100, ls, color=color,
                    label=f"{label}, {rlabel} ({lost.mean() * 100:.2f}%)")
ax_a.set_xlabel("Time [ms]")
ax_a.set_ylabel("Loss Fraction [%]")
ax_a.grid(True, which="major", alpha=0.3)
ax_a.legend(loc="lower right")
fig_a.tight_layout()

# (b) Energy loss fraction vs time (collisional: weighted by (v_end/v0)^2 at loss)
fig_e, ax_e = plt.subplots(figsize=FIGSIZE)
for tag, label, color in configs:
    d = data[tag]
    times = np.logspace(-5, np.log10(float(d["tmax"])), 300)
    for key, ls, rlabel in runs:
        if f"t_end_{key}" not in d:
            continue
        t_end, lost = d[f"t_end_{key}"], d[f"lost_{key}"]
        if key == "coll":
            w = np.where(lost, (d["v_end_coll"] / float(d["v0"])) ** 2, 0.0)
        else:
            w = lost.astype(float)
        efrac = np.array([w[t_end <= t].sum() / w.size for t in times])
        ax_e.loglog(times * 1e3, efrac * 100, ls, color=color,
                    label=f"{label}, {rlabel} ({efrac[-1] * 100:.2f}%)")
ax_e.set_xlabel("Time [ms]")
ax_e.set_ylabel("Energy Loss Fraction [%]")
ax_e.grid(True, which="major", alpha=0.3)
ax_e.legend(loc="lower right")
fig_e.tight_layout()

# (c) Loss fraction vs normalized Bcrit, with particle-count histogram (trapped only)
fig_b, ax_b = plt.subplots(figsize=(8, 5.5))
ax_b2 = ax_b.twinx()
edges = np.linspace(0, 1, NBINS + 1)
centers = 0.5 * (edges[:-1] + edges[1:])
for tag, label, color in configs:
    d = data[tag]
    Bcrit, lo, hi = d["Bcrit"], float(d["Bmin_global"]), float(d["Bmax_global"])
    trapped = Bcrit < hi
    v = np.clip((Bcrit[trapped] - lo) / (hi - lo), 0, 1)
    idx = np.clip(np.digitize(v, edges) - 1, 0, NBINS - 1)
    counts = np.bincount(idx, minlength=NBINS)
    ax_b2.bar(centers, counts, width=1 / NBINS, color=color, alpha=0.25, edgecolor="none")
    m = counts >= MIN_COUNT
    for key, ls, rlabel in runs:
        if f"lost_{key}" not in d:
            continue
        n_lost = np.bincount(idx, weights=d[f"lost_{key}"][trapped], minlength=NBINS)
        frac = n_lost / np.maximum(counts, 1)
        ax_b.plot(centers[m], 100 * frac[m], "o" + ls, color=color, markersize=4,
                  label=f"{label}, {rlabel}")
    print(f"{tag}: trapped {trapped.sum()}/{trapped.size}, passing {100 * (~trapped).mean():.1f}%")
for x in VLINES:
    ax_b.plot([x, x], [0, 110], "-.", color="tab:green")
ax_b.set_xlabel(r"$\overline{B_{\mathrm{crit}}}$")
ax_b.set_ylabel("Loss Fraction [%]")
ax_b2.set_ylabel("Number of Particles", rotation=270, labelpad=24)
ax_b.set_xlim([0, 1])
ax_b.set_ylim([0, 105])
ax_b.set_zorder(ax_b2.get_zorder() + 1)
ax_b.patch.set_visible(False)
ax_b.grid(True, alpha=0.3)
ax_b.legend(loc="upper right")
fig_b.tight_layout()

# Summary stats
for tag, _, _ in configs:
    d = data[tag]
    v0 = float(d["v0"])
    s = f"{tag}: N={int(d['nparticles'])} tmax={float(d['tmax'])} s"
    for key, _, rlabel in runs:
        if f"lost_{key}" in d:
            s += f" | {rlabel} loss {d[f'lost_{key}'].mean() * 100:.2f}%"
    lost = d["lost_coll"]
    s += (f" | energy lost {np.sum((d['v_end_coll'][lost] / v0) ** 2) / lost.size * 100:.2f}%"
          f" | <E/E0> confined {np.mean((d['v_end_coll'][~lost] / v0) ** 2):.3f}")
    print(s)

os.makedirs(args.outdir, exist_ok=True)
for f, name in [(fig_a, "loss"), (fig_e, "energy"), (fig_b, "bcrit")]:
    for ext in ("png", "pdf"):
        f.savefig(f"{args.outdir}/fig15_collisions_{name}{args.suffix}.{ext}", dpi=600, bbox_inches="tight")
print(f"wrote figures to {args.outdir}/")
