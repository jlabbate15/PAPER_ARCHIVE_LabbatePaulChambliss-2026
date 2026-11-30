#!/usr/bin/env python3
"""Plot Figure 11 from an explicitly selected radial-scan JSON."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, default=ROOT / "recomputed/tr_resolution_recomputed.json")
p.add_argument("--output-dir", type=Path, default=ROOT / "plots")
args = p.parse_args()
data = json.loads(args.data.read_text())
vals = data["stab"]["num_rho"]["vals"]
if vals != data["nostab"]["num_rho"]["vals"]:
    raise ValueError("The two curves must use the same radial resolutions")
blue_y = data["nostab"]["num_rho"]["tr_sum"]
green_y = data["stab"]["num_rho"]["tr_sum"]
try:
    font_manager.findfont(font_manager.FontProperties(family="Times New Roman"),
                          fallback_to_default=False)
    font = "Times New Roman"
except ValueError:
    font = "STIXGeneral"
    print("Times New Roman unavailable; using STIXGeneral.")
plt.rcParams.update({"font.family": font, "mathtext.fontset": "custom",
                     "mathtext.rm": font, "mathtext.it": font + ":italic",
                     "mathtext.bf": font + ":bold"})
label_kw = {"fontfamily": font, "fontsize": 22}
fig, ax1 = plt.subplots(figsize=(7, 5.5))
ax1.plot(vals, blue_y, "o-", color="tab:blue", lw=1.8, ms=7)
ax1.set_yscale("log")
ax1.set_xlabel(r"Number of $\rho$ points", **label_kw)
ax1.set_ylabel(r"$\sum_s \Delta_{\rm res}(s)$", color="tab:blue", **label_kw)
ax1.tick_params(axis="y", labelcolor="tab:blue", labelsize=20)
ax1.tick_params(axis="x", labelsize=20)
ax1.grid(True, which="major", lw=0.6, alpha=0.4)
ax2 = ax1.twinx()
ax2.plot(vals, green_y, "o-", color="tab:green", lw=1.8, ms=7)
ax2.set_yscale("log")
ax2.set_ylabel(r"$\sum_s \Delta_{\rm res}(s) \cdot \Omega_\eta'(s)^2$",
               color="tab:green", rotation=270, labelpad=40, **label_kw)
ax2.tick_params(axis="y", labelcolor="tab:green", labelsize=20)
lo, hi = min(blue_y + green_y), max(blue_y + green_y)
for ax in [ax1, ax2]:
    ax.set_ylim(lo / 1.6, hi * 1.6)
fig.subplots_adjust(left=0.18, right=0.82, bottom=0.14, top=0.97)
args.output_dir.mkdir(parents=True, exist_ok=True)
for ext in ["pdf", "png"]:
    dest = args.output_dir / ("figure11_reproduced." + ext)
    fig.savefig(dest, dpi=300)
    print(dest.resolve())
plt.close(fig)
