"""Plot styling and the loss-fraction / proxy overlay shared by the proxy notebooks."""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

LABEL_SIZE = 26  # overlay axis-label font size
TICK_SIZE = 23   # overlay tick-label font size
R_OFFSET = 1.36  # position of the outer (orange) right axis, in axes widths
TOP = 1.08       # each overlay axis is scaled to TOP * its own peak
FIGSIZE = (5, 5)  # inches; the axes box is matplotlib's default subplot position in it
# Saved page, in inches of the FIGSIZE figure (same for every overlay / loss_only PDF, so all
# of them have the same page size, axes box and font scale; bbox_inches="tight" would crop
# each PDF to its own tick labels). Fits the widest labels of both proxy notebooks plus ~0.1 in.
SAVE_BOX = Bbox([[-0.55, -0.35], [7.40, 4.60]])

PITCH_LOCAL_LABELS = (r"$\sum_\rho~\langle\gamma_c^{2}\rangle(\rho)$",
                      r"$\sum_\rho~\delta_\mathrm{res}(\rho)$")
WEIGHTED_LABELS = (r"$\sum_\rho~\partial\Gamma_c/\partial B_\mathrm{crit}$ [1/T]",
                   r"$\sum_\rho~\partial\Delta_\mathrm{res}/\partial B_\mathrm{crit}$ [1/T]")


def use_times_style():
    """Times New Roman look if installed, else metric-compatible clones; STIX for math."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman No9 L",
                       "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
    })


def set_font_sizes(fig, label_size, tick_size):
    """Axis-label and tick-label font sizes for every axes in fig (colorbars included)."""
    for a_ in fig.axes:
        a_.xaxis.label.set_size(label_size)
        a_.yaxis.label.set_size(label_size)
        a_.tick_params(labelsize=tick_size)


def _save(fig, path):
    """Save on the fixed SAVE_BOX page; warn if anything drawn falls outside it."""
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if (bb.x0 < SAVE_BOX.x0 or bb.y0 < SAVE_BOX.y0 or bb.x1 > SAVE_BOX.x1
            or bb.y1 > SAVE_BOX.y1):
        warnings.warn(f"{os.path.basename(path)}: content {bb.bounds} extends past "
                      f"SAVE_BOX {SAVE_BOX.bounds} (inches) and is clipped; widen SAVE_BOX "
                      "in proxy_tools/plotting.py")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches=SAVE_BOX)


def _set_top(a_, y):
    y = np.asarray(y, dtype=float)
    if np.isfinite(y).any() and np.nanmax(y) > 0:
        a_.set_ylim(0, TOP * np.nanmax(y))
    else:
        a_.set_ylim(bottom=0)


def overlay(x_loss, loss, x, y_g, y_r, labels, xlabel, path, title, vlines=(), xticks=None):
    """Loss fraction (blue, left), Gamma_c-type proxy (green), Delta_res-type proxy (orange).

    labels: PITCH_LOCAL_LABELS or WEIGHTED_LABELS. Saved to path, then titled (the title is
    not in the saved file). vlines: x positions of dotted gray lines (e.g. global min/max |B|).
    xticks: explicit x tick positions (default: matplotlib's choice).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x_loss, loss, "o-", ms=7, color="tab:blue")
    ax.set_ylabel("EP Loss Fraction", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)
    ax_g = ax.twinx()
    ax_g.plot(x, y_g, "^-", ms=7, color="tab:green")
    ax_g.set_ylabel(labels[0], color="tab:green")
    ax_g.tick_params(axis="y", labelcolor="tab:green")
    ax_r = ax.twinx()
    ax_r.spines["right"].set_position(("axes", R_OFFSET))
    ax_r.plot(x, y_r, "s-", ms=7, color="tab:orange")
    ax_r.set_ylabel(labels[1], color="tab:orange")
    ax_r.tick_params(axis="y", labelcolor="tab:orange")
    for a_, y in ((ax, loss), (ax_g, y_g), (ax_r, y_r)):
        _set_top(a_, y)
    for v in vlines:
        ax.axvline(v, color="gray", ls=":", lw=1)
    if xticks is not None:
        ax.set_xticks(xticks)
    set_font_sizes(fig, LABEL_SIZE, TICK_SIZE)
    _save(fig, path)
    ax.set_title(title)


def loss_only(x_loss, loss, xlabel, path, vlines=(), xticks=None):
    """The blue loss-fraction curve of overlay() on its own (same size, fonts and scaling)."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x_loss, loss, "o-", ms=7, color="tab:blue")
    ax.set_ylabel("EP Loss Fraction", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)
    _set_top(ax, loss)
    for v in vlines:
        ax.axvline(v, color="gray", ls=":", lw=1)
    if xticks is not None:
        ax.set_xticks(xticks)
    set_font_sizes(fig, LABEL_SIZE, TICK_SIZE)
    _save(fig, path)
