"""
Convergence of the fig15 alpha-loss comparison (scan60 = with Delta_res,
scan62 = without) w.r.t. field interpolation grid (res^3) and GC tolerance.

1. Consistency: runs/res48_tol1e-8 vs the Fig. 15 data in ../data/fig15_collisions_*_new.npz
   (the archived Fig. 15 data are copies of this baseline run, so this should be bitwise).
2. Loss fractions (collisionless and collisional) for every runs/res*_tol*,
   with the binomial Monte Carlo sampling error sqrt(f(1-f)/N), the change
   from the baseline (48^3, 1e-8), and whether scan60 < scan62 holds.

Writes convergence_table.txt and convergence_table.csv.
"""

import glob
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["scan60", "scan62"]
KINDS = ["cless", "coll"]
BASE = (48, "1e-8")

# --- 1. reproduction -----------------------------------------------------------
print("== Baseline run vs archived Fig. 15 data (48^3, tol 1e-8) ==")
for tag in TAGS:
    new_f = f"{HERE}/runs/res{BASE[0]}_tol{BASE[1]}/fig15_collisions_{tag}.npz"
    if not os.path.exists(new_f):
        print(f"{tag}: baseline run missing")
        continue
    old, new = np.load(f"{HERE}/../data/fig15_collisions_{tag}_new.npz"), np.load(new_f)
    print(f"{tag}:")
    for k in old.files:
        if k not in new.files:
            print(f"  {k:18s} MISSING in new")
            continue
        a, b = np.asarray(old[k]), np.asarray(new[k])
        if a.dtype == bool:
            print(f"  {k:18s} identical={np.array_equal(a, b)}  n_differ={np.sum(a != b)}  "
                  f"frac old/new={a.mean():.5f}/{b.mean():.5f}")
        else:
            d = np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)) if a.size else 0.0
            print(f"  {k:18s} bitwise={np.array_equal(a, b)}  max rel diff={d:.2e}")

# --- 2. scan -------------------------------------------------------------------
rows = []
for d in sorted(glob.glob(f"{HERE}/runs/res*_tol*")):
    m = re.match(r"res(\d+)_tol(.+)", os.path.basename(d))
    res, tol = int(m.group(1)), m.group(2)
    for tag in TAGS:
        f = f"{d}/fig15_collisions_{tag}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        N = int(z["nparticles"])
        for kind in KINDS:
            if f"lost_{kind}" in z.files:
                p = z[f"lost_{kind}"].mean()
                rows.append(dict(res=res, tol=tol, tag=tag, kind=kind, N=N, f=p,
                                 err=np.sqrt(p * (1 - p) / N)))

lookup = {(r["res"], r["tol"], r["tag"], r["kind"]): r for r in rows}
lines = [f"{'res':>4} {'tol':>6} {'config':>7} {'kind':>6} {'loss %':>8} {'MC 1sig %':>9} "
         f"{'d vs base %pt':>13} {'d/sig':>6} {'d rel %':>8} {'60<62':>6}"]
for r in sorted(rows, key=lambda r: (r["kind"], r["tag"], r["res"], float(r["tol"]))):
    b = lookup.get((*BASE, r["tag"], r["kind"]))
    other = lookup.get((r["res"], r["tol"], "scan62" if r["tag"] == "scan60" else "scan60", r["kind"]))
    d = r["f"] - b["f"] if b else np.nan
    sig = b["err"] if b else np.nan  # MC sampling 1-sigma of the baseline loss fraction
    r.update(delta=d, delta_rel=d / b["f"] if b else np.nan, delta_over_sig=d / sig if sig else np.nan)
    order = ""
    if other:
        f60 = r["f"] if r["tag"] == "scan60" else other["f"]
        f62 = other["f"] if r["tag"] == "scan60" else r["f"]
        order = str(f60 < f62)
    r["order_60_lt_62"] = order
    lines.append(f"{r['res']:>4} {r['tol']:>6} {r['tag']:>7} {r['kind']:>6} {100*r['f']:8.3f} "
                 f"{100*r['err']:9.3f} {100*d:13.3f} {r['delta_over_sig']:6.2f} "
                 f"{100*r['delta_rel']:8.2f} {order:>6}")

summary = ["", "== Max |change| from baseline over the scan =="]
for kind in KINDS:
    for tag in TAGS:
        sel = [r for r in rows if r["tag"] == tag and r["kind"] == kind]
        if not sel:
            continue
        i = int(np.nanargmax([abs(r["delta"]) for r in sel]))
        r = sel[i]
        summary.append(
            f"{kind:>6} {tag}: base {100*lookup[(*BASE, tag, kind)]['f']:.3f}%  "
            f"max |d| = {100*abs(r['delta']):.3f} %pt ({100*abs(r['delta_rel']):.2f}% rel, "
            f"{abs(r['delta_over_sig']):.2f} sigma) at res={r['res']} tol={r['tol']}"
        )
ords = {r["order_60_lt_62"] for r in rows if r["order_60_lt_62"]}
summary.append(f"ordering scan60 < scan62 in every run/kind: {ords == {'True'}} ({ords})")

print("\n== Loss fractions ==")
print("\n".join(lines + summary))
with open(f"{HERE}/convergence_table.txt", "w") as fh:
    fh.write("\n".join(lines + summary) + "\n")
with open(f"{HERE}/convergence_table.csv", "w") as fh:
    keys = ["res", "tol", "tag", "kind", "N", "f", "err", "delta", "delta_rel", "delta_over_sig",
            "order_60_lt_62"]
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join(str(r[k]) for k in keys) + "\n")
