"""Write convergence_table.tex (reviewer-response table) from convergence_table.csv."""

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(f"{HERE}/convergence_table.csv")))
get = {(int(r["res"]), r["tol"], r["tag"], r["kind"]): r for r in rows}
COLS = [("scan60", "cless"), ("scan60", "coll"), ("scan62", "cless"), ("scan62", "coll")]
TOLS = ["1e-7", "1e-8", "1e-9"]
BASE = (48, "1e-8")

out = [
    r"\begin{table}[h]",
    r"\centering",
    r"\caption{Alpha-particle loss fractions (\%) at $t = 0.1$~s for $N = 10^5$ fusion-born alphas "
    r"(identical initial conditions in every run), as the field-interpolation grid and the "
    r"guiding-center tolerance are varied. The settings used in the manuscript are in bold. "
    r"The last two rows give the binomial Monte Carlo sampling uncertainty "
    r"$\sqrt{f(1-f)/N}$ and the largest change from the bold row.}",
    r"\label{tab:convergence}",
    r"\begin{tabular}{cc cc cc}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{with $\Delta_\mathrm{res}$} & \multicolumn{2}{c}{without $\Delta_\mathrm{res}$} \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
    r"Grid & Tolerance & collisionless & collisional & collisionless & collisional \\",
    r"\midrule",
]
for res in (32, 48, 64):
    for tol in TOLS:
        vals = [100 * float(get[(res, tol, t, k)]["f"]) for t, k in COLS]
        b = (res, tol) == BASE
        fmt = (lambda s: rf"{{\boldmath\textbf{{{s}}}}}") if b else (lambda s: s)
        tol_tex = rf"$10^{{{int(tol.split('e')[1])}}}$"
        cells = [fmt(rf"${res}^3$"), fmt(tol_tex)] + [fmt(f"{v:.2f}") for v in vals]
        out.append(" & ".join(cells) + r" \\")
    if res != 64:
        out.append(r"\addlinespace")
out.append(r"\midrule")
sig = [100 * float(get[(*BASE, t, k)]["err"]) for t, k in COLS]
dmax = [
    100 * max(abs(float(r["delta"])) for r in rows if r["tag"] == t and r["kind"] == k)
    for t, k in COLS
]
out.append(r"\multicolumn{2}{l}{MC uncertainty ($1\sigma$)} & " + " & ".join(f"$\\pm${s:.2f}" for s in sig) + r" \\")
out.append(r"\multicolumn{2}{l}{Max.\ $|$change$|$} & " + " & ".join(f"{d:.2f}" for d in dmax) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

open(f"{HERE}/convergence_table.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out))
print("max |change| (pt):", [round(d, 3) for d in dmax], " sigma:", [round(s, 3) for s in sig])
