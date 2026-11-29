"""Extract contour paths from the archived, previously computed Fig. 9 J grids.

No tracing or bounce calculations are performed. Only the small gridded arrays
are read from the NPZ files. The initial mirror branch is retained in each case.

Archived copy of export_fig9_curves.py (2026-10-12). Step 2 of the QI contour chain:

    qi_compute_jpar_desc.py          -> CASE_DIR/jpar_desc_sheets.npz  (J grid, not distributed)
    qi_export_fig9_contour_paths.py  -> qi_fig9_contour_paths.json     (archived in ../inputs/)

Usage:

    python qi_export_fig9_contour_paths.py ARCHIVE_DIR [CASE ...]

ARCHIVE_DIR holds one subfolder per case, each with jpar_desc_sheets.npz (from
qi_compute_jpar_desc.py) and traj_init.npz (launch point: s0, eta0). The QI row of
Figure 9 is case "conv_june" (Bcrit = 6.24 T), the default. Both inputs are derived
from the QI equilibrium and are not distributed.

Changes from the original, for archiving only (the extraction is unchanged):
  * The archive directory, a hard-coded local path, is now a command-line argument.
  * The original also extracted "diff_hires", the QA row of the published Figure 9
    (Bcrit = 4.8199 T). The revised QA row computes its own contours
    (compute_qa_simple_section.py), so the archived JSON keeps only "fig9_convection".
    Pass "diff_hires" as an extra CASE to extract it too.
  * Outputs are written as qi_fig9_contour_paths.json and
    qi_fig9_contour_provenance.json (originally fig9_contour_paths.json and
    figure9_provenance.json).
Running it on the archived conv_june grid reproduces the content of
../inputs/qi_fig9_contour_paths.json exactly (same 14 levels and 49 polylines; checked
2026-11-29). The archived file differs only by a trailing newline.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

BASE=Path(__file__).resolve().parent
KEYS={"conv_june":"fig9_convection","diff_hires":"fig9_diffusion"}
BCRIT={"conv_june":6.24,"diff_hires":4.8199}


def paths_for_level(ax, eta, s, J, level, highlighted=False):
    contour=ax.contour(eta,s,np.ma.masked_invalid(J),levels=[level],corner_mask=False)
    return [{"J":float(level),"highlight":highlighted,"points":segment.tolist()}
            for segment in contour.allsegs[0] if len(segment)>1]


def extract(root):
    with np.load(root/"jpar_desc_sheets.npz") as data:
        key=str(data["star_sheet"])
        s=data["s"]
        eta=np.r_[data["eta"],2*np.pi]
        J=data[f"J_grid_{key}"]
        J=np.c_[J,J[:,0]]
    with np.load(root/"traj_init.npz") as init:
        s0=float(init["s0"]);eta0=float(init["eta0"])
    levels=np.linspace(np.nanmin(J),np.nanmax(J),16)[1:-1]
    J0=float(RegularGridInterpolator((s,eta),J,bounds_error=False)([[s0,eta0%(2*np.pi)]])[0])
    if not np.isfinite(J0):raise ValueError("Initial point has no J value on selected branch")
    fig,ax=plt.subplots()
    paths=[]
    for level in levels:paths.extend(paths_for_level(ax,eta,s,J,level))
    paths.extend(paths_for_level(ax,eta,s,J,J0,True))
    plt.close(fig)
    return {"paths":paths,"star":[eta0,s0],"star_J":J0,
            "mirror_branch":key,"levels":levels.tolist()}


def sha256_file(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive",type=Path,help="Directory holding the case subfolders")
    parser.add_argument("cases",nargs="*",default=["conv_june"],choices=sorted(KEYS))
    args=parser.parse_args()
    archive=args.archive.expanduser().resolve()
    curves={KEYS[case]:extract(archive/case) for case in args.cases}
    (BASE/"qi_fig9_contour_paths.json").write_text(json.dumps(curves))
    provenance={"computation":"Reused archived grids; no new tracing or bounce integration",
        "Bcrit_T":{KEYS[case]:BCRIT[case] for case in args.cases},
        "QA_branch_note":"Only the mirror branch containing the starred initial bounce is shown. Other branches can overlap in the plotted (eta,s) coordinates.",
        "curve_metadata":{k:{kk:vv for kk,vv in v.items() if kk!="paths"} for k,v in curves.items()},
        "sources":{f"{case}/jpar_desc_sheets.npz":sha256_file(archive/case/"jpar_desc_sheets.npz")
                   for case in args.cases}}
    (BASE/"qi_fig9_contour_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    for k,v in curves.items():print(k,"branch",v["mirror_branch"],"J(initial)",v["star_J"],"paths",len(v["paths"]))


if __name__=="__main__":main()
