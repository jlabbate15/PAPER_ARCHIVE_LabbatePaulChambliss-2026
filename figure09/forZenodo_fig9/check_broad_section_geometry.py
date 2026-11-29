"""Check both mirror roots across the displayed radial window, in small blocks."""
import json
from pathlib import Path
import resource
import time

import numpy as np
from firm3d.field.boozermagneticfield import BoozerRadialInterpolant

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
FIELD = PACKAGE_ROOT/'inputs/qa_boozmn.nc'


def main():
    start = time.time()
    f = BoozerRadialInterpolant(str(FIELD), 3, no_K=True)
    bc = 5.04
    s = np.linspace(.24, .75, 65)
    eta = np.linspace(0, 2*np.pi, 256, endpoint=False)
    theta = np.linspace(0, 2*np.pi, 513)
    ee, tt = np.meshgrid(eta, theta, indexing='ij')
    min_bt = min_line = np.inf
    max_error = 0.
    counts = []
    mismatch = 0
    for k, ss in enumerate(s):
        points = np.c_[np.full(tt.size, ss), tt.ravel(), -ee.ravel()/f.nfp]
        values = np.empty(tt.size)
        for lo in range(0, tt.size, 2048):
            f.set_points(np.ascontiguousarray(points[lo:lo+2048]))
            values[lo:lo+2048] = f.modB()[:, 0]
        g = values.reshape(tt.shape) - bc
        crossings = g[:, :-1] * g[:, 1:] < 0
        counts.extend(crossings.sum(axis=1).tolist())
        ie, it = np.nonzero(crossings)
        th = theta[it] - g[ie, it] / (g[ie, it+1]-g[ie, it]) * (theta[1]-theta[0])
        for _ in range(8):
            f.set_points(np.ascontiguousarray(np.c_[np.full(len(th), ss), th, -eta[ie]/f.nfp]))
            error = f.modB()[:, 0].copy()-bc
            bt = f.dmodBdtheta()[:, 0].copy()
            if abs(error).max() < 1e-11:
                break
            th -= error/bt
        line = f.iota()[:, 0]*bt + f.dmodBdzeta()[:, 0]
        mismatch += int((line*bt <= 0).sum())
        min_bt = min(min_bt, float(abs(bt).min()))
        min_line = min(min_line, float(abs(line).min()))
        max_error = max(max_error, float(abs(error).max()))
        if k % 16 == 0:
            print(f'Geometry {k+1}/{len(s)}; elapsed {time.time()-start:.1f}s', flush=True)
    report = dict(Bcrit_T=bc, checked_radial_window=[.24, .75], displayed_window=[.24, .55],
                  surfaces=len(s), eta_samples=len(eta), theta_bracket_samples=len(theta),
                  min_root_count=min(counts), max_root_count=max(counts),
                  root_sign_mismatches=mismatch, min_abs_dB_dtheta=min_bt,
                  min_abs_field_line_derivative=min_line, max_root_residual_T=max_error,
                  numerical_fold_check_passed=min(counts)==2 and max(counts)==2 and mismatch==0,
                  caveat='Sampled geometric check; no global claim for the orbit outside this window.',
                  elapsed_seconds=time.time()-start,
                  peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    (BASE/'qa_stronger_chaos/broad_section_geometry.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if not report['numerical_fold_check_passed']:
        raise RuntimeError('Section failed the no-fold check')


if __name__ == '__main__':
    main()
