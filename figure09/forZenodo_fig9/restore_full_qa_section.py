"""Restore all oriented mirror returns from the previous six cached orbits.

No radial cut or fixed-theta derivative-sign cut is applied. In the core,
both projected mirror branches can therefore appear in the same section.
"""
import json
from pathlib import Path
import resource

import numpy as np
from firm3d.field.boozermagneticfield import BoozerRadialInterpolant, InterpolatedBoozerField

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
ROOT = BASE/'qa_colored_initial_conditions'
OUT = BASE/'qa_full_region'
FIELD = PACKAGE_ROOT/'inputs/qa_boozmn.nc'


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT/'manifest.json').read_text())
    bri = BoozerRadialInterpolant(str(FIELD), 3, no_K=True)
    field = InterpolatedBoozerField(bri, 3, ns_interp=48, ntheta_interp=48, nzeta_interp=48)
    all_states, all_times, all_ids, reports = [], [], [], []
    for row in manifest['trajectories']:
        with np.load(ROOT/row['file']) as d:
            states = d['full_states'].copy()
            times = d['full_time'].copy()
        bt = np.empty(len(states))
        line = np.empty(len(states))
        for lo in range(0, len(states), 2048):
            hi = min(lo+2048, len(states))
            q = states[lo:hi]
            field.set_points(np.ascontiguousarray(np.c_[q[:,0], q[:,1], -q[:,2]/bri.nfp]))
            bt[lo:hi] = field.dmodBdtheta()[:,0]
            line[lo:hi] = field.iota()[:,0]*bt[lo:hi] + field.dmodBdzeta()[:,0]
        select = line > 0
        select[0] = False
        all_states.append(states[select])
        all_times.append(times[select])
        all_ids.append(np.full(select.sum(), row['index'], dtype=np.int16))
        reports.append(dict(index=row['index'], source=str(ROOT/row['file']),
                            s0=row['s0'], eta0=row['eta0'], oriented_crossings=int(select.sum()),
                            below_previous_window=int((select & (states[:,0]<.24)).sum()),
                            above_previous_window=int((select & (states[:,0]>.55)).sum()),
                            negative_chi_slope_crossings=int((select & (bt<0)).sum()),
                            s_range=[float(states[select,0].min()),float(states[select,0].max())]))
    with np.load(ROOT/'initial_01.npz') as d:
        initial = d['full_states'][0].copy()
    states = np.vstack([initial, *all_states])
    np.savez_compressed(OUT/'previous_orbits_full_section.npz', states=states,
                        time=np.r_[0.,np.concatenate(all_times)],
                        source_trajectory_index=np.r_[1,np.concatenate(all_ids)],
                        s0=.34, eta0=0., chi0=initial[1], Bcrit=5.04)
    report = dict(Bcrit_T=5.04, sample_initial_condition=[.34,0.],
                  displayed_radial_range=[0.,1.], trajectory_count=len(reports),
                  selection='Positive field-line derivative at the mirror; includes either sign of dB/dtheta, with no radial cut.',
                  returns=len(states)-1, trajectories=reports,
                  restored_below_s_024=sum(r['below_previous_window'] for r in reports),
                  restored_above_s_055=sum(r['above_previous_window'] for r in reports),
                  negative_chi_slope_returns=sum(r['negative_chi_slope_crossings'] for r in reports),
                  s_range=[float(states[:,0].min()),float(states[:,0].max())],
                  action_contour_validated_range=[.24,.75],
                  computation='Reclassified cached mirror crossings; no new orbit integration.',
                  peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    (OUT/'previous_orbits_full_section.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='trajectories'},indent=2))


if __name__=='__main__':
    main()
