"""Serial, bounded-memory trajectories for a section colored by initial condition."""
import inspect
import json
from pathlib import Path
import resource
import time

import numpy as np
import firm3dpp
from firm3d.field.boozermagneticfield import BoozerRadialInterpolant, InterpolatedBoozerField
from firm3d.trajectory_helpers import TrappedPoincare
from firm3d.util.constants import ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
OUT = BASE/'qa_colored_initial_conditions'
SOURCE = PACKAGE_ROOT/'inputs/qa_boozmn.nc'
SEEDS = [(.28, 0.), (.34, 0.), (.38, 0.), (.44, 0.), (.38, 2*np.pi/3), (.46, 2*np.pi/3)]
COLORS = ['#0072b2', '#e69f00', '#cc79a7', '#d55e00', '#009e73', '#56b4e9']


def main():
    OUT.mkdir(exist_ok=True)
    start = time.time()
    bc, lower, upper, target = 5.04, .24, .55, 4096
    bri = BoozerRadialInterpolant(str(SOURCE), 3, no_K=True)
    f = InterpolatedBoozerField(bri, 3, ns_interp=48, ntheta_interp=48, nzeta_interp=48)
    reports = []
    for index, ((s0, eta0), color) in enumerate(zip(SEEDS, COLORS)):
        path = OUT/f'initial_{index:02d}.npz'
        report_path = OUT/f'initial_{index:02d}.json'
        if path.exists() and report_path.exists():
            reports.append(json.loads(report_path.read_text()))
            continue
        if (s0, eta0) == (.38, 0.) and (BASE/'qa_stronger_chaos/broad_oriented_B5.040.npz').exists():
            # This existing trajectory uses the same field, solver and orientation.
            with np.load(BASE/'qa_stronger_chaos/broad_oriented_B5.040.npz') as p:
                states = p['states'].copy()
                times = p['time'].copy()
                whole = p['full_states'].copy()
                whole_times = p['full_time'].copy()
                indices = p['half_bounce_indices'].copy()
            reason = 'completed (reused existing identical initial condition)'
        else:
            p = TrappedPoincare(f, 1, 0, ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE,
                               FUSION_ALPHA_PARTICLE_ENERGY, lam=1/bc, s_init=[s0],
                               etas_init=[eta0], Nmaps=0, comm=None, tmax=1e-3,
                               solver_options={'reltol': 1e-9, 'abstol': 1e-9, 'axis': 0})
            q = [s0, float(p.chis_init[0]), eta0]
            selected, times, whole, whole_times, indices = [q.copy()], [0.], [q.copy()], [0.], [0]
            reason = 'half-bounce cap reached'
            for half in range(1, 40001):
                try:
                    q, dt = p.trapped_map(q.copy())
                except RuntimeError as exc:
                    reason = str(exc)
                    break
                whole.append(q.copy())
                whole_times.append(whole_times[-1]+dt)
                if lower <= q[0] <= upper:
                    f.set_points(np.ascontiguousarray([[q[0], q[1], -q[2]/bri.nfp]]))
                    bt = float(f.dmodBdtheta()[0, 0])
                    line = float(f.iota()[0, 0])*bt + float(f.dmodBdzeta()[0, 0])
                    if bt > 0 and line > 0:
                        selected.append(q.copy())
                        times.append(whole_times[-1])
                        indices.append(half)
                if len(selected)-1 >= target:
                    reason = 'completed'
                    break
            states = np.array(selected)
            whole = np.array(whole)
        # Audit the selected branch at all retained points, including cached points.
        f.set_points(np.ascontiguousarray(np.c_[states[:, 0], states[:, 1], -states[:, 2]/bri.nfp]))
        bt = f.dmodBdtheta()[:, 0].copy()
        line = f.iota()[:, 0]*bt + f.dmodBdzeta()[:, 0]
        if not np.all((bt > 0) & (line > 0) & (states[:, 0] >= lower) & (states[:, 0] <= upper)):
            raise RuntimeError(f'Initial condition {index} failed the local-section audit')
        np.savez_compressed(path, states=states, time=times, full_states=whole,
                            full_time=whole_times, half_bounce_indices=indices,
                            s0=s0, eta0=eta0, Bcrit=bc, section_smin=lower, section_smax=upper)
        report = dict(index=index, s0=s0, eta0=eta0, color=color, file=path.name,
                      section_crossings=len(states)-1, half_bounces=len(whole)-1,
                      displayed_s_range=[float(states[:, 0].min()), float(states[:, 0].max())],
                      full_mirror_s_range=[float(whole[:, 0].min()), float(whole[:, 0].max())],
                      all_retained_points_pass_branch_audit=True, stop_reason=reason)
        report_path.write_text(json.dumps(report, indent=2)+'\n')
        reports.append(report)
        print(f'Initial {index+1}/{len(SEEDS)}: ({s0:.2f}, {eta0:.4f}), {len(states)-1} selected crossings; elapsed {time.time()-start:.1f}s', flush=True)
    manifest = dict(Bcrit_T=bc, nominal_energy_MeV=3.5, displayed_window=[lower, upper],
                    trajectories=reports, point_color='One fixed color per initial condition, matching its initial-position star.',
                    orientation='dB/dtheta > 0 and iota*dB/dtheta + dB/dzeta > 0',
                    caveat='The displayed local section is fold-free; full trajectories can leave the displayed window.',
                    field_source=str(SOURCE), resolution=48, tol=1e-9, solver_axis=0,
                    field_module=inspect.getfile(BoozerRadialInterpolant), compiled_module=firm3dpp.__file__,
                    elapsed_seconds=time.time()-start,
                    peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Completed serial trace; peak RSS {manifest["peak_RSS_MiB"]:.0f} MiB', flush=True)
    if any(p['section_crossings'] != target for p in reports):
        raise RuntimeError('At least one trajectory did not reach the requested number of section crossings')


if __name__ == '__main__':
    main()
