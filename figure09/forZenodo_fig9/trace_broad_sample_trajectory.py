"""One continuous GC trajectory for the original-style three-panel preview.

Only one particle is traced. The saved path has bounded temporal sampling;
this trajectory is independent of the cached mirror-return interpolation.
"""
import argparse
import inspect
import json
from pathlib import Path
import resource
import time

import numpy as np
import firm3dpp
from firm3d.field.boozermagneticfield import BoozerRadialInterpolant, InterpolatedBoozerField
from firm3d.field.tracing import trace_particles_boozer, MaxToroidalFluxStoppingCriterion
from firm3d.util.constants import ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
OUT = BASE/'qa_colored_initial_conditions'
FIELD = PACKAGE_ROOT/'inputs/qa_boozmn.nc'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--initial-index', type=int, default=2)
    parser.add_argument('--tmax', type=float, default=.06)
    parser.add_argument('--output-stem', default='sample_continuous_trajectory')
    args = parser.parse_args()
    start = time.time()
    with np.load(OUT/f'initial_{args.initial_index:02d}.npz') as p:
        q0 = p['states'][0].copy()
        bc = float(p['Bcrit'])
    bri = BoozerRadialInterpolant(str(FIELD), 3, no_K=True)
    field = InterpolatedBoozerField(bri, 3, ns_interp=48, ntheta_interp=48, nzeta_interp=48)
    point = np.array([[q0[0], q0[1], -q0[2]/bri.nfp]], dtype=float)
    field.set_points(point)
    actual_Bcrit = float(field.modB()[0, 0])
    if abs(actual_Bcrit-bc) > 1e-7:
        raise RuntimeError('Sample trajectory initial condition does not match the selected pitch')
    # 0.25 us resolves each bounce without storing every adaptive step.
    tmax, dt_save, tol = args.tmax, 2.5e-7, 1e-9
    print(f'Tracing one particle to {tmax:g} s, at most {int(tmax/dt_save)+2:,} saved samples', flush=True)
    trajectories, hits = trace_particles_boozer(
        field, point, [0.], tmax=tmax, mass=ALPHA_PARTICLE_MASS,
        charge=ALPHA_PARTICLE_CHARGE, Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
        stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.)],
        forget_exact_path=False, dt_save=dt_save, abstol=tol, reltol=tol, axis=0)
    trajectory = trajectories[0]
    if not np.isfinite(trajectory).all() or not np.all(np.diff(trajectory[:, 0]) > 0):
        raise RuntimeError('Continuous trajectory has invalid samples')
    # Check the conserved energy implied by fixed mu, in small field batches.
    mu = FUSION_ALPHA_PARTICLE_ENERGY/(ALPHA_PARTICLE_MASS*actual_Bcrit)
    energy_error = 0.
    for lo in range(0, len(trajectory), 2048):
        block = trajectory[lo:lo+2048]
        field.set_points(np.ascontiguousarray(block[:, 1:4]))
        energy = .5*ALPHA_PARTICLE_MASS*block[:, 4]**2 + ALPHA_PARTICLE_MASS*mu*field.modB()[:, 0]
        energy_error = max(energy_error, float(abs(energy/FUSION_ALPHA_PARTICLE_ENERGY-1).max()))
    if energy_error > 1e-4:
        raise RuntimeError(f'Sample trajectory has excessive relative energy drift: {energy_error}')
    np.savez_compressed(OUT/f'{args.output_stem}.npz', trajectory=trajectory,
                        s0=q0[0], eta0=q0[2], chi0=q0[1], Bcrit=bc,
                        Ekin=FUSION_ALPHA_PARTICLE_ENERGY, dt_save=dt_save, tmax_requested=tmax)
    report = dict(initial_index=args.initial_index, s0=float(q0[0]), eta0=float(q0[2]), chi0=float(q0[1]),
                  Bcrit_T=bc, initial_B_T=actual_Bcrit,
                  trajectory_columns=['t', 's', 'theta_B', 'zeta_B', 'v_parallel'],
                  helicity=dict(M=1, N=0, Mp=0, Np=bri.nfp),
                  tmax_requested_s=tmax, final_time_s=float(trajectory[-1, 0]),
                  dt_save_s=dt_save, tol=tol, axis=0, samples=len(trajectory),
                  s_range=[float(trajectory[:, 1].min()), float(trajectory[:, 1].max())],
                  max_relative_energy_error=energy_error, field_source=str(FIELD),
                  field_module=inspect.getfile(BoozerRadialInterpolant), compiled_module=firm3dpp.__file__,
                  elapsed_seconds=time.time()-start,
                  peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    (OUT/f'{args.output_stem}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
