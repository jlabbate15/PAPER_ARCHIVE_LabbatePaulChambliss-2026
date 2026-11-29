"""
Fig. 15 of Labbate, Paul & Chambliss (arXiv:2609.01890) with collisions:
fusion-born alphas on scan60 (with Delta_res) / scan62 (without), traced on
the GPU with and without Monte Carlo Coulomb collisions from the same
initial conditions.

Birth profile and background follow Bader et al., Nucl. Fusion 61 116060
(2021): n = n0 (1 - s^5), T = 11.5 (1 - s) keV, n_e0 = 4.8e20,
n_D0 = n_T0 = 2.25e20 m^-3, no impurities.

Usage:
    python -u fig15_collisions.py --boozmn boozmn.nc --tag scan60
"""

import argparse
import time

import numpy as np

from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_with_collisions_gpu,
)
from firm3d.field.boozermagneticfield import InterpolatedBoozerField
from firm3d.field.collisions import ThermalBackground
from firm3d.field.tracing_helpers import initialize_position_profile, initialize_velocity_uniform
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY,
    PROTON_MASS,
)

parser = argparse.ArgumentParser()
parser.add_argument("--boozmn", default="boozmn.nc")
parser.add_argument("--tag", default="scan")
parser.add_argument("--nparticles", type=int, default=100000)
parser.add_argument("--resolution", type=int, default=48)
parser.add_argument("--tol", type=float, default=1e-8)
parser.add_argument("--tmax", type=float, default=1e-1)
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--ne0", type=float, default=4.8e20)
parser.add_argument("--nDT0", type=float, default=2.25e20, help="n_D0 = n_T0")
parser.add_argument("--T0", type=float, default=11.5, help="keV")
parser.add_argument("--skip-collisionless", action="store_true")
args = parser.parse_args()

field = InterpolatedBoozerField.from_booz_xform(
    args.boozmn, degree=3, ns=args.resolution, ntheta=args.resolution, nzeta=args.resolution,
    field_type="vac",
)
print(f"field_type={field.field_type!r} nfp={field.nfp} psi0={field.psi0:.4f}", flush=True)

prof_n = lambda s: 1 - s**5
prof_T = lambda s: args.T0 * (1 - s)


def sigmav(T):
    if T > 0:
        return T ** (-2 / 3) * np.exp(-19.94 * T ** (-1 / 3))
    return 0


reactivity = lambda s: prof_n(s) ** 2 * sigmav(prof_T(s))
stz_inits = initialize_position_profile(field, args.nparticles, reactivity, seed=args.seed)

Ekin = FUSION_ALPHA_PARTICLE_ENERGY
mass = ALPHA_PARTICLE_MASS
charge = ALPHA_PARTICLE_CHARGE
v0 = np.sqrt(2 * Ekin / mass)
vpar_inits = initialize_velocity_uniform(v0, args.nparticles, seed=args.seed)

Te = lambda s: 1e3 * prof_T(s)
backgrounds = [
    ThermalBackground(lambda s: args.nDT0 * prof_n(s), Te, 2 * PROTON_MASS, ELEMENTARY_CHARGE),
    ThermalBackground(lambda s: args.nDT0 * prof_n(s), Te, 3 * PROTON_MASS, ELEMENTARY_CHARGE),
    ThermalBackground(lambda s: args.ne0 * prof_n(s), Te, ELECTRON_MASS, -ELEMENTARY_CHARGE),
]

t0 = time.perf_counter()
field_gpu = CatapultBoozerField(field, args.resolution, args.resolution, args.resolution)
print(f"catapult table: {time.perf_counter() - t0:.1f} s", flush=True)

out = {}
if not args.skip_collisionless:
    t0 = time.perf_counter()
    res_tys, _ = trace_particles_boozer_gpu(
        field_gpu, stz_inits, vpar_inits, tmax=args.tmax, mass=mass, charge=charge,
        Ekin=Ekin, tol=args.tol, forget_exact_path=True,
    )
    final = np.array([ty[-1] for ty in res_tys])
    out["t_end_cless"] = final[:, 0]
    out["s_end_cless"] = final[:, 1]
    lost = final[:, 0] < args.tmax
    out["lost_cless"] = lost
    print(
        f"collisionless: {time.perf_counter() - t0:.1f} s, "
        f"lost {lost.sum()}/{args.nparticles} = {lost.mean():.4%}",
        flush=True,
    )

t0 = time.perf_counter()
final = trace_particles_boozer_with_collisions_gpu(
    field_gpu, stz_inits, vpar_inits, backgrounds=backgrounds, tmax=args.tmax,
    mass=mass, charge=charge, Ekin=Ekin, tol=args.tol, rng_seed=args.seed,
)
lost = final[:, 0] < args.tmax
out.update(
    t_end_coll=final[:, 0], s_end_coll=final[:, 1], vpar_end_coll=final[:, 4],
    v_end_coll=final[:, 5], lost_coll=lost,
)
E_lost = np.sum((final[lost, 5] / v0) ** 2) / args.nparticles
print(
    f"collisional: {time.perf_counter() - t0:.1f} s, "
    f"lost {lost.sum()}/{args.nparticles} = {lost.mean():.4%}, energy lost {E_lost:.4%}, "
    f"<E/E0> confined {np.mean((final[~lost, 5] / v0) ** 2):.4f}",
    flush=True,
)

# Bcrit = B_init / (1 - xi^2); normalized by global and per-surface |B| extrema
field.set_points(np.ascontiguousarray(stz_inits))
B_init = field.modB()[:, 0]
xi_init = vpar_inits / v0
Bcrit = B_init / (1 - xi_init**2)

s_grid = np.linspace(0, 1, 200)
th, ze = np.meshgrid(
    np.linspace(0, 2 * np.pi, 100, endpoint=False),
    np.linspace(0, 2 * np.pi / field.nfp, 100, endpoint=False),
    indexing="ij",
)
grid = np.zeros((th.size, 3))
grid[:, 1], grid[:, 2] = th.ravel(), ze.ravel()
Bmin_s, Bmax_s = np.empty(s_grid.size), np.empty(s_grid.size)
for i, s in enumerate(s_grid):
    grid[:, 0] = s
    field.set_points(grid)
    B = field.modB()[:, 0]
    Bmin_s[i], Bmax_s[i] = B.min(), B.max()

n_unique = len(np.unique(stz_inits, axis=0))
print(f"[check] unique initial positions: {n_unique}/{args.nparticles}", flush=True)

np.savez(
    f"fig15_collisions_{args.tag}.npz",
    **out,
    tmax=args.tmax, nparticles=args.nparticles, resolution=args.resolution, tol=args.tol,
    seed=args.seed, ne0=args.ne0, nDT0=args.nDT0, T0=args.T0, v0=v0,
    s_init=stz_inits[:, 0], theta_init=stz_inits[:, 1], zeta_init=stz_inits[:, 2],
    xi_init=xi_init, B_init=B_init, Bcrit=Bcrit,
    Bmin_at_particle=np.interp(stz_inits[:, 0], s_grid, Bmin_s),
    Bmax_at_particle=np.interp(stz_inits[:, 0], s_grid, Bmax_s),
    Bmin_global=Bmin_s.min(), Bmax_global=Bmax_s.max(),
    s_grid=s_grid, Bmin_s=Bmin_s, Bmax_s=Bmax_s,
)
