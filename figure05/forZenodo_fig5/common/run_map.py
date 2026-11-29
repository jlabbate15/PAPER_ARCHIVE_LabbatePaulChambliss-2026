"""
Parameterized trapped-particle Poincare map for the precise QH equilibrium.

Two uses:
  * scan:   coarse s grid, few maps, no chaos detection -> rotation-number
            profile iota_b(s) = <d eta>/(2 pi) per bounce
  * target: dense seeds in a narrow s band (several eta) around a resonance,
            many maps, chaos detection on -> island-resolving Poincare plot

All raw data are written to an .npz on rank 0 so plots can be remade offline.

Example:
  srun -n 128 python -u run_map.py --E 1.0 --Bcrit 5.9 --mode scan --tag scan
  srun -n 128 python -u run_map.py --E 1.0 --Bcrit 5.9 --mode target \
       --smin 0.30 --smax 0.45 --ns 60 --neta 8 --Nmaps 1500 --tag q5
"""

import argparse
import os
import time

import numpy as np

from firm3d.field.boozermagneticfield import InterpolatedBoozerField
from firm3d.trajectory_helpers import TrappedPoincare
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)
from firm3d.util.mpi import comm_world

HERE = os.path.dirname(os.path.abspath(__file__))
BOOZMN = {"qh": os.path.join(HERE, "..", "..", "inputs", "boozmn_wout_precise_QH.nc"),
          "qa": os.path.join(HERE, "..", "..", "inputs", "boozmn6_wout_precise_QA.nc")}

p = argparse.ArgumentParser()
p.add_argument("--E", type=float, required=True, help="Ekin / 3.5 MeV")
p.add_argument("--Bcrit", type=float, required=True, help="1/lambda [T]")
p.add_argument("--mode", choices=["scan", "target"], default="scan")
p.add_argument("--smin", type=float, default=0.02)
p.add_argument("--smax", type=float, default=0.98)
p.add_argument("--ns", type=int, default=80)
p.add_argument("--neta", type=int, default=1)
p.add_argument("--Nmaps", type=int, default=60)
p.add_argument("--resolution", type=int, default=48)
p.add_argument("--tol", type=float, default=1e-8)
p.add_argument("--tmax", type=float, default=1e-2)
p.add_argument("--outdir", default=os.path.join(HERE, "out"))
p.add_argument("--tag", default="")
p.add_argument("--eq", choices=["qh", "qa"], default="qh", help="precise QH or precise QA")
p.add_argument("--sdefault", action="store_true",
               help="firm3d default seeding: s = linspace(0,1,ns+1)[1:]")
p.add_argument("--boozmn", default=None,
               help="booz_xform file (overrides --eq; default: precise QH)")
args = p.parse_args()
BOOZMN = args.boozmn or BOOZMN[args.eq]

rank = comm_world.rank if comm_world is not None else 0
os.makedirs(args.outdir, exist_ok=True)
name = ("QA_" if args.eq == "qa" else "") + f"E{args.E:g}_B{args.Bcrit:g}_{args.mode}" + (f"_{args.tag}" if args.tag else "")
t0 = time.time()

field = InterpolatedBoozerField.from_booz_xform(
    BOOZMN,
    degree=3,
    ns=args.resolution,
    ntheta=args.resolution,
    nzeta=args.resolution,
    comm=comm_world,
)

s1d = (np.linspace(0, 1.0, args.ns + 1, endpoint=False)[1:] if args.sdefault
       else np.linspace(args.smin, args.smax, args.ns))
eta1d = np.linspace(0, 2 * np.pi, args.neta, endpoint=False)
E2, S2 = np.meshgrid(eta1d, s1d)

# chi = M*theta - N*zeta must be the helical angle of |B| so that the chi in [0, pi]
# mirror-point root solve picks the same bounce tip for every eta seed.
# precise QH: dominant Boozer mode (m, n) = (1, -nfp) -> |B| ~ B(s, theta + nfp*zeta) -> N = -nfp.
# precise QA: |B| ~ B(s, theta) -> N = 0.
helicity_N = -field.nfp if args.eq == "qh" else 0

poinc = TrappedPoincare(
    field,
    1,  # helicity_M
    helicity_N,
    ALPHA_PARTICLE_MASS,
    ALPHA_PARTICLE_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY * args.E,
    lam=1 / args.Bcrit,
    s_init=S2.flatten().tolist(),
    etas_init=E2.flatten().tolist(),
    Nmaps=args.Nmaps,
    chaos_detection=(args.mode == "target"),
    comm=comm_world,
    solver_options={"reltol": args.tol, "abstol": args.tol, "axis": 0},
    tmax=args.tmax,
)

if rank == 0:
    # per-trajectory rotation number per full bounce
    iota_b, s_mean, ntr = [], [], []
    for s_t, e_t in zip(poinc.s_all, poinc.etas_all):
        n = len(e_t) - 1
        ntr.append(n)
        if n < 2:
            iota_b.append(np.nan)
            s_mean.append(np.nan)
            continue
        iota_b.append((e_t[-1] - e_t[0]) / n / (2 * np.pi))
        s_mean.append(np.mean(s_t))
    DA = [d[-1] if len(d) else np.nan for d in poinc.DA_all] if poinc.DA_poinc else []
    obj = lambda L: np.array([np.asarray(x, dtype=float) for x in L] + [None], dtype=object)[:-1]
    np.savez(
        os.path.join(args.outdir, name + ".npz"),
        s_all=obj(poinc.s_all),
        etas_all=obj(poinc.etas_all),
        t_all=obj(poinc.t_all),
        s_init=np.array([s[0] for s in poinc.s_all]),
        eta_init=np.array([e[0] for e in poinc.etas_all]),
        iota_b=np.array(iota_b),
        s_mean=np.array(s_mean),
        nmaps_done=np.array(ntr),
        DA=np.array(DA),
        args=np.array(str(vars(args))),
        n_seeded=len(S2.flatten()),
    )
    print(f"{name}: {len(poinc.s_all)}/{S2.size} trajectories survived, "
          f"time {time.time() - t0:.1f} s", flush=True)
