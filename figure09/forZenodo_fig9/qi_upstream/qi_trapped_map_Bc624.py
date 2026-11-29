"""FIRM3D trapped-particle Poincare map for the QI row of Figure 9 (Bcrit = 6.24 T).

Produces qi_full_data_convQI_Bc624.npz (arrays s_all, etas_all, t_all; one row per
trapped initial condition, Nmaps+1 = 1001 returns). Archived from
firm3d/examples/trapped_map_QI/trapped_map_QI.py. The run that made the archived
data (2026-06-10, 3 MPI ranks, 322 s wall time) used these settings with
Bcrit = 6.24; afterwards the working copy was edited to Bcrit = 6.19 for another
figure. Here Bcrit is restored to 6.24 and the output file is named directly
(it was originally written as full_data.npz and renamed by hand).

The QI equilibrium (booz_xform boozmn file) is not distributed. Set
boozmn_filename to your own booz_xform file to run:
    mpiexec -n <N> python qi_trapped_map_Bc624.py
"""
import time

import numpy as np

from firm3d.field.boozermagneticfield import (
    InterpolatedBoozerField,
)
from firm3d.field.trajectory_helpers import TrappedPoincare
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)
from firm3d.util.functions import in_github_actions, proc0_print, setup_logging
from firm3d.util.mpi import comm_size, comm_world, verbose

boozmn_filename = "<path to QI boozmn file (not distributed)>"

charge = ALPHA_PARTICLE_CHARGE
mass = ALPHA_PARTICLE_MASS
Ekin = FUSION_ALPHA_PARTICLE_ENERGY

in_github_actions = False
resolution = 10 if in_github_actions else 48  # Resolution for field interpolation
neta_poinc = 5  # Number of eta initial conditions for poincare
ns_poinc = 5 if in_github_actions else 120  # Number of s initial conditions
Nmaps = 5 if in_github_actions else 1000  # Number of Poincare return maps to compute
ns_interp = resolution  # number of radial grid points for interpolation
ntheta_interp = resolution  # number of poloidal grid points for interpolation
nzeta_interp = resolution  # number of toroidal grid points for interpolation
order = 3  # order for interpolation
tol = 1e-4 if in_github_actions else 1e-8  # Tolerance for ODE solver
s_mirror = 0.5  # flux surface for mirroring
theta_mirror = 0  # poloidal angle for mirroring
helicity_M = 0  # helicity of field strength contours
degree = 3  # Degree for Lagrange interpolation

# Setup logging to redirect output to file
setup_logging(f"qi_stdout_trapped_map_{resolution}_{comm_size}.txt")

time1 = time.time()

field = InterpolatedBoozerField.from_booz_xform(
    boozmn_filename,
    degree=order,
    ns=ns_interp,
    ntheta=ntheta_interp,
    nzeta=nzeta_interp,
    comm=comm_world,
)
nfp = field.nfp
helicity_N = nfp  # helicity of field strength contours
print(f"nfp: {nfp}")
zeta_mirror = np.pi / (2 * nfp)  # poloidal angle for mirroring

Bcrit = 6.24

poinc = TrappedPoincare(
    field,
    helicity_M,
    helicity_N,
    mass,
    charge,
    Ekin,
    lam=1/Bcrit,
    ns_poinc=ns_poinc,
    neta_poinc=neta_poinc,
    Nmaps=Nmaps,
    comm=comm_world,
    solver_options={"reltol": tol, "abstol": tol, "axis": 0},
    tmax=1e-4,
)

verbose = True
if verbose and not in_github_actions:
    poinc.plot_poincare(filename="qi_trapped_map_Bc624.png", save_data=True,
                        data_filename="qi_full_data_convQI_Bc624.npz")

time2 = time.time()

proc0_print("poincare time: ", time2 - time1)
