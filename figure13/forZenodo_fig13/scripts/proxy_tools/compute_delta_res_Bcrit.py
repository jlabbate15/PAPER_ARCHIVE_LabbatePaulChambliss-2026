"""Delta_res side of the proxy comparison for one equilibrium (worker script).

Runs in the firm3d_revisions env with the pinned DESC_TrappedRes checkout (commit 4b77719)
and its desc/compute/_trapped_resonanceDmod.py (TrappedResonanceBcrit). At each
1/lambda = B_crit, on every surface rho, it returns
  delta_res = sum_q res_weight * Delta_s_q^4                      pitch-local   [unitless]
  D_res     = dDelta_res/d(1/lambda)                              v*tau_b-weighted [1/T]
            = sum_w sum_alpha v tau_b delta_res / (B_crit^2 * 2 N_alpha <int dl/B>_alpha)
delta_res is identical to the output of the original TrappedResonance(pitch_invs=B_crit).

TrappedResonance settings are those of Fig. 13 (generate_delta_res.py); only the resonance
weighting is selectable:
  bump      : weight_method="bump", Delta_Omega=0.002   (Fig. 13)
  bump_auto : weight_method="bump", Delta_Omega=None    (1.25 x largest Omega jump between surfaces)
  linear    : weight_method="linear"                    (2-point interpolation across Omega = 0)

Usage: python compute_delta_res_Bcrit.py <eq.h5> <out_prefix> --weight <w> Bcrit1 Bcrit2 ...
Writes <out_prefix>.npz (Bcrit, rho, delta_res, D_res, Omega, vtau, fl_length, weight) and
<out_prefix>.txt (Bcrit, sum_rho delta_res, sum_rho D_res [1/T]).
Large equilibria need a compute node (run_delta_res.slurm): the login node runs out of memory.
"""
import sys

DESC_PIN = "<DESC_TRAPPEDRES_DIR>"
sys.path.insert(0, DESC_PIN)

import numpy as np
from desc import set_device

set_device("cpu")
import desc.compute
import desc.compute._trapped_resonanceDmod  # noqa: F401
import desc.io

desc.compute._build_data_index()
from desc.compute._trapped_resonanceDmod import TrappedResonanceBcrit

WEIGHTS = {"bump": dict(weight_method="bump", Delta_Omega=0.002),
           "bump_auto": dict(weight_method="bump", Delta_Omega=None),
           "linear": dict(weight_method="linear")}

eq_path, out_prefix = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
weight = "bump"
if args and args[0] == "--weight":
    weight, args = args[1], args[2:]
Bcrit = np.array([float(x) for x in args])

eq = desc.io.load(eq_path)
if hasattr(eq, "__len__"):
    eq = eq[-1]
obj = TrappedResonanceBcrit(
    eq, num_rho=60, num_eta=20, M=0, N=1, pitch_invs=Bcrit, num_well=1,
    num_transit=4, knots_per_transit=50, num_quad=48, KE_frac=1,
    p_max=0, q_max=5, fill_value=11, **WEIGHTS[weight],
)
obj.build(verbose=0)
val = obj.compute(eq.params_dict)

Bc = np.asarray(val["pitch_inv"][0, :])
delta_res = np.asarray(val["f_res"][:, :, 0])  # (rho, Bcrit)
D_res = np.asarray(val["D_res"])  # (rho, Bcrit)
np.savez(out_prefix + ".npz", Bcrit=Bc, rho=np.asarray(val["rhos"]), delta_res=delta_res,
         D_res=D_res, Omega=np.asarray(val["Omega"][:, :, 0]), vtau=np.asarray(val["vtau_psa"]),
         fl_length=np.asarray(val["fl_length"]), weight=weight)
np.savetxt(out_prefix + ".txt", np.column_stack((Bc, delta_res.sum(0), D_res.sum(0))),
           header=f"Bcrit[T]  sum_rho_delta_res  sum_rho_D_res[1/T]  (weight={weight}, num_eta=20)",
           fmt="%.8e")
print(f"{out_prefix}: weight={weight}, max sum_rho delta_res = {delta_res.sum(0).max():.4e}, "
      f"max sum_rho D_res = {D_res.sum(0).max():.4e} 1/T", flush=True)
