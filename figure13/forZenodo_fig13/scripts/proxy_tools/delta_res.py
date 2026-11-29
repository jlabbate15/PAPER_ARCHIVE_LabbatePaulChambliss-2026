"""Delta_res side of the proxy comparison, called from the notebooks (desc-env).

The computation runs in a separate python (firm3d_revisions env, pinned DESC_TrappedRes),
so run() starts compute_delta_res_Bcrit.py as a subprocess and caches its output at
<prefix>.npz / <prefix>.txt. For equilibria too large for the login node, produce the same
files with run_delta_res.slurm (see slurm_command()) and run() will just load them.
"""
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY_DRES = os.path.expanduser("~/.conda/envs/firm3d_revisions/bin/python")
WORKER = os.path.join(HERE, "compute_delta_res_Bcrit.py")
SLURM = os.path.join(HERE, "run_delta_res.slurm")


def _bcrit_args(Bcrit):
    return [repr(float(b)) for b in np.asarray(Bcrit)]  # full precision


def _load(prefix, Bcrit, weight):
    f = prefix + ".npz"
    if not os.path.isfile(f):
        return None
    d = np.load(f)
    if (str(d["weight"]) != weight or d["Bcrit"].shape != np.shape(Bcrit)
            or not np.allclose(d["Bcrit"], Bcrit)):
        return None
    out = {k: d[k] for k in ("Bcrit", "rho", "delta_res", "D_res", "Omega")}
    out.update(sum_delta_res=out["delta_res"].sum(axis=0), sum_D_res=out["D_res"].sum(axis=0))
    return out


def run(eq_path, prefix, Bcrit, weight="bump", recompute=False):
    """delta_res and D_res, shape (rho, Bcrit), plus their rho sums, for one equilibrium.

    Returns a dict with Bcrit, rho, delta_res, D_res, Omega, sum_delta_res and sum_D_res.
    """
    out = None if recompute else _load(prefix, Bcrit, weight)
    if out is not None:
        return out
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    cmd = [PY_DRES, "-u", WORKER, eq_path, prefix, "--weight", weight, *_bcrit_args(Bcrit)]
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env.pop("PYTHONPATH", None)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"compute_delta_res_Bcrit.py failed (exit {r.returncode}; -9 or 137 = out of "
            f"memory: run it on a compute node instead):\n  {slurm_command(eq_path, prefix, Bcrit, weight)}\n"
            + r.stderr[-3000:])
    out = _load(prefix, Bcrit, weight)
    assert out is not None, f"{prefix}.npz was not written as expected"
    return out


def slurm_command(eq_path, prefix, Bcrit, weight="bump"):
    """sbatch command that writes the same cache files on a 1-node debug job."""
    q = lambda s: "'" + str(s).replace("'", "'\\''") + "'"
    return " ".join(["sbatch", SLURM, q(eq_path), q(prefix), weight, *_bcrit_args(Bcrit)])
