"""Check boozmn_*.nc reproduces the field-only quantities (initial positions, pitch, |B|) stored in
../data/fig15_collisions_*_new.npz, without tracing. Run from this folder; CPU only."""
import numpy as np
from firm3d.field.boozermagneticfield import InterpolatedBoozerField
from firm3d.field.tracing_helpers import initialize_position_profile, initialize_velocity_uniform
from firm3d.util.constants import ALPHA_PARTICLE_MASS, FUSION_ALPHA_PARTICLE_ENERGY
for tag in ["scan60", "scan62"]:
    o = np.load(f"../data/fig15_collisions_{tag}_new.npz")
    R, N, seed, T0 = int(o["resolution"]), int(o["nparticles"]), int(o["seed"]), float(o["T0"])
    f = InterpolatedBoozerField.from_booz_xform(f"boozmn_{tag}.nc", degree=3, ns=R, ntheta=R, nzeta=R, field_type="vac")
    sv = lambda T: T ** (-2 / 3) * np.exp(-19.94 * T ** (-1 / 3)) if T > 0 else 0
    stz = initialize_position_profile(f, N, lambda s: (1 - s**5) ** 2 * sv(T0 * (1 - s)), seed=seed)
    v0 = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
    vpar = initialize_velocity_uniform(v0, N, seed=seed)
    f.set_points(np.ascontiguousarray(stz)); B = f.modB()[:, 0]
    rel = lambda a, b: np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))
    print(tag, "max rel diff: s_init", rel(stz[:, 0], o["s_init"]), "theta", rel(stz[:, 1], o["theta_init"]),
          "xi", rel(vpar / v0, o["xi_init"]), "B_init", rel(B, o["B_init"]), flush=True)
