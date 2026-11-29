"""Run booz_xform on wout_scan60.nc / wout_scan62.nc (from_booz_xform defaults, mboz=nboz=32),
writing boozmn_scan60.nc / boozmn_scan62.nc. Run from this folder; CPU only."""
from firm3d.field.boozermagneticfield import InterpolatedBoozerField
for tag in ["scan60", "scan62"]:
    InterpolatedBoozerField.from_booz_xform(f"wout_{tag}.nc", degree=3, ns=48, ntheta=48, nzeta=48,
        field_type="vac", write_boozmn=True, boozmn_name=f"boozmn_{tag}.nc")
    print(tag, "done", flush=True)
