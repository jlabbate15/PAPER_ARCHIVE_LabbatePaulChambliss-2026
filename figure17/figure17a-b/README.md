# Figure 17a, 17b — trapped Poincaré maps and Ω_η profiles

Each panel pairs a trapped-particle Poincaré map (ρ = √s against η) with an
Ω_η profile on the same ρ axis. Both panels use the v2 HighShear β = 0
equilibrium.

| Panel | B_crit |
|---|---|
| 17a | 5.962 T |
| 17b | 6.469 T |

| File | Role |
|---|---|
| `trapped_map_v2_Bcrit_scan.py` | FIRM3D driver that traces the Poincaré maps |
| `desc_omega_eta.py` | Computes the normalized precession frequency Ω = Ω_η/ω_b with DESC's `TrappedResonance` |
| `plot_map_and_omega.ipynb` | Makes the figure from the data files of the two scripts above |

## Code versions

### FIRM3D (Poincaré maps)

| | |
|---|---|
| Repository | `https://github.com/ColumbiaStellaratorTheory/firm3d` |
| Branch | `master` |
| Commit | `a3f530da105f1c41bd60bca5b2af5b3ca60ecab7` (merge of PR #62, 2026-07-25) |

```bash
git clone https://github.com/ColumbiaStellaratorTheory/firm3d.git
cd firm3d
git checkout a3f530da105f1c41bd60bca5b2af5b3ca60ecab7
pip install -e .
```

No commit hash was recorded for the run, so this one was worked out from other
records:

- The maps were traced on Perlmutter around 2026-08-04, with a shared conda
  environment. On that date `master` was at
  `3a2940c8c9b34a5af308030ef5162b5d6fd87bc4` (2026-07-30).
- The run took about 20 minutes to build the field and used about 2.27 GB of
  interpolant memory per rank. Later code is much faster and smaller: PR #73
  (merged 2026-08-17) cut field setup to seconds, and PR #69 (merged
  2026-08-19) cut interpolant memory. So the run used code from before those
  PRs.
- Two comments in the driver script fit code from before PR #65 (2026-07-30)
  but not after it:
  - it cites `trajectory_helpers.py:563` for the `s_init`/`etas_init` check,
    which PR #65 moved to line 570;
  - it says `plot_poincare` never closes its figures, which PR #65 fixed.

  That points to `a3f530da`.

Any commit from `a3f530da` to `3a2940c8` should give the same maps. A later
commit, `83777f5b1b7bc4f13fa7988d02f4b21724c3a055` (2026-08-25), also
reproduces them within floating-point error: its field-evaluation changes are
about 1e-15 relative. It is not the commit that made the data.

### DESC (Ω_η)

| | |
|---|---|
| Repository | `git@github.com:jlabbate15/DESC_TrappedRes.git` |
| Branch | `ejp-merge-master` (head of PlasmaControl/DESC PR #2257) |
| Commit | `88f0c2ff68ba0ae3ae289a31c480ff1517e2ab36` ("Clean up comments in _trapped_resonance.py", 2026-08-05) |

```bash
git clone git@github.com:jlabbate15/DESC_TrappedRes.git
cd DESC_TrappedRes
git checkout 88f0c2ff68ba0ae3ae289a31c480ff1517e2ab36   # on branch ejp-merge-master
pip install -e .
```

On 2026-11-29 the DESC data was re-run at this commit with Python 3.14.0,
JAX 0.9.2 and NumPy 2.4.6. The new Ω values matched the stored
`desc_omega_eta_rho.npz` to about 5e-9 relative or better at ρ = 0.25, 0.5,
0.75 and 1.0, for both B_crit values. The line the script cites,
`_trapped_resonance.py:612` (`Omega = eta_drift_avg / omega_bounce_avg`), is
correct at this commit.

## Input equilibrium

`wout_v20250319_v2_HighShear_000_000000_desc` (v2 HighShear, β = 0):

| File | Used by | md5 |
|---|---|---|
| `wout_v20250319_v2_HighShear_000_000000_desc.nc` (VMEC wout) | FIRM3D | `dfd9c5921b8f515a2931b833cb5a6e73` |
| `wout_v20250319_v2_HighShear_000_000000_desc.h5` (DESC) | DESC | `fab76135db8a70404e8757530465fed0` |

## Regenerating the data

### Poincaré maps (FIRM3D)

The maps were run on Perlmutter with 64 MPI ranks on one node and took about
10 minutes. Each rank needs about 4.2 GB, so use no more than 64 ranks on a
503 GB node.

```bash
srun -n 64 -c 4 python -u trapped_map_v2_Bcrit_scan.py \
  --equil wout_v20250319_v2_HighShear_000_000000_desc.nc \
  --tag rhogrid_res96 --Bcrit-min 5.962 --Bcrit-max 6.469 --nBcrit 2 \
  --resolution 96 --neta-poinc 21 --ns-poinc 120 --rho-grid --skip-existing
```

This writes two files, each with 2520 initial conditions and `Nmaps=3000`:

- `rhogrid_res96_poincare_data_Bcrit_5.962.npz` (md5 `90529987fa03c117bb889f4f7df4cac0`)
- `rhogrid_res96_poincare_data_Bcrit_6.469.npz` (md5 `835063d7653a4e1824e2ce8c5a90bcba`)

Other settings come from the script defaults:

- `tmax = 1e-3` s and `tol = 1e-8`
- `helicity_M = 0` and `helicity_N = nfp`
- fusion alphas at 3.52 MeV

What the flags do:

- `--rho-grid` places the starting radii uniformly in ρ = √s. FIRM3D's
  default spaces them uniformly in s instead.
- `--neta-poinc 21` is odd on purpose. With an even count, starting lines fall
  on both symmetry planes, η = 0 and η = π.

### Ω_η (DESC)

```bash
python desc_omega_eta.py --eq wout_v20250319_v2_HighShear_000_000000_desc.h5 \
  --bcrit 5.962 6.469 --M 0 --N 1 --num-rho 64
```

`--M 0 --N 1` is required. `TrappedResonance` defaults to M = 1, N = 0, which
does not match the FIRM3D helicity (`helicity_M = 0`, `helicity_N = nfp`).
With the defaults, Ω comes out about 4 times too large and has a different
shape.

The stored data file is `desc_omega_eta_rho.npz` (md5
`5685a49fdbb4b4567738e883888f574f`, 64 surfaces, keys `rho_*`, `Omega_*`,
`eta_drift_*`). The archived script names its keys `s_*` instead of `rho_*`,
so convert with `rho = sqrt(s)` before plotting.

The script needs more than 8 GB of RAM at 32 or more ρ surfaces.

## Making the figure

Open `plot_map_and_omega.ipynb`. The second cell sets the input paths
(`map_dir`, `desc`) and the plot options. Run all cells. The notebook writes
`poincare_rho_and_omega_eta_Bcrit_5.962.{png,pdf}` and
`poincare_rho_and_omega_eta_Bcrit_6.469.{png,pdf}`.

The right panel is the DESC Ω_η profile, plotted in DESC's sign convention,
which makes it positive. FIRM3D's native sign is the opposite. The curve is
clipped to the ρ range of the Poincaré orbits launched at η = 0.

### Which orbits the notebook plots

Not every traced orbit is plotted. The notebook applies two filters to the
left panel and prints how many orbits each one removes.

1. **Thinning.** Only every second radial launch point is kept
   (`subsample_rho=2`). All 21 η launch points are kept (`subsample_eta=1`).
2. **Island orbits close to the axis.** An island (librating) orbit is
   dropped if its smallest ρ is below 0.14 (`island_rho_min=0.14`; set it to
   `None` to turn this off). An orbit counts as librating if its unwrapped η
   spans less than 2π.

   Island orbits that come this close to the magnetic axis do not close on
   themselves. Over the traced length (about 14–20 libration cycles) the
   loop's extent changes by about 0.05–0.085 in ρ at 5.962 T and about 0.16
   at 6.469 T, so these orbits smear the island and cross other orbits.
   Island orbits that stay above ρ = 0.14 change by less than 0.015. Because the drift depends on distance from the axis, it is treated
   as a numerical error near the axis, not as physics.

Dropped orbits keep their place in the color cycle, so every plotted orbit
keeps the color it would have without the filter.

| B_crit | Plotted | Thinned out | Island orbits dropped | Indices dropped (into `s_all`/`etas_all`) |
|---|---|---|---|---|
| 5.962 T | 707 of 1460 | 729 | 24 | 0, 3, 4, 5, 15, 16, 17, 19, 31, 33, 36, 38, 53, 60, 62, 81, 253, 288, 316, 325, 353, 706, 894, 983 |
| 6.469 T | 711 of 1429 | 716 | 2 | 0, 2 |

At 5.962 T both islands stay but look smaller: their lowest rings now sit at
ρ ≈ 0.15 instead of ≈ 0.11. At 6.469 T the small island near η ≈ 5.1 and
ρ ≈ 0.1–0.36 is removed completely, so 17b shows no island. The data has 4
orbits in that island; 2 are removed by thinning and the other 2 by the axis
filter. All 4 come below ρ = 0.14 and drift.
