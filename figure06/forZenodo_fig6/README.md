# Fig. 6 archive: EP loss fraction vs B_crit and trapped-particle Poincaré maps (β = 0 low-shear SQuID)

This folder holds the three figure files, the data plotted in them, and the scripts and notebook
that produced that data. **The magnetic equilibrium is not included.** There are no VMEC `wout`,
`booz_xform` `boozmn` or DESC `.h5` files here, and no equilibrium file names or paths (see
[Redactions](#redactions-and-what-is-not-included)). The figures can be rebuilt exactly from this folder alone.
The FIRM3D runs that produced the data need the equilibrium.

## Figures

| File | Content |
|---|---|
| `figures/loss_fraction_vs_Bcrit_beta_0_marked.pdf` | EP loss fraction vs B_crit, 40 values of B_crit. The two B_crit values used for the Poincaré maps are marked with solid diamonds (red 6.1205 T, teal 5.1089 T). |
| `figures/poincare_Bcrit_6.1205.pdf` | Trapped-particle Poincaré map (η, s) at B_crit = 6.12045118126693 T, the loss peak (red). |
| `figures/poincare_Bcrit_5.1089.pdf` | Trapped-particle Poincaré map at B_crit = 5.108924446523473 T, where the loss is zero (teal). |

Rebuild them with `python make_figures.py`, which needs only numpy and matplotlib. It writes into
`figures/`, or into a folder you pass as `python make_figures.py <outdir>`. I checked on
2026-11-28 that this reproduces all three PDFs with the same byte sizes as the archived ones.

## Pipeline

```
 FIRM3D, 40 runs (one per B_crit)                 FIRM3D, 2 runs
 firm3d_loss_fraction/                            firm3d_trapped_maps/Bcrit_<x>/
   fusion_distribution_classification_fig6a.py      trapped_map_QI.py   (+ firm3d_patch/)
   run_Bscan.slurm                                   run.slurm
        │                                                 │
        ▼                                                 ▼
 data/loss_fraction_per_Bcrit/                    firm3d_trapped_maps/Bcrit_<x>/outputs/
   Bcrit_<x>_loss_fraction_vs_Bcrit.txt  (×40)      *_s.npy, *_etas.npy
        │                                                 │
        ▼  notebook/GammaC_sum_rho_vs_Bcrit_beta.ipynb    │
           (bscan40_loss; same as collect_loss_fraction.py)
 data/loss_fraction_vs_Bcrit_beta_0.txt                   │
        └──────────────────────┬──────────────────────────┘
                               ▼
                 make_figures.py (+ plotting.py)  →  figures/*.pdf
```

### 1. EP loss fraction vs B_crit (`firm3d_loss_fraction/`, `data/`)

* **B_crit grid.** 40 values evenly spaced from the global minimum to the global maximum of |B| of
  the β = 0 equilibrium: `np.linspace(4.51886718458979, 7.806329072506026, 40)`. The two end values
  came from DESC (`min_tz |B|` and `max_tz |B|` over the 60 surfaces ρ = 1/60 … 1). They are
  written into `run_Bscan.slurm` as `B_MIN` and `B_MAX`.
* **Script.** `fusion_distribution_classification_fig6a.py` is the paper archive's
  `figure06/figure6a/fusion_distribution_classification.py` with one change, marked `MODIFIED`:
  the list of B_crit values is read from the command line. Everything else keeps the original
  defaults:
  * 1000 alpha particles per B_crit (3.5 MeV, `FUSION_ALPHA_PARTICLE_ENERGY`);
  * starting radius drawn from the D-T fusion reactivity profile: n = 1 − s⁵, T = 11.5(1 − s) keV;
  * each particle is placed only where |B| < B_crit, with v∥ = ±v₀ √(1 − |B|/B_crit), so its
    turning point is at |B| = B_crit;
  * guiding-centre tracing in Boozer coordinates, t_max = 0.1 s, rtol = atol = 1e-8;
  * field interpolation 48³, `BoozerRadialInterpolant` order 3, 3-D interpolation degree 3;
  * a particle counts as lost when it reaches s = 1;
  * loss fraction = lost / traced.
* **Runs.** On 2026-11-25 on Perlmutter CPU, `sbatch run_Bscan.slurm <chunk>` for chunks 0–4. Each
  chunk is an 8-node, 30-minute debug job running 8 B_crit values, one node and 128 MPI ranks
  per B_crit. The jobs were 62014175–62014178 and 62014278, and each took 5–10 minutes.
* **Outputs.** Each run wrote one row `Bcrit loss_count loss_fraction` to
  `data/loss_fraction_per_Bcrit/Bcrit_<x>_loss_fraction_vs_Bcrit.txt`. The run's stdout is
  `Bcrit_<x>_stdout.txt`. At B_crit = 4.5189 and 4.6032 T the loss fraction is NaN: these values are
  at or near the global minimum of |B|, so FIRM3D could not place particles with |B| < B_crit
  (100 tries per particle).
* **Assembly.** `bscan40_loss()` and `bcrit_scan_overlays()` in
  `notebook/GammaC_sum_rho_vs_Bcrit_beta.ipynb` (the cell "Overlay on Fig. 13(a)") sort the 40 rows
  by B_crit and write columns (Bcrit, loss_fraction) to `data/loss_fraction_vs_Bcrit_beta_0.txt`.
  The rest of that notebook computes Γ_c and Δ_res proxies, which need the equilibrium and are not
  used in Fig. 6. `collect_loss_fraction.py` repeats only the assembly step, without the
  equilibrium, and checks that its result is identical to the archived table (it is).

### 2. Trapped-particle Poincaré maps (`firm3d_trapped_maps/`, `firm3d_patch/`)

* **Script.** `trapped_map_QI.py` is FIRM3D's `examples/trapped_map_QI/trapped_map_QI.py`. It differs
  from the example in two places: the `Bcrit` line, and the input file path, which is redacted here.
  It builds a `TrappedPoincare` map with:
  * pitch λ = 1/B_crit, alpha particles at 3.5 MeV;
  * helicity M = 0, N = n_fp;
  * starting points: 120 values of s × 5 values of η;
  * 1000 return maps, tmax = 1e-4 s, rtol = atol = 1e-8;
  * `InterpolatedBoozerField.from_booz_xform`, 48³ grid, order 3.
* **B_crit values** are taken from the 40-point grid: index 19 (6.12045118126693 T, the loss peak,
  loss fraction 0.201) and index 7 (5.108924446523473 T, loss fraction 0).
* **FIRM3D patch.** `firm3d_patch/poincare_save_points.patch` is a small local change to
  `src/firm3d/trajectory_helpers/poincare.py`. It adds `plot_poincare(save_points=True)`, which saves
  the map points to `<filename>_s.npy` and `<filename>_etas.npy`, and it rasterizes the scatter
  points. It also adds one commented-out line, which has no effect. The patch does not change any
  orbit calculation.
* **Runs.** On 2026-11-25, `sbatch run.slurm` in each `Bcrit_<x>/` folder: a 1-node debug job with
  128 MPI ranks, about 80 s of compute. Each folder was run twice. In the first jobs
  (62016971 and 62016973) the patch was not yet in place. The `.npy` files come from the second
  jobs (62017514 and 62017515), which ran after the patch was applied. `stdout_trapped_map_QI_48_128.txt`
  holds both runs' timings.
* **Outputs** (`Bcrit_<x>/outputs/`):
  * `*_s.npy` and `*_etas.npy`: object arrays with one entry per orbit, so load them with
    `allow_pickle=True`. There are 363 orbits at 6.1205 T and 456 at 5.1089 T.
  * The `.pdf` in the same folder is FIRM3D's own quick-look plot.

### 3. Figures (`make_figures.py`, `plotting.py`)

`make_figures.py` is the archive copy of `trapped_maps_beta_0/make_figures.py`; only the input and
output paths were changed. `plotting.py` is a copy of `proxy_tools/plotting.py`, which provides the
Times/STIX style, font sizes and the axis-top factor. The figure script reads only
`data/loss_fraction_vs_Bcrit_beta_0.txt` and the `.npy` files, at 600 dpi.

## Software

| Step | Environment | Versions |
|---|---|---|
| FIRM3D runs | conda `firm3d_revisions`, Perlmutter CPU, `module load cray-hdf5 cray-netcdf` | FIRM3D master at commit `ae063c1dab483e6794a2f7da1f8b1026fff002e4` (2026-10-31, "Merge pull request #67 … ep_thermal_collisions"), https://github.com/ColumbiaStellaratorTheory/firm3d, plus `firm3d_patch/` for the Poincaré maps; Python 3.13.18, numpy 2.2.6, scipy 1.15.3, mpi4py 4.1.2 |
| Notebook, figures | conda `desc-env` | Python 3.12.12, numpy 2.2.6, matplotlib 3.10.8 |

All 40 loss-fraction runs and both Poincaré maps used the same FIRM3D build.

## Redactions and what is not included

The equilibrium cannot be shared. For that reason:

* **Not copied:**
  * the VMEC `wout_*.nc` file, the symlinks to it in each run folder, and the `boozmn.nc` files;
  * the DESC `.h5` equilibria;
  * the DESC `*_Gamma_c_Bcrit*.npz` files, which contain profiles derived from the equilibrium
    (min/max |B| on each surface, Γ_c);
  * the SLURM `.out` files and per-run `.log` files, which print the equilibrium path and its VMEC
    resolution.
* **Not copied, for size:** the trajectory, hit and orbit-classification files of each lost particle
  (`*_particle_<n>_traj.txt`, `*_hits.txt`, `*.npz`), about 100 GB in total. Fig. 6 uses only each
  run's summary row, which is archived.
* **Redacted in the copied scripts and notebook:**
  * the equilibrium file path and name are replaced by `EQUILIBRIUM_wout.nc`, `<EQUILIBRIUM_DIR>` or
    `EQUILIBRIUM`;
  * the cluster paths are replaced by `<ARCHIVE_ROOT>` or `<GAMMAC_REVIEWS_DIR>`;
  * in the stdout files, the equilibrium file stem is replaced by `EQUILIBRIUM`;
  * all cell outputs were stripped from the notebook.
  
  Apart from these replacements, the scripts are the ones that were run.
* **Still present:** the two numbers B_MIN and B_MAX (the global minimum and maximum of |B|) are the
  end points of the B_crit axis in the figure, so they appear in `run_Bscan.slurm` and in the data.
