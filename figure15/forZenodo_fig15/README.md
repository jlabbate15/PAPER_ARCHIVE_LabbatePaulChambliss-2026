# Fig. 15 with collisions: alpha-particle losses with and without Δ_res

This archive holds the data, scripts and figures for the collisional version of Fig. 15 of
Labbate, Paul & Chambliss, arXiv:2609.01890. It also holds a convergence scan over the
field-interpolation grid and the guiding-center integration tolerance.

The figures compare two optimized stellarator equilibria:

| tag      | configuration                         |
|----------|---------------------------------------|
| `scan60` | optimized **with** Δ_res  (blue)      |
| `scan62` | optimized **without** Δ_res (red)     |

10^5 fusion-born alpha particles (3.5 MeV) are traced for 0.1 s on a GPU with
[FIRM3D](https://github.com/ColumbiaStellaratorTheory/firm3d). Each particle is traced twice
from the same initial conditions: once with Monte Carlo Coulomb collisions (solid lines) and
once without collisions (dashed lines).

- The alphas are born with the D-T fusion-reactivity profile.
- The background plasma follows Bader et al., Nucl. Fusion 61, 116060 (2021):
  - n = n0 (1 - s^5), with n_e0 = 4.8e20 m^-3 and n_D0 = n_T0 = 2.25e20 m^-3, and no impurities;
  - T = 11.5 (1 - s) keV.

## The figures

| file | content |
|------|---------|
| `figures/fig15_collisions_loss_new.pdf`   | cumulative fraction of particles lost vs time |
| `figures/fig15_collisions_energy_new.pdf` | cumulative fraction of alpha energy lost vs time (for collisional runs each lost particle is weighted by (v_end/v0)^2) |
| `figures/fig15_collisions_bcrit_new.pdf`  | loss fraction of trapped particles vs normalized B_crit = B_init/(1 - ξ²), normalized as (B_crit - B_min)/(B_max - B_min) with global \|B\| extrema; shaded histogram = number of particles per bin (right axis); green dash-dotted lines at normalized B_crit = 0.258, 0.290, 0.581, 0.742 are fixed reference values carried over from the paper's figure |

PNG versions at 600 dpi sit beside the PDFs. The `_new` suffix marks data produced with the
current FIRM3D master (see [Provenance](#provenance)).

Headline numbers at t = 0.1 s:

|                         | collisionless loss | collisional loss | collisional energy loss |
|-------------------------|-------------------:|-----------------:|------------------------:|
| scan60 (with Δ_res)     | 0.555 %            | 0.943 %          | 0.419 %                 |
| scan62 (without Δ_res)  | 2.004 %            | 5.957 %          | 2.946 %                 |

## Contents

```
README.md
figures/       the three published figures (PDF + PNG)
plotting/
  plot_fig15_collisions.ipynb   notebook that made the figures (outputs kept)
  plot_fig15_collisions.py      the same plotting code as a command-line script
data/
  fig15_collisions_scan60_new.npz   traced particles, with Δ_res     (input to the figures)
  fig15_collisions_scan62_new.npz   traced particles, without Δ_res  (input to the figures)
  scan60.log, scan62.log            stdout of the runs that produced them
simulation/
  fig15_collisions.py   particle tracing script (GPU); writes fig15_collisions_<tag>.npz
  run_fig15.sh          SLURM batch script that runs both configurations (Perlmutter)
equilibria/
  wout_scan60.nc, wout_scan62.nc       VMEC-format equilibria
  boozmn_scan60.nc, boozmn_scan62.nc   Boozer-coordinate transforms of the wouts (tracing input)
  make_boozmn.py                       wout -> boozmn (booz_xform, mboz = nboz = 32)
  check_field.py                       checks the boozmn files reproduce the stored initial conditions
convergence/
  run_conv.sh              SLURM batch script for the scan
  runs/res<R>_tol<T>/      fig15_collisions_scan6{0,2}.npz + logs, R in {32,48,64}, T in {1e-7,1e-8,1e-9}
  logs/                    SLURM job logs of the scan
  analyze_convergence.py   writes convergence_table.{txt,csv}
  make_latex_table.py      writes convergence_table.tex from the csv
  convergence_table.{txt,csv,tex}
```

The archive is about 240 MB, and most of that is the convergence scan (18 npz files, 11 MB each).

## Software

These versions were used for the data and for testing this archive:

- FIRM3D commit `ae063c1dab483e6794a2f7da1f8b1026fff002e4` (master, 2026-10-31), built with
  GPU support (the `firm3d.catapult` module and the `firm3dpp` extension). It was installed as an
  editable install from https://github.com/ColumbiaStellaratorTheory/firm3d; follow that
  repository's build instructions.
- Python 3.13, numpy 2.2.6, scipy 1.15.3, matplotlib 3.10.5, booz_xform 0.1.0, netCDF4 1.7.2,
  cupy-cuda13x 14.2.0
- NERSC Perlmutter GPU nodes (NVIDIA A100 40 GB), modules `cudatoolkit cray-hdf5 cray-netcdf`

Plotting only needs numpy and matplotlib; you do not need FIRM3D or a GPU to remake the figures.

## Regenerating the figures

### 1. From the archived data (minutes, any machine)

```bash
cd plotting
python plot_fig15_collisions.py
```

Or run every cell of `plot_fig15_collisions.ipynb`. Either one reads
`../data/fig15_collisions_scan6{0,2}_new.npz` and writes
`figures_regenerated/fig15_collisions_{loss,energy,bcrit}_new.{pdf,png}`. The originals in
`../figures/` are not overwritten. The script also prints the trapped/passing split and the
summary loss numbers. The expected output is:

```
scan62: trapped 41306/100000, passing 58.7%
scan60: trapped 37950/100000, passing 62.1%
scan62: N=100000 tmax=0.1 s | collisional loss 5.96% | collisionless loss 2.00% | energy lost 2.95% | <E/E0> confined 0.008
scan60: N=100000 tmax=0.1 s | collisional loss 0.94% | collisionless loss 0.56% | energy lost 0.42% | <E/E0> confined 0.008
```

The figures use Times New Roman if it is installed and otherwise fall back to STIX or DejaVu
Serif. Without Times New Roman the regenerated figures show the same curves, but the glyphs
and the image size differ by a few pixels.

### 2. From the equilibria (rerun the particle tracing; needs FIRM3D + GPU)

```bash
cd simulation
mkdir -p output
PYTHON=/path/to/env/bin/python sbatch -A <account> -q regular -t 00:45:00 -J fig15 run_fig15.sh
```

`run_fig15.sh` runs `fig15_collisions.py` for scan60 and scan62 at the same time on one node,
one GPU each. It uses the script's default settings, which are the settings used for the
figures:

| option          | value  | meaning |
|-----------------|--------|---------|
| `--nparticles`  | 100000 | number of alphas |
| `--resolution`  | 48     | ns = ntheta = nzeta of the interpolated Boozer field (48^3 grid) |
| `--tol`         | 1e-8   | guiding-center integration tolerance |
| `--tmax`        | 0.1    | tracing time [s] |
| `--seed`        | 1000   | seed for the initial conditions and the collision RNG |
| `--ne0`, `--nDT0`, `--T0` | 4.8e20, 2.25e20, 11.5 | background profiles (m^-3, m^-3, keV) |

On an A100 each configuration takes about 25 minutes: about 15 minutes for the collisionless
run and 8 minutes for the collisional run (see `data/scan6*.log`). Outside SLURM, you can run
one configuration directly:

```bash
python -u fig15_collisions.py --boozmn ../equilibria/boozmn_scan60.nc --tag scan60
```

The output is `output/fig15_collisions_scan6{0,2}.npz`, which has no `_new` suffix. Plot it with:

```bash
cd ../plotting
python plot_fig15_collisions.py --data-dir ../simulation/output --suffix ""
```

With the same FIRM3D commit and GPU type, the npz files should match those in `data/`. The
baseline run of the convergence scan reproduced them bitwise. Other FIRM3D versions or hardware
can change individual particle orbits, so the loss fractions may move by roughly the Monte
Carlo uncertainty (see below).

**Optional: rebuild the Boozer files.** `boozmn_scan6{0,2}.nc` are already included. To make
them again from the wouts, run this (CPU only):

```bash
cd equilibria
python make_boozmn.py    # overwrites boozmn_scan6{0,2}.nc
python check_field.py    # compares initial positions, pitch and |B| with data/*.npz; expect max rel diff 0.0
```

### Contents of the npz files

There is one entry per particle (arrays of length N = 10^5) unless the table says otherwise:

| key | meaning |
|-----|---------|
| `s_init`, `theta_init`, `zeta_init` | initial Boozer coordinates (s = normalized toroidal flux) |
| `xi_init` | initial pitch v_par/v |
| `B_init`, `Bcrit` | \|B\| at birth; B_crit = B_init / (1 - ξ²) |
| `t_end_cless`, `s_end_cless`, `lost_cless` | collisionless run: final time, final s, lost flag (t_end < tmax) |
| `t_end_coll`, `s_end_coll`, `vpar_end_coll`, `v_end_coll`, `lost_coll` | collisional run: final time, s, v_par, \|v\|, lost flag |
| `Bmin_global`, `Bmax_global` | global \|B\| extrema (scalars), used to normalize B_crit |
| `s_grid`, `Bmin_s`, `Bmax_s` | per-surface \|B\| extrema on 200 s values |
| `Bmin_at_particle`, `Bmax_at_particle` | per-surface extrema interpolated to each particle's s_init |
| `tmax`, `nparticles`, `resolution`, `tol`, `seed`, `ne0`, `nDT0`, `T0`, `v0` | run settings (scalars; v0 = birth speed in m/s) |

A particle counts as lost when it reaches the last closed flux surface (s = 1) before `tmax`.

## Convergence scan

All 18 runs use the unmodified `simulation/fig15_collisions.py` and the same initial conditions.
They vary the interpolation grid over 32^3, 48^3 and 64^3, and the tolerance over 1e-7, 1e-8 and
1e-9. The baseline run `convergence/runs/res48_tol1e-8/` is the data in `data/`; the npz files are
byte-identical copies. The scan's results:

- Every change from the baseline is within about 3σ of the binomial Monte Carlo uncertainty
  sqrt(f(1-f)/N). The largest changes are:

  | case                   | largest change from baseline |
  |------------------------|------------------------------|
  | collisionless, scan60  | 0.04 %pt                     |
  | collisionless, scan62  | 0.08 %pt                     |
  | collisional, scan60    | 0.09 %pt                     |
  | collisional, scan62    | 0.17 %pt                     |

- scan60 < scan62 holds in every run, both with and without collisions.

Full numbers are in `convergence/convergence_table.txt`.

To recompute the tables from the stored runs (seconds, CPU):

```bash
cd convergence
python analyze_convergence.py   # checks the baseline run against data/, then writes convergence_table.{txt,csv}
python make_latex_table.py      # writes convergence_table.tex
```

To rerun the scan itself (GPU), give a list of `tag:res:tol` specs, at most 4 per node:

```bash
cd convergence
PYTHON=/path/to/env/bin/python sbatch -A <account> -N 2 -q regular -t 01:00:00 -J conv run_conv.sh \
    scan60:48:1e-8 scan62:48:1e-8 scan60:32:1e-8 scan62:32:1e-8 \
    scan60:64:1e-8 scan62:64:1e-8 scan60:32:1e-7 scan62:32:1e-7
```

The original scan ran as three jobs: the 1e-8 runs, the 1e-7 runs and the 1e-9 runs. Their wall
times were 22 minutes (1e-7), 27 minutes (1e-8) and 56 minutes (1e-9).

## Provenance

- **Equilibria.** `wout_scan60.nc` and `wout_scan62.nc` are the optimized equilibria with and
  without Δ_res from the paper. The `boozmn` files were made from them with `make_boozmn.py`.
- **Tracing runs.** All tracing runs (`data/` and `convergence/runs/`) used FIRM3D master at
  commit `ae063c1d` and ran on Perlmutter A100 GPUs on 2026-11-27.
  - `simulation/fig15_collisions.py` is the exact script that ran (md5
    `e17df3b4beae8f5731ea3c22dd98f2fb`).
  - The SLURM scripts here are cleaned-up copies of the ones that were used: site-specific
    paths and account information were removed, and the file layout matches this archive.
  - The logs in `data/` and `convergence/` are unedited, so they still show the original
    paths.
- **Figures.** The figures in `figures/` were made with `plotting/plot_fig15_collisions.ipynb`
  from the npz files in `data/`.
- **Earlier version.** An earlier version of this figure used data from an older FIRM3D build.
  Its loss fractions agree with the `_new` data to within the Monte Carlo uncertainty: for
  example, collisional scan60 is 0.875 % (old) vs 0.943 % (new), and collisional scan62 is
  6.066 % (old) vs 5.957 % (new). The `_new` data replace it.
