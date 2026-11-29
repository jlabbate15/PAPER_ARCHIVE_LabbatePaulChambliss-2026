# Figure 7: trapped-particle Poincaré maps, unperturbed vs. perturbed

This archive holds the equilibrium, data and scripts that produce the three panels of Figure 7:

| Panel | File | Content |
|---|---|---|
| (a) | `fig7_withDres_unperturbed.pdf` | Trapped-particle Poincaré map, $(\eta, s)$, with quasi-symmetry (QS) enforced on $B$ |
| (b) | `fig7_withDres_perturbed.pdf` | Same map for the full field, with all QS-breaking harmonics kept |
| (c) | `fig7_withDres_Omega_eta.pdf` | Profile of the unperturbed frequency ratio $\Omega_\eta = \omega_\eta/\omega_b$ against $s$, with low-order rationals $p/q$ ($q \le 8$) dashed and their crossings marked × |

A PNG copy of each panel is included as well.

## Physical setup

- **Equilibrium:** `wout_scan60.nc`, a quasi-axisymmetric (QA) VMEC equilibrium with 2 field periods, optimized with the $D_\mathrm{res}$ objective. FIRM3D converts it to Boozer coordinates with `booz_xform` ($m_\mathrm{boz} = n_\mathrm{boz} = 32$).
- **Particles:** 3.5 MeV fusion alphas, using the `ALPHA_PARTICLE_MASS`, `ALPHA_PARTICLE_CHARGE` and `FUSION_ALPHA_PARTICLE_ENERGY` constants from `firm3d.util.constants`.
- **Pitch:** all orbits share $\lambda = \mu/E = 1/B_\mathrm{crit}$, with $B_\mathrm{crit} = 5.43$ T.
- **Map:** `firm3d.trajectory_helpers.TrappedPoincare` with 100 initial $s$ values × 7 initial $\eta$ values, 1500 return maps per orbit, ODE tolerance $10^{-8}$ (relative and absolute), `tmax = 1e-4` s, and Weighted Birkhoff Averaging chaos detection turned on.
- **Field interpolation:** `InterpolatedBoozerField`, degree 3, on a $48 \times 48 \times 48$ grid in $(s, \theta, \zeta)$.
- **Unperturbed vs. perturbed:** the two run scripts are identical except for the output name and one setting. `trapped_map_unpert.py` passes `helicity_M=1, helicity_N=0` to `InterpolatedBoozerField.from_booz_xform`, which keeps only the QA harmonics of $B$. `trapped_map_pert.py` leaves those two arguments out, so every harmonic is kept.

## Contents

```
forZenodo_fig7/
├── README.md
├── wout_scan60.nc                       # VMEC equilibrium (input)
├── trapped_map_unpert.py                # step 1: unperturbed (QS-enforced) Poincaré data
├── trapped_map_pert.py                  # step 1: perturbed (full-field) Poincaré data
├── plot_trapped_map_breaknobreak.ipynb  # step 2: makes the three figure panels
├── stdout_trapped_map_48_128.txt        # wall-clock log of the two runs
├── results/
│   ├── withDres_QSnobreak_s.npy            # unperturbed: s of every map point, per orbit
│   ├── withDres_QSnobreak_etas.npy         # unperturbed: eta of every map point, per orbit
│   ├── withDres_QSnobreak_frequencies.npz  # unperturbed: arr_0 = omega_eta, arr_1 = omega_b, arr_2 = s
│   ├── withDres_QSnobreak.pdf              # quick-look plot made by FIRM3D
│   ├── withDres_QSbreak_s.npy              # perturbed: same quantities
│   ├── withDres_QSbreak_etas.npy
│   ├── withDres_QSbreak_frequencies.npz
│   └── withDres_QSbreak.pdf
├── fig7_withDres_unperturbed.{pdf,png}  # panel (a)
├── fig7_withDres_perturbed.{pdf,png}    # panel (b)
└── fig7_withDres_Omega_eta.{pdf,png}    # panel (c)
```

The `.npy` files hold object arrays with one entry per orbit, so load them with `np.load(..., allow_pickle=True)`. The unperturbed run has 546 orbits and the perturbed run has 450.

The Boozer-coordinate file (`boozmn.nc`) is not included. The run scripts regenerate it from `wout_scan60.nc`.

## Software

- FIRM3D, https://github.com/ColumbiaStellaratorTheory/firm3d, branch `master`, commit `ae063c1dab483e6794a2f7da1f8b1026fff002e4` (31 Oct 2026, merge of PR #67 into `master`), built with MPI support.
- Python 3.13 with NumPy, Matplotlib, mpi4py and Jupyter.

## Reproducing the figure

You only need step 2 to remake the figure from the archived data. Step 1 recomputes the data.

### Step 1: compute the Poincaré data

Run both scripts from this folder. Each one reads `wout_scan60.nc` and writes its output to `results/`:

```bash
srun -n 128 python trapped_map_unpert.py   # writes results/withDres_QSnobreak_*
srun -n 128 python trapped_map_pert.py     # writes results/withDres_QSbreak_*
# (or mpiexec -n 128 python ...)
```

Each run also writes `boozmn.nc` (the `booz_xform` output) into the working folder, and appends its wall-clock time to `stdout_trapped_map_48_<nranks>.txt`.

The archived data were computed on 128 MPI ranks (NERSC Perlmutter CPU nodes). The perturbed run took about 454 s of wall-clock time and the unperturbed run about 73 s (see `stdout_trapped_map_48_128.txt`, where the perturbed run is the first line).

### Step 2: make the panels

Open and run all cells of `plot_trapped_map_breaknobreak.ipynb` from this folder, or run it headless:

```bash
jupyter nbconvert --to notebook --execute plot_trapped_map_breaknobreak.ipynb
```

The notebook reads `results/withDres_QSnobreak_*` and `results/withDres_QSbreak_*`, and computes $\Omega_\eta = \omega_\eta/\omega_b$ from `withDres_QSnobreak_frequencies.npz`. It then writes the three `fig7_withDres_*.pdf` files (300 dpi, with the scatter points rasterized) and the matching `.png` files (200 dpi). Every plot window is 2.7 × 4.0 in, and all text is set in Times/STIX. The font sizes, `qmax` and the figure geometry are set at the top of the third code cell.

For reference, the notebook prints the following when it runs:

```
rational lines: 1/8, 1/7, 1/6, 1/5, 1/4, 2/7, 1/3, 3/8, 2/5, 3/7
crossings (Omega_eta, s): (0.2, 0.4524) (0.25, 0.2412) (0.2857, 0.1754)
                          (0.3333, 0.1237) (0.375, 0.0963) (0.4, 0.084) (0.4286, 0.0744)
```
