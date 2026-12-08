# Fig. 13 archive: EP loss fraction vs the Γ_c and Δ_res proxies (vτ_b-weighted)

This folder contains three figure files, the data plotted in them, and the scripts and notebooks
that produced that data. The figures compare the energetic-particle (EP) loss fraction from FIRM3D
with two proxies, each evaluated at a single inverse pitch λ⁻¹ = B_crit and summed over 60 flux
surfaces ρ:

* **∂Γ_c/∂B_crit** (green): the integrand of DESC's `Gamma_c` with respect to λ⁻¹, in units of 1/T.
* **∂Δ_res/∂B_crit** (orange): the integrand of the trapped-resonance metric Δ_res with respect to
  λ⁻¹, in units of 1/T.

Integrating either one over λ⁻¹ gives back Γ_c or Δ_res. `docs/proxy_metrics.pdf` gives the
definitions and the checks.


**Update 12/08/2026**: This code computes Δ_res as 2 x (3.11), or twice the reported Δ_res in the published origin paper of Δ_res. 


Two equilibria are used:

| Equilibrium | Included? | Used in |
|---|---|---|
| **QA** (`Dres_optimized`) | **Yes**: `equilibrium_QA/final.h5` (DESC) and `equilibrium_QA/wout_scan60.nc` (VMEC) | figure 1 |
| **QI**, a β scan (β = 0, 0.2, 0.4, 0.6, 0.8, 1.0 %) | **No** (see [What is not included](#what-is-not-included)) | figures 2 and 3 |

## Figures

| File | Content |
|---|---|
| `figures/loss_fraction_dgamma_c_ddelta_res_vs_Bcrit.pdf` | QA: loss fraction and both proxies vs B_crit. 40 values of B_crit, from the global min\|B\| to the global max\|B\| (4.3473–6.2153 T, dotted lines). Δ_res uses the `linear` resonance weighting. |
| `figures/loss_fraction_dgamma_c_ddelta_res_vs_Bcrit_beta_0.pdf` | QI, β = 0: the same plot. 40 values of B_crit, from the global min\|B\| to the global max\|B\| (4.5189–7.8063 T, dotted lines). Δ_res uses the `bump` weighting (Δ_Ω = 0.002). |
| `figures/loss_fraction_dgamma_c_ddelta_res_vs_beta.pdf` | QI: loss fraction and both proxies vs β, at B_crit = 6.24 T (loss fraction) and 6.2368 T (proxies; see [Notes](#notes)). |

A missing blue point means FIRM3D could not place particles at that B_crit, so the loss fraction is NaN.

## Rebuilding the figures

```
python make_figures.py              # writes figures/*.pdf
python make_figures.py <outdir>     # or writes them into <outdir>/
```

The script needs only numpy and matplotlib. It reads `data/` and calls the same
`plotting.overlay()` as the notebooks; `plotting.py` is a copy of `proxy_tools/plotting.py`.
On 2026-11-28 the rebuilt files were checked by rendering them with Ghostscript at 150 dpi:

* the two QI figures are pixel-for-pixel identical to the archived PDFs, with the same byte size;
* the QA figure has identical curves, axes and labels, but its page is about 0.1 in larger. The
  archived QA PDF was saved before `plotting.py` switched to a fixed page box (`SAVE_BOX`), which
  all three figures now share. The rebuilt file is what the current code produces.

## Contents

```
make_figures.py, plotting.py        rebuild the three PDFs from data/
figures/                            the three archived PDFs
equilibrium_QA/                     QA equilibrium: final.h5 (DESC), wout_scan60.nc (VMEC)
data/
  QA_Dres_optimized/
    loss_fraction_vs_Bcrit.txt          Bcrit, loss_fraction (40 rows, plotted)
    loss_fraction_per_Bcrit/            one FIRM3D run per B_crit: summary row + stdout
    Gamma_c_Bcrit_alpha20.npz           Gamma_c side on (rho, Bcrit) (plotted: sum over rho)
    delta_res_Bcrit_<w>.npz / .txt      Delta_res side on (rho, Bcrit); w = bump, bump_auto,
                                        linear (plotted: linear)
    sum_gamma_c[_sq]_vs_Bcrit_alpha20.txt   rho sums written by the notebook
  QI_beta_0_vs_Bcrit/
    loss_fraction_vs_Bcrit_beta_0.txt   Bcrit, loss_fraction (40 rows, plotted)
    loss_fraction_per_Bcrit/            one FIRM3D run per B_crit: summary row + stdout
    proxies_sum_rho_vs_Bcrit_beta_0.npz rho-summed proxies (plotted) + global min/max |B|
  QI_vs_beta/
    loss_fraction_vs_beta.txt           beta, loss_fraction at 6.24 T (plotted)
    loss_fraction_per_beta/             one FIRM3D run per beta: summary row + stdout
    proxies_sum_rho_vs_beta.npz         rho-summed proxies at 6.2368 T (plotted)
    sum_gamma_c_vs_beta_alpha20.txt     the same Gamma_c numbers, as written by the notebook
    sum_delta_res_and_D_res_vs_beta.txt the same Delta_res numbers (+ pitch-local delta_res)
scripts/
  notebooks/                        the two analysis notebooks (outputs stripped)
  proxy_tools/                      Gamma_c / Delta_res code shared by both notebooks
  desc_modules/                     the two DESC compute modules added for this analysis
  firm3d/                           FIRM3D loss-fraction scripts and SLURM files
docs/proxy_metrics.pdf, .tex        definitions of the proxies, and checks
```

### npz contents

* `Gamma_c_Bcrit_alpha20.npz` (QA): `rho` (60), `Bcrit` (40), `alpha` (20 field lines),
  `Gamma_c_Bcrit` = ∂Γ_c/∂λ⁻¹ (60×40, 1/T), `gamma_c_sq_Bcrit` = ⟨γ_c*²⟩ (60×40, unitless),
  `min_B`, `max_B` (min and max of |B| on each surface, 60).
* `delta_res_Bcrit_<w>.npz` (QA): `Bcrit`, `rho`, `delta_res` = δ_res (60×40),
  `D_res` = ∂Δ_res/∂λ⁻¹ (60×40, 1/T), `Omega` = Ω_η (60×40; 11 means no well), `vtau`
  (vτ_b per surface, field line and B_crit), `fl_length`, `weight`.
* `proxies_sum_rho_vs_Bcrit_beta_0.npz` (QI): `Bcrit` (40), `sum_rho_dGamma_c_dBcrit`,
  `sum_rho_dDelta_res_dBcrit` (40 each, 1/T), `global_min_B`, `global_max_B` (T), `num_rho`,
  `num_alpha`, `delta_res_weight`.
* `proxies_sum_rho_vs_beta.npz` (QI): `beta` (6), `Bcrit` (6.2368 T),
  `sum_rho_dGamma_c_dBcrit`, `sum_rho_dDelta_res_dBcrit` (6 each, 1/T), `num_rho`, `num_alpha`,
  `delta_res_weight`.

In the QI cases, each plotted proxy curve is `.sum(axis=0)` of a (ρ, B_crit) array, as for QA.
Only those sums are archived (see [What is not included](#what-is-not-included)).

## Pipeline

```
 equilibrium (.h5 / wout .nc)
   │
   ├─ FIRM3D (scripts/firm3d/)  ──────────────►  loss_fraction_per_*/…_loss_fraction_vs_Bcrit.txt
   │     1000 alphas per B_crit                              │  sorted / stacked in the notebook
   │                                                         ▼
   ├─ Gamma_c  (proxy_tools/gamma_c.py, DESC + _fast_ion_GammaCmod.py)   ┐
   │                                                                      ├─► notebook ─► data/ ─► make_figures.py
   └─ Delta_res (proxy_tools/delta_res.py → compute_delta_res_Bcrit.py,   ┘
                 DESC_TrappedRes + _trapped_resonanceDmod.py)
```

### 1. EP loss fraction (FIRM3D)

Both FIRM3D scripts are copies of the guiding-centre alpha-particle scripts from the paper's
archive. In both, 1000 alpha particles (3.5 MeV) are born with the D-T fusion profile
(n = 1 − s⁵, T = 11.5(1 − s) keV), only where |B| < B_crit, with v∥ = ±v₀√(1 − |B|/B_crit). They
are traced in Boozer coordinates for t_max = 0.1 s (rtol = atol = 1e-8), with a field interpolation
of resolution 48 and 128 MPI ranks. A particle is lost when it reaches s = 1, and the loss fraction
is lost/traced. Each run writes one row, `Bcrit loss_count loss_fraction`, to
`*_loss_fraction_vs_Bcrit.txt`. If any rank cannot place a particle within 100 tries, the
row is NaN.

| Figure | Script | SLURM file | Runs |
|---|---|---|---|
| QA vs B_crit | `fusion_distribution_classification_fig6a.py` | `run_Bscan_QA.slurm` | 2026-11-24, `sbatch run_Bscan_QA.slurm <chunk>` for chunks 0–4. Each chunk is an 8-node debug job running 8 B_crit, one per node (jobs 61943389–61943393). |
| QI β = 0 vs B_crit | `fusion_distribution_classification_fig6a.py` | `run_Bscan_QI_beta_0.slurm` | 2026-11-25, chunks 0–4 in the same way. These are the same 40 runs as the Fig. 6(a) archive. |
| QI vs β | `fusion_distribution_classification.py` (B_crit fixed at 6.24 T) | `run_loss_fraction_QI_vs_beta.slurm` | 2026-11-21. β = 0.2–1.0 % as a 5-task array, one β per 1-node task. β = 0 is not in the array, because its equilibrium file has no β suffix. It was run separately on one node with the same script and settings; the command is in a comment at the top of the SLURM file. |

`fusion_distribution_classification_fig6a.py` differs from `fusion_distribution_classification.py`
in one place, marked `MODIFIED`: the list of B_crit values is read from the command line. The SLURM
files compute the 40 B_crit as `np.linspace(B_MIN, B_MAX, 40)`, where B_MIN and B_MAX are the
global min and max of |B| over the 60 surfaces from DESC.

To assemble a table, sort the per-run rows by B_crit and keep columns (Bcrit, loss_fraction). This
is the cell "EP loss fraction from FIRM3D" in the QA notebook, and `bscan40_loss()` in the QI
notebook.

### 2. Γ_c side (`scripts/proxy_tools/gamma_c.py`)

* `scripts/desc_modules/_fast_ion_GammaCmod.py` is a copy of DESC's `desc/compute/_fast_ion.py`
  that adds two quantities. `"Gamma_c(B_crit)"` is the integrand of `Gamma_c` at λ⁻¹ = B_crit, in
  1/T; it is zero on surfaces where B_crit ∉ [min|B|, max|B|]. `"<gamma_c^2>(B_crit)"` is the mean
  of γ_c*² over the wells that exist.
  `GammaC_sum_rho_vs_Bcrit_beta.ipynb` checks that summing `Gamma_c(B_crit)` with DESC's
  Simpson weights in λ⁻¹ reproduces `Gamma_c` (rtol 1e-6).
* Settings: ρ = `linspace(0, 1, 61)[1:]` (60 surfaces), `LinearGrid(M=eq.M_grid, N=eq.N_grid,
  sym=False)`. The field-line map is X × Y = 32 × 64, with 20 field-period transits and at most 80
  wells. The result is averaged over **20 field lines** α₀ = 2πj/20, the same lines as Δ_res's
  `num_eta=20`.
* The computation runs in the conda env `desc-env` on CPU. For the QI β scan, the caches were
  filled in parallel by `gamma_c_parallel.py` (`run_gamma_c_parallel.slurm`, 2026-11-28). For QA,
  the notebook computed them directly (2026-11-28).

### 3. Δ_res side (`scripts/proxy_tools/delta_res.py`, `compute_delta_res_Bcrit.py`)

* `scripts/desc_modules/_trapped_resonanceDmod.py` defines `TrappedResonanceBcrit`. It returns
  δ_res = Σ_q w_res Δs_q⁴ (the same value as `TrappedResonance(pitch_invs=B_crit)`) and
  ∂Δ_res/∂λ⁻¹ = Σ_w Σ_α vτ_b δ_res / (B_crit² · 2N_α ⟨∫dl/B⟩_α).
* Settings, those of the original Fig. 13 Δ_res: `num_rho=60, num_eta=20, M=0, N=1, num_well=1,
  num_transit=4, knots_per_transit=50, num_quad=48, KE_frac=1, p_max=0, q_max=5, fill_value=11`.
  Three resonance weightings are available:
  * `bump`: Δ_Ω = 0.002, as in Fig. 13. Used for QI.
  * `bump_auto`: as `bump`, but the half-width is set automatically.
  * `linear`: 2-point interpolation across Ω_η = 0. Used for QA. On QA, Ω_η crosses zero
    steeply between neighbouring surfaces, so the fixed-width bump can miss the crossing.
* The worker runs as a subprocess in the conda env `firm3d_revisions` against the pinned
  DESC_TrappedRes checkout. `delta_res.py` starts it from the notebook. For equilibria that do not
  fit on a login node, use `run_delta_res.slurm`; `delta_res.slurm_command()` prints the command.
  QI: SLURM jobs 61941977–61942130 (2026-11-24) for the 20-point β scan and 62014174
  (2026-11-25) for the 40-point β = 0 scan. QA: run from the notebook on 2026-11-24.

### 4. Notebooks (`scripts/notebooks/`)

* `GammaC_Dres_vs_Bcrit_Dres_optimized.ipynb` (QA) produces the QA files in `data/` and figure 1
  (cell "v*tau_b-weighted overlay").
* `GammaC_sum_rho_vs_Bcrit_beta.ipynb` (QI) produces `QI_vs_beta/*.txt` and figure 3 (cell
  "Overlay on Fig. 13(b)"), and figure 2 (cell "Overlay on Fig. 13(a)").

Each notebook also draws the pitch-local versions (⟨γ_c*²⟩ and δ_res) and some diagnostic plots.
Those are not part of this archive.

## Recomputing the QA figure from the equilibrium

Every step for figure 1 can be rerun from this archive. In all copied scripts and notebooks, set
the placeholders `<ARCHIVE_ROOT>`, `<GAMMAC_REVIEWS_DIR>`, `<DESC_DIR>` and
`<DESC_TRAPPEDRES_DIR>` to your own paths, and add an `#SBATCH --account=` line to the SLURM files
if your cluster needs one. `proxy_tools` and the notebooks expect the
`gammaC_reviews/` layout of the original working directory: `proxy_tools/` and the notebooks side
by side, with outputs under `Dres_optimized/{data,delta_res,particle_tracing}`.

1. **DESC (Γ_c).** Check out DESC (https://github.com/PlasmaControl/DESC) at commit
   `4f0ec67826c4f75f2d9b96e3ca57d7ed584f8847` and copy `_fast_ion_GammaCmod.py` into
   `desc/compute/`. This DESC is `DESC_PATH` in `gamma_c.py`. The module registers itself when
   `gamma_c.setup()` imports it.
2. **DESC_TrappedRes (Δ_res).** Check out the trapped-resonance DESC fork at commit
   `4b77719dfa44ef26df29ba80b9c620ecb19faaf4`, copy `_trapped_resonanceDmod.py` into
   `desc/compute/`, and set `DESC_PIN` in `compute_delta_res_Bcrit.py`. Its python, which must
   also have FIRM3D installed, is `PY_DRES` in `delta_res.py`.
3. **FIRM3D.** For each chunk 0–4, run `sbatch run_Bscan_QA.slurm <chunk>`. It links
   `equilibrium_QA/wout_scan60.nc` into each `Bcrit_<x>/` folder.
4. **Notebook.** Run `GammaC_Dres_vs_Bcrit_Dres_optimized.ipynb` with `RECOMPUTE = True`. It writes
   the `data/` files and the PDF.

For the QI figures, only the step from data to figure can be repeated (`make_figures.py`).

## Software

| Step | Environment | Versions |
|---|---|---|
| FIRM3D runs | conda `firm3d_revisions`, Perlmutter CPU, `module load cray-hdf5 cray-netcdf` | FIRM3D master at commit `ae063c1dab483e6794a2f7da1f8b1026fff002e4` (2026-10-31), https://github.com/ColumbiaStellaratorTheory/firm3d, unmodified for these runs; Python 3.13.18, numpy 2.2.6, scipy 1.15.3, mpi4py 4.1.2 |
| Δ_res worker | conda `firm3d_revisions` | DESC_TrappedRes (fork https://github.com/jlabbate15/DESC_TrappedRes), branch `ejp-merge-master`, commit `4b77719dfa44ef26df29ba80b9c620ecb19faaf4` (2026-07-06) + `_trapped_resonanceDmod.py`, JAX 0.6.2 (CPU) |
| Γ_c, notebooks, figures | conda `desc-env` | DESC (https://github.com/PlasmaControl/DESC), branch `master`, commit `4f0ec67826c4f75f2d9b96e3ca57d7ed584f8847` (2026-11-20) + `_fast_ion_GammaCmod.py`, Python 3.12.12, numpy 2.2.6, matplotlib 3.10.8, JAX 0.7.2 (CPU) |

The environment names are the ones used for the original runs; build your own with the versions
listed. Any DESC installed in your environment is not used for these steps: `gamma_c.py` and
`compute_delta_res_Bcrit.py` put `DESC_PATH` and `DESC_PIN` at the front of `sys.path`, so DESC is
imported from the checkouts set up in steps 1–2.

All FIRM3D runs for these three figures used the same FIRM3D build.

## Notes

* **B_crit in the β figure.** The loss fractions were traced at exactly 6.24 T. The proxies are
  index 10 of the Fig. 13 Δ_res grid `linspace(4.5, 7.8, 20)`, which is 6.2368 T.
* **Different Δ_res weighting** in figure 1 (`linear`) and figures 2–3 (`bump`, Δ_Ω = 0.002). The
  `bump` and `bump_auto` results for QA are archived alongside.
* **Titles.** `overlay()` adds its title only after saving, so the PDFs have no title.
* The QA FIRM3D SLURM logs start with an Lmod message that `cray-hdf5` could not be loaded because
  `cray-hdf5-parallel` was already loaded. This did not affect the runs: all 40 ran, and the
  NaN rows are B_crit values below the |B| of the birth points.

## What is not included

The QI equilibrium cannot be shared. For that reason:

* **Not copied:**
  * the QI VMEC `wout_*.nc`, `boozmn.nc` and DESC `.h5` files;
  * QI arrays resolved by surface: Γ_c(ρ, B_crit), ⟨γ_c*²⟩, min/max |B| on each surface, and
    δ_res, Ω_η, vτ_b and field-line lengths on each surface. For QI, only the ρ-sums that are
    plotted are archived, plus the global min/max |B|, which are the end points of the B_crit
    axis and are drawn in figure 2;
  * SLURM `.out` files, per-run `.log` files and the executed notebooks, because they print the
    equilibrium path, its file name or its resolution.
* **Not copied, for size:** the trajectory, hit and orbit-classification files of each lost
  particle (more than 100 GB). The figures use only each run's summary row, which is archived.
* **Redacted in the copied scripts, notebooks and stdout files:** the QI equilibrium file name is
  replaced by `EQUILIBRIUM`, its folder by `<EQUILIBRIUM_DIR>`, and the description of the QI
  equilibrium by "QI". Cluster paths are replaced by the placeholders listed above, the
  `#SBATCH --account` lines are removed from the SLURM files, the QA file names lose their "` (1)`" suffix, and all cell outputs are stripped from the
  notebooks. One comment, marked as added for the archive, gives the β = 0 command in
  `run_loss_fraction_QI_vs_beta.slurm`. Apart from these changes, the scripts are the ones that
  were run.
