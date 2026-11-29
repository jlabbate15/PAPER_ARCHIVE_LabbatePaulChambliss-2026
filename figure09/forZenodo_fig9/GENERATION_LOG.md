# Generation log for Figure 9 (revision)

This log records how each file in this archive was produced, from FIRM3D runs to the final PDFs. It was written on 2026-11-29 from the working directories, scripts, stdout logs and provenance files that produced the figures.

Dates are file modification dates unless a run log gives the time. All energies refer to a 3.5 MeV fusion alpha particle (FIRM3D `FUSION_ALPHA_PARTICLE_ENERGY`, `ALPHA_PARTICLE_MASS`, `ALPHA_PARTICLE_CHARGE`). The trapped-particle pitch is fixed by the critical field: λ = 1/Bcrit.

## Final outputs

| File | Built by | Built on | Check (2026-11-29) |
|---|---|---|---|
| `reference_outputs/qi_convection_threepanel_revisions.pdf` | `qi_compose_convection_row.py` | 2026-11-25 | Rebuilt file is byte-identical. |
| `reference_outputs/diffusion_threepanel_revisions.pdf` | `plot_original_style_broad_section.py` | 2026-11-25 | Rebuilt file renders pixel-identical. Only the Matplotlib version string in the PDF differs (3.10.5 originally, 3.10.8 in the check). |

Both PDFs were first written by the working bundle's `reproduce_split.py` as `figure9_convection.pdf` and `figure9_diffusion.pdf`, then renamed by hand. `make_figure9_rows.py` now writes the final names directly, with the same arguments.

---

## A. Bottom row: QA diffusion (`diffusion_threepanel_revisions.pdf`)

### A.0 Software and field

**Magnetic field.** `inputs/qa_boozmn.nc` is a booz_xform file of a two-field-period QA configuration (file date 2026-10-12, SHA-256 `2a7b0b09…c83f`). Helicity: M = 1, N = 0.

**FIRM3D.** Commit `f298805dcac9bc2a5a3bf4fb3ffd366805262e4d` (branch `fix/cuda-detection`), Python 3.14, macOS (arm64). FIRM3D is not included in this archive.

**Field interpolation, used by all stages.** `BoozerRadialInterpolant(file, order=3, no_K=True)`, then `InterpolatedBoozerField(degree 3, 48 × 48 × 48)`. Stages 4 and 5 use the radial interpolant directly.

**Threads.** All stages ran serially, with OpenMP and BLAS threads limited to 1.

The stages below are the order run by `regenerate_qa.py`. Archived outputs are dated 2026-11-22 (stages 1, 4 and 5) and 2026-11-23 (stages 2 and 3).

### A.1 Mirror-map histories: `trace_colored_initial_conditions.py`

**Method.** `TrappedPoincare(field, M=1, N=0, …, lam=1/5.04, s_init=[s0], etas_init=[eta0], Nmaps=0, tmax=1e-3, reltol=abstol=1e-9, axis=0)`. Then `trapped_map()` is called repeatedly, up to 40,000 half bounces.

**Selection.** A half bounce counts as a section crossing when all three conditions hold:

- 0.24 ≤ s ≤ 0.55
- ∂B/∂θ > 0
- ι ∂B/∂θ + ∂B/∂ζ > 0

Each orbit stops at 4096 crossings. Every half bounce is also stored, in `full_states`.

**Outputs.** `qa_colored_initial_conditions/initial_00.npz`–`initial_05.npz` and `.json`, plus `manifest.json`. Wall time 43 s.

| index | s0 | η0 | section crossings | half bounces | note |
|---|---|---|---|---|---|
| 0 | 0.28 | 0 | 4096 | 12,722 | |
| 1 | 0.34 | 0 | 4096 | 14,396 | the sample orbit's launch point |
| 2 | 0.38 | 0 | 4096 | 14,242 | reused (see below) |
| 3 | 0.44 | 0 | 4096 | 8,748 | |
| 4 | 0.38 | 2π/3 | 4096 | 8,192 | |
| 5 | 0.46 | 2π/3 | 4096 | 13,944 | |

Orbit 2 was reused from an earlier run with an identical field, solver and orientation (`qa_stronger_chaos/broad_oriented_B5.040.npz`, not archived). A fresh run of the script traces it from scratch.

### A.2 Continuous sample orbit: `trace_broad_sample_trajectory.py --initial-index 1 --tmax .0082 --output-stem sample_continuous_initial_01`

**Method.** One particle is launched with v∥ = 0 at the mirror point stored as row 0 of `initial_01.npz`: (s, η) = (0.34, 0), χ0 = 0.6883. It is traced with `trace_particles_boozer(…, tmax=8.2e-3, dt_save=2.5e-7, abstol=reltol=1e-9, axis=0, stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)])`.

**Output.** `qa_colored_initial_conditions/sample_continuous_initial_01.npz` (and `.json`): 32,801 samples, with s between 0.093 and 0.573.

**Accuracy.** The largest relative energy error is 3.8 × 10⁻⁶. The script stops with an error if the error exceeds 10⁻⁴.

### A.3 Full-radius section: `restore_full_qa_section.py`

**Method.** No new integration. Every stored half bounce of the six histories is reclassified, keeping those with ι ∂B/∂θ + ∂B/∂ζ > 0. There is no radial cut and no condition on the sign of ∂B/∂θ, so folded crossings in the core are included.

**Output.** `qa_full_region/previous_orbits_full_section.npz` (and `.json`), holding 36,122 crossings. Of these:

- 11,268 lie below s = 0.24.
- 278 lie above s = 0.55.
- 1,268 have ∂B/∂θ < 0.

Row 0 is the sample's launch point, and the plot leaves it out.

### A.4 Mirror-root geometry check: `check_broad_section_geometry.py`

**Method.** For 65 surfaces in 0.24 ≤ s ≤ 0.75 and 256 values of η, the script checks that B = Bcrit has exactly two roots in θ and that their slope signs agree.

**Output.** `qa_stronger_chaos/broad_section_geometry.json`. The check passed: every surface had exactly 2 roots, with no sign mismatches. The plotting script reads this file.

### A.5 J∥ grid: `compute_qa_simple_section.py --bcrit 5.04 --smin .24 --smax .75 --ns 48 --neta 128`

**Method.** For each (s, η) grid point, the script:

1. Finds the mirror point (B = Bcrit, ∂B/∂θ > 0) by Newton's method.
2. Follows the field line to the partner mirror point.
3. Integrates A = ∫ √(1 − B/Bcrit) |G + ιI| / B dζ along the line with 96-point Gauss–Legendre quadrature. This equals ∫ √(1 − B/Bcrit) dl.

**Output.** `qa_Bcrit_5.040/simple_section.npz` and `section_summary.json`.

- Grid: 48 × 128.
- A ranges from 1.69 to 8.56 m.
- Largest residual in B: 1 × 10⁻¹⁰ T.
- Wall time: 37 s.

### A.6 Plot: `plot_original_style_broad_section.py`

Arguments:

```
--sample-stem sample_continuous_initial_01 --output-stem diffusion_threepanel_revisions
--no-initial-colors --section-data qa_full_region/previous_orbits_full_section.npz
--full-region --contour-window .24 .55 --standalone-row
--contour-color '#e66100' --contour-alpha .9 --contour-width 1.1
```

**Panel 1.**

- Points: the 36,122 crossings from A.3, in gray (#4d4d4d), point size 1, alpha 0.65, drawn in an order shuffled with seed 2170.
- Axes: 0 ≤ s ≤ 1.1.
- Contours: 12 J∥ levels, evenly spaced between the minimum and maximum of A over 0.23 ≤ s ≤ 0.56. They are clipped to 0.24 ≤ s ≤ 0.55 and drawn in orange (#e66100) with a white halo.

**Panels 2 and 3.** The A.2 orbit for 0 ≤ t ≤ 8.2 ms. Time runs from green (#2ca02c) to purple (#8b2fc9). A dotted line marks s = 0.34 and a dashed line marks s = 1.

**Page and fonts.** The page is 15 × 4 in. The panel boxes match the QI row exactly. Fonts are Times New Roman: 24 pt labels and 22 pt ticks.

**Style origin.** The layout and styling reproduce the original Figure 9b notebook (`animate_diffusive_woutDres_opt.ipynb`, cell 9, in the published-paper archive). That notebook plotted a different QA equilibrium at Bcrit = 4.82 T. It was not used to make this revision, so it is not included here.

---

## B. Top row: QI convection (`qi_convection_threepanel_revisions.pdf`)

### B.0 Software and field

**Magnetic field.** A QI booz_xform file. **Not distributed.** All `boozmn_filename` entries in the archived scripts are placeholders.

**FIRM3D.** [FIRM3D](https://github.com/ColumbiaStellaratorTheory/firm3d) commit `f298805dcac9bc2a5a3bf4fb3ffd366805262e4d` (branch `fix/cuda-detection`). See the README's "Software versions" section.

**Notebook kernel.** Python 3.11.7.

### B.1 Poincaré map: `qi_upstream/qi_trapped_map_Bc624.py`

**Archived from.** `firm3d/examples/trapped_map_QI/trapped_map_QI.py`.

**Method.**

- `InterpolatedBoozerField.from_booz_xform(file, degree=3, ns=ntheta=nzeta=48)`.
- `TrappedPoincare(field, M=0, N=nfp, …, lam=1/6.24, ns_poinc=120, neta_poinc=5, Nmaps=1000, tmax=1e-4, reltol=abstol=1e-8, axis=0)`.
- Data saved with `plot_poincare(save_data=True)`.

**Run.** 2026-06-10, 15:50, 3 MPI ranks, 322 s wall time (`stdout_trapped_map_QI_48_3.txt`).

**Output.** `full_data.npz`, renamed by hand to `full_data_convQI_Bc624.npz`. The archived copy is `qi_upstream/qi_full_data_convQI_Bc624.npz`.

- Arrays `s_all`, `etas_all` and `t_all`, each 343 × 1001.
- Rows are the 343 of the 600 initial conditions that are trapped. They lie on 99 distinct launch surfaces, 0.025 ≤ s ≤ 0.835.
- Columns are the launch point plus 1000 returns.

**Archive edits.** The working copy of the script had since been edited to Bcrit = 6.19 for another figure. The archived copy restores 6.24 and names its output directly. These are the only changes, and the header comment describes them.

### B.2 Continuous orbit: `qi_upstream/qi_plot_trajectory_QIconv.py`

**Archived from.** `firm3d/examples/animations/plot_trajectory_QIconv.py`.

**Method.**

- `BoozerRadialInterpolant(file, 3, no_K=True)`, then `InterpolatedBoozerField(degree 3, 48³)`.
- The mirror point at (s, η) = (0.2, 0) is found with `TrappedPoincare(…, lam=1/6.24, s_init=[0.2], etas_init=[0], Nmaps=1)`.
- From there, with v∥ = 0: `trace_particles_boozer(tmax=1e-2, dt_save=1e-7, abstol=reltol=1e-8, stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)])`.

**Run.** 2026-06-10, 15:56, 3 MPI ranks, 33 s of tracing (`stdout_trajectory_48_3.txt`).

**Output.** `traj_booz.txt`, renamed by hand to `traj_booz_convective_s02_eta0.txt`. The archived copy is `qi_upstream/qi_traj_booz_convective_s02_eta0.txt`.

- 100,001 rows.
- Columns `[t, s, theta_B, zeta_B, v_par]`.

**Archive edits.** The archived script writes this name directly.

### B.3 Three-panel QI plot: `qi_upstream/qi_animate_convective.ipynb`

**Archived from.** `firm3d/examples/animations/animate_convective_QI.ipynb`, last saved 2026-07-24. It is identical to the copy in the published-paper archive.

**Archive edits.**

- Code cells: only the file names were changed, to the `qi_` names.
- A provenance note was added as cell 0.
- The kernel display name was set to "Python 3".
- Stored outputs were left unchanged.

**What the cells do.**

- **Cells 1–4** load the trajectory and keep its first 6,500 samples (0 ≤ t ≤ 0.65 ms).
- **Cell 5** builds an animation preview.
- **Cells 6–7** write a GIF and a two-panel preview. These are not used in the figure.
- **The cell headed `# Poincare`** makes the paper figure:
  - Panel 1: all 343 × 1001 points of B.1, in gray (#4d4d4d), point size 0.3, alpha 0.3, plus the launch star.
  - Panels 2 and 3: the trajectory, coloured green to purple, with dotted s = 0.2 and dashed s = 1 guides.
  - Axes: s from 0 to 1.1.
  - Output: `figures/convection_threepanel.pdf`, on 2026-07-24, with Matplotlib 3.10.9.

The archived copy of that output is `inputs/qi_convection_threepanel.pdf` (SHA-256 `304e6d73…8d8a`).

**Rerun note.** The `# Poincare` cell sets its rcParams after it creates its figure. In a fresh kernel, run it twice. On 2026-11-29, a second run of the archived notebook cells reproduced `inputs/qi_convection_threepanel.pdf` pixel for pixel. A single run differs only in the mathtext font.

### B.4 QI action contours: `inputs/qi_fig9_contour_paths.json`

**Contents.** 49 polylines in (η, s), plus:

- 14 contour levels (8.0495 to 8.1958 in the computation's own normalization).
- The launch star (η, s) = (0, 0.2), with J = 8.1345.
- The mirror branch `plus_chiminus`.

**Origin.** Two scripts, both in `qi_upstream/`, run in a separate session on 2026-10-12 (archive id `20261012_fig9_jpar_poincare_overlay`):

1. `qi_compute_jpar_desc.py CASE_DIR EQ_H5` (archived from `compute_jpar_desc_v2.py`) computes the J∥ grid with DESC.
   - It evaluates J = ∫ √(1 − B/Bcrit) dl, in metres, with DESC `Bounce2D`, on 96 × 96 field lines (ρ, α) at Bcrit = 6.24 T.
   - It maps every bounce point to FIRM3D Boozer coordinates (s, η), using the DESC Boozer transform and the QI `boozmn.nc`.
   - It sorts the points into four sheets, by the sign of dB/dl along the field line and the sign of dB/dχ at fixed η.
   - It interpolates each sheet onto s = `linspace(0.005, 0.995, 96)` × 512 values of η.
   - Output: `CASE_DIR/jpar_desc_sheets.npz`. The launch point lies on the `plus_chiminus` sheet, recorded as `star_sheet`.

   For the QI row, `CASE_DIR` was `conv_june`. It held:
   - `poincare_data.npz`: a QI trapped map at Bcrit = 6.24 T with 339 × 3001 returns. This is not the Poincaré set plotted in the figure. It supplies only Bcrit, the helicities, and the sheet and diagnostic checks; the J∥ grid does not depend on it.
   - `traj_init.npz`: the launch point.
   - The QI `boozmn.nc`.

   `EQ_H5` was the DESC file of the same QI equilibrium.
2. `qi_export_fig9_contour_paths.py ARCHIVE_DIR` (archived from `export_fig9_curves.py`) extracts the contours.
   - It reads `J_grid_<star_sheet>` and draws 14 evenly spaced levels between the grid's minimum and maximum (`linspace(min, max, 16)[1:-1]`), plus the level through the launch point.
   - It writes the polylines with Matplotlib's contour routine.

**Software.** DESC: [`DESC_TrappedRes`](https://github.com/jlabbate15/DESC_TrappedRes) commit `103b33f26b40dd8cc6189881e4ba38f7a18ddaee` (branch `jpar-graze-flux`). FIRM3D: [FIRM3D](https://github.com/ColumbiaStellaratorTheory/firm3d) commit `f298805dcac9bc2a5a3bf4fb3ffd366805262e4d` (branch `fix/cuda-detection`).

**Check.** On 2026-11-29, the export script was run on the archived `plus_chiminus` grid. It reproduced the content of `inputs/qi_fig9_contour_paths.json` exactly; the files differ only by a trailing newline. The DESC script was not rerun.

**Not distributed.** The equilibrium files, `poincare_data.npz`, `traj_init.npz` and `jpar_desc_sheets.npz` are derived from the QI configuration. The archived scripts differ from the originals only in their documentation, a command-line argument replacing a hard-coded local path, the output file names, and one change to the saved data: `jpar_desc_sheets.npz` no longer stores the equilibrium's file path. None of these changes affect the computed values. Each script's header lists its changes.

### B.5 Compose: `qi_compose_convection_row.py`

Arguments: `--output-stem qi_convection_threepanel_revisions --contour-color '#e66100' --contour-alpha .9 --contour-width 1.1`.

**Method.**

1. Read page 1 of `inputs/qi_convection_threepanel.pdf` (1080 × 288 pt).
2. Map each polyline onto the Poincaré frame: η from 0 to 2π spans x = 75.6–316.52 pt, and s from 0 to 1.1 spans y = 63.36–259.2 pt.
3. Clip the lines to that frame and draw them in orange with a white halo, using ReportLab.
4. Redraw the launch star on top and merge the result into the page with pypdf.

The panels themselves are not re-rendered. This is the convection-only path of the working bundle's `qi_compose_complete_convection_diffusion.py`, with the drawing code unchanged.

---

## C. What is excluded, and why

The working bundle contains the files below, which are not in this archive:

| File | Reason |
|---|---|
| `inputs/qi_boozmn.nc`, and any QI VMEC/DESC `.nc` or `.h5` | The QI equilibrium cannot be shared. |
| `inputs/qi_jpar_plot_grid.npz` | Full J∥ grid derived from the QI equilibrium. Only the plotted contours are archived. |
| `inputs/qi_poincare_data.npz` | A different QI Poincaré set (339 × 3001), not used in this figure. Its metadata names the equilibrium file. |
| `inputs/qi_trajectory.npz`, `inputs/qi_traj_init.npz`, `trace_qi_sample.py` | A later re-trace from the same launch point, not used in the figure. It needs the QI field. |
| `reproduce.py`, `qi_compose_complete_convection_diffusion.py`, `reference_outputs/figure9_full_s_local_jpar.*` | Older combined two-row figure. |
| JSON provenance files containing absolute local paths | Replaced by this log. |

## D. Verification on 2026-11-29

Environment: macOS arm64, Python 3.14.3, numpy 2.4.3, Matplotlib 3.10.8, pypdf 6.21.4, ReportLab 4.4.9, Pillow 12.2.0, with Times New Roman installed.

1. `python make_figure9_rows.py`, run from a clean copy of this folder with an unrelated working directory:
   - The QI row was byte-identical to `reference_outputs/qi_convection_threepanel_revisions.pdf`.
   - The QA row rendered pixel-identical to `reference_outputs/diffusion_threepanel_revisions.pdf` (rasterized with macOS `sips`).
2. The archived notebook's plotting cells, run headless from `qi_upstream/`, reproduced `inputs/qi_convection_threepanel.pdf` pixel for pixel.
3. The FIRM3D stages (A.1–A.5, B.1, B.2) were not rerun while this archive was being prepared.
