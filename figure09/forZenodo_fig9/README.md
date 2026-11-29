# Figure 9: convective (QI) and diffusive (QA) trapped-particle transport

This archive regenerates the two rows of Figure 9 as separate PDFs:

| Row | File | Configuration | Bcrit | Launch point (s, η) |
|---|---|---|---|---|
| Top: convection | `qi_convection_threepanel_revisions.pdf` | quasi-isodynamic (QI) | 6.24 T | (0.2, 0) |
| Bottom: diffusion | `diffusion_threepanel_revisions.pdf` | quasi-axisymmetric (QA) | 5.04 T | (0.34, 0) |

Each row has three panels:

1. A trapped-particle Poincaré section (η, s) in gray, with constant-J∥ contours in orange.
2. The radial position s(t) of one guiding-centre orbit.
3. The same orbit in the poloidal plane (s cos χ, s sin χ).

Orbit time is shown from green to purple. A dotted line marks the launch surface and a dashed line marks the last closed flux surface (s = 1).

Reference copies of both PDFs are in `reference_outputs/`. `GENERATION_LOG.md` records how every data file, FIRM3D run and notebook was produced.

**The QI equilibrium is not distributed.** This archive contains no QI VMEC, DESC or booz_xform file (`.nc` or `.h5`). It also contains no quantity derived from the QI equilibrium other than the plotted orbit data and contour lines. Every QI-related file has `qi` in its name.

## Quick start: plot from the archived data

Use Python 3.11 or later. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python make_figure9_rows.py
```

This writes `output/pdf/qi_convection_threepanel_revisions.pdf` and `output/pdf/diffusion_threepanel_revisions.pdf`. Before plotting, the driver checks every archived file against `SHA256.json`. If you have deliberately edited a file, add `--skip-checksums`.

It does not need FIRM3D, MPI or a compiler. It runs in a few seconds.

The figures use Times New Roman when it is installed. Otherwise they fall back to Matplotlib's STIXGeneral. Install Times New Roman to match the reference typography.

## How each row is built

### Bottom row: QA diffusion

`plot_original_style_broad_section.py` draws all three panels from data in this archive:

- **Poincaré section:** `qa_full_region/previous_orbits_full_section.npz` holds 36,122 oriented mirror crossings from six orbits, plotted over the full range 0 ≤ s ≤ 1.
- **J∥ contours:** computed from `qa_Bcrit_5.040/simple_section.npz`. Twelve levels are drawn, shown only for 0.24 ≤ s ≤ 0.55.
- **Continuous orbit (panels 2 and 3):** `qa_colored_initial_conditions/sample_continuous_initial_01.npz`, plotted for 8.2 ms.

### Top row: QI convection

`qi_compose_convection_row.py` takes the archived three-panel QI figure (`inputs/qi_convection_threepanel.pdf`). It overlays the archived constant-J contour lines (`inputs/qi_fig9_contour_paths.json`) on the Poincaré panel and redraws the launch star on top. The orbit panels are not re-plotted.

The contour lines come from a J∥ grid computed with DESC (`qi_upstream/qi_compute_jpar_desc.py`) and extracted with `qi_upstream/qi_export_fig9_contour_paths.py`. Both scripts need the QI equilibrium, which is not distributed.

`inputs/qi_convection_threepanel.pdf` itself was made by `qi_upstream/qi_animate_convective.ipynb` from two FIRM3D outputs:

- `qi_upstream/qi_full_data_convQI_Bc624.npz`: the Poincaré map.
- `qi_upstream/qi_traj_booz_convective_s02_eta0.txt`: the continuous orbit.

To rebuild that PDF, open the notebook, create `qi_upstream/figures/`, and run the cells in order. Run the cell headed `# Poincare` **twice**: it sets its fonts after it creates its figure, so the first run uses Matplotlib's default mathtext font. The second run matches `inputs/qi_convection_threepanel.pdf` pixel for pixel.

## Regenerating the physics data (optional)

This step needs a working FIRM3D installation with its compiled extension, at the version listed under [Software versions](#software-versions).

**QA row.** The QA field `inputs/qa_boozmn.nc` is included. Run:

```bash
python regenerate_qa.py --firm-python /path/to/firm3d-env/bin/python --output-dir regenerated
python make_figure9_rows.py --data-dir regenerated
```

`regenerate_qa.py` runs five FIRM3D stages one after another, each in a single process; together they take a few minutes. They are listed in `GENERATION_LOG.md`. The orbits are chaotic, so a fresh integration with a different compiler or library version will not reproduce every crossing point exactly. The statistics and contours will match.

**QI row.** `qi_upstream/qi_trapped_map_Bc624.py` and `qi_upstream/qi_plot_trajectory_QIconv.py` are the FIRM3D run files that produced the QI data. They need a QI booz_xform file, which is not distributed: set `boozmn_filename` before running them under `mpiexec`.

## Software versions

The data for Figure 9 were computed with these versions:

| Code | Repository | Commit | Branch |
|---|---|---|---|
| DESC | [jlabbate15/DESC_TrappedRes](https://github.com/jlabbate15/DESC_TrappedRes) | `103b33f26b40dd8cc6189881e4ba38f7a18ddaee` | `jpar-graze-flux` |
| FIRM3D | [ColumbiaStellaratorTheory/firm3d](https://github.com/ColumbiaStellaratorTheory/firm3d) | `f298805dcac9bc2a5a3bf4fb3ffd366805262e4d` | `fix/cuda-detection` |

DESC is used only by `qi_upstream/qi_compute_jpar_desc.py`, the QI J∥ grid. FIRM3D is used by the QA stages and the QI run files. Plotting the figures from the archived data needs neither code: see `requirements.txt`.

## Contents

| Path | What it is |
|---|---|
| `make_figure9_rows.py` | Driver: builds both rows. |
| `plot_original_style_broad_section.py` | Plots the QA row. |
| `qi_compose_convection_row.py` | Composes the QI row (archived panels plus contours). |
| `bundle_support.py` | Path and font helpers. |
| `regenerate_qa.py` | Optional: reruns all QA FIRM3D stages. |
| `trace_colored_initial_conditions.py` | QA FIRM3D stage 1: six mirror-map histories. |
| `trace_broad_sample_trajectory.py` | QA FIRM3D stage 2: continuous orbit from (0.34, 0). |
| `restore_full_qa_section.py` | QA stage 3: oriented full-radius section. |
| `check_broad_section_geometry.py` | QA stage 4: mirror-root geometry check. |
| `compute_qa_simple_section.py` | QA stage 5: J∥ grid from field-line bounce integrals. |
| `inputs/qa_boozmn.nc` | QA magnetic field (booz_xform). |
| `inputs/qi_convection_threepanel.pdf` | Archived QI three-panel row, before contours. |
| `inputs/qi_fig9_contour_paths.json` | QI constant-J contour polylines in (η, s), with levels and launch point. |
| `qa_colored_initial_conditions/` | QA mirror histories `initial_00`–`05` (`.npz` + `.json`), `manifest.json`, and the continuous orbit `sample_continuous_initial_01`. |
| `qa_full_region/` | QA Poincaré section used in the figure. |
| `qa_Bcrit_5.040/` | QA J∥ grid (0.24 ≤ s ≤ 0.75, 48 × 128). |
| `qa_stronger_chaos/broad_section_geometry.json` | Result of QA stage 4. |
| `qi_upstream/` | QI FIRM3D run files, their output data, the plotting notebook, and the two scripts behind the QI contours: `qi_compute_jpar_desc.py` (DESC J∥ grid) and `qi_export_fig9_contour_paths.py` (contour lines). |
| `reference_outputs/` | The two PDFs as used in the revised manuscript. |
| `GENERATION_LOG.md` | Full provenance log. |
| `SHA256.json` | Checksums of all archived files. |

## Data conventions

**Mirror-map states.** `states` and `full_states` in the QA `.npz` files have columns `[s, chi, eta]`, where χ = θ_B and η = −2 ζ_B (nfp = 2).

**Continuous orbits.** `trajectory` arrays and the QI `.txt` file have columns `[t, s, theta_B, zeta_B, v_parallel]`, in seconds and SI units.

**QI Poincaré file.** `qi_full_data_convQI_Bc624.npz` has arrays `s_all`, `etas_all` and `t_all`, each of shape (343, 1001). Rows are the 343 trapped initial conditions; columns are the launch point plus 1000 mirror returns.

**QA J∥ grid.** The stored `J` is the one-way integral A = ∫ √(1 − B/Bcrit) dl, in metres. In terms of the closed integral, J∥ = ∮ v∥ dl = 2 v A at fixed speed v. Constant factors do not change the contours.

**QI contours.** These keep the normalization of their own computation. Do not compare J values between the two rows.
