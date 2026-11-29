# Trapped-particle island width benchmarks: DESC `TrappedResonance` vs. FIRM3D Poincaré maps

This archive holds two figures and everything needed to regenerate them:

| Figure | Equilibrium | E / 3.5 MeV | 1/λ = B_crit | Resonance (FIRM3D p/q ↔ DESC p/q) |
|---|---|---|---|---|
| `precise_QA/compare_island_width_QA_E0.0178_B5.6_p_-1_q7.pdf` | precise QA | 0.0178 | 5.6 T | 1/7 ↔ −1/7 |
| `precise_QH/compare_island_width_QH_E1_B5.6_p_-1_q7.pdf` | precise QH | 1 | 5.6 T | 1/7 ↔ −1/7 |

Each figure overlays a FIRM3D trapped-particle Poincaré map (s vs. η) with three dashed lines from DESC: the resonance location s_res and the island edges s_res ± Δs/2. Both figures use alpha particles. DESC's Ω has the opposite sign to FIRM3D's ι_b, so FIRM3D's 1/7 is labelled −1/7 in DESC.

Log compiled 2026-11-28 from file timestamps, Slurm logs, the `args` stored in each FIRM3D `.npz`, and git state.

---

## Layout

```
common/
  run_map.py                          FIRM3D driver (current version, edited 2026-11-27; used for QH)
  run_map_2026-11-21.py               the earlier version (last saved 2026-11-21 20:32), see "QA: run_map.py version"
  env.sh                              runtime environment (conda env firm3d_revisions)
  firm3d_poincare_local_changes.diff  uncommitted edits to firm3d/src/.../poincare.py (plotting only)
  scale_vmec_input.py                 VMEC rescaling to ARIES-CS size/field (as provided), see "Equilibrium scaling"
  check_scaling.py, check_scaling_output.txt   test of that scaling against the equilibria used
precise_QA/
  compare_island_width_QA_E0.0178_B5.6_p_-1_q7.pdf      FIGURE
  desc/   notebook, DESC result .npz, DESC equilibrium .h5, notebook generator + template, Slurm script
  firm3d/ FIRM3D Poincaré output .npz, Slurm script, booz_xform input
  logs/   Slurm/nbconvert logs
  equilibrium_unscaled/   unscaled precise QA (wout_precise_QA_desc.nc, precise_QA_output.h5), see "Equilibrium files"
precise_QH/
  compare_island_width_QH_E1_B5.6_p_-1_q7.pdf           FIGURE
  desc/  firm3d/  logs/   (same layout)
  equilibrium_unscaled/   unscaled precise QH (wout_precise_QH_output.nc, precise_QH_output.h5)
SHA256SUMS
```

## Software

| Component | Version |
|---|---|
| DESC | fork `DESC_TrappedRes`, branch `ejp`, commit `e2638d76c449c6865db3365806af9e73499111e5` (2026-07-04); editable install. There are no uncommitted edits under `desc/`; `pip` reports `.dirty` only because of untracked files and a deleted test notebook. |
| FIRM3D | `ColumbiaStellaratorTheory/firm3d`, branch `master`, commit `ae063c1dab483e6794a2f7da1f8b1026fff002e4` (2026-10-31; merge of PR #67 into `master`), editable install, plus the local edits in `common/firm3d_poincare_local_changes.diff`. Those edits only add `rasterized=True`, an optional `save_points` argument to the plot routine, and a comment. They do not change the orbits. |
| Python stack | Python 3.13.18, numpy 2.2.6, jax 0.6.2 (CPU), scipy 1.15.3, matplotlib 3.10.5; conda env `firm3d_revisions` |
| Machine | NERSC Perlmutter CPU nodes. The archived Slurm scripts have the allocation (`#SBATCH -A`) line removed; add your own account to run them. |

## Common DESC settings (both cases)

`TrappedResonance(eq, num_rho=30, num_eta=30, M=1, N=helicity_N, pitch_invs=[B_crit], num_well=1, num_transit=6, knots_per_transit=40, num_quad=20, KE_frac=E, q_max=10)`
QA uses N = 0 (the class default). QH uses N = 1. The result dictionary `val` (from `obj.compute(eq.params_dict)`) was saved with `np.savez(desc_out, val=val)`. Load it with `np.load(..., allow_pickle=True)['val'][()]`.

---

## precise_QA — `compare_island_width_QA_E0.0178_B5.6_p_-1_q7.pdf`

**Inputs**
- DESC equilibrium: `desc/desc_eq6_wout_precise_QA.h5` (2026-11-20)
- FIRM3D field: `firm3d/boozmn6_wout_precise_QA.nc` (booz_xform of the precise QA equilibrium)

**Step 1: FIRM3D Poincaré map** → `firm3d/QA_E0.0178_B5.6_scan_s0.23-0.42.npz`
Slurm job 61806687, 2026-11-22 15:52. 256 MPI ranks on 1 node. 240/240 trajectories survived (76 s).
```
sbatch --export=ALL,E=0.0178,B=5.6,SMIN=0.23,SMAX=0.42,TMAX=1e-2 qa_zoom_param.slurm
# runs:
srun -n 256 python -u run_map.py --eq qa --E 0.0178 --Bcrit 5.6 --mode scan \
     --smin 0.23 --smax 0.42 --ns 120 --neta 2 --Nmaps 1500 --tmax 1e-2 --tag s0.23-0.42
```
These arguments are recorded in the `.npz` (`args` key): resolution=48, tol=1e-8, chaos detection off (scan mode), η seeds {0, π}, helicity (M, N) = (1, 0).

**Step 2: DESC computation** → `desc/desc_QA_E0.0178_Bcrit_5.6_p-1q7.npz`
1. Generate the notebook from the template `compare_island_width_QA_E1_B6.2_q4.ipynb`:
   `python make_qa_notebook_param.py --E 0.0178 --B 5.6 --p 1 --q 7 --smin 0.23 --smax 0.42`
2. Execute it on a compute node. Slurm job 61805527, 2026-11-22 15:41, `logs/nb_..._61805527.log`:
   `sbatch --export=ALL,NBS="compare_island_width_QA_E0.0178_B5.6_q7.ipynb" run_notebooks.slurm`
   This run built and computed `TrappedResonance` and saved the `.npz`.

**Step 3: Figure**
1. Regenerate the notebook with `--load_desc`. The DESC build/compute cells become comments and the result loads from the `.npz`. Execute it on a login node (2026-11-22 15:59, `logs/nb_login_...log`).
2. Edit the final plotting cells (cells 9 and 10) by hand and re-run them interactively. The PDF was written 2026-11-22 16:39 and the notebook saved at 16:40, so the archived notebook and its outputs match the PDF. Hand-set values: `offset = 0.001` (the DESC lines are shifted up by 0.001 in s, for display only), `thin = 2`, `keep_band = (0.385, 0.395)`, `ylim = [0.37, 0.41]`.
   Cell 9 writes `compare_island_width_QA_E0.0178_B5.6_p_-1_q7.pdf`. It plots every second seed level plus all orbits whose mean s falls in `keep_band`, with both η seeds.
3. The DESC values used (s_res, Δs for −1/7) are printed in cell 6 and shown in the plot titles of the saved notebook.

**QA: run_map.py version.** `run_map.py` has no git history (`island_search/` is untracked), and it was edited again on 2026-11-27, after this run. The last saved version before this run is `common/run_map_2026-11-21.py`, recovered from the Claude Code edit history. It differs from the current `run_map.py` only in how the helicity N is set. The old file hard-codes N = 0. The new file sets `N = -nfp if --eq qh else 0`. For `--eq qa` both give N = 0, so the current `run_map.py` reproduces this run.

---

## precise_QH — `compare_island_width_QH_E1_B5.6_p_-1_q7.pdf`

**Inputs**
- DESC equilibrium: `desc/desc_eq2_wout_precise_QH.h5` (2026-11-20)
- FIRM3D field: `firm3d/boozmn_wout_precise_QH.nc`

**Step 1: FIRM3D Poincaré map** → `firm3d/E1_B5.6_target_q7_hN.npz` (plus quick-look `E1_B5.6_target_q7_hN.png` from `plot_target.py`)
Slurm job 62129279, 2026-11-27 20:24. 256 ranks on 1 node. 256/256 trajectories survived (201 s).
```
sbatch --export=ALL,E=1.0,B=5.6,SMIN=0.20,SMAX=0.26,TAG=q7_hN,NMAPS=3000 target.slurm
# runs:
srun -n 256 python -u run_map.py --E 1.0 --Bcrit 5.6 --mode target \
     --smin 0.2 --smax 0.26 --ns 64 --neta 4 --Nmaps 3000 --tag q7_hN
```
These arguments are recorded in the `.npz`: eq=qh, tmax=1e-2, resolution=48, tol=1e-8, chaos detection on (target mode).
This run used the current `common/run_map.py`, with helicity (M, N) = (1, −nfp) = (1, −4), so χ = θ + 4ζ is the helical angle of |B|. With that choice, every η seed starts on the same bounce tip, which means the same Poincaré section. An earlier run, `E1_B5.6_target_q7.npz` from 2026-11-21 with N = 0, was superseded and is **not** used.

**Step 2: DESC computation** → `desc/desc_E1_Bcrit_5.6_p-1q7.npz`
Notebook `compare_island_width_E1_B5.6_q7.ipynb`, generated from the template `compare_island_width_E1_B5.6.ipynb` by `make_compare_notebook.py`. Executed with `run_notebooks.slurm`: Slurm job 61757031, 2026-11-21 16:31, `logs/nb_..._61757031.log`. That run saved the `.npz`.

**Step 3: Figure**
On 2026-11-27, after the FIRM3D rerun, the notebook was edited by hand: `firm3d_npz` now points to `E1_B5.6_target_q7_hN.npz`, `np.savez` is commented out, and the figure cell (cell 10) was added. Then it was re-run interactively. The PDF was written at 20:33:10 and the notebook saved at 20:33:31. Cells 3–5 (DESC build/compute) are still in the notebook, but cell 6 overwrites `val` with the saved `.npz`, so the plotted numbers come from Step 2.
Figure settings: `offset = -0.005` (the DESC lines are shifted down by 0.005 in s to compare widths; the offset between centres is treated separately), `band_lw = 4`, `ylim = (0.20, 0.25)`, all seeds plotted.

**Filename note.** The original notebook's cell 10 saved the figure as `compare_island_width_QA_E1_B5.6_p_-1_q7.pdf`, with "QA" in the name, although the figure is the precise QH case; the file was then renamed to `..._QH_...pdf` by hand. In this archived copy, that `savefig` filename was changed to `compare_island_width_QH_E1_B5.6_p_{pp}_q{qq}.pdf` on 2026-11-28, so re-running the notebook writes the archived filename. No other part of the notebook was changed, and the stored cell outputs are those of the 2026-11-27 run.

---

## Reproducing

1. Install DESC and FIRM3D at the commits above. Apply `common/firm3d_poincare_local_changes.diff` (optional, since it only affects plotting).
2. FIRM3D: put `run_map.py` in a directory with `../../inputs/boozmn*.nc` next to it, or pass `--boozmn <file>`. Then run the `srun` lines above. `run_map.py` uses MPI, but any number of ranks gives the same orbits.
3. DESC/figures: the notebooks load the equilibrium and the DESC `.npz` by relative path, so run them from their `desc/` folder. `firm3d_npz` is an absolute Perlmutter path; change it to `../firm3d/<file>.npz`.

## Equilibrium scaling (ARIES-CS size and field)

**Origin of the equilibria.** The unscaled precise QA and precise QH equilibria are those of M. Landreman and E. Paul, "Magnetic fields with precise quasisymmetry for plasma confinement," *Phys. Rev. Lett.* **128**, 035001 (2022), doi:10.1103/PhysRevLett.128.035001. Cite that paper for the equilibria. Both the unscaled versions and the rescaled versions actually used are included here (see "Equilibrium files" below).

The precise QA and QH equilibria are published at roughly unit size and field (a ≈ 0.17 / 0.12 m, ⟨B⟩ ≈ 1 T). The versions used here were rescaled to ARIES-CS size and field strength before the DESC and FIRM3D runs. The scaling was most likely done with `common/scale_vmec_input.py`, which is archived as the author provided it. That script rescales the VMEC boundary by L and `phiedge` by L²·(B_t/⟨B⟩), then re-runs VMEC. Both equilibria have zero pressure and zero net current, so this gives exactly the same equilibrium enlarged by L, with |B| multiplied by B_t/⟨B⟩. The script was not run for this archive because no VMEC build was available. `common/check_scaling.py` (output in `common/check_scaling_output.txt`) instead applies the same rescaling directly to the unscaled equilibria in DESC, then measures the files that were actually used:

| | V [m³] | a [m] | √⟨B²⟩ (VMEC `volavgB`) [T] | Φ_edge [Wb] |
|---|---|---|---|---|
| ARIES-CS targets | 444.386 | 1.70442 | 5.86461 | |
| QA, used (`boozmn6_…`, `desc_eq6_…`) | 586.43 | 1.70443 | 5.86461 | 50.482 |
| QA, `scale_vmec_input.py` as written | 444.39 | 1.5539 | 5.86461 | 41.94 |
| QH, used (`boozmn_…`, `desc_eq2_…`) | 781.91 | 1.70443 | 5.86461 | 41.864 |
| QH, `scale_vmec_input.py` as written | 444.39 | 1.4118 | 5.86461 | 30.46 |

Findings:
- **The rescaling works.** The rescaled equilibria hit the volume and field targets exactly, and their normalized force error is unchanged.
- **The field was scaled as in the script.** In both used equilibria, √⟨B²⟩ = B_t to 5 digits.
- **The length was scaled differently from the script.** The used equilibria match the ARIES-CS minor radius a = 1.70442 m, not the ARIES-CS volume. V/V_t is 1.32 for QA and 1.76 for QH, while a/a_t = 1.00000 for both. The production run therefore used L = a_t / `Aminor_p` instead of (V_t/V)^(1/3). Neither archived figure depends on which convention is called "ARIES-CS size", but anyone reproducing the figures must use the minor-radius version.
- The FIRM3D `boozmn` files and the DESC `.h5` files agree with each other in V, a, ⟨|B|⟩ and Φ_edge to the digits shown, so both codes used the same scaled equilibrium.
- `equilibrium_unscaled/wout_precise_QA_desc.nc` and `equilibrium_unscaled/wout_precise_QH_output.nc` are not the exact VMEC parents of the scaled files. The parents used ns = 201, and their ι profiles differ slightly. Neither parent nor its scaled VMEC input is archived, which is why Φ_edge in the "as written" rows differs from the used value beyond the change in L.
- `scale_vmec_input.py` as written ends with `np.savefile`, which does not exist in numpy. The rescaled `wout` is the file written by the second `vmec.run()`.

## Equilibrium files

These files let you check a rescaled equilibrium of your own against the ones used here:

| | Unscaled (Landreman & Paul 2022 size, ⟨B⟩ ≈ 1 T) | Scaled, used by DESC | Scaled, used by FIRM3D |
|---|---|---|---|
| precise QA | `precise_QA/equilibrium_unscaled/wout_precise_QA_desc.nc` (VMEC format), `precise_QA/equilibrium_unscaled/precise_QA_output.h5` (DESC) | `precise_QA/desc/desc_eq6_wout_precise_QA.h5` | `precise_QA/firm3d/boozmn6_wout_precise_QA.nc` |
| precise QH | `precise_QH/equilibrium_unscaled/wout_precise_QH_output.nc` (VMEC format), `precise_QH/equilibrium_unscaled/precise_QH_output.h5` (DESC) | `precise_QH/desc/desc_eq2_wout_precise_QH.h5` | `precise_QH/firm3d/boozmn_wout_precise_QH.nc` |

- **Unscaled files.** Each `precise_Q*_output.h5` is a DESC `EquilibriaFamily` of 9 solutions; use the last one (`desc.io.load(f)[-1]`, L = M = N = 8). Each `wout_*.nc` next to it is a VMEC-format export of that last solution, made 2026-11-20 at the same time as the `.h5`. The two agree in V, a and ι to 5 digits, and in ⟨|B|⟩ to 3×10⁻⁵ relative (QA: V = 0.60032 m³, a = 0.17178 m, `volavgB` = 0.99551 T, Φ_edge = 0.0870 Wb; QH: V = 0.30193 m³, a = 0.12412 m, `volavgB` = 0.99635 T, Φ_edge = 0.0400 Wb).
- **Scaled files.** Their V, a, √⟨B²⟩ and Φ_edge are in the table under "Equilibrium scaling".
- **How to match.** Rescale an unscaled file with L = 1.70442 m / a and b = 5.86461234641553 T / `volavgB`, i.e. multiply every length by L and Φ_edge by L²·b. The result should reproduce the scaled a and √⟨B²⟩ to 5 digits, and V to about 1.5×10⁻⁵ relative (QA: 586.423 vs 586.430 m³; QH: 781.896 vs 781.907 m³). It will not reproduce Φ_edge or ι exactly, because these unscaled files are not the exact parents of the scaled ones (see "Equilibrium scaling"). `common/check_scaling.py` does this with the archived unscaled files.

## Not recorded

- The exact unscaled VMEC inputs (ns = 201) that were rescaled, the scaled VMEC `wout` files, and the commands that ran `booz_xform` (FIRM3D input) and loaded the scaled `wout` into DESC (`desc_eq6_…`, `desc_eq2_…`). No script for these steps was found in the working directories.
