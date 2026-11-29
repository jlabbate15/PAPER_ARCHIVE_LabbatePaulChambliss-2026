# Figure 14 — max |f_QS| / B0³ vs ρ, with and without Δ_res

`plot_fC_overlay.ipynb` plots the two-term quasisymmetry metric `f_C`
(helicity (M, N) = (1, 0)) against ρ for two equilibria:

- **With Δ_res**: optimized with the trapped-resonance objective (scan60)
- **Without Δ_res**: baseline without that objective (scan62)

At each of 20 ρ surfaces (0.05 to 1.0), the notebook takes max |f_C| over (θ, ζ)
and normalizes it by B0³, where B0 = ⟨|B|√g⟩ / ⟨√g⟩ (the volume average
`desc.plotting.plot_qs_error` uses).

## Code version

Use DESC from the **DESC_TrappedRes** fork:

| | |
|---|---|
| Repository | `git@github.com:jlabbate15/DESC_TrappedRes.git` |
| Branch | `ejp` |
| Commit | `e2638d76c449c6865db3365806af9e73499111e5` ("Update to example notebooks.", 2026-07-04) |

```bash
git clone git@github.com:jlabbate15/DESC_TrappedRes.git
cd DESC_TrappedRes
git checkout e2638d76c449c6865db3365806af9e73499111e5   # on branch ejp
pip install -e .
```

The figure was reproduced on 2026-11-29 with Python 3.12.12, JAX 0.6.2 (CPU),
NumPy 1.26.4 and Matplotlib 3.10.5.

## Input equilibria

Both equilibria are in this archive under `optimization/final-equilibria/`. The
notebook's `RUNS` list still loads `../scan60/final.h5` and `../scan62/final.h5`,
so point it at these files before running:

| Curve | File (relative to the archive root) | md5 |
|---|---|---|
| With Δ_res (scan60) | `optimization/final-equilibria/with-Delta_res/final.h5` | `333fa592b040d2a07e56376faf45d102` |
| Without Δ_res (scan62) | `optimization/final-equilibria/without-Delta_res/final.h5` | `6338efc35b30371d8230a0ce6da7f0fb` |

From this directory, those paths are `../optimization/final-equilibria/with-Delta_res/final.h5`
and `../optimization/final-equilibria/without-Delta_res/final.h5`.

## Output

The notebook writes `forpaper/fC_max_desc_norm_vs_rho_overlay.pdf`. Create the
`forpaper/` directory first. Expected values:

| | B0 [T] | ρ = 0.05 | ρ = 1.0 |
|---|---|---|---|
| With Δ_res | 5.2197 | 1.0807e-02 | 5.6457e-02 |
| Without Δ_res | 5.3088 | 6.2939e-03 | 8.3459e-02 |

The curves cross near ρ ≈ 0.15.

The paper figure uses the Times New Roman font. If that font is not installed,
Matplotlib falls back to DejaVu Sans. The data stay the same, but the y-axis
label may be clipped at the left margin.
