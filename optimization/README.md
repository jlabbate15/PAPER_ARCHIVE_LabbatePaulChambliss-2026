# Optimization

Scripts, logs and outputs for the two QA optimizations in this paper: one with the
trapped-resonance (Δ_res) objective and one baseline without it.

| Directory | Run | Trapped-resonance weight | Final equilibrium |
|---|---|---|---|
| `optimization-scripts/scan60/` | scan60, job 2 (slurm array 55663317_2), finished 2026-07-07 | 10.0 | `final-equilibria/with-Delta_res/` |
| `optimization-scripts/scan62/` | scan62, job 1 (slurm array 55746105_1), run 2026-07-10 | 0.0 | `final-equilibria/without-Delta_res/` |

Both runs use `optimization-scripts/proximal_lsq_scan_run.py`, starting from
`optimization-scripts/wout_new_QA_aScaling_desc.h5`. The full arguments are in each
run's `config.json`, `manifest.json` and the header of its `slurm_*.out` log.

## DESC version

Both optimizations were run with **DESC_TrappedRes commit
`4b77719dfa44ef26df29ba80b9c620ecb19faaf4`**
(2026-07-06, "Remove duplicate CHANGELOG Performance Improvements section").

- Repository: `github.com/jlabbate15/DESC_TrappedRes`
- Branch: **`ejp-merge-master`**. The commit is also on `jpar-graze-flux`.
  It is **not** on `ejp` itself. It contains the whole of `ejp` (tip `e2638d7`, 2026-07-04)
  plus 171 more commits: a merge of upstream DESC `master`, style fixes, unit tests for
  `TrappedResonance`, and the removal of scratch files.

The DESC working tree had uncommitted changes when the runs were made. These changes
are recorded in [`desc_4b77719_scan60_changes.patch`](desc_4b77719_scan60_changes.patch);
see [Uncommitted changes](#uncommitted-changes-desc_4b77719_scan60_changespatch) below.

To get the DESC version used for the runs, check out the commit and apply the patch:

```bash
git clone git@github.com:jlabbate15/DESC_TrappedRes.git
cd DESC_TrappedRes
git checkout 4b77719dfa44ef26df29ba80b9c620ecb19faaf4
git apply /path/to/optimization/desc_4b77719_scan60_changes.patch
```

The patch applies cleanly to `4b77719`. Without it, `proximal_lsq_scan_run.py` fails on
import, because it needs `QuasisymmetryTwoTermNormalized`.

### How the commit was identified

DESC writes its version string into every `.h5` file it saves. All four final
equilibria contain the same version:

```
__version__ = "0+untagged.14561.g4b77719.dirty"
```

These four files are `optimization-scripts/scan60/final.h5`,
`optimization-scripts/scan62/final.h5`, `final-equilibria/with-Delta_res/final.h5` and
`final-equilibria/without-Delta_res/final.h5`. The `g4b77719` part is the abbreviated
commit hash.

To check this yourself:

```bash
h5dump final-equilibria/with-Delta_res/final.h5 | grep -A10 'DATASET "__version__"' | grep '(0)'
```

The `slurm_*.out` and `slurm_*.err` logs agree. They show that both runs imported DESC
from an editable install of DESC_TrappedRes.

### Uncommitted changes (`desc_4b77719_scan60_changes.patch`)

The `.dirty` suffix in the version string means the working tree had uncommitted
changes. The patch records them. It puts back two features that were removed from the
branch on 2026-07-06, shortly before `4b77719`, to tidy it for a pull request. The
optimizations still used both features.

1. **Four-point crossing stencil for trapped-resonance weighting**
   (`desc/compute/_trapped_resonance.py`). With `weight_method="linear"`, the weight
   depends on where Ω crosses the resonance between neighbouring ρ points. The patch
   finds that crossing location with a Catmull-Rom cubic Hermite interpolant on a
   4-point ρ stencil, refined by four Newton steps. Without the patch it is a 2-point
   linear (secant) estimate. The linear estimate is still used as the fallback wherever
   four consecutive valid points are not available. Which crossings are detected does
   not change. With the patch, this file is identical to commit `bad8c2e3f`. Commit
   `58ee02efa` had reverted that change.
2. **`QuasisymmetryTwoTermNormalized` objective** (`desc/objectives/_omnigenity.py`,
   exported in `desc/objectives/__init__.py`). It returns f_C / ψ_r, which removes the
   ψ_r ∝ ρ factor that makes `QuasisymmetryTwoTerm` weight the outer surfaces more
   heavily. Both runs use it (`qs_norm_psi_r: true`). With the patch, these files are
   identical to their state before commit `2ecb9810e`, which removed the objective.

The patch was saved from the working tree used for scan60. scan62 reports the same
version string (`g4b77719.dirty`) and also needs `QuasisymmetryTwoTermNormalized`, so it
very likely ran with the same changes. This has not been checked separately for scan62.

### Caveats

- **Starting equilibrium.** The input file `wout_new_QA_aScaling_desc.h5` was saved by an
  earlier commit: `0+untagged.14382.g7f47c50.dirty`, which is commit
  `7f47c50352ac3971e15c2ab8d109d48fdbdcbbd3` (2026-03-15, "Fixing radial weighting.").
  This affects only where the starting point came from. The optimizations themselves ran
  on `4b77719`.
