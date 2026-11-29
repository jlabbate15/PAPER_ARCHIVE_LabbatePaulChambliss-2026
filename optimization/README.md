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

To get this version:

```bash
git clone git@github.com:jlabbate15/DESC_TrappedRes.git
cd DESC_TrappedRes
git checkout 4b77719dfa44ef26df29ba80b9c620ecb19faaf4
```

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

### Caveats

- **Uncommitted changes.** The `.dirty` suffix means the DESC working tree had
  uncommitted changes when the runs were made. Those changes are not recorded here, so
  commit `4b77719` may not reproduce the runs exactly.
- **Starting equilibrium.** The input file `wout_new_QA_aScaling_desc.h5` was saved by an
  earlier commit: `0+untagged.14382.g7f47c50.dirty`, which is commit
  `7f47c50352ac3971e15c2ab8d109d48fdbdcbbd3` (2026-03-15, "Fixing radial weighting.").
  This affects only where the starting point came from. The optimizations themselves ran
  on `4b77719`.
