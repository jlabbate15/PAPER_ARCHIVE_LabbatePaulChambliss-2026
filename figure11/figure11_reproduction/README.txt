FIGURE 11: NUMERICAL REPRODUCTION


**Update 12/08/2026**: This code computes Δ_res as 2 x (3.11), or twice the reported Δ_res in the published origin paper of Δ_res. 


This package contains the original equilibrium, reference values, a frozen DESC
source tree, explicit settings, a fresh numerical scan, plotting scripts, and
recorded environment versions. The complete fresh scan passed all 32 scalar
checks, with maximum relative difference 1.842697925e-09. Results are recorded in
recomputed/comparison.json and validation.json.

WHY THE PREVIOUS ARCHIVE WAS INSUFFICIENT

The paper archive includes v14 data but a later v15 calculation driver.
Figure 11 used num_eta=25 and p_max=q_max=5. The later driver uses 40 and 8.
The original v14 study also specifies delta_chi < 2.5*pi for the barely-trapped
filter, whereas the subsequent committed source uses 2*pi.

The supplied frozen source is DESC_TrappedRes commit
4b77719dfa44ef26df29ba80b9c620ecb19faaf4, with the one-line historical cutoff
restored by historical_v14_bt_cutoff.patch. It retains the two-point linear
crossing interpolation. This is the verified reproduction implementation;
4b77719 postdates the original July 2 run and is not claimed to have been its
original runtime commit. The patch is inferred from the original v14 figure's
explicit cutoff annotation, then checked by fresh numerical evaluation.

EQUILIBRIUM

inputs/scan42_job038_final.h5
Original run: scan_runs/iota_scan42/
job_038_nfp2_QA_AR3p5_iota0p6_stab_trw1p0_nt32_100it/final.h5
SHA256: c3a5ecab3e61920b75a98e1411ea2b044ccad69a4bceca12ec33d0aa68374665
The original run log records loading this equilibrium and saving the v14 data.

NUMERICAL SETTINGS

num_rho = 10, 20, 30, 40, 55, 80, 110, 140
rho grid = linspace(0,1,num_rho+1)[1:]; s=rho**2
num_eta = 25
p_max = q_max = 5
res_range_min = -3; res_range_max = 3
num_transit = 5; knots_per_transit = 50
num_pitch = 80; num_quad = 24
KE_frac = 1; M = 1; N = 0
weight_method = linear; Delta_Omega = 0.25
bt_filter_flag = True; cutoff = 2.5*pi
num_well = 1 (hard-coded in the frozen compute implementation)
field-line normalization uses the historical single-transit prescription
fill_value = 11; objective weight = 1
stab_sacrifice = True and False, each evaluated separately
ObjectiveFunction uses deriv_mode=batched and jac_chunk_size=2.

As in the original driver, the saved values are:
  residual = abs(ObjectiveFunction.compute_scaled(ObjectiveFunction.x(eq)))
  tr_max = residual.max()
  tr_sum = residual.mean() * num_rho
The blue plot uses nostab tr_sum, and green uses stab tr_sum.

QUICK VERIFICATION / PLOTTING

From the extracted package directory:
  python verify.py
  python plot.py

verify.py uses only the Python standard library. plot.py needs matplotlib and
uses the bundled fresh results by default and writes to plots/, preserving
the supplied output/pdf/ figures. It uses Times New Roman when
available and otherwise STIXGeneral; font substitution can change appearance.
The provided PDF and PNG preserve the original plotting style.

FRESH CALCULATION

Use Python 3.12 and the supplied requirements_cpu.lock, for example:
  python3.12 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements_cpu.lock
  FIG11_PYTHON="$PWD/.venv/bin/python" bash run_cpu.sh
  python plot.py --data fresh_run/tr_resolution_recomputed.json
  python verify.py --results fresh_run

The source tree is imported directly by recompute.py; installing a separate
DESC checkout is unnecessary. Calculations run serially in fresh subprocesses
so JAX compilation memory is released between radial resolutions. The default
fresh_run directory is distinct from the bundled verified recomputed results.
Reusing a previously completed case is allowed only when the source, input
hashes, and settings match, and is explicitly logged as REUSE.

PERLMUTTER

Activate the desired Python environment, or set FIG11_PYTHON to its executable:
  sbatch --export=ALL,FIG11_PYTHON=/absolute/path/to/python submit_perlmutter.sh

Set the Slurm account (YOUR_NERSC_PROJECT placeholder) before submitting. The tested allocation requests 8 CPU cores,
24 GB RAM, and serial cases. Both JAX and jaxlib are 0.6.2; the exact dependency
versions used in the successful calculation are recorded in environment.json
and requirements_cpu.lock. Existing GPU plugins in the Perlmutter environment
may emit CUDA discovery messages on CPU nodes; the recorded numerical backend
for these runs is CPU.

CONTENTS

recompute.py / run_cpu.sh / submit_perlmutter.sh: numerical calculation
plot.py: portable Figure 11 plotter
verify.py: file-integrity and numerical-comparison verification
inputs/: original equilibrium
vendor/DESC_TrappedRes_v14/: frozen source, license, and build metadata
historical_v14_bt_cutoff.patch: complete change relative to the base source
reference/: original numerical data, original figure, and archived drivers
recomputed/: independently computed cases and comparison against the reference
run_records/: original and reproduction execution logs
source_provenance.json / environment.json: provenance and environment
SHA256SUMS.json: hashes of every packaged file

VERIFICATION RESULTS

All 16 scan points were independently recomputed from the equilibrium.
All 32 tr_max/tr_sum comparisons passed rtol=1e-8, atol=1e-12.
Maximum relative difference: 1.84269792499e-09.
Peak worker memory: 14053.8 MiB.
The final rendered PDF differs from the original in 0 pixels at width1400.
Both Slurm runs completed successfully with ExitCode 0:0.
The calculation and submission scripts are byte-identical to their executed copies.

REDACTION NOTE

For distribution, machine-specific information was removed after the runs:
the Slurm project number (now YOUR_NERSC_PROJECT, in both submit scripts) and
absolute paths in recomputed/nrho_*.json and run_records/*.err (now <bundle>/
and <python-env>/). No numerical value, setting, or source file was changed.
