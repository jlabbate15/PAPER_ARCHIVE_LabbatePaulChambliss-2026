#!/usr/bin/env python3
"""Recompute the original Figure 11 radial scan, serially and with fresh processes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_RHOS = [10, 20, 30, 40, 55, 80, 110, 140]
BASE = dict(num_eta=25, num_transit=5, num_pitch=80, num_quad=24,
            knots_per_transit=50, p_max=5, q_max=5, weight_method="linear",
            res_range_min=-3, res_range_max=3,
            Delta_Omega=0.25, M=1, N=0, KE_frac=1, bt_filter_flag=True,
            fill_value=11, weight=1.0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_digest(root):
    h = hashlib.sha256()
    for p in sorted((root / "desc").rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(bytes.fromhex(digest(p)))
    return h.hexdigest()


def case_path(output, nrho, mode):
    return output / f"nrho_{nrho:03d}_{mode}.json"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(args):
    # The caller supplies an immutable DESC tree. No installed DESC is modified.
    sys.path.insert(0, str(args.source_root))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import numpy as np
    import desc
    from desc.objectives import ObjectiveFunction, TrappedResonance
    from desc.io import load
    import jax
    import resource

    if len(args.num_rho) != 1 or args.mode == "both":
        raise ValueError("A worker handles exactly one resolution and one mode")
    nrho = args.num_rho[0]
    eq = load(str(args.equilibrium))
    if not hasattr(eq, "compute"):
        eq = eq[-1]
    start = time.monotonic()
    tr = TrappedResonance(eq, num_rho=nrho,
                         stab_sacrifice=(args.mode == "stab"), **BASE)
    objective = ObjectiveFunction((tr,), deriv_mode="batched", jac_chunk_size=2)
    objective.build(verbose=0)
    residuals = np.abs(np.asarray(objective.compute_scaled(objective.x(eq))))
    if not np.isfinite(residuals).all():
        raise FloatingPointError("Nonfinite objective residual")
    record = dict(num_rho=nrho, mode=args.mode,
                  stab_sacrifice=(args.mode == "stab"), settings=BASE,
                  tr_max=float(residuals.max()),
                  tr_sum=float(residuals.mean()) * nrho,
                  elapsed_seconds=time.monotonic() - start,
                  residuals=residuals.tolist(),
                  equilibrium_sha256=digest(args.equilibrium),
                  source_tree_sha256=source_digest(args.source_root),
                  desc_module=str(Path(desc.__file__).resolve()),
                  desc_version=desc.__version__,
                  backend=jax.default_backend(),
                  devices=[str(x) for x in jax.devices()],
                  python=sys.version,
                  packages={p: importlib.metadata.version(p) for p in
                            ["jax", "jaxlib", "numpy", "scipy", "h5py"]},
                  peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                  (1024 * 1024 if sys.platform == "darwin" else 1024))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save(case_path(args.output_dir, nrho, args.mode), record)
    print(f"DONE nrho={nrho} {args.mode}: tr_max={record['tr_max']:.16g} "
          f"tr_sum={record['tr_sum']:.16g} "
          f"seconds={record['elapsed_seconds']:.1f} "
          f"peak_MiB={record['peak_rss_MiB']:.1f}", flush=True)


def parent(args):
    expected_source = source_digest(args.source_root)
    expected_eq = digest(args.equilibrium)
    modes = ["stab", "nostab"] if args.mode == "both" else [args.mode]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for nrho in args.num_rho:
        for mode in modes:
            path = case_path(args.output_dir, nrho, mode)
            if path.exists():
                old = json.loads(path.read_text())
                if (old["source_tree_sha256"] != expected_source or
                        old["equilibrium_sha256"] != expected_eq or old["settings"] != BASE):
                    raise RuntimeError(f"Cached case has a different source/input: {path}")
                print(f"REUSE nrho={nrho} {mode}", flush=True)
                continue
            print(f"START nrho={nrho} {mode}", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker",
                            "--num-rho", str(nrho), "--mode", mode,
                            "--source-root", str(args.source_root),
                            "--equilibrium", str(args.equilibrium),
                            "--output-dir", str(args.output_dir)], check=True)
    reference = json.loads(args.reference.read_text())
    results = {mode: {"num_rho": {"vals": [], "tr_max": [], "tr_sum": [], "t": []}}
               for mode in modes}
    comparisons = []
    for mode in modes:
        ref = reference[mode]["num_rho"]
        for nrho in args.num_rho:
            row = json.loads(case_path(args.output_dir, nrho, mode).read_text())
            out = results[mode]["num_rho"]
            out["vals"].append(nrho)
            for key in ["tr_max", "tr_sum"]:
                out[key].append(row[key])
                expected = ref[key][ref["vals"].index(nrho)]
                absolute_error = abs(row[key] - expected)
                relative_error = absolute_error / abs(expected) if expected else 0.0
                comparisons.append(dict(mode=mode, num_rho=nrho, quantity=key,
                                        recomputed=row[key], archived=expected,
                                        absolute_error=absolute_error,
                                        relative_error=relative_error,
                                        within_tolerance=absolute_error <=
                                        args.atol + args.rtol * abs(expected)))
            out["t"].append(row["elapsed_seconds"])
    save(args.output_dir / "tr_resolution_recomputed.json", results)
    summary = dict(reference_sha256=digest(args.reference),
                   equilibrium_sha256=expected_eq, source_tree_sha256=expected_source,
                   rtol=args.rtol, atol=args.atol,
                   all_match=all(x["within_tolerance"] for x in comparisons),
                   max_relative_error=max(x["relative_error"] for x in comparisons),
                   full_original_scan=(args.num_rho == DEFAULT_RHOS and args.mode == "both"),
                   comparisons=comparisons)
    save(args.output_dir / "comparison.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "comparisons"}, indent=2), flush=True)
    if not summary["all_match"]:
        raise SystemExit("Recomputed values differ from reference; inspect comparison.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-rho", nargs="+", type=int, default=DEFAULT_RHOS)
    p.add_argument("--mode", choices=["both", "stab", "nostab"], default="both")
    p.add_argument("--source-root", type=Path, default=ROOT / "vendor/DESC_TrappedRes_v14")
    p.add_argument("--equilibrium", type=Path, default=ROOT / "inputs/scan42_job038_final.h5")
    p.add_argument("--reference", type=Path, default=ROOT / "reference/tr_resolution_v14_num_rho.json")
    p.add_argument("--output-dir", type=Path, default=ROOT / "fresh_run")
    p.add_argument("--rtol", type=float, default=1e-8)
    p.add_argument("--atol", type=float, default=1e-12)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    for key in ["source_root", "equilibrium", "reference", "output_dir"]:
        setattr(args, key, getattr(args, key).resolve())
    worker(args) if args.worker else parent(args)


if __name__ == "__main__":
    main()
