#!/usr/bin/env python3
"""Check packaged file hashes and the archived-versus-recomputed numerical comparison."""
import hashlib
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--results", type=Path, default=ROOT / "recomputed")
args = p.parse_args()
manifest = json.loads((ROOT / "SHA256SUMS.json").read_text())
for name, expected in manifest.items():
    path = ROOT / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Hash mismatch: {name}")
comparison = json.loads((args.results / "comparison.json").read_text())
if not comparison["full_original_scan"] or not comparison["all_match"]:
    raise SystemExit("The bundled comparison does not verify the complete original scan")
print(f"Verified {len(manifest)} files and {len(comparison['comparisons'])} numerical comparisons.")
print(f"Maximum relative difference: {comparison['max_relative_error']:.6g}")
