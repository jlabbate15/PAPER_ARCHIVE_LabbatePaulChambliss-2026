#!/usr/bin/env python3
"""Build the two rows of Figure 9 as separate PDFs from the archived data.

Outputs, in output/pdf/:
  qi_convection_threepanel_revisions.pdf  QI row (Bcrit = 6.24 T) with action contours.
  diffusion_threepanel_revisions.pdf      QA row (Bcrit = 5.04 T): full radial section
                                          with J-parallel contours for 0.24 <= s <= 0.55.
Reference copies of both are in reference_outputs/.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# J-parallel contour style, chosen to stand apart from the gray Poincare
# points and from the green-to-purple time coloring in columns 2 and 3.
CONTOUR = ['--contour-color', '#e66100', '--contour-alpha', '.9', '--contour-width', '1.1']


def verify_files():
    hashes = json.loads((ROOT/'SHA256.json').read_text())
    for name, expected in hashes.items():
        digest = hashlib.sha256()
        with (ROOT/name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(f'File differs from the archived version: {name}')
    print(f'Verified {len(hashes)} archived files.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT,
                        help='QA dataset directory, e.g. one written by regenerate_qa.py')
    parser.add_argument('--skip-checksums', action='store_true',
                        help='Use after intentionally editing archived files')
    args = parser.parse_args()
    if not args.skip_checksums:
        verify_files()
    work = args.data_dir.expanduser().resolve()
    env = os.environ.copy()
    env['FIGURE_WORK_DIR'] = str(work)
    env['MPLCONFIGDIR'] = str(work/'.cache/matplotlib')
    env['XDG_CACHE_HOME'] = str(work/'.cache')

    def run(script, *arguments):
        subprocess.run([sys.executable, str(ROOT/script), *map(str, arguments)],
                       cwd=work, env=env, check=True)

    run('plot_original_style_broad_section.py',
        '--sample-stem', 'sample_continuous_initial_01', '--output-stem', 'diffusion_threepanel_revisions',
        '--no-initial-colors', '--section-data', work/'qa_full_region/previous_orbits_full_section.npz',
        '--full-region', '--contour-window', '.24', '.55', '--standalone-row', *CONTOUR)
    run('qi_compose_convection_row.py', '--output-stem', 'qi_convection_threepanel_revisions', *CONTOUR)
    print(f'Figures: {work/"output/pdf"}', flush=True)


if __name__ == '__main__':
    main()
