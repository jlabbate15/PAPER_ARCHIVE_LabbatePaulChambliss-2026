#!/usr/bin/env python3
"""Optional serial regeneration of the QA inputs using an installed FIRM3D."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--firm-python', default=sys.executable,
                        help='Python interpreter in the environment with FIRM3D installed')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'regenerated_inputs')
    args = parser.parse_args()
    work = args.output_dir.expanduser().resolve()
    if work == ROOT:
        raise ValueError('Choose a separate output directory to preserve the archived inputs')
    work.mkdir(parents=True, exist_ok=True)
    (work/'qa_stronger_chaos').mkdir(exist_ok=True)
    env = os.environ.copy()
    env['FIGURE_WORK_DIR'] = str(work)
    env['MPLCONFIGDIR'] = str(work/'.cache/matplotlib')
    env['XDG_CACHE_HOME'] = str(work/'.cache')
    env['OMPI_MCA_btl'] = 'self,vader'
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        env[name] = '1'
    steps = [
        ('trace_colored_initial_conditions.py', []),
        ('trace_broad_sample_trajectory.py', ['--initial-index','1','--tmax','.0082',
                                               '--output-stem','sample_continuous_initial_01']),
        ('restore_full_qa_section.py', []),
        ('check_broad_section_geometry.py', []),
        ('compute_qa_simple_section.py', ['--bcrit','5.04','--smin','.24','--smax','.75',
                                          '--ns','48','--neta','128']),
    ]
    for script, options in steps:
        print(f'Running {script} serially...', flush=True)
        subprocess.run([args.firm_python, str(ROOT/script), *options],
                       cwd=work, env=env, check=True)
    print('Regenerated QA dataset:', work)
    print('Replot with:', sys.executable, ROOT/'make_figure9_rows.py', '--data-dir', work)


if __name__ == '__main__':
    main()
