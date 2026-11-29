"""Reproduce the original Figure 9b layout with the new section and GC orbit.

The three equal panel boxes, Times fonts, time colormap, and reference guides
follow the archived original plotting script. Initial-condition colors on
the section are retained from the preceding preview.
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter, FixedLocator
import numpy as np

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
ROOT = BASE/'qa_colored_initial_conditions'
OUT = BASE/'output/pdf'
SERIF, _FONT_PATH = figure_font()
FONT, TICK_FONT = 24, 22


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-stem', default='sample_continuous_trajectory')
    parser.add_argument('--output-stem', default='qa_broader_chaos_original_style')
    parser.add_argument('--no-initial-colors', action='store_true')
    parser.add_argument('--section-data', type=Path)
    parser.add_argument('--section-upper', type=float, default=.55)
    parser.add_argument('--full-region', action='store_true')
    parser.add_argument('--contour-window', type=float, nargs=2, metavar=('SMIN','SMAX'))
    parser.add_argument('--contour-color', default='black')
    parser.add_argument('--contour-alpha', type=float, default=1.)
    parser.add_argument('--contour-width', type=float, default=.75)
    parser.add_argument('--standalone-row', action='store_true',
                        help='Standalone row: 15 x 4 in page matching the QI row, s axis 0-1.1, '
                             'no s(t) ticks, and no caption text')
    args = parser.parse_args()
    if args.full_region:
        args.section_upper = 1.
    plt.rcParams.update({
        'font.family': SERIF, 'font.serif': [SERIF],
        'mathtext.fontset': 'custom', 'mathtext.rm': SERIF,
        'mathtext.it': f'{SERIF}:italic', 'mathtext.bf': f'{SERIF}:bold',
        'font.size': FONT, 'axes.labelsize': FONT,
        'xtick.labelsize': TICK_FONT, 'ytick.labelsize': TICK_FONT,
        'pdf.fonttype': 3,
    })
    manifest = json.loads((ROOT/'manifest.json').read_text())
    manifest['displayed_window'] = [0. if args.full_region else .24, args.section_upper]
    audit = json.loads((BASE/'qa_stronger_chaos/broad_section_geometry.json').read_text())
    if not args.full_region and not audit['numerical_fold_check_passed']:
        raise RuntimeError('The local section has not passed the fold check')
    sample_report = json.loads((ROOT/f'{args.sample_stem}.json').read_text())
    with np.load(ROOT/f'{args.sample_stem}.npz') as d:
        trajectory = d['trajectory'].copy()
        s0, eta0, chi0 = [float(d[key]) for key in ['s0', 'eta0', 'chi0']]
        bc = float(d['Bcrit'])
    # Use the same 8.2 ms displayed interval as the original figure. Keep the
    # longer cached trace available, but resolve individual bounces here.
    plotted_tmax = .0082
    trajectory = trajectory[trajectory[:, 0] <= plotted_tmax+1e-12]
    sample = next((row for row in manifest['trajectories']
                   if np.isclose(row['s0'],s0) and np.isclose(row['eta0'],eta0)),
                  dict(index=-1,color='#2ca02c'))
    sample_color = '#2ca02c' if args.no_initial_colors else sample['color']
    states, colors, legend = [], [], []
    for row in manifest['trajectories']:
        with np.load(ROOT/row['file']) as d:
            q = d['states'][1:].copy()
        states.append(q)
        colors.extend([row['color']]*len(q))
        label_eta = '0' if row['eta0']==0 else r'2\pi/3'
        is_sample = row['index']==sample['index']
        legend.append(Line2D([], [], ls='none', marker='*' if is_sample else 'o',
                             color=row['color'], markersize=13 if is_sample else 7,
                             markeredgecolor='black' if is_sample else row['color'],
                             markeredgewidth=.7 if is_sample else 0,
                             label=rf'$({row["s0"]:.2f},{label_eta})$'))
    states = np.concatenate(states)
    colors = np.array(colors)
    if args.section_data is not None:
        if not args.no_initial_colors:
            raise ValueError('A custom section currently requires the gray plotting option')
        with np.load(args.section_data) as d:
            states = d['states'][1:].copy()
        colors = np.full(len(states), '#4d4d4d')
    order = np.random.default_rng(2170).permutation(len(states))
    states, colors = states[order], colors[order]
    with np.load(BASE/'qa_Bcrit_5.040/simple_section.npz') as d:
        radial_grid = d['s'].copy()
        eta_grid = np.r_[d['eta'], 2*np.pi]
        action = np.c_[d['J'], d['J'][:, 0]]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4. if args.standalone_row else 4.8))
    # Match the archived 15 x 4 inch figure's physical panel sizes, adding
    # a strip below them for the initial-condition legend and window note.
    width = (.94-.07)/(3+2*.45)
    gap = .45*width
    bottom, height = .3333333333, .5666666667
    if args.standalone_row:
        # Same physical panel boxes as inputs/convection_threepanel.pdf
        # (1080 x 288 pt page, frames from y = 63.36 to 259.2 pt).
        bottom, height = 63.36/288, 195.84/288
    positions = []
    for i, a in enumerate(ax):
        x0 = .07+i*(width+gap)-(.05 if i else 0)
        pos = [x0, bottom, width, height]
        a.set_position(pos)
        positions.append(pos)

    ax[0].scatter(states[:, 2] % (2*np.pi), states[:, 0],
                  c='#4d4d4d' if args.no_initial_colors else colors,
                  s=1., alpha=.65 if args.no_initial_colors else .9,
                  edgecolors='none', rasterized=True, zorder=2)
    contour_min, contour_max = (args.contour_window if args.contour_window is not None else
                                [float(radial_grid[0]), min(float(radial_grid[-1]), args.section_upper)])
    if not radial_grid[0] <= contour_min < contour_max <= radial_grid[-1]:
        raise ValueError('Contour window must lie within the computed action grid')
    # Select levels independently of the Poincare axis limits. The grid-cell
    # margin matches the level selection used for the attached cropped plot.
    visible = action[(radial_grid >= contour_min-.01) & (radial_grid <= contour_max+.01)]
    levels = np.linspace(visible.min(), visible.max(), 14)[1:-1]
    curves = ax[0].contour(eta_grid, radial_grid, action, levels=levels,
                           colors=args.contour_color, linewidths=args.contour_width,
                           alpha=args.contour_alpha, zorder=4)
    curves.set_path_effects([pe.Stroke(linewidth=args.contour_width+.8, foreground='white'), pe.Normal()])
    curves.set_clip_path(Rectangle((0,contour_min), 2*np.pi, contour_max-contour_min,
                                   transform=ax[0].transData))
    ax[0].set_xlim(0, 2*np.pi)
    ax[0].set_ylim(*((0., 1.1) if args.standalone_row else manifest['displayed_window']))
    ax[0].set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
                     [r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
    # Keep the large star at the periodic boundary clear of the tick labels.
    tick_sets = ([[0., .5, 1.]] if args.full_region else
                 [[.25, .50, .75]] if args.section_upper>.6 else [[.25, .35, .45, .55], [.25, .40, .55]])
    ax[0].set_yticks(max(tick_sets, key=lambda ticks: min(abs(s0-tick) for tick in ticks)))
    ax[0].set_xlabel(r'$\eta$')
    ax[0].set_ylabel(r'$s$')

    t, s, chi = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]
    cmap = LinearSegmentedColormap.from_list('green_purple', ['#2ca02c', '#8b2fc9'])
    norm = plt.Normalize(t[0], t[-1])
    def colored_line(a, x, y):
        points = np.c_[x, y].reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        line = LineCollection(segments, cmap=cmap, norm=norm, linewidths=2., rasterized=True)
        line.set_array(t[:-1])
        a.add_collection(line)
        return line
    line = colored_line(ax[1], t, s)
    ax[1].set_xlim(t[0], t[-1])
    ax[1].set_ylim(0, 1.1)
    ax[1].set_xlabel('t [sec]')
    # The section is a radial zoom, so retain ticks on s(t) to make the
    # different vertical ranges explicit instead of hiding this axis.
    ax[1].set_yticks([] if args.standalone_row else [0, .5, 1.])
    ax[1].axhline(s0, color='black', ls=':', lw=3, zorder=1)
    ax[1].axhline(1., color='black', ls='--', lw=3, zorder=1)
    ax[1].xaxis.set_major_locator(FixedLocator([0, .005]))
    ax[1].ticklabel_format(style='sci', axis='x', scilimits=(-3, -3), useMathText=True)

    x, y = s*np.cos(chi), s*np.sin(chi)
    colored_line(ax[2], x, y)
    circle = np.linspace(0, 2*np.pi, 400)
    ax[2].plot(s0*np.cos(circle), s0*np.sin(circle), color='black', ls=':', lw=3, zorder=10)
    ax[2].plot(np.cos(circle), np.sin(circle), color='black', ls='--', lw=3, zorder=1)
    ax[2].set_xlabel(r'$s\cdot\cos(\chi)$')
    ax[2].set_ylabel(r'$s\cdot\sin(\chi)$', labelpad=0)
    ax[2].set_aspect('equal', adjustable='datalim')
    ax[2].set_xlim(-1.05, 1.05)
    ax[2].set_ylim(-1.1, 1.1)
    ax[2].set_xticks([-1, 0, 1])
    ax[2].set_yticks([-1, 0, 1])
    star = dict(marker='*', s=700, color=sample_color, edgecolors='black',
                linewidths=1., clip_on=False, zorder=11)
    ax[0].scatter(eta0, s0, **star)
    ax[1].scatter(t[0], s0, **star)
    ax[2].scatter(s0*np.cos(chi0), s0*np.sin(chi0), **star)

    right = positions[2]
    cax = fig.add_axes([right[0]+right[2]+.015, bottom, .02, height])
    cb = fig.colorbar(line, cax=cax)
    cb.set_label('t [sec]', fontsize=FONT, labelpad=15)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))
    cb.ax.yaxis.set_major_formatter(formatter)
    cb.set_ticks([0, .002, .004, .006, .008])
    cb.ax.yaxis.get_offset_text().set_position((1., 1.02))
    cb.ax.yaxis.get_offset_text().set_ha('left')
    for a in [*ax, cb.ax]:
        a.tick_params(labelsize=TICK_FONT)
        for axis in [a.xaxis, a.yaxis]:
            axis.get_offset_text().set_fontsize(TICK_FONT)
    # The gray variant uses the original green launch star and a plain sample
    # label; the continuous-trajectory panels still encode time with color.
    if args.standalone_row:
        pass
    elif args.no_initial_colors:
        rational_eta = Fraction(float(eta0/np.pi)).limit_denominator(16)
        if eta0 == 0:
            eta_text = '0'
        elif np.isclose(float(rational_eta)*np.pi, eta0):
            eta_text = rf'{rational_eta.numerator}\pi/{rational_eta.denominator}'
        else:
            eta_text = f'{eta0:.3g}'
        fig.text(.07, .135, rf'Sample orbit: $(s_0,\eta_0)=({s0:.2f},{eta_text})$.', fontsize=14)
    else:
        fig.text(.07, .135, r'$(s_0,\eta_0):$', fontsize=14)
        fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.17, .185),
                   ncol=6, fontsize=14, frameon=False, columnspacing=1.5,
                   handlelength=.8, handletextpad=.4)
    window_note = (rf'Full radial view; $J_\parallel$ contours shown only for ${contour_min:.2f}\leq s\leq{contour_max:.2f}$.'
                   if args.full_region else
                   rf'Full orbit remains in $0.24\leq s\leq {args.section_upper:.2f}$ for {sample_report["tmax_requested_s"]:g} s.'
                   if args.section_data is not None else 'Only the displayed section window is required to be fold-free.')
    if not args.standalone_row:
        fig.text(.07, .035,
                 rf'$B_{{\rm crit}}={bc:.2f}$ T. Black: constant $J_\parallel$. Star: sample orbit. '+window_note, fontsize=12)
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT/f'{args.output_stem}.pdf'
    png = BASE/f'{args.output_stem}.png'
    fig.savefig(pdf, dpi=300)
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = dict(
        style_reference='diffusion_threepanel.pdf; archived animate_diffusive_woutDres_opt.code.py, cell 9',
        original_physical_panel_size_inches=[15*width, 4.8*height],
        font=SERIF, labels_pt=FONT, ticks_pt=TICK_FONT,
        section_window=manifest['displayed_window'],
        section_crossings_per_initial_condition=None if args.full_region else len(states) if args.section_data is not None else 4096,
        section_total_crossings=len(states),
        custom_section_data=str(args.section_data) if args.section_data is not None else None,
        full_radial_view=args.full_region,
        contour_radial_window=[contour_min,contour_max], contour_levels=levels.tolist(),
        initial_condition_colors_preserved=not args.no_initial_colors,
        section_colors='Uniform gray (#4d4d4d)' if args.no_initial_colors else 'Fixed color per initial condition',
        sample_initial_condition=[s0, eta0],
        sample_star_color=sample_color, sample_trajectory=sample_report,
        plotted_trajectory_time_span_s=[float(t[0]), float(t[-1])],
        trajectory_time_colors=['#2ca02c', '#8b2fc9'],
        guides={'dotted': 's=s0', 'dashed': 's=1 (LCFS)'},
        note=(f'Full radial section, including the folded core; action contours are displayed only for {contour_min:.2f} <= s <= {contour_max:.2f}.'
              if args.full_region else
              'The full sample trajectory stays within the verified fold-free band over the stated numerical integration interval.'
              if args.section_data is not None else
              'The section is restricted to a fold-free window; the continuous trajectory panels show its full radial motion, including outside that window.'),
        pdf=str(pdf), png=str(png), overleaf_modified=False)
    report_name = 'original_style_plot_manifest' if args.output_stem=='qa_broader_chaos_original_style' else args.output_stem+'_manifest'
    (ROOT/f'{report_name}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Rendered {pdf}')


if __name__ == '__main__':
    main()
