"""QI row of Figure 9: the archived three-panel QI PDF plus the action contours.

The QI Poincare section, s(t) and poloidal panels are taken unchanged from
inputs/qi_convection_threepanel.pdf (made by qi_upstream/qi_animate_convective.ipynb).
This script draws the archived constant-J contour polylines
(inputs/qi_fig9_contour_paths.json) over the Poincare panel, clipped to its frame,
redraws the launch star on top, and writes the result as one PDF page.

This is the convection-only path of the bundle's
qi_compose_complete_convection_diffusion.py, with the drawing code unchanged.
"""
import argparse
import io
import json
import math

from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from bundle_support import PACKAGE_ROOT, data_root

BASE = data_root()
SOURCE = PACKAGE_ROOT/'inputs'
OUT = BASE/'output/pdf'


def add_convective_action_contours(color=(0, 0, 0), alpha=1., width=.75):
    page = PdfReader(SOURCE/'qi_convection_threepanel.pdf').pages[0]
    curves = json.loads((SOURCE/'qi_fig9_contour_paths.json').read_text())['fig9_convection']
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=(1080, 288))
    # Frame of the Poincare panel in the source PDF, in points:
    # eta in [0, 2*pi] maps to x0..x1 and s in [0, 1.1] maps to y0..y1.
    x0, y0, x1, y1 = 75.6, 63.36, 316.523077, 259.2
    c.saveState()
    clip = c.beginPath()
    clip.rect(x0, y0, x1-x0, y1-y0)
    c.clipPath(clip, stroke=0, fill=0)
    c.setLineCap(1)
    c.setLineJoin(1)
    for curve in curves['paths']:
        points = curve['points']
        path = c.beginPath()
        for i, (eta, s) in enumerate(points):
            x = x0 + eta/(2*math.pi)*(x1-x0)
            y = y0 + s/1.1*(y1-y0)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        c.setStrokeColorRGB(1, 1, 1)
        c.setStrokeAlpha(alpha)
        c.setLineWidth(width+.8)
        c.drawPath(path)
        c.setStrokeColorRGB(*color)
        c.setLineWidth(width)
        c.drawPath(path)
        c.setStrokeAlpha(1)
    c.restoreState()
    # Redraw the initial star in front of the contours, with the original color.
    eta, s = curves['star']
    sx = x0 + eta/(2*math.pi)*(x1-x0)
    sy = y0 + s/1.1*(y1-y0)
    star = c.beginPath()
    for i in range(10):
        angle = math.pi/2+i*math.pi/5
        radius = 13 if i % 2 == 0 else 5.5
        x, y = sx+radius*math.cos(angle), sy+radius*math.sin(angle)
        if i == 0:
            star.moveTo(x, y)
        else:
            star.lineTo(x, y)
    star.close()
    c.setFillColorRGB(44/255, 160/255, 44/255)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(1)
    c.drawPath(star, fill=1, stroke=1)
    c.save()
    page.merge_page(PdfReader(buffer).pages[0])
    return page, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-stem', default='qi_convection_threepanel_revisions')
    parser.add_argument('--contour-color', default='#000000', help='Hex color of the QI action contours')
    parser.add_argument('--contour-alpha', type=float, default=1.)
    parser.add_argument('--contour-width', type=float, default=.75)
    args = parser.parse_args()
    rgb = tuple(int(args.contour_color.lstrip('#')[i:i+2], 16)/255 for i in (0, 2, 4))
    page, curves = add_convective_action_contours(color=rgb, alpha=args.contour_alpha,
                                                  width=args.contour_width)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = OUT/f'{args.output_stem}.pdf'
    writer = PdfWriter()
    writer.add_page(page)
    with filename.open('wb') as stream:
        writer.write(stream)
    report = dict(
        convection_source='inputs/qi_convection_threepanel.pdf',
        convection_Bcrit_T=6.24, convection_initial_condition_s_eta=[curves['star'][1], curves['star'][0]],
        convection_action_contours='inputs/qi_fig9_contour_paths.json',
        convection_action_mirror_branch=curves['mirror_branch'],
        contour_style=dict(color=args.contour_color, alpha=args.contour_alpha, width_pt=args.contour_width),
        note='Standalone QI row: archived three-panel PDF plus archived action contours; no row title.',
        output=f'output/pdf/{filename.name}')
    (OUT/f'{args.output_stem}_provenance.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Created {filename}')


if __name__ == '__main__':
    main()
