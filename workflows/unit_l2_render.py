"""Render only the configured eight panels, isolated from paper/ and live previews."""
import json
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unit_l2_tables import COLUMNS, OUT, ROOT, file_digest, load_config, read
from embedding_analysis.config import merge
from embedding_analysis.publication.figures import build_figure, selected_performance, selected_samples
from embedding_analysis.publication.render import render_panel

CONFIG = ROOT/'configs/unit_l2_panels.json'
OPTIONS = json.loads(CONFIG.read_text())
REVIEW = OUT/'before_after_review'


def panels():
    for number, letters in OPTIONS['panels'].items():
        path = ROOT/f'paper/figures/figure{number}.json'
        config = json.loads(path.read_text())
        for letter in letters:
            spec = config['panels'][letter]
            yield number, letter, spec, merge(config['style'], spec.get('style', {})), path


def layout(data, cfg, spec, style):
    kind = spec['source']['workflow']
    with plt.rc_context({'font.family': style['font']}):
        fig, ax, handles, _ = build_figure(data, cfg, spec, style)
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            def ticks(axis):
                lo, hi = axis.get_view_interval()
                return [t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi]

            texts = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts,
                     *ticks(ax.xaxis), *ticks(ax.yaxis)]
            boxes = [(a.get_text(), a.get_window_extent(renderer)) for a in texts
                     if a.get_visible() and a.get_text()]
            for label, box in boxes:
                if not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
                    raise ValueError(f'Text outside figure: {label}, {box}')
            for (a, x), (b, y) in combinations(boxes, 2):
                if x.overlaps(y):
                    raise ValueError(f'Text overlap: {a}, {b}')
            lo, hi = ax.get_ylim()
            if kind == 'performance':
                values = selected_performance(data, spec['selection']).value
            else:
                column = COLUMNS[kind][1]
                values = selected_samples(data, spec['selection'], column)[column]
                if not any(line.get_linestyle() == '--' and np.all(np.asarray(line.get_ydata()) == 0)
                           for line in ax.lines):
                    raise ValueError('Missing zero baseline')
            if not lo < values.min() <= values.max() < hi:
                raise ValueError('Axis clips observations')
            if kind == 'multilabel':
                highest = ax.transData.transform((0, values.max()))[1]
                if any(box.y0 <= highest for label, box in boxes if label.startswith('N=')):
                    raise ValueError('Count label covers violin')
            if ax.get_legend() is not None or not handles:
                raise ValueError('Expected detached legend')
            return dict(ylim=[lo, hi], shown_rows=len(values), minimum=values.min(), maximum=values.max(),
                        separate_legend=[h.get_label() for h in handles], checked_text_boxes=len(boxes))
        finally:
            plt.close(fig)


def render(number, letter, spec, style, config):
    system = spec['source']['system']
    kind = spec['source']['workflow']
    cfg = merge(load_config(ROOT/f'configs/{system}.json'), {'plot': OPTIONS['plot']})
    cfg = {k: v for k, v in cfg.items() if not k.startswith('_')}
    base = OUT/kind/system
    before, after = ((base/'original_metrics.csv', base/'metrics.csv') if kind == 'performance'
                     else (base/'pca100/samples.csv', base/'samples.csv'))
    selected = []
    for old, file in [(True, before), (False, after)]:
        frame = read(file)
        check = layout(frame, cfg, spec, style)
        record = dict(checkpoint=str(file.relative_to(OUT)), sha256=file_digest(file),
                      version_style_sha256=file_digest(CONFIG), rows=len(frame), layout=check)
        dest = (OUT/'before_panels' if old else OUT/'paper_panels')/f'figure{number}'
        render_panel(dest, letter, spec, {**style, 'formats': ['png']} if old else style,
                     frame, cfg, record, file_digest(config))
        print(number+letter, 'old' if old else 'new', check, flush=True)
        if kind == 'performance':
            y = selected_performance(frame, spec['selection'])
            selected.append(y.set_index(['task', 'method', 'metric']).value)
        else:
            group, value = COLUMNS[kind]
            y = selected_samples(frame, spec['selection'], value)
            selected.append(y.groupby(['route', group])[value].median())
    delta = (selected[1] - selected[0]).abs()
    if delta.isna().any():
        raise ValueError('Unmatched plot groups')
    compare_image(number, letter, kind, delta.max())


def compare_image(number, letter, kind, maximum):
    """Use the renderer's original PNG pixels and separate legends in each review column."""
    sources = [OUT/d/f'figure{number}' for d in ('before_panels', 'paper_panels')]
    plots = [Image.open(d/f'{letter}.png').convert('RGB') for d in sources]
    legends = [Image.open(d/f'{letter}_legend.png').convert('RGB') for d in sources]
    w = max(im.width for im in plots + legends) + 80
    h = max(im.height for im in plots) + max(im.height for im in legends) + 330
    result = Image.new('RGB', (2*w, h), 'white')
    draw = ImageDraw.Draw(result)
    def label(x, y, text, size, color='#1e3345'):
        weight = 'bold' if size > 40 else 'normal'
        font = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(
            family='Arial', weight=weight), fallback_to_default=False), size)
        draw.text((x, y), text, fill=color, font=font, anchor='mm')
    unit = 'pp' if kind == 'performance' else ''
    stat = 'score' if kind == 'performance' else 'group median'
    title = f'Fig. {number}{letter}    /    Maximum absolute change in {stat}    {maximum:.4f} {unit}'
    label(w, 62, title, 48)
    draw.line([(w, 123), (w, h-30)], fill='#ccd6dc', width=3)
    old = 'Raw Euclidean' if kind == 'performance' else 'PCA100'
    for i, (plot, legend) in enumerate(zip(plots, legends)):
        x = i*w + w//2
        label(x, 158, 'Before   /   '+old+'   (re-rendered)' if i == 0 else
              'After   /   Native row-L2 Euclidean', 40, '#53616a' if i == 0 else '#00655e')
        result.paste(plot, (x-plot.width//2, 218))
        result.paste(legend, (x-legend.width//2, 245+plot.height))
    REVIEW.mkdir(exist_ok=True)
    result.save(REVIEW/f'old_vs_new_{number}_{letter}.png', dpi=(300, 300))


if __name__ == '__main__':
    for args in panels():
        render(*args)
