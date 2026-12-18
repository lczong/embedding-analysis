"""Shared-scale local panels. Only the cached coordinates reach scatter()."""
from contourpy import contour_generator
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

from ..boundary.plotting import axis_indicator
from ..held_out.validation import require
from .inputs import point_hash, system
from .layout import INK, SUB, label_points, panels, separate

STOPS = (("#fafaf9", "#d6d3d1", "#9a938c"), ("#8b7cf6", "#5b3cc4", "#2a105c"))
EDGES = ("#334155", "#ffffff")
WIDTHS = (.6, .5)


def colors(values):
    """Interpolate both halves separately. The exact gate belongs to accepted."""
    values = np.asarray(values)
    rgb = np.empty((len(values), 3))
    for side, stops in enumerate(STOPS):
        use = (values > 1) == side
        for i, channel in enumerate(zip(*map(to_rgb, stops))):
            rgb[use, i] = np.interp(values[use], np.array([.5, .75, 1.]) + side*.5, channel)
    return rgb


def contours(xy):
    """T004 density level with an expanding grid so contours never end at the grid edge."""
    if len(xy) < 10 or np.linalg.matrix_rank(xy-xy.mean(0)) < 2:
        return []
    kde = gaussian_kde(xy.T)
    level = np.quantile(kde(xy.T), 1-.70)
    lo, hi = xy.min(0), xy.max(0)
    for padding in (.1, .25, .5, 1., 2.):
        pad = padding*(hi-lo)+1e-9
        x, y = np.linspace(lo-pad, hi+pad, 96 if padding == .1 else 160).T
        grid = np.array(np.meshgrid(x, y))
        z = kde(grid.reshape(2, -1)).reshape(len(y), len(x))
        if max(z[[0, -1]].max(), z[:, [0, -1]].max()) < level:
            paths = contour_generator(x=x, y=y, z=z, line_type="Separate").lines(level)
            require(paths and all(np.allclose(line[0], line[-1]) for line in paths), "Open contour")
            return paths
    raise ValueError("Could not enclose reference density")


def reference_lines(frame, case):
    parent = frame.loc[frame.cazy_family == case, "cazy_class"].iloc[0]
    refs = frame[frame.node_role.eq("known_reference") & frame.cazy_class.eq(parent)]
    return {k: contours(g[["x", "y"]].to_numpy()) for k, g in refs.groupby("cazy_family")}


def bounds(frames, lines=()):
    points = np.concatenate([f[["x", "y"]].to_numpy() for f in frames] + list(lines))
    lower, upper = points.min(0), points.max(0)
    span = max(upper-lower) / .855
    center = (lower+upper)/2 - .023*span
    return np.column_stack((center-span/2, center+span/2))


def draw_points(ax, frame, case, style, lines):
    groups = dict(list(frame.groupby("cazy_family", sort=True)))
    parent = groups[case].cazy_class.iloc[0]
    base = np.array(to_rgb(style["class_colors"][parent]))
    same = sorted(k for k, g in groups.items() if k != case and g.cazy_class.iloc[0] == parent)
    tints = {k: base*(1-t)+t for k, t in zip(same, np.linspace(.12, .62, len(same)))}
    layers = []

    def paint(g, **kwargs):
        art = ax.scatter(g.x, g.y, **kwargs)
        points = g[["sequence_id"]].copy()
        points[["x", "y"]] = np.asarray(art.get_offsets())
        layers.append(points)

    for family, g in groups.items():
        if family == case:
            continue
        c = tints.get(family, "#cad3de")
        paint(g, s=5 if len(frame) > 5000 else 8, color=c, alpha=.55, linewidths=0,
              zorder=2 if family in same else 1)
        for line in lines.get(family, []):
            ax.plot(*line.T, color=c, lw=.85, zorder=40,
                    path_effects=[effects.withStroke(linewidth=2.8, foreground="white", alpha=.78)])
    held = groups[case].sort_values("ratio", kind="stable")
    size = 19 if len(held) < 130 else 12
    if case == "A32":
        size = 8
    for side in (0, 1):
        g = held[held.ratio.gt(1) == side]
        if len(g):
            paint(g, s=size, c=colors(g.ratio), edgecolors=EDGES[side], linewidths=WIDTHS[side],
                  zorder=50+side)
    labels = []
    for family in [case, *same, *sorted(set(groups)-set(same)-{case})]:
        xy = groups[family][["x", "y"]].to_numpy()
        anchor = xy[np.argmin(np.linalg.norm(xy - np.median(xy, axis=0), axis=1))]
        color = INK if family == case else (base*.66 if family in same else "#576678")
        labels.append((family, anchor, color, family == case))
    label_points(ax, labels, frame[["x", "y"]], held[["x", "y"]], corner=True)
    return point_hash(pd.concat(layers))


def local(inputs, case, models, log):
    s = system(case)
    style = inputs.styles[s]
    fig, axes = panels(len(models), 4.99, 5.17, (.28, .09, 4.65, 4.65))
    lines = {m: reference_lines(inputs.nodes[case, m], case) for m in models}
    paths = [line for groups in lines.values() for paths in groups.values() for line in paths]
    limits = bounds([inputs.nodes[case, m] for m in models], paths)
    for ax, model in zip(axes, models):
        frame = inputs.nodes[case, model]
        rec = inputs.headers.loc[s, model, case]
        ax.set(xlim=limits[0], ylim=limits[1])
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.apply_aspect()
        axis_indicator(ax, "t-SNE")
        for item in ax.texts:
            if item.get_text() in ("t-SNE-x", "t-SNE-y"):
                item.set_text("t-SNE 1" if item.get_text().endswith("x") else "t-SNE 2")
                item.set_fontsize(9)
        xy = ax.transAxes.inverted().transform(ax.transData.transform(frame[["x", "y"]].values))
        require(xy.min() > .075 and xy.max() < .96, "Corner indicator clearance")
        observed = draw_points(ax, frame, case, style, lines[model])
        expected = inputs.coordinates[f"{case}.{model}"]["points_sha256"]
        require(observed == expected, f"Scatter data modified {case} {model}")
        # Exact membership counts remain readable even in the very dense A32 focus.
        for xpos, side, count, label in [(.554, 0, rec.accepted, "accepted"), (.796, 1, rec.isolated, "isolated")]:
            ax.plot(xpos, .04, marker="o", ms=5.4, mec=EDGES[side], mew=WIDTHS[side],
                    color=STOPS[side][1], transform=ax.transAxes)
            ax.text(xpos+.021, .04, f"{label} {int(count)}", va="center", fontsize=8.6,
                    color=SUB, transform=ax.transAxes)
        name = style["models"][model]["label"]
        header = f"NAE {rec.centroid_nae:.2f} · R95 {rec.r95_pct:.1f}% · y {rec.y:.2f}".replace("-", "−")
        left = ax.set_title(name, loc="left", weight="bold", fontsize=10.6, pad=7)
        right = ax.set_title(header, loc="right", color=SUB, fontsize=9.3, pad=7)
        separate([left, right])
        dx, dy = np.diff(ax.get_xlim()).item(), np.diff(ax.get_ylim()).item()
        require(abs(dx-dy) < 1e-10 and abs(ax.bbox.width-ax.bbox.height) < 1e-8, "Distorted local panel")
        log.append(dict(family=case, model=model, columns=len(models), header=header,
                        closed_contours=sum(map(len, lines[model].values())),
                        span_x=dx, span_y=dy, points_sha256=observed, n=len(frame)))
    fig.text(.122/fig.get_figwidth(), .47, f"{case}   (n = {int(rec.n)})", rotation=90,
             weight="bold", fontsize=11, va="center", ha="center")
    return fig


def legend():
    fig = plt.figure(figsize=(10, 1.54))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for y, label, c in [(.64, "Same parent class/type (known)", "#d17142"),
                        (.37, "Other parent class/type (known)", "#c6d0dc")]:
        ax.scatter([.035], [y], color=c, s=40)
        ax.text(.055, y, label, va="center", fontsize=10.4)
    ax.text(.67, .90, r"External k-NN distance ($d_{\mathrm{ext}}\,/\,\tau_{95}$)",
            fontsize=11, weight="bold", ha="center", va="center")
    left, width = .402, .536
    # Use adjacent vector rectangles to preserve the discontinuity in both PDF and SVG.
    for j, rgb in enumerate(colors(.5 + (np.arange(512)+.5)/512)):
        ax.add_patch(Rectangle((left+width*j/512, .34), width/512+.0001, .16,
                               fc=rgb, ec="none", antialiased=False))
    for j, name in enumerate(["accepted (≤ 1.0)", "isolated (> 1.0)"]):
        x = left + width*(.25+.5*j)
        ax.scatter([x-.075], [.648], c=[STOPS[j][1]], edgecolors=EDGES[j], linewidths=WIDTHS[j], s=42)
        ax.text(x+.012, .648, name, ha="center", va="center", fontsize=10)
    for i, label in enumerate(["≤0.5", "0.75", r"1.0 ($\tau_{95}$)", "1.25", "≥1.5"]):
        x = left+width*i/4
        ax.plot([x, x], [.29, .5 if i == 2 else .34], color=INK, lw=.75)
        ax.text(x, .16, label, va="center", ha="center")
    return fig
