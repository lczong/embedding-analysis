"""Point-aware family labels and consistent typography for Fig. 6."""
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyBboxPatch

from ..held_out.validation import require

INK = "#202936"
SUB = "#4a5967"
RED = "#9b2535"
GREY = "#929eaa"
EXTERNAL = r"External k-NN distance ($x = d_{\mathrm{ext}}\,/\,\tau_{95}$)"
INTERNAL = r"Internal k-NN distance ($y = d_{\mathrm{int}}\,/\,\tau_{95}$)"


def typography():
    font = findfont(FontProperties(family="Arial"), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 10, "axes.labelsize": 11, "axes.labelpad": 6,
        "axes.linewidth": .8, "axes.edgecolor": SUB, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": INK, "xtick.color": SUB, "ytick.color": SUB,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "fig6",
        "mathtext.fontset": "custom", "mathtext.cal": "Arial", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular",
        "path.simplify": False, "savefig.dpi": 300, "figure.dpi": 110,
    })
    return font


def panels(count, width, height, rect):
    fig = plt.figure(figsize=(count*width, height))
    x, y, w, h = rect
    return fig, [fig.add_axes([(i*width+x)/(count*width), y/height, w/(count*width), h/height])
                 for i in range(count)]


def title(ax, name, note):
    ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=11)
    ax.set_title(note, loc="right", fontsize=10, color=SUB, pad=11)


def legend_box(fig, x, y, w, h):
    fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure, lw=.65,
                                  boxstyle="round,pad=0.002,rounding_size=0.005",
                                  facecolor="white", edgecolor="#cdd2d8", alpha=.92, zorder=0))


def separate(texts):
    boxes = [t.get_window_extent() for t in texts]
    for i, j in combinations(range(len(boxes)), 2):
        require(not boxes[i].overlaps(boxes[j]), f"Overlapping labels {texts[i]} / {texts[j]}")


def label_points(ax, labels, points, protected, *, corner=False, preferred=None):
    """Place labels in physical points using summed-area tables for dense reference clouds.

    Prefer empty space near each anchor. Keep a separate high cost for covering queries.
    Coordinates are never moved. Leaders go to actual points, even for multimodal families.
    """
    ax.apply_aspect()
    unit = ax.figure.dpi / 72
    zero = ax.bbox.min
    extent = ax.bbox.size / unit

    def screen(data):
        return (ax.transData.transform(np.asarray(data)) - zero) / unit

    def data(xy):
        return ax.transData.inverted().transform(np.asarray(xy) * unit + zero)

    def integral(xy):
        limits = np.ceil(extent).astype(int) + 1
        counts = np.zeros(limits, dtype=int)
        ix, iy = np.clip(screen(xy).astype(int), 0, limits-1).T
        np.add.at(counts, (ix, iy), 1)
        return np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    bg, fg = integral(points), integral(protected)
    angles = np.arange(32) * np.pi/16
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    preferred = preferred or {}
    placed, texts, lines = [], [], []
    for name, anchor, color, bold in labels:
        text = ax.text(*anchor, name, color=color, size=10 if bold else 8.7,
                       weight="bold" if bold else "normal", ha="center", va="center", zorder=70,
                       bbox=dict(boxstyle="square,pad=.055", fc="white", alpha=.91, ec="none"))
        half = text.get_window_extent().size / (2*unit) + [1.4, 1.2]
        a = screen(anchor)
        radius = 1 / np.max(np.abs(ring)/half, axis=1)
        candidates = (a + ring * (radius + np.arange(4 if corner else 7, 124, 2)[:, None])[:, :, None]).reshape(-1, 2)
        if name in preferred:
            candidates = np.vstack([screen(preferred[name]), candidates])
        lo, hi = candidates-half, candidates+half
        valid = ((lo > 1) & (hi < extent - 1)).all(axis=1)
        if corner:
            valid &= ~(((lo[:, 0] < 14) & (lo[:, 1] < 94)) | ((lo[:, 0] < 94) & (lo[:, 1] < 14)))
            valid &= ~((hi[:, 0] > extent[0]-165) & (lo[:, 1] < 23))
        for mn, mx in placed:
            valid &= ((lo > mx+1) | (hi < mn-1)).any(axis=1)
        lo, hi, candidates = lo[valid], hi[valid], candidates[valid]
        require(len(candidates), f"Cannot place {name}")

        def covered(grid, pad):
            x, y = np.maximum(0, lo-pad).astype(int).T
            r, t = np.minimum(extent, np.ceil(hi+pad)).astype(int).T
            return grid[r, t] - grid[x, t] - grid[r, y] + grid[x, y]

        edges = np.clip(a, lo, hi)
        dist = np.linalg.norm(edges-a, axis=1)
        cost = dist + .23*np.linalg.norm(candidates-a, axis=1)
        if name in preferred:
            cost = 2*np.linalg.norm(candidates-screen(preferred[name]), axis=1)
        cost += 7*covered(bg, 1.5) + 200*covered(fg, 3.2 if corner else 5.0)
        # Avoid crossing previous text and leaders, especially near overlapping triangles.
        sample = a + (edges-a)[:, None, :] * np.linspace(.1, 1, 12)[None, :, None]
        for mn, mx in placed:
            cost += 150*((sample > mn) & (sample < mx)).all(axis=2).any(axis=1)
        for path in lines:
            cost += 150*((path > lo[:, None]) & (path < hi[:, None])).all(axis=2).any(axis=1)
            def side(p, q, r):
                return (q[..., 0]-p[..., 0])*(r[..., 1]-p[..., 1]) - (q[..., 1]-p[..., 1])*(r[..., 0]-p[..., 0])

            u, v = path[0], path[-1]
            cost += 60*((side(a, edges, u)*side(a, edges, v) < 0) &
                        (side(u, v, a)*side(u, v, edges) < 0))
        i = int(cost.argmin())
        text.set_position(data(candidates[i]))
        texts.append(text)
        placed.append((lo[i], hi[i]))
        if dist[i] > 5:
            start = a + (edges[i]-a)*(3 if corner else 4.3)/dist[i]
            ax.plot(*data([start, edges[i]]).T, lw=.58, color=color, alpha=.85, zorder=59)
            lines.append(np.linspace(start, edges[i], 20))
    separate(texts)
    return texts
