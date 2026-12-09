"""Direct-to-conditioned family shifts: parent-class organization against isolation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from .config import load_style
from .plot_common import configure_font, paired_family_order, save_figure
from .results import Results
from .validation import digest, require, write_json

FORMATS = ("pdf", "svg")
CIRCLE = 5.2  # open start marker diameter, points
HEAD = "-|>,head_length=.42,head_width=.2"
# Optional `arrow_color: "direction"` style: colour by the direction of the shift instead of the
# parent class. R95 losses smaller than TOLERANCE_PP still count as keeping isolation.
TOLERANCE_PP = 5
DIRECTION = {  # key: (arrow colour, label colour, legend text)
    "gain": ("#D1495B", "#B83246", "ΔNAE > 0, ΔR95 ≥ −5 pp"),
    "trade": ("#4E79A7", "#3B6390", "ΔNAE > 0, ΔR95 < −5 pp"),
    "none": ("#C4C4C4", "#8A8A8A", "ΔNAE ≤ 0"),
}


def limits(values, low, high, pad):
    """Data limits that always contain [low, high]; unclipped negatives open the axis."""
    floor = min(low, np.floor(values.min()*10)/10)
    return floor - pad, high + pad


def direction(data):
    """gain / trade / none for each family, from the centroid NAE and R95 shifts."""
    nae = data.conditioned_centroid_nae - data.direct_centroid_nae
    r95 = (data.conditioned_rejection - data.direct_rejection) * 100
    return np.where(nae <= 0, "none", np.where(r95 >= -TOLERANCE_PP, "gain", "trade"))


def arrow(ax, a, b, color, lw=1.3, largest=13, zorder=3):
    length = np.linalg.norm(ax.transData.transform(b) - ax.transData.transform(a)) * 72 / ax.figure.dpi
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=HEAD, mutation_scale=min(largest, max(7, length*.8)),
                                 color=color, lw=lw, shrinkA=min(CIRCLE/2, length*.3), shrinkB=0,
                                 zorder=zorder, joinstyle="miter", capstyle="butt"))


def draw_arrows(ax, data, ycol, scale, colors):
    """`colors` holds one arrow colour per family row."""
    start = data[["direct_centroid_nae", f"direct_{ycol}"]].to_numpy(float) * [1, scale]
    end = data[["conditioned_centroid_nae", f"conditioned_{ycol}"]].to_numpy(float) * [1, scale]
    for a, b, color in zip(start, end, colors):
        arrow(ax, a, b, color)
    ax.scatter(*start.T, s=CIRCLE**2, facecolors="white", edgecolors=list(colors), linewidths=1.2, zorder=4)
    return start, end


def covered(box, points, pad=0.):
    """Points (pixels) falling inside a label box grown by pad."""
    x0, y0, x1, y1 = box
    return ((points[:, 0] > x0-pad) & (points[:, 0] < x1+pad) & (points[:, 1] > y0-pad) & (points[:, 1] < y1+pad))


def free_positions(sizes, start, end, frame, unit):
    """Greedy label centers (pixels) that avoid arrows, markers, earlier labels and the frame.

    Candidates lie around each family's own arrow at growing distance; crowded families go first.
    """
    paths = [a + (b-a)*np.linspace(0, 1, max(2, int(np.linalg.norm(b-a)/(1.2*unit))))[:, None] for a, b in zip(start, end)]
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    ring = np.c_[np.cos(angles), np.sin(angles)]
    # Arrowheads and start circles are wider than the line.
    markers = np.concatenate([(p[None] + ring*3.5*unit) for ends in zip(start, end) for p in ends])
    ink = np.concatenate([*paths, markers])
    middles = (start+end)/2
    crowding = [np.sum(np.linalg.norm(ink-m, axis=1) < 45*unit) for m in middles]
    centers, boxes = np.empty_like(start), []
    for i in np.argsort(crowding, kind="stable")[::-1]:
        w, h = sizes[i]/2
        best = None
        for t in [.5, .35, .65, .2, .8, 0., 1.]:
            base = start[i] + t*(end[i]-start[i])
            for gap in [2.5, 5, 9, 14, 20, 27, 35, 45]:
                for direction in ring:
                    # Offset so that the label edge, not its center, sits at the gap.
                    reach = 1/max(abs(direction[0])/w, abs(direction[1])/h)
                    center = base + direction*(reach + gap*unit)
                    box = (center[0]-w, center[1]-h, center[0]+w, center[1]+h)
                    outside = box[0] < frame.x0 or box[1] < frame.y0 or box[2] > frame.x1 or box[3] > frame.y1
                    clashes = sum(box[0] < o[2]+2*unit and o[0] < box[2]+2*unit
                                  and box[1] < o[3]+unit and o[1] < box[3]+unit for o in boxes)
                    # Nearest ink should be the family's own arrow, so the label reads unambiguously.
                    own = np.linalg.norm(paths[i]-center, axis=1).min()
                    other = min((np.linalg.norm(q-center, axis=1).min() for j, q in enumerate(paths) if j != i), default=np.inf)
                    cost = (1e4*outside + 1e3*clashes + 60*covered(box, ink, 1.2*unit).sum()
                            + gap + 6*abs(t-.5) + 8*(other < own))
                    if best is None or cost < best[0]:
                        best = (cost, center, box)
        centers[i] = best[1]
        boxes.append(best[2])
    return centers, ink


def label_families(ax, data, start, end, colors):
    """Label every family beside its arrow; adjustText resolves any remaining text overlap.

    `colors` holds one label colour per family row.
    """
    renderer = ax.figure.canvas.get_renderer()
    unit = ax.figure.dpi/72
    to_pixels, to_data = ax.transData.transform, ax.transData.inverted().transform
    texts = [ax.text(*anchor, family, fontsize=8, color=color, ha="center", va="center", zorder=6,
                     path_effects=[pe.withStroke(linewidth=1.6, foreground="white", alpha=.9)])
             for anchor, family, color in zip((start+end)/2, data.cazy_family, colors)]
    sizes = np.array([[box.width, box.height] for box in [t.get_window_extent(renderer) for t in texts]])
    a, b = to_pixels(start), to_pixels(end)
    centers, ink = free_positions(sizes, a, b, ax.get_window_extent(renderer), unit)
    for text, center in zip(texts, to_data(centers)):
        text.set_position(center)
    state = np.random.get_state()
    np.random.seed(42)
    try:
        adjust_text(texts, ax=ax, avoid_self=False, explode_radius=0, force_pull=(0, 0), force_static=(0, 0),
                    expand=(1., 1.), force_text=(.1, .2), ensure_inside_axes=True, min_arrow_len=1e6)
    finally:
        np.random.set_state(state)
    hidden = []
    for text, p, q in zip(texts, a, b):
        box = text.get_window_extent(renderer)
        if covered((box.x0, box.y0, box.x1, box.y1), ink).any():
            hidden.append(text.get_text())
        path = p + (q-p)*np.linspace(0, 1, 101)[:, None]
        edges = np.clip(path, [box.x0, box.y0], [box.x1, box.y1])
        distance = np.linalg.norm(path-edges, axis=1)
        j = distance.argmin()
        if distance[j] > 6*unit:
            ax.plot(*to_data(np.array([edges[j], path[j]])).T, color=text.get_color(), lw=.55, alpha=.75, zorder=2)
    return texts, hidden


def label_overlaps(texts, renderer):
    boxes = [t.get_window_extent(renderer) for t in texts]
    return [(texts[i].get_text(), texts[j].get_text()) for i in range(len(boxes)) for j in range(i)
            if boxes[i].overlaps(boxes[j])]


def legend_arrow(width, height, **_):
    return FancyArrowPatch((0, height/2), (width, height/2), mutation_scale=12,
                           arrowstyle=HEAD, lw=1.3)


def plot_arrows(output, style_path, *, destination=None):
    output = Path(output)
    destination = Path(destination or output)
    style = load_style(style_path)
    results = Results(output, "statistics")
    config = results.audit("analysis_config.json")
    data = paired_family_order(results.csv("tables/paired_family_effects.csv"), style["class_order"])
    configure_font(style["font"])
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "held-out-arrows"})
    models = style["models"]
    mode = style.get("arrow_color", "class")
    require(mode in ["class", "direction"], f"Unknown arrow_color: {mode}")
    if mode == "class":
        colors = data.cazy_class.map(style["class_colors"]).to_numpy()
        label_colors = data.cazy_class.map(style["class_label_colors"]).to_numpy()
    else:
        kind = direction(data)
        colors = np.array([DIRECTION[k][0] for k in kind])
        label_colors = np.array([DIRECTION[k][1] for k in kind])
        counts = {k: int((kind == k).sum()) for k in DIRECTION}
    baseline, conditioned = [models[config["comparison"][key]]["label"] for key in ["baseline", "conditioned"]]
    exports = []
    panels = [("rejection", 100, "Held-out rejection $R_{95}$ (%)", 4, "arrows_centroid_nae_rejection95"),
              ("nie", 1, f"Mean NIE (k={config['rejection_k']})", .06, "arrows_centroid_nae_mean_nie")]
    if mode == "direction":  # the rule is defined on R95, so only that panel is drawn
        panels = [(*panels[0][:4], panels[0][4] + "_direction")]
    for ycol, scale, ylabel, pad, stem in panels:
        fig = plt.figure(figsize=(6.8, 6.9))
        ax = fig.add_axes([.12, .09, .85, .81])
        x = data[["direct_centroid_nae", "conditioned_centroid_nae"]].to_numpy()
        y = data[[f"direct_{ycol}", f"conditioned_{ycol}"]].to_numpy()
        ax.set_xticks(np.arange(-5, 6)/5)
        ax.set_yticks(np.arange(0, 101, 20) if scale == 100 else np.arange(-5, 6)/5)
        ax.set_xlim(limits(x, 0, 1, .06))
        # Rejection is a percentage and cannot be negative; NIE can.
        ax.set_ylim((-pad, 100+pad) if scale == 100 else limits(y, 0, 1, pad))
        ax.grid(color=style["grid_color"], lw=.6)
        ax.set_axisbelow(True)
        ax.axvline(0, color="#999999", ls="--", lw=.9, zorder=1)
        if scale == 1:
            ax.axhline(0, color="#999999", ls="--", lw=.9, zorder=1)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(style["spine_color"])
        ax.tick_params(labelsize=style["tick_fontsize"], width=.8)
        ax.set_xlabel(f"Family-centroid NAE (M={config['paired_parent_M']})", fontsize=style["label_fontsize"], labelpad=8)
        ax.set_ylabel(ylabel, fontsize=style["label_fontsize"], labelpad=8)
        fig.canvas.draw()
        start, end = draw_arrows(ax, data, ycol, scale, colors)
        texts, hidden = label_families(ax, data, start, end, label_colors)
        extra = {}
        if mode == "direction":
            # Family-equal macro mean, drawn over the families.
            arrow(ax, start.mean(0), end.mean(0), "black", lw=2.2, largest=16, zorder=5)
            ax.scatter(*start.mean(0), s=(CIRCLE+1.5)**2, facecolors="white", edgecolors="black",
                       linewidths=1.6, zorder=5)
            extra = dict(arrow_color=mode, tolerance_pp=TOLERANCE_PP, direction_counts=counts,
                         macro_mean=dict(start=start.mean(0).tolist(), end=end.mean(0).tolist()))
        fig.legend(handles=[Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#444444",
                                   markeredgewidth=1.2, ms=CIRCLE+.6, label=baseline),
                            FancyArrowPatch((0, 0), (1, 0), color="#444444", label=conditioned)],
                   handler_map={FancyArrowPatch: HandlerPatch(patch_func=legend_arrow)},
                   loc="upper center", bbox_to_anchor=(.545, .995), ncol=2, frameon=False, fontsize=10)
        if mode == "class":
            present = [c for c in style["class_order"] if c in set(data.cazy_class)]
            fig.legend(handles=[Line2D([], [], color=style["class_colors"][c], lw=3, label=c) for c in present],
                       loc="upper center", bbox_to_anchor=(.545, .95), ncol=len(present), frameon=False,
                       fontsize=9.5, handlelength=1.1, columnspacing=1.4)
        else:
            fig.legend(handles=[Line2D([], [], color=color, lw=3, label=f"{text} ({counts[k]})")
                                for k, (color, _, text) in DIRECTION.items()]
                       + [FancyArrowPatch((0, 0), (1, 0), color="black", lw=2.2, label="Family macro mean")],
                       handler_map={FancyArrowPatch: HandlerPatch(patch_func=legend_arrow)},
                       loc="upper center", bbox_to_anchor=(.545, .955), ncol=2, frameon=False,
                       fontsize=9, handlelength=1.6, columnspacing=1.6)
        overlaps = label_overlaps(texts, fig.canvas.get_renderer())
        exports.append(save_figure(fig, destination, f"figures/{stem}.png", style["dpi"], formats=FORMATS,
                                   n_families=len(data), overlapping_labels=overlaps, labels_on_arrows=hidden,
                                   **extra))
        if overlaps or hidden:
            print(f"Crowded family labels in {stem}: overlaps {overlaps}, on arrows {hidden}", flush=True)
    write_json(destination / "artifacts/audit/arrow_figure_manifest.json",
               dict(renderer_sha256=digest(__file__), input_sha256=results.read_inputs, outputs=exports))
