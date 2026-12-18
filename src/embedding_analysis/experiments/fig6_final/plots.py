"""Family summaries, calibrated isolation curves and matched family comparisons."""
from types import SimpleNamespace

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import PercentFormatter

from ..held_out.arrow_plot import DIRECTION, arrow, label_families, label_overlaps
from ..held_out.validation import require
from .inputs import CAZY, KINDS, MAIN, MODELS, GRID, SYSTEMS
from .layout import (EXTERNAL, GREY, INK, INTERNAL, RED, SUB, label_points, legend_box,
                     panels, title)


def centroid(inputs, s):
    fig, (ax,) = panels(1, 5.15, 4.49, (.7, .83, 4.24, 3.20))
    ax.set(xlabel="Number of nearest family centroids (M)", ylabel="Family-centroid NAE",
           xticks=GRID, xlim=(.55, 15.45), ylim=(0, 1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.6, color="#e4e8ed")
    title(ax, SYSTEMS[s], "Family mean and 95% bootstrap CI")
    for model in MODELS:
        style = inputs.styles[s]["models"][model]
        rows = inputs.bands[s].query("model == @model")
        ax.fill_between(rows.M, rows.ci_lo, rows.ci_hi, color=style["color"], lw=0, alpha=.135)
        ax.plot(rows.M, rows["mean"], color=style["color"], marker=style["marker"],
                label=style["label"], ms=6.6, mec="white", mew=.7, lw=2.1)
    fig.legend(loc="lower center", ncol=3, fontsize=9.2, columnspacing=1.3, handletextpad=.5,
               frameon=False, bbox_to_anchor=(.53, .002))
    return fig


def curve_key(fig, inputs, s, i, count):
    """Aligned metric columns below each chart, outside the data rectangle."""
    def x(a):
        return (i+a)/count

    def line(a, b, y, **kwargs):
        fig.add_artist(Line2D([x(a), x(b)], [y, y], transform=fig.transFigure, **kwargs))

    legend_box(fig, x(.105), .02, .856/count, .202)
    for col, name, align in [(.205, "Model", "left"), (.706, "AUROC", "right"), (.917, "R95 (%)", "right")]:
        fig.text(x(col), .193, name, fontsize=9.2, color=SUB, weight="bold", ha=align, va="center")
    for y, model in zip([.154, .117, .080], MODELS):
        style = inputs.styles[s]["models"][model]
        row = inputs.metrics.loc[s, model]
        line(.13, .186, y, color=style["color"], lw=2)
        fig.add_artist(Line2D([x(.158)], [y], transform=fig.transFigure, marker=style["marker"],
                              mec="white", mew=.55, ms=6.3, color=style["color"]))
        for col, val, align in [(.205, style["label"], "left"), (.706, f"{row.auroc:.3f}", "right"),
                                (.917, f"{row.r95_pct:.1f}%", "right")]:
            fig.text(x(col), y, val, ha=align, va="center", fontsize=9.4)
    for a, name, ls in [(.13, "Chance reference (100% − α)", "--"), (.60, "Known evaluation", ":")]:
        line(a, a+.056, .043, color=SUB, lw=1.45, ls=ls)
        fig.text(x(a+.075), .043, name, fontsize=8.8, color=SUB, va="center")


def isolation(inputs, systems, zoom):
    fig, axes = panels(len(systems), 5.18, 6.3, (.76, 2.03, 4.1, 3.79))
    low = 80 if zoom else 0
    for i, (ax, s) in enumerate(zip(axes, systems)):
        ax.set(xlabel="Known calibration acceptance (%)", ylabel="Held-out isolation rate (%)",
               xticks=np.arange(low, 101, 5 if zoom else 20), yticks=np.arange(0, 101, 20),
               xlim=(low, 100), ylim=(0, 100))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.55, color="#e5e9ed")
        title(ax, SYSTEMS[s], r"95% gate ($\tau_{95}$)" if zoom else "Full range")
        if zoom:
            ax.axvline(95, color=SUB, lw=1.1, ls="--")
        else:
            ax.add_patch(Rectangle((80, 0), 20, 100, ls=":", color="#b1bac4",
                                   lw=1.5, fill=False, clip_on=False, zorder=2))
        ax.plot([low, 100], [100-low, 0], ls="--", lw=1.5, color="#65717f", zorder=1)
        for model in MODELS:
            style = inputs.styles[s]["models"][model]
            color = style["color"]
            curves = inputs.curves[s, model]
            ax.step(*curves["known_evaluation"], where="pre", color=color, ls=":", lw=1.15, zorder=2)
            ax.step(*curves["held_out"], where="pre", color=color, lw=2, zorder=3, clip_on=True)
            ax.plot(95, inputs.metrics.loc[(s, model), "gate_pct"], marker=style["marker"],
                    color=color, ms=7.6, mew=.95, mec="white", zorder=5)
        curve_key(fig, inputs, s, i, len(systems))
    return fig


# Fixed label destinations for tight groups in the frozen maps. Never offset observations.
LABEL_POSITIONS = {
    ("cazy", MODELS[2]): dict(AA2=(1.43, 1.14), PL10=(1.41, 1.02), GH141=(1.42, .935),
                             GH6=(1.43, .845), GH4=(1.43, .745), CBM38=(1.17, 1.31), GH161=(.82, .36)),
    ("cazy", MODELS[1]): dict(GH141=(.86, .92), GH6=(1.10, .58), CBM38=(1.105, 1.22),
                             PL10=(1.25, .81), AA2=(1.30, .96)),
    ("cazy", MODELS[0]): dict(GH141=(.47, .41), PL10=(.62, .38), GH6=(.41, .54),
                             CBM38=(.38, .88), GH161=(.815, .40), AA2=(.815, .84), GH4=(.92, .52)),
    ("peptidase", MODELS[2]): dict(S78=(1.10, .77), M09=(1.19, .64), A32=(.86, .51),
                                  S82=(.85, .75), C45=(.69, .56)),
    ("peptidase", MODELS[1]): dict(C111=(1.32, .70), A32=(1.22, .54), M76=(1.06, .85),
                                  M09=(1.23, .86), S78=(1.08, .48), S82=(.84, .73)),
    ("peptidase", MODELS[0]): dict(A32=(.91, .55), C111=(.912, .456), M76=(.91, .65),
                                  C18=(.705, .70), C45=(.67, .597), S78=(.78, .36), S82=(.49, .50)),
}


def comparison(inputs, pairs, supp=False):
    fig, axes = panels(len(pairs), 5.18, 5.68, (.74, 1.14, 4.10, 4.10))
    lo, hi = (.2, 1.7) if supp else (.2, 1.55)
    ticks = np.arange(.2, hi, .2)
    for ax, (s, model) in zip(axes, pairs):
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks,
               xlabel=EXTERNAL, ylabel=INTERNAL, aspect="equal")
        ax.apply_aspect()
        require(np.allclose(ax.get_xlim(), ax.get_ylim()) and abs(ax.bbox.width-ax.bbox.height) < 1e-8,
                "Non-square distance panel")
        title(ax, SYSTEMS[s], inputs.styles[s]["models"][model]["label"])
        ax.add_patch(Polygon([(1, lo), (hi, lo), (hi, hi), (1, 1)], fc="#fcf2f2", ec="none"))
        gate = ax.axvline(1, color=SUB, ls="--", lw=1.1, label="x = 1 (95% known gate)")
        diag, = ax.plot([lo, hi], [lo, hi], color=SUB, ls=":", lw=1.4, label="y = x")
        frame = inputs.xy[s, model]
        require(set(frame.kind) == set(KINDS), "Unexpected bridge cohort")
        known, unseen = (frame[frame.kind == kind] for kind in KINDS)
        groups = []
        for group, name, color, size, marker in [(known, "Known evaluation", GREY, 21, "o"),
                                                 (unseen, "Held-out", RED, 47, "^")]:
            n = (group.y < group.x).sum()
            groups.append(ax.scatter(group.x, group.y, s=size, c=color, marker=marker,
                                     alpha=.8 if marker == "o" else 1, lw=.48, edgecolors="white",
                                     zorder=4 if marker == "o" else 5, label=f"{name} ({n}/{len(group)} below y = x)"))
        labels = [(r.truth, (r.x, r.y), RED if r.truth in MAIN else INK, r.truth in MAIN)
                  for r in unseen.itertuples() if s == "peptidase" or r.truth in CAZY | {"CBM38", "GH161"}]
        preferred = LABEL_POSITIONS[s, model]
        label_points(ax, sorted(labels, key=lambda item: item[0] not in preferred),
                     frame[["x", "y"]], unseen[["x", "y"]], preferred=preferred)
        ax.legend(handles=[groups[0], gate, groups[1], diag], loc="upper center", bbox_to_anchor=(.5, -.145),
                  frameon=False, ncol=2, columnspacing=1, fontsize=8.7, handlelength=1.8, handletextpad=.35)
    return fig


def endpoints(a, b, floor, ceiling):
    values = np.concatenate([a, b])
    low = min(floor, np.floor(values.min()*10)/10)
    high = max(ceiling, np.ceil(values.max()*10)/10)
    return low-.085*(high-low), high+.085*(high-low)


def arrows(inputs, s, metric, log):
    f = inputs.families.loc[s]
    direct, cond = [f.loc[m].sort_index() for m in MODELS[1:]]
    require(direct.index.equals(cond.index), "Pairing failure")
    rate = metric == "r95"
    start, end = [np.column_stack([g.nae, 100*g.rejection_mean if rate else g.x]) for g in [direct, cond]]
    dx, dy = (end-start).T
    # The continuous panel uses a 0.05 gate-unit tolerance, distinct from the R95 5 pp rule.
    kind = np.where(dx <= 0, "none", np.where(dy >= (-5 if rate else -.05), "gain", "trade"))
    if rate:
        expected = inputs.directions[s].reindex(direct.index)
        require(np.array_equal(kind, expected), "Direction differs from T015")
    fig, (ax,) = panels(1, 6.94, 6.24, (.79, 1.37, 5.91, 4.38))
    ax.set(xlabel="Family-centroid NAE (M=10)", ylabel="Held-out isolation rate R95 (%)" if rate else EXTERNAL,
           xlim=endpoints(start[:, 0], end[:, 0], 0, 1),
           ylim=endpoints(start[:, 1], end[:, 1], 0 if rate else .6, 100 if rate else 1.3))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ebeff3", lw=.6)
    title(ax, SYSTEMS[s], "Direct L2 NCA → L1-conditioned L2 NCA")
    if not rate:
        ax.axhline(1, ls="--", lw=1, color=SUB)
        ax.text(.012, 1, "x = 1", transform=ax.get_yaxis_transform(), va="bottom", color=SUB)
    else:
        ax.set_yticks(range(0, 101, 20))
    a, b = [np.vstack([p, p.mean(0)]) for p in (start, end)]
    colors = [DIRECTION[k][0] for k in kind]+["#101010"]
    names = list(direct.index)+["Mean"]
    for j, (p, q, color) in enumerate(zip(a, b, colors)):
        mean = j == len(a)-1
        arrow(ax, p, q, color, lw=2.65 if mean else 1.36, largest=17 if mean else 14, zorder=5 if mean else 3)
        ax.scatter(*p, s=37 if mean else 24, edgecolors=color, facecolors="white", lw=1.2,
                   zorder=5 if mean else 4)
    texts, hidden = label_families(ax, SimpleNamespace(cazy_family=names), a, b,
                                   [DIRECTION[k][1] for k in kind]+["#101010"])
    for text in texts:
        text.set_path_effects([])
        text.set_bbox(dict(facecolor="white", edgecolor="none", alpha=.90, pad=.18))
    texts[-1].set_weight("bold")
    fig.canvas.draw()
    require(not label_overlaps(texts, fig.canvas.get_renderer()), "Arrow labels overlap")
    scaled = ax.transLimits.transform(np.vstack([a, b]))
    margin = float(np.minimum(scaled, 1-scaled).min())
    require(margin > .05, "Arrow endpoints too close to frame")
    log.append(dict(system=s, ordinate=metric, families=len(start), min_margin=margin,
                    mean_from=a[-1].tolist(), mean_to=b[-1].tolist(), labels_on_paths=hidden,
                    directions=dict(zip(direct.index, kind))))
    dy_label = "ΔR95" if rate else "Δx"
    tol = "−5 pp" if rate else "−0.05"
    labels = [f"ΔNAE > 0, {dy_label} ≥ {tol}", f"ΔNAE > 0, {dy_label} < {tol}", "ΔNAE ≤ 0", "Family mean"]
    handles = [Line2D([], [], color=c, marker=">", markevery=[1], lw=1.6 if i < 3 else 2.7, label=label)
               for i, (c, label) in enumerate(zip([DIRECTION[k][0] for k in ("gain", "trade", "none")]+
                                                  ["#101010"], labels))]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9.4, bbox_to_anchor=(.53, .016),
               facecolor="white", edgecolor="#d5dce2", framealpha=.94)
    return fig
