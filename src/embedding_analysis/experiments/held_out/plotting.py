"""Main held-out panels, each exported as a PNG with its own integrated legend."""
from pathlib import Path
import numpy as np

from .config import load_style
from .plot_common import configure_font, paired_family_order, save_figure
from .results import Results
from .validation import digest, write_json


VECTOR = ("pdf", "svg")  # main curves are also placed in assembled figures


def nae_limits(lowest):
    """Chance (0) to 1, extended downwards only when an interval goes below chance."""
    return (min(0., np.floor((lowest-.02)*10)/10) if lowest < 0 else 0., 1.02)


def plot_all(output, style_path, *, destination=None):
    output = Path(output).resolve()
    destination = Path(destination or output)
    style = load_style(style_path)
    results = Results(output, "statistics")
    config = results.audit("analysis_config.json")
    model_order = list(config["models"])
    nca = [m for m, spec in config['models'].items() if spec['rejection']]
    figures = destination / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    font_path = configure_font(style["font"])
    plt.rcParams.update({"font.size": 11, "axes.linewidth": .8,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "held-out-curves"})
    def table(name):
        return results.csv(f"tables/{name}")

    summary = table("centroid_nae_summary.csv")
    curves = table("acceptance_rejection_curves.csv.gz")
    points = table("rejection_operating_points.csv").set_index("model").loc[nca]
    isolation = table("nie_summary.csv").set_index("model").loc[nca]
    effects = table("paired_family_effects.csv")
    paired_summary = table("paired_summary.csv").set_index("metric")
    exports = []

    def axis_style(ax, grid="y"):
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(style["spine_color"])
            ax.spines[side].set_linewidth(.8)
        ax.tick_params(labelsize=style["tick_fontsize"], direction="out", width=.8)
        ax.grid(axis=grid, color=style["grid_color"], linewidth=.6)
        ax.set_axisbelow(True)

    def labels(ax, x, y):
        ax.set_xlabel(x, fontsize=style["label_fontsize"], labelpad=9)
        ax.set_ylabel(y, fontsize=style["label_fontsize"], labelpad=9)

    def handles(models, auc=False, markers_only=False):
        result = []
        for model in models:
            s = style["models"][model]
            label = s["label"] + (f" (AUROC {points.loc[model, 'roc_auc']:.3f}, NIE {isolation.loc[model, 'nie_mean']:.3f})" if auc else "")
            result.append(Line2D([], [], color=s["color"], marker=s["marker"],
                                  linestyle="none" if markers_only else "-", lw=style["line_width"],
                                  ms=style["marker_size"], markeredgecolor="white", markeredgewidth=.6, label=label))
        return result

    def panel(key):
        s = style[key]
        fig = plt.figure(figsize=s["size_inches"])
        ax = fig.add_axes(s["axes_rect"])
        axis_style(ax)
        return fig, ax

    mean = config.get("distance_aggregation") == "mean"

    def save(fig, stem, square_axes=None, formats=()):
        if mean:
            formats = VECTOR
        exports.append(save_figure(fig, destination, f"figures/{stem}.png", style["dpi"], square_axes, formats=formats))

    fig, ax = panel("centroid_nae")
    sizes = config.get("parent_curve_M", config["parent_M"])
    for model in model_order:
        s = style["models"][model]
        rows = summary[summary.model.eq(model)].set_index("M").loc[sizes]
        ax.fill_between(sizes, rows.ci_lo, rows.ci_hi, color=s["color"], alpha=.10, linewidth=0)
        ax.plot(sizes, rows["mean"], color=s["color"], marker=s["marker"], lw=2, ms=7,
                markeredgecolor="white", markeredgewidth=.6)
    ax.set(xlim=(min(sizes)-.75, max(sizes)+.75), xticks=sizes,
           yticks=np.arange(-1, 1.01, .2).round(1))
    ax.set_ylim(nae_limits(summary[summary.M.isin(sizes)].ci_lo.min()))
    if ax.get_ylim()[0] < 0:
        ax.axhline(0, color="#999999", ls="--", lw=.9, zorder=0)
    labels(ax, "Number of nearest family centroids (M)", "Family-centroid NAE")
    fig.legend(handles=handles(model_order), loc="upper center", bbox_to_anchor=(.53, .995),
               ncol=3, frameon=False, fontsize=style["legend_fontsize"], handlelength=2, columnspacing=1.4)
    save(fig, "centroid_nae_bands", formats=VECTOR)

    if mean and config["calibration_target"] == .95:
        from .survival import curves as survival_curves, plot
        plot(style, nca, isolation, curves, points, survival_curves(table("nie_per_protein.csv.gz")), save)
    else:
        for xmin, stem in [(0, "acceptance_rejection_full"), (90, "acceptance_rejection_zoom")]:
            fig, ax = panel("acceptance_rejection")
            ax.set_box_aspect(1)
            for model in nca:
                s = style["models"][model]
                curve = curves[curves.model.eq(model)].sort_values("threshold", kind="stable")
                point = points.loc[model]
                ax.plot(curve.known_acceptance*100, curve.heldout_rejection*100, color=s["color"], lw=2)
                ax.plot(point.known_acceptance*100, point.heldout_rejection*100,
                        marker=s["marker"], ms=7, color=s["color"], linestyle="none",
                        markeredgecolor="white", markeredgewidth=.6)
            ax.axvline(95, color="#999999", lw=.85, ls="--", zorder=0)
            ax.set(xlim=(xmin, 100), ylim=(0, 101), yticks=np.arange(0, 101, 20),
                   xticks=[90, 92.5, 95, 97.5, 100] if xmin else np.arange(0, 101, 20))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            labels(ax, "Known acceptance (%)", "Held-out rejection (%)")
            # Near 95% acceptance the weakest curve runs along the bottom, so the zoom legend goes on top.
            ax.legend(handles=handles(nca, auc=True), loc="upper right" if xmin else "lower left",
                      bbox_to_anchor=(1., 1.) if xmin else (.02, .025),
                      frameon=bool(xmin), facecolor="white", edgecolor="#D0D0D0", framealpha=.92,
                      fancybox=True, borderpad=.6 if xmin else .4,  # full panel: unframed, unchanged
                      fontsize=8, handlelength=1.6, handletextpad=.5,
                      title="Full-range AUROC; family-mean NIE" if xmin else None, title_fontsize=8)
            save(fig, stem, square_axes=ax, formats=VECTOR)

    def errorbars(table, columns, scale, fmt, ylabel, stem):
        fig, ax = panel("rejection95")
        values = table[columns]*scale
        for i, model in enumerate(nca):
            s = style["models"][model]
            mean, low, high = values.loc[model].to_numpy(float)
            ax.errorbar(i, mean, yerr=[[mean-low], [high-mean]], marker=s["marker"], color=s["color"],
                         ms=7, markeredgecolor="white", markeredgewidth=.6, linestyle="none",
                         capsize=3, capthick=1, elinewidth=1.2)
            ax.annotate(fmt.format(mean), (i, mean), xytext=(-6 if i == 0 else 6, 0),
                        textcoords="offset points", ha="right" if i == 0 else "left", va="center",
                        fontsize=9, color=s["color"])
        # Rejection starts at 0; mean NIE can go below the known-protein level.
        low = min(0, np.floor(values.min().min()/scale*5)/5*scale)
        ax.set(xlim=(-.9, len(nca)-.1), yticks=np.arange(-5, 6)/5*scale,
               xticks=list(range(len(nca))),
               xticklabels=[{"direct_nca": "Direct\nL2 NCA", "l1_conditioned_nca": "L1-cond.\nL2 NCA"}.get(m, style["models"][m]["label"]) for m in nca])
        ax.set_ylim(low, 1.02*scale)
        if low < 0:
            ax.axhline(0, color="#999999", ls="--", lw=.9, zorder=0)
        ax.tick_params(axis="x", length=0, pad=9, labelsize=9)
        labels(ax, "", ylabel)
        fig.legend(handles=handles(nca, markers_only=True), loc="upper center", bbox_to_anchor=(.51, .995),
                   frameon=False, fontsize=8.2, handlelength=1.2, handletextpad=.4, labelspacing=.7)
        save(fig, stem)

    errorbars(points, ["heldout_rejection", "ci_lo", "ci_hi"], 100, "{:.2f}", "Held-out rejection (%)", "rejection95_errorbars")
    errorbars(isolation, ["nie_mean", "nie_ci_lo", "nie_ci_hi"], 1, "{:.3f}", f"Mean NIE (k={config['rejection_k']})", "nie_mean_errorbars")

    class_order = style["class_order"]
    effects = paired_family_order(effects, class_order)
    present = [c for c in class_order if c in set(effects.cazy_class)]
    s = style["paired_effects"]
    # Both versions keep the rejection-based family order, so rows can be compared directly.
    for right, stem in [(("delta_rejection", "Δ held-out rejection (pp)", 100), "paired_family_effects"),
                        (("delta_nie", f"Δ mean NIE (k={config['rejection_k']})", 1), "paired_family_effects_nie")]:
        fig, axes = plt.subplots(1, 2, figsize=s["size_inches"], sharey=True)
        fig.subplots_adjust(left=s["left"], right=s["right"], bottom=s["bottom"], top=s["top"], wspace=.16)
        y = np.arange(1, len(effects)+1)
        colors = style["effect_colors"]
        for ax, metric, xlabel, scale in [
                (axes[0], "delta_centroid_nae", f"Δ family-centroid NAE (M={config['paired_parent_M']})", 1),
                (axes[1], *right)]:
            axis_style(ax, "x")
            values = effects[metric].to_numpy()*scale
            signs = np.where(values > 1e-10, colors["positive"], np.where(values < -1e-10, colors["negative"], colors["zero"]))
            mean, low, high = paired_summary.loc[metric, ["mean", "ci_lo", "ci_hi"]].to_numpy(float)*scale
            ax.axhspan(-.5, .5, color="#F4F4F4", zorder=-2)
            ax.axvline(0, color="#999999", ls="--", lw=.9, zorder=0)
            ax.hlines(y, 0, values, color=signs, alpha=.5, lw=1.1)
            ax.scatter(values, y, c=signs, s=28, edgecolor="white", linewidth=.6, zorder=3)
            ax.errorbar(mean, 0, xerr=[[mean-low], [high-mean]], fmt="D", color="#333333", ms=6,
                         markeredgecolor="white", markeredgewidth=.6, elinewidth=1.3, capsize=3)
            ax.annotate(f"{mean:+.3f}" if scale == 1 else f"{mean:+.2f}", (high, 0), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
            bound = scale if np.abs(values).max() <= scale else np.ceil(np.abs(values).max()/scale*5)/5*scale
            ax.set(xlim=(-bound, bound), xticks=np.array([-1, -.5, 0, .5, 1])*scale)
            ax.set_xlabel(xlabel, fontsize=12, labelpad=9)
            ax.tick_params(axis="y", length=0, labelsize=10)
            ax.axhline(.5, color="#cccccc", lw=.7)
        axes[0].set_yticks(np.arange(len(effects)+1))
        axes[0].set_yticklabels(["Family-macro mean", *effects.cazy_family])
        axes[0].get_yticklabels()[0].set_fontsize(9.5)
        axes[0].set_ylim(len(effects)+.6, -.7)
        axes[1].tick_params(axis="y", labelleft=False, left=False)
        separators = [i+.5 for i in range(1, len(effects)) if effects.cazy_class.iloc[i] != effects.cazy_class.iloc[i-1]]
        for boundary in separators:
            for ax in axes:
                ax.axhline(boundary, color="#dddddd", lw=.65)
        pos = axes[0].get_position()
        count_ax = fig.add_axes([.015, pos.y0, .115, pos.height], sharey=axes[0])
        counts = effects.n.to_numpy()
        nmax = counts.max()
        count_ax.barh(y, counts, left=nmax-counts, height=.6,
                      color=effects.cazy_class.map(style["class_colors"]), edgecolor="none")
        for position, count in zip(y, counts):
            count_ax.text(nmax*.98, position, str(count), ha="right", va="center", fontsize=8, color="white")
        count_ax.set(xlim=(0, nmax*1.03), ylim=axes[0].get_ylim(), xticks=[])
        count_ax.set_frame_on(False)
        count_ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        count_ax.text(.5, 0, "n proteins", transform=count_ax.get_yaxis_transform(), ha="center", va="center", fontsize=9, color="#555555")
        for boundary in [.5, *separators]:
            count_ax.axhline(boundary, color="#dddddd", lw=.65)
        sign_handles = [Line2D([], [], marker="o", color=colors[key], linestyle="none", ms=6, label=label)
                        for key, label in [("positive", "Increase"), ("negative", "Decrease"), ("zero", "Unchanged")]]
        sign_handles.append(Line2D([], [], marker="D", color="#333333", lw=1.3, ms=6, label="Macro mean + 95% CI"))
        fig.legend(handles=sign_handles, loc="upper center", bbox_to_anchor=(.62, .992), ncol=4,
                   frameon=False, fontsize=10.5, columnspacing=1.8)
        fig.legend(handles=[Patch(facecolor=style["class_colors"][c], label=c) for c in present],
                   loc="upper center", bbox_to_anchor=(.62, .95), ncol=len(present), frameon=False, fontsize=9,
                   title=style["parent_label"], title_fontsize=9, handlelength=1.3)
        save(fig, stem)

    write_json(destination / "artifacts/audit/plotting_config.json", style)
    write_json(destination / "artifacts/audit/figure_manifest.json", dict(status="passed", font_path=font_path,
        renderer_sha256=digest(__file__), input_sha256=results.read_inputs, outputs=exports))
    print(f"Saved {len(exports)} PNG figures with integrated legends: {figures}", flush=True)
