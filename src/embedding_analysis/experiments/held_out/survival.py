"""Left-continuous empirical survival functions. Integrate with right endpoints."""
import numpy as np
import pandas as pd

from .validation import require


def survival(frame, family):
    values = frame.NIE.to_numpy()
    weights = (1 / frame.groupby("cazy_family").NIE.transform("size").to_numpy()
               if family else np.ones(len(frame)))
    x, inverse = np.unique(np.r_[values, -1., 0., .9, 1.], return_inverse=True)
    mass = np.bincount(inverse[:len(values)], weights=weights, minlength=len(x))
    y = mass[::-1].cumsum()[::-1]
    return pd.DataFrame(dict(threshold=x, survival=y / y[0]))


def curves(proteins):
    tables = []
    for (model, role), frame in proteins.groupby(["model", "role"]):
        for weight in ("family", "protein"):
            tables.append(survival(frame, weight == "family").assign(
                model=model, role=role, weighting=weight))
    return pd.concat(tables, ignore_index=True)


def plot(style, models, iso, acceptance, points, table, save):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    for kind in ("acceptance_rejection", "nie_survival", "nie_survival_dual_axis"):
        dual = kind.endswith("axis")
        ar = kind == "acceptance_rejection"
        for zoom in (False, True):
            fig = plt.figure(figsize=(6.5, 8.1))
            ax = fig.add_axes([.145, .25, .8, 5.2 / 8.1])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=style["grid_color"], lw=.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, 1)
            ax.axvline(.95 if ar else .9, ls="--", lw=1, color="#888888")
            handles = []
            if ar:
                ax.set(xlim=(.9 if zoom else 0, 1), xlabel="Known-family acceptance",
                       ylabel="Held-out isolation rate (family-weighted)")
                ax.set_xticks(np.linspace(.9, 1, 5) if zoom else np.linspace(0, 1, 6))
            else:
                ticks = np.array([.6, .7, .8, .9, 1] if zoom else [-1, -.5, 0, .5, .9, 1])
                ax.set(xlim=(ticks[0], 1), xlabel="NIE threshold",
                       ylabel=("Held-out isolation rate (family-weighted, NIE ≥ x)" if dual
                               else "Family-weighted fraction with NIE ≥ x"))
                ax.set_xticks(ticks, [f"{x:+g}" if x else "0" for x in ticks], fontsize=10)
                if not zoom:
                    ax.axvline(0, ls=":", lw=.9, color="#aaaaaa")
                ax.plot(ticks, (1-ticks)/2, "--", color="#BBBBBB", lw=1.6)
                if dual:
                    top = ax.secondary_xaxis("top", functions=(lambda x: (x+1)/2, lambda a: 2*a-1))
                    top.set_xticks((ticks+1)/2, [f"{(x+1)/2:.0%}" for x in ticks], fontsize=9)
                    top.set_xlabel("Known calibration acceptance", labelpad=8)
                if not zoom:
                    for axis in ([ax, top] if dual else [ax]):
                        axis.get_xticklabels()[-2].set_ha("right")
                        axis.get_xticklabels()[-1].set_ha("left")
            for model in models:
                s, row = style["models"][model], iso.loc[model]
                color = s["color"]
                label = f"{s['label']}    R95 {row.rejection95:.3f}"
                if ar:
                    part = acceptance[acceptance.model == model].sort_values("threshold", kind="stable")
                    ax.plot(part.known_acceptance, part.heldout_rejection, color=color, lw=2)
                    point = points.loc[model, "known_acceptance"]
                    label += f"    AUROC (known eval) {row.auroc_known_evaluation_vs_held_out:.3f}"
                else:
                    point = .9
                    for role, weight, ls, width in [("known_evaluation", "protein", "--", 1),
                                                    ("held_out", "family", "-", 2)]:
                        part = table[(table.model == model) & (table.role == role) &
                                     (table.weighting == weight)]
                        ax.step(part.threshold, part.survival, where="pre", color=color,
                                ls=ls, lw=width, zorder=width+1)
                    label += f"    Mean NIE {row.nie_mean:.3f}"
                    if dual:
                        label += f"  (AUROC calib {row.auroc_calibration_vs_held_out:.3f})"
                ax.plot(point, row.rejection95, ls="none", marker=s["marker"], color=color,
                        ms=8, markeredgecolor="white", zorder=5)
                handles.append(Line2D([], [], color=color, marker=s["marker"], lw=2, label=label))
            if not ar:
                handles += [Line2D([], [], color="#999999", ls="--", label="Uniform reference"),
                            Line2D([], [], color="#555555", ls="--",
                                   label="Known evaluation (protein-weighted, model colours)")]
            legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .012),
                                fontsize=9, facecolor="white", edgecolor="#cccccc", framealpha=.94)
            fig.canvas.draw()
            require(legend.get_window_extent().y1 < ax.xaxis.label.get_window_extent().y0,
                    "Legend overlaps axis title")
            for axis in ([ax, top] if dual else [ax]):
                boxes = [t.get_window_extent() for t in axis.get_xticklabels()]
                require(all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:])), "Overlapping ticks")
            save(fig, kind + ("_zoom" if zoom else "_full"), square_axes=ax, formats=("pdf", "svg"))
