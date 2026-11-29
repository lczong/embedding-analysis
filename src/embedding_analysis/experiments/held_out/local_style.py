"""Shared Arial typography, direct labels and existing-style KDE contours."""
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from adjustText import adjust_text
from scipy.stats import gaussian_kde


LABEL_COLOR_NOTE = "Labels: same class = dark class color; other class = gray; held-out = bold."


def family_label_colors(classes, heldout_family, palette):
    heldout_class = classes[heldout_family]
    return {family: palette[heldout_class] if cls == heldout_class else "#606060"
            for family, cls in classes.items()}


def add_contour(ax, points, color):
    draw_kde_contour(ax, np.asarray(points), color=color, percentile=70.0)


def add_family_labels(ax, nodes, xcol, ycol, heldout_family, label_colors=None):
    texts, anchors = [], []
    for family, group in nodes.groupby("cazy_family", sort=True):
        center = group[[xcol, ycol]].median().to_numpy(float)
        anchors.append(center)
        heldout = family == heldout_family
        color = label_colors[family] if label_colors else ("#111111" if heldout else "#353535")
        text = ax.text(*center, family, fontsize=10 if heldout else 8.5,
                       fontweight="bold" if heldout else "normal", color=color,
                       ha="center", va="center", zorder=60,
                       path_effects=[pe.withStroke(linewidth=2.5, foreground="white", alpha=.95)])
        texts.append(text)
    anchors = np.asarray(anchors)
    # Deterministic tie separation, while preserving the caller's random state.
    state = np.random.get_state()
    np.random.seed(42)
    try:
        _, arrows = adjust_text(texts, x=nodes[xcol].to_numpy(), y=nodes[ycol].to_numpy(),
                    target_x=anchors[:, 0], target_y=anchors[:, 1], ax=ax,
                    force_text=(.3, .4), force_static=(.08, .12), force_pull=(.02, .02),
                    expand=(1.15, 1.25), max_move=(10, 12), iter_lim=150,
                    ensure_inside_axes=True, min_arrow_len=3,
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=.6, alpha=.8),
                    zorder=59)
        if label_colors:
            for arrow in arrows:
                arrow.remove()
            for text, anchor in zip(texts, anchors):
                separation = np.linalg.norm(ax.transData.transform(text.get_position())-ax.transData.transform(anchor))
                if separation > 7:
                    ax.annotate("", xy=anchor, xytext=text.get_position(),
                                arrowprops=dict(arrowstyle="-", color=text.get_color(), lw=.65,
                                                alpha=.85, shrinkA=5, shrinkB=2), zorder=59)
    finally:
        np.random.set_state(state)


def draw_kde_contour(
    ax: plt.Axes,
    coords: np.ndarray,
    color: str,
    percentile: float = 70.0,
    gridsize: int = 140,
) -> None:
    """Draw one haloed 2-D KDE boundary enclosing the densest points."""
    if len(coords) < 10 or np.ptp(coords[:, 0]) == 0 or np.ptp(coords[:, 1]) == 0:
        return
    try:
        xy = coords.T
        kde = gaussian_kde(xy)
        point_density = kde(xy)
        level = float(np.quantile(point_density, 1.0 - percentile / 100.0))

        xlo, ylo = coords.min(axis=0)
        xhi, yhi = coords.max(axis=0)
        xpad = 0.10 * (xhi - xlo) + 1e-9
        ypad = 0.10 * (yhi - ylo) + 1e-9
        xs = np.linspace(xlo - xpad, xhi + xpad, gridsize)
        ys = np.linspace(ylo - ypad, yhi + ypad, gridsize)
        mesh_x, mesh_y = np.meshgrid(xs, ys)
        density = kde(np.vstack([mesh_x.ravel(), mesh_y.ravel()])).reshape(mesh_x.shape)
        contour = ax.contour(
            mesh_x, mesh_y, density, levels=[level], colors=[color],
            linewidths=1.55, linestyles="solid", zorder=40,
        )
        effects = [
            pe.Stroke(linewidth=2.8, foreground="white", alpha=0.78),
            pe.Normal(),
        ]
        if hasattr(contour, "collections") and contour.collections:
            for collection in contour.collections:
                collection.set_path_effects(effects)
        else:
            contour.set_path_effects(effects)
    except (np.linalg.LinAlgError, ValueError):
        # Collinear/tiny families can have a singular KDE covariance matrix.
        return
