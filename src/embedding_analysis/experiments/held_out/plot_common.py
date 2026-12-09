"""Shared typography, family ordering, and checked PNG export."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np

from .validation import digest, require


def configure_font(font):
    path = findfont(FontProperties(family=font), fallback_to_default=False)
    plt.rcParams.update({"font.family": font, "font.sans-serif": [font],
                         "mathtext.fontset": "custom", "mathtext.rm": font,
                         "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold", "mathtext.cal": font})
    return path


def paired_family_order(frame, class_order):
    frame = frame.copy()
    frame["_class"] = frame.cazy_class.map({cls: i for i, cls in enumerate(class_order)})
    require(frame._class.notna().all(), "Parent class missing from plotting order")
    frame["_number"] = frame.cazy_family.str.extract(r"(\d+)")[0].astype(int)
    return frame.sort_values(["_class", "delta_rejection", "_number"]).reset_index(drop=True)


def validate_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    visible = list(fig.legends) + list(fig.texts)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            visible.append(ax.get_legend())
        # Axes children include the center, left, and right titles.
        visible += [item for item in ax.get_children() if isinstance(item, matplotlib.text.Text)]
        visible += [ax.xaxis.label, ax.yaxis.label]
        for axis in [ax.xaxis, ax.yaxis]:
            lo, hi = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if lo <= tick.get_loc() <= hi:
                    visible += [tick.label1, tick.label2]
    overflow = []
    for item in visible:
        if not item.get_visible() or (hasattr(item, "get_text") and not item.get_text()):
            continue
        box = item.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            overflow.append(str(item))
    require(not overflow, f"Clipped text or legend: {overflow}")
    return renderer


def save_figure(fig, output, relative, dpi, square_axes=None, formats=(), **metadata):
    """Validate every plot type before saving, and return its manifest entry.

    `formats` adds vector copies next to the PNG.
    """
    try:
        renderer = validate_canvas(fig)
        ratio = None
        if square_axes is not None:
            box = square_axes.get_window_extent(renderer)
            ratio = box.width / box.height
            np.testing.assert_allclose(ratio, 1, atol=1e-12, rtol=0)
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor="white")
        if formats:
            copies = {}
            for suffix in formats:
                fig.savefig(path.with_suffix(f".{suffix}"), facecolor="white",
                            metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(suffix))
                copies[suffix] = digest(path.with_suffix(f".{suffix}"))
            metadata["vector_sha256"] = copies
        return dict(path=relative, sha256=digest(path), size_inches=fig.get_size_inches().tolist(),
                    axes_width_height_ratio=ratio, legend_integrated=True, text_within_canvas=True,
                    **metadata)
    finally:
        plt.close(fig)
