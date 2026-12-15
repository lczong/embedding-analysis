"""Export the isolated Fig. 6 review set from validated mean-distance statistics."""
import json
import sys
from pathlib import Path

import matplotlib as mpl

from .absolute_plot import plot_absolute
from .arrow_plot import plot_arrows
from .plotting import plot_all


def render(root, stage):
    out = root / "_versions/t015_mean_sk_nie"
    style = json.loads((root / "held-out/artifacts/audit/plotting_config.json").read_text())
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "fig6"})
    if stage == "main":
        plot_all(out, style)
    elif stage == "support":
        plot_arrows(out, style)
        plot_arrows(out, dict(style, arrow_color="direction"),
                    destination=out.with_name(out.name + "_arrow_direction"))
        plot_absolute(out, style)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve(), sys.argv[2])
