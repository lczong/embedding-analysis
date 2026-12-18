"""Build a new Fig. 6/S6 review tree. Release only after visual inspection."""
import argparse
import datetime
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image
from threadpoolctl import threadpool_limits

from ..held_out.validation import digest, require, versions, write_json
from .audit import FORMATS, boundary, check_triplet, clean, inventory, release
from .inputs import Inputs, MAIN, MODELS, ROOT, SUPP, SYSTEMS
from .layout import INK, RED, SUB, typography
from .local import legend, local
from .plots import arrows, centroid, comparison, isolation


def contact(main):
    """Overview for inspection. All panels are also available separately at full size."""
    fig = plt.figure(figsize=(14, 17))
    fig.text(.029, .968, "Figure 6", weight="bold", fontsize=19, color=RED)
    fig.text(.153, .968, "Held-out families", fontsize=19, color=INK)
    fig.text(.971, .969, "CAZy  /  Peptidase", ha="right", fontsize=13, color=SUB)

    def place(name, box):
        ax = fig.add_axes(box)
        with Image.open(main / (name + ".png")) as im:
            ax.imshow(im, interpolation="lanczos")
        ax.axis("off")

    def section(x, y, name):
        fig.text(x, y, name, weight="bold", fontsize=12, va="bottom")
        fig.add_artist(plt.Line2D([x, x+.456], [y-.004, y-.004], transform=fig.transFigure,
                                  color="#d4d9df", lw=.8))

    section(.029, .932, "A    Parent agreement")
    for i, s in enumerate(SYSTEMS):
        x = .029+.231*i
        fig.text(x+.112, .909, SYSTEMS[s], ha="center", fontsize=11, weight="bold", color=SUB)
        place("protein_nae/"+s, [x, .774, .225, .131])
        place("centroid_nae/"+s, [x, .609, .225, .160])
    section(.029, .583, "B    External isolation")
    for i, name in enumerate(("full", "zoom")):
        place("isolation_curves/both_"+name, [.029, .404-.177*i, .456, .173])
    section(.029, .202, "C    External and internal distance")
    place("dual_distance_xy/both", [.029, .018, .456, .176])
    section(.516, .932, "D    Local neighborhoods")
    for i, case in enumerate(MAIN):
        place("local_tsne/"+case, [.516, .730-.207*i, .456, .196])
    place("local_tsne/legend", [.516, .030, .456, .068])
    fig.savefig(main/"fig6_main_contact_sheet.png", dpi=300)
    plt.close(fig)


def draw(stage, inputs, report):
    main, supp = stage/"main_panels", stage/"supp_panels"
    checks = report["triplets"] = {}
    local_log = report["rendered_coordinates"] = []
    arrow_log = report["arrows"] = []

    def check(path):
        checks[str(path.relative_to(stage))] = check_triplet(path)
        print("Checked", path.relative_to(stage), flush=True)

    def save(fig, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        for text in fig.findobj(mpl.text.Text):
            if text.get_visible():
                clean(text.get_text())
        for suffix in FORMATS:
            fig.savefig(path.with_suffix("."+suffix), dpi=300)
        plt.close(fig)
        check(path)

    for s, level in zip(SYSTEMS, ("class", "type")):
        # Reuse T006 verbatim for Act A. No calls to the NAE scoring pipeline.
        source = inputs.outputs.parents[1]/"NAE/figures/publication"/s/"held_out_vs_train"
        stem = main/"protein_nae"/s
        stem.parent.mkdir(exist_ok=True, parents=True)
        for ext in FORMATS:
            original = source/f"{level}_nae_survival_k50.{ext}"
            sha = inputs.record(original)
            require(digest(shutil.copyfile(original, stem.with_suffix("."+ext))) == sha, "T006 copy error")
        check(stem)
        save(centroid(inputs, s), main/"centroid_nae"/s)
    for systems in [("cazy",), ("peptidase",), tuple(SYSTEMS)]:
        name = "both" if len(systems) == 2 else systems[0]
        for zoom in (False, True):
            suffix = "_zoom" if zoom else "_full"
            save(isolation(inputs, systems, zoom), main/"isolation_curves"/(name+suffix))
        save(comparison(inputs, [(s, MODELS[-1]) for s in systems]), main/"dual_distance_xy"/name)
    for s in SYSTEMS:
        save(comparison(inputs, [(s, m) for m in MODELS], True), supp/"dual_distance_xy_3spaces"/s)
    save(legend(), main/"local_tsne/legend")
    for case in MAIN + SUPP:
        path = main/"local_tsne" if case in MAIN else supp/"local_tsne_2col_supp"
        save(local(inputs, case, MODELS[1:], local_log), path/case)
        if case in MAIN:
            save(local(inputs, case, MODELS, local_log), supp/"local_tsne_3col_main"/case)
    for s in SYSTEMS:
        for metric in ("r95", "x"):
            save(arrows(inputs, s, metric, arrow_log), supp/"arrows_external"/s/f"arrows_nae_vs_{metric}")
    require(len(checks) == 34 and len(local_log) == 32 and len(inputs.coordinates) == 24, "Incomplete build")
    contact(main)


def regression():
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    result = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": str(ROOT/"src")})
    print(result.stdout[-1300:], flush=True)
    result.check_returncode()
    require(result.stdout.strip().endswith("OK"), "Incomplete unit tests")
    return dict(command=cmd, passed=int(re.search(r"Ran (\d+) tests", result.stdout)[1]),
                summary=result.stdout.strip().splitlines()[-3:])


def build(outputs, since):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()

    t = time.monotonic()
    font = typography()
    inputs = Inputs(outputs)
    for weight in ("normal", "bold"):
        inputs.record(Path(findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)))
    l1 = inputs.metrics.xs(MODELS[-1], level="model")
    totals = l1[["known", "known_below", "held_out", "held_below", "held_below_over_gate"]].sum().to_dict()
    require(list(totals.values()) == [264, 0, 31, 30, 19], "L1c anchors")
    report = dict(inputs_root=str(outputs), since=since, commit=git("rev-parse", "HEAD"),
                  branch=git("branch", "--show-current"), environment=versions(), platform=platform.platform(),
                  font=font, dpi=300, inputs_sha256=inputs.hashes, coordinates=inputs.coordinates,
                  anchors=inputs.metrics.reset_index().to_dict("records"), l1c=totals,
                  max_error_pp=float(inputs.metrics.error_pp.max()), mismatch=int(inputs.metrics.mismatch.sum()),
                  checked_proteins=int(inputs.metrics.proteins.sum()), k=10, M=10,
                  protein_nae="T006 original files, k=50", local="B-Royal-Violet")
    report["environment"].update({n: importlib.metadata.version(n) for n in ("contourpy", "pypdf")})
    report["sources_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in
                                [*sorted(Path(__file__).parent.glob("*.py")), ROOT/"tests/test_fig6_final.py"]}
    report["unit_tests"] = regression()
    cache = ROOT/".cache"
    cache.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="t022-", dir=cache))
    print("Stage", stage, flush=True)
    (stage/"tables").mkdir()
    inputs.metrics.to_csv(stage/"tables/fig6_metrics_summary.csv")
    inputs.headers.to_csv(stage/"tables/local_tsne_header_metrics.csv")
    start = time.monotonic()
    with threadpool_limits(limits=1):
        draw(stage, inputs, report)
    report["render_and_audit_seconds"] = time.monotonic()-start
    report["boundary"] = boundary(outputs, since)
    report["artifacts_sha256"] = inventory(stage)
    report["elapsed_seconds"] = time.monotonic()-t
    report["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(stage/"manifest.json", report)
    print(stage/"manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT.parent/"embedding-analysis/outputs")
    parser.add_argument("--since", help="UTC start for find -newermt")
    parser.add_argument("--release", type=Path, help="A visually inspected stage")
    args = parser.parse_args()
    if args.release:
        release(args.release.resolve(), args.outputs.resolve())
    else:
        build(args.outputs.resolve(), args.since or datetime.datetime.now(datetime.timezone.utc).isoformat())
