"""Read-only T015 / T017 joins. All checks run before creating a result directory."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..held_out.validation import digest, require

ROOT = Path(__file__).resolve().parents[4]
SYSTEMS = {"cazy": "CAZy", "peptidase": "Peptidase"}
MODELS = ("esm2", "direct_nca", "l1_conditioned_nca")
MAIN = ("GH6", "AA2", "C111", "A32")
SUPP = ("S78", "GH4", "GH141", "PL10", "M09", "C18")
CAZY = {"GH6", "AA2", "GH4", "GH141", "PL10"}
GRID = (1, 3, 5, 10, 15)
KINDS = ("known_evaluation", "held_out")
# Reference counts of known, held out, held out below diagonal, held out in shaded region.
COUNTS = {"cazy": (151, 21, 20, 13), "peptidase": (113, 10, 10, 6)}
EXPECTED = {
    "cazy": [(0.12788929641246796, "0.673", "6.7"), (0.833533787727356, "0.887", "45.9"),
             (0.7222452342510224, "0.930", "64.3")],
    "peptidase": [(0.13934579193592073, "0.779", "15.7"), (0.7678571283817291, "0.947", "67.6"),
                  (0.5980839133262634, "0.924", "57.0")],
}


def system(family):
    return "cazy" if family in CAZY else "peptidase"


def point_hash(frame):
    """Hash every ID and both IEEE coordinates, independent of marker paint order."""
    rows = frame.set_index("sequence_id", verify_integrity=True).sort_index()
    h = hashlib.sha256()
    for key, x, y in rows[["x", "y"]].itertuples():
        h.update(f"{key}\t{x.hex()}\t{y.hex()}\n".encode())
    return h.hexdigest()


def check_rejection(frame, tau):
    require(tau > 0 and frame.k.eq(10).all() and np.isfinite(frame.distance).all(), "Invalid distances")
    ratio = frame.distance / tau
    require(frame.rejected.dtype == bool and (ratio.gt(1) == frame.rejected).all(),
            "Protein rejection mismatch")
    return ratio


def percent_curve(frame, role):
    weight = "family" if role == "held_out" else "protein"
    block = frame[frame.role.eq(role) & frame.weighting.eq(weight)].sort_values("threshold")
    x = (block.threshold.to_numpy() + 1) / 2 * 100
    y = block.survival.to_numpy() * 100
    require(len(x) and x[0] == 0 and x[-1] == 100 and np.all(np.diff(x) > 0) and
            np.all(np.diff(y) <= 0) and y[0] == 100 and y[-1] >= 0, "Invalid survival curve")
    return x, y


def check_gate(curve, r95):
    x, y = curve
    require(np.count_nonzero(x == 95) == 1, "Missing or duplicate gate")
    point = float(y[x == 95].item())
    error = abs(point - r95 * 100)
    require(error < 1e-12, f"Gate error {error} pp")
    return point, error


def bridge(raw):
    rows = raw[raw.kind.isin(KINDS)].copy()
    require(not rows.duplicated(["kind", "truth"]).any(), "Repeated family")
    rows["x"], rows["y"] = rows.E_ext, -rows.I_knn
    require(np.isfinite(rows[["x", "y"]]).all().all(), "Non-finite bridge point")
    return rows[["kind", "truth", "n", "x", "y", "R95_frac"]]


class Inputs:
    def __init__(self, outputs):
        self.outputs = Path(outputs).resolve()
        self.hashes, self.styles, self.bands, self.curves, self.xy = {}, {}, {}, {}, {}
        self.proteins, self.nodes, self.coordinates, self.directions = {}, {}, {}, {}
        self.families, self.metrics, self.headers = [], [], []
        self.benchmark = self.outputs / "_versions/pilot_t017_discovery_metrics_benchmark"
        self.t017 = self.json(self.benchmark / "manifest.json")["sha256"]
        self.anchors = self.csv(self.benchmark / "tables/anchors.csv", self.t017["tables/anchors.csv"]).set_index(
            ["system", "model"], verify_integrity=True)
        for s in SYSTEMS:
            self.load_system(s)
        self.metrics = pd.DataFrame(self.metrics).set_index(["system", "model"])
        self.families = pd.concat(self.families).set_index(["system", "model", "cazy_family"],
                                                          verify_integrity=True)
        for s in SYSTEMS:
            self.load_nodes(s)
        self.headers = pd.DataFrame(self.headers).set_index(["system", "model", "family"])

    def record(self, path, expected=None):
        value = digest(path)
        require(value == self.hashes.setdefault(str(path), value), f"Changed input {path}")
        require(expected is None or value == expected, f"Hash mismatch {path}")
        return value

    def json(self, path):
        self.record(path)
        return json.loads(path.read_text())

    def csv(self, path, expected=None):
        self.record(path, expected)
        return pd.read_csv(path, float_precision="round_trip")

    def load_system(self, s):
        self.styles[s] = self.json(ROOT / f"configs/{s}_held_out.json")["plot"]["held_out"]
        base = self.outputs / s / "_versions/t015_mean_sk_nie"
        audit = self.json(base / "manifest.json")
        require(audit["system"] == s and audit["distance_aggregation"] == "mean" and audit["k"] == 10,
                "Expected frozen T015 mean distances")

        def table(name):
            key = "tables/" + name + ".csv" + (".gz" if name in {"nie_per_protein", "nie_survival_curves"} else "")
            return self.csv(base / key, audit["extra_tables"][Path(key).name])

        bands = table("centroid_nae_summary")
        self.bands[s] = bands[bands.M.isin(GRID)].sort_values("M")
        means = table("centroid_nae_per_family").query("M == 10")
        shifts = table("diff_vs_sk_per_family")
        self.directions[s] = shifts[shifts.model == MODELS[-1]].set_index("cazy_family").direction_mean
        rates = table("rejection_per_family")
        summary = table("nie_summary").set_index("model", verify_integrity=True)
        curves, proteins = table("nie_survival_curves"), table("nie_per_protein")
        for model, expected in zip(MODELS, EXPECTED[s]):
            key = s, model
            row, anchor = summary.loc[model], self.anchors.loc[key]
            auroc, r95 = row.auroc_calibration_vs_held_out, row.rejection95
            require((anchor.tau, f"{auroc:.3f}", f"{100*r95:.1f}") == expected and
                    abs(anchor.r95 - r95) < 1e-14 and row.k == 10, f"Anchor mismatch {key}")
            part = proteins[proteins.model == model].copy()
            require(len(part) and not part.duplicated(["role", "sequence_id"]).any(), "Protein IDs")
            part["ratio"] = check_rejection(part, anchor.tau)
            held = part[part.role == "held_out"]
            require(len(held) == row.n_held_out, "Missing queries")
            require(set(part.role) == set(KINDS), "Unexpected query roles")
            self.proteins[key] = held
            self.curves[key] = {role: percent_curve(curves[curves.model == model], role) for role in KINDS}
            point, error = check_gate(self.curves[key]["held_out"], r95)
            path = f"{s}/{model}/a_clusters.csv"
            xy = self.xy[key] = bridge(self.csv(self.benchmark / path, self.t017[path]))
            known, unseen = (xy[xy.kind == role] for role in KINDS)
            below = int((unseen.y < unseen.x).sum())
            joint = int(((unseen.y < unseen.x) & (unseen.x > 1)).sum())
            known_below = int((known.y < known.x).sum())
            require((len(known), len(unseen)) == COUNTS[s][:2], f"Bridge counts {key}")
            if model == MODELS[-1]:
                require((below, joint) == COUNTS[s][2:] and known_below == 0, f"L1c separation {s}")
            band = self.bands[s].query("model == @model")
            require(tuple(band.M) == GRID and (band.ci_lo <= band["mean"]).all() and
                    (band["mean"] <= band.ci_hi).all(), "Centroid bands")
            self.metrics.append(dict(system=s, model=model, tau95=anchor.tau, auroc=auroc,
                                     r95_pct=100*r95, gate_pct=point, error_pp=error,
                                     centroid_nae_M10=band.loc[band.M == 10, "mean"].item(),
                                     proteins=len(part), mismatch=0, known=len(known), known_below=known_below,
                                     held_out=len(unseen), held_below=below, held_below_over_gate=joint))
            f = means[means.model == model].set_index("cazy_family", verify_integrity=True).copy()
            u = unseen.set_index("truth")
            require(set(u.index) == set(f.index) == set(held.cazy_family), "Family key mismatch")
            f[["x", "y"]] = u[["x", "y"]]
            f["rejection_mean"] = (shifts[shifts.model == model].set_index("cazy_family").rejection_mean
                                   if model != "esm2" else rates[rates.model == model].set_index("cazy_family").rejection)
            require((f.n == u.loc[f.index, "n"]).all() and
                    (abs(f.rejection_mean - u.R95_frac) < 1e-12).all() and
                    (abs(f.rejection_mean - held.groupby("cazy_family").rejected.mean()) < 1e-12).all(),
                    f"Family rates {key}")
            self.families.append(f.assign(system=s).reset_index())

    def load_nodes(self, s):
        base = self.outputs / s / "held-out"
        audit = self.json(base / "artifacts/audit/local_result_manifest.json")
        for family in MAIN + SUPP:
            if system(family) != s:
                continue
            for model in (MODELS if family in MAIN else MODELS[1:]):
                path = f"artifacts/local/tsne/{family}.{model}.coordinates.csv"
                stamp = self.json(base / (path + ".json"))
                require(audit[path] == stamp["sha256"], "Coordinate stamp mismatch")
                frame = self.csv(base / path, audit[path])
                q = frame.node_role.eq("heldout")
                held = self.proteins[s, model]
                held = held[held.cazy_family == family].set_index("sequence_id", verify_integrity=True)
                require(set(frame.loc[q, "sequence_id"]) == set(held.index) and
                        frame.cazy_family.eq(family).equals(q) and frame.node_role[~q].eq("known_reference").all()
                        and np.isfinite(frame[["x", "y"]]).all().all(), f"Coordinate join {family}")
                frame["ratio"] = frame.sequence_id.map(held.ratio).where(q)
                self.nodes[family, model] = frame
                self.coordinates[f"{family}.{model}"] = dict(rows=len(frame), file_sha256=audit[path],
                                                              points_sha256=point_hash(frame))
                f = self.families.loc[s, model, family]
                require(len(held) == f.n and abs(held.rejected.mean() - f.rejection_mean) < 1e-12,
                        "Local header mismatch")
                self.headers.append(dict(system=s, model=model, family=family, n=int(f.n),
                                         accepted=int((~held.rejected).sum()), isolated=int(held.rejected.sum()),
                                         centroid_nae=f.nae, rejection_mean=f.rejection_mean,
                                         r95_pct=100*f.rejection_mean, x=f.x, y=f.y,
                                         tau95=self.anchors.loc[(s, model), "tau"],
                                         r95_source="rejection" if model == "esm2" else "rejection_mean"))
