"""Parameter grids computed from the same full-training reference and saved scores."""
import pandas as pd

from .rejection import evaluate_threshold


def calculate(scores, parent, config, output):
    rows, points = [], []
    for model, roles in scores.items():
        cal, known, held = [roles[r] for r in ["calibration", "known_evaluation", "held_out"]]
        for k in config.get("rejection_ks", [config["rejection_k"]]):
            family, point = evaluate_threshold(
                cal, known, held, config["calibration_target"],
                config["quantile_method"], column=f"score_k{k}")
            rows.append(family.assign(model=model, k=k, threshold=point["threshold"]))
            points.append(dict(model=model, k=k, **point))
    pd.concat(rows, ignore_index=True).to_csv(output / "tables/k_sensitivity_per_family.csv", index=False)
    pd.DataFrame(points).to_csv(output / "tables/k_sensitivity_operating_points.csv", index=False)
    parent = parent[parent.M.isin(config.get("sensitivity_M", config["parent_M"]))]
    parent.drop(columns=["support", "maximum_possible_support"], errors="ignore").to_csv(
        output / "tables/m_sensitivity_per_family.csv", index=False)
