"""Stage-owned manifests, verified result reads, and cross-stage provenance."""
import json
from pathlib import Path

import pandas as pd

from .config import validate_local
from .validation import digest, require, write_json


STAGES = {
    "statistics": ("status.json", "result_manifest.json"),
    "local": ("local_status.json", "local_result_manifest.json"),
}


class Results:
    def __init__(self, output, *stages):
        self.output = Path(output).resolve()
        self.hashes, self.read_inputs = {}, {}
        for stage in stages:
            status, manifest = STAGES[stage]
            require(self.audit(status)["status"] == "complete", f"{stage} analysis incomplete")
            for relative, checksum in self.audit(manifest).items():
                require(relative not in self.hashes or self.hashes[relative] == checksum,
                        f"Conflicting stage manifests: {relative}")
                self.hashes[relative] = checksum

    def path(self, relative):
        path = (self.output / relative).resolve()
        require(path.is_relative_to(self.output), f"Result path leaves output directory: {relative}")
        require(relative in self.hashes, f"Unregistered result: {relative}")
        require(path.is_file() and digest(path) == self.hashes[relative], f"Modified result: {relative}")
        self.read_inputs[relative] = self.hashes[relative]
        return path

    def csv(self, relative):
        return pd.read_csv(self.path(relative))

    def audit(self, name):
        relative = f"artifacts/audit/{name}"
        # Pre-refactor outputs did not include audit records in their manifests.
        path = self.path(relative) if relative in self.hashes else self.output / relative
        return json.loads(path.read_text())


def write_manifest(output, stage, paths):
    output = Path(output)
    hashes = {relative: digest(output / relative) for relative in sorted(set(paths))}
    write_json(output / "artifacts/audit" / STAGES[stage][1], hashes)


def statistics_paths(config):
    """Declare only files produced by statistics, regardless of previous local runs."""
    paths = [f"tables/{name}.csv" for name in [
        "centroid_nae_per_family", "centroid_nae_summary", "centroid_nae_paired_effects",
        "supplement/parent_support_per_family", "supplement/parent_support_summary",
        "supplement/parent_support_paired_effects", "rejection_per_family",
        "rejection_operating_points", "rejection_paired_effects", "paired_family_effects",
        "paired_summary", "k_sensitivity_per_family", "k_sensitivity_operating_points",
        "m_sensitivity_per_family", "nie_per_family", "nie_summary", "nie_paired_effects"]]
    paths += ["tables/acceptance_rejection_curves.csv.gz", "tables/rejection_bootstrap_draws.csv.gz",
              "tables/nie_per_protein.csv.gz", "tables/nie_bootstrap_draws.csv.gz",
              "artifacts/parent_bootstrap_indices.npz"]
    for model, spec in config["models"].items():
        paths += [f"artifacts/{model}/{name}" for name in ["centroids.npz", "centroid_labels.csv"]]
        paths += [f"artifacts/scores/{model}/{name}.csv.gz" for name in ["centroid_nae", "centroid_neighbors"]]
        if spec["rejection"]:
            for role in ["calibration", "known_evaluation", "held_out"]:
                path = f"artifacts/scores/{model}/knn_{role}.csv.gz"
                paths += [path, path + ".json", str(Path(path).with_suffix(".validation.json"))]
    paths += [f"artifacts/audit/{name}" for name in ["analysis_config.json", "input_manifest.json",
              "environment.json", "source_manifest.json", "split_manifest.csv", "excluded_test.csv"]]
    return paths


def validate_local_provenance(results):
    """Allow local layout changes, but never mix embeddings or model identities."""
    config = results.audit("analysis_config.json")
    local_config = results.audit("local_config.json")
    validate_local(local_config)
    statistics_inputs = results.audit("input_manifest.json")
    local_inputs = results.audit("local_inputs.json")
    roles = ["train", "held_out"]
    required = {config["metadata"][role] for role in roles}
    for model in [m for m, s in config["models"].items() if s["rejection"]]:
        required.update(config["models"][model]["embeddings"][role] for role in roles)
    require(set(local_inputs) == required, "Local/statistics input mappings differ; rerun matching stages")
    for relative in required:
        require(relative in statistics_inputs
                and statistics_inputs[relative]["sha256"] == local_inputs[relative],
                f"Local/statistics input mismatch: {relative}; rerun matching stages")
    full_config = results.output / "artifacts/audit/local_analysis_config.json"
    if full_config.is_file():
        local = results.audit("local_analysis_config.json")
        require(local["comparison"] == config["comparison"], "Local/statistics model comparison differs")
        require([m for m, s in local["models"].items() if s["rejection"]]
                == [m for m, s in config["models"].items() if s["rejection"]],
                "Local/statistics rejection models differ")
        require(local.get("metadata_columns") == config.get("metadata_columns"),
                "Local/statistics metadata columns differ")
        require(local["normalization"] == config["normalization"], "Local/statistics normalization differs")
        for model in [m for m, s in config["models"].items() if s["rejection"]]:
            require(local["models"][model]["dimension"] == config["models"][model]["dimension"],
                    f"Local/statistics dimension differs: {model}")
            for role in roles:
                require(local["models"][model]["embeddings"][role] == config["models"][model]["embeddings"][role],
                        f"Local/statistics embedding mapping differs: {model}/{role}")
    return config, local_config
