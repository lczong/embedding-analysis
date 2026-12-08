"""Resolve registry-backed inputs for one system without touching the published configs."""
import json
from pathlib import Path

from ..held_out.validation import require

REPOSITORY = Path(__file__).resolve().parents[4]
PROBES = ["ood", "shuffled", "idr"]


def load(path):
    config = json.loads(Path(path).read_text())
    config["_path"] = str(Path(path).resolve())
    require(config["primary_k"] in config["ks"], "Primary k missing from grid")
    require(config["lof"]["floor_minimum"] > 0, "The denominator floor must be positive")
    return config


def output_root(config, system):
    return Path(config["output_root"].format(system=system))


def space_directory(config, system, space):
    """Default registry entry for a space, checked for dimension."""
    spec = config["spaces"][space]
    registry = json.loads((Path(config["project_root"]) / config["registry"]).read_text())
    found = [e for e in registry["representations"] if e["dataset"] == system and e["default"]
             and e["model"] == config["registry_model"] and e["route"] == spec["registry_route"]]
    require(len(found) == 1 and found[0]["dimension"] == spec["dimension"], f"Ambiguous registry entry: {system}/{space}")
    return f"{config['embedding_root']}/{found[0]['directory']}"


def dataset_paths(config, system, space):
    """Project-relative path of every dataset role."""
    info = config["systems"][system]
    names = {**info["datasets"], **info.get("dataset_overrides", {}).get(space, {})}
    directory = space_directory(config, system, space)
    return {role: f"{directory}/{name}" for role, name in names.items()
            if role != "held_out" or "held_out_model" in config["spaces"][space]}


def boundary_config(config, system):
    """In-memory config accepted by the official boundary sampling and data readers."""
    routes = {}
    for space, spec in config["spaces"].items():
        paths = dataset_paths(config, system, space)
        routes[spec["route"]] = dict(dimensions=spec["dimension"], datasets={
            role: dict(format="csv", path=paths[role]) for role in ["train", *PROBES]})
    return dict(system=system, seed=config["seed"], _root=config["project_root"], routes=routes,
                preprocessing=config["preprocessing"], experiments=dict(boundary=config["boundary"]))
