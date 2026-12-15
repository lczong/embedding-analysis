"""Configuration loading and supported analysis contracts."""
import copy
import json
from importlib.resources import files
from pathlib import Path

from .validation import require


def default_config(name):
    return Path(str(files(__package__).joinpath("defaults", name)))


def positive_grid(values, name):
    require(isinstance(values, list) and bool(values)
            and all(type(value) is int and value > 0 for value in values)
            and values == sorted(set(values)),
            f"{name} must contain unique positive integers in ascending order")


def validate_local(config):
    require(config["reference"] == "full_train", "Local reference must be full training set")
    require(config["selection"] == "mean_distance_to_centroid_nearest_member",
            "Unsupported local family selection")
    require(config["shared_scale"] is True, "Only within-family shared scales are supported")
    require(type(config["family_count"]) is int and config["family_count"] > 0,
            "Local family_count must be a positive integer")
    require(config["tsne"]["perplexity"] > 0 and config["tsne"]["max_iter"] >= 250,
            "Invalid t-SNE settings")
    require(config["mds"]["eps"] > 0 and config["mds"]["max_iter"] > 0, "Invalid MDS settings")


def load_config(path):
    config = copy.deepcopy(path) if isinstance(path, dict) else json.loads(Path(path).read_text())
    require(config["normalization"] == "row_l2_float32", "Unsupported normalization")
    require(config["quantile_method"] == "higher", "Quantile convention must be higher")
    require(0 < config["calibration_target"] < 1, "Calibration target must lie in (0, 1)")
    positive_grid(config["parent_M"], "M grid")
    for key in ["parent_curve_M", "sensitivity_M"]:
        config.setdefault(key, config["parent_M"])
        positive_grid(config[key], key)
        require(set(config[key]) <= set(config["parent_M"]), f"{key} must be a subset of parent_M")
    require(config["paired_parent_M"] in config["parent_M"], "Paired M must be in the support grid")
    config.setdefault("rejection_ks", [config["rejection_k"]])
    positive_grid(config["rejection_ks"], "k grid")
    require(config.setdefault("distance_aggregation", "kth") in ("kth", "mean"), "Invalid distance_aggregation")
    require(type(config["rejection_k"]) is int and config["rejection_k"] in config["rejection_ks"],
            "Primary k missing from grid")
    comparison = config["comparison"]
    require(set(comparison) == {"baseline", "conditioned"}
            and len(set(comparison.values())) == 2, "Comparison must name two distinct models")
    require(set(comparison.values()) <= {m for m, s in config["models"].items() if s["rejection"]},
            "Rejection models differ from comparison")
    for name in ["threads", "query_batch_size", "csv_chunk_size",
                 "parent_bootstrap_replicates", "rejection_bootstrap_replicates"]:
        require(type(config[name]) is int and config[name] > 0, f"{name} must be a positive integer")
    if "local" in config:
        validate_local(config["local"])
    return config


def load_style(path):
    """Older style overrides inherit newly introduced palette settings."""
    style = json.loads(default_config("plotting.json").read_text())
    style.update(copy.deepcopy(path) if isinstance(path, dict) else json.loads(Path(path).read_text()))
    return style


def repository_analysis(cfg):
    """Translate the repository's route names into the original paired-model contract."""
    from ...config import merge

    require(cfg['system'] in ['cazy', 'peptidase'], 'Unsupported held-out system')
    require('held_out' in cfg['experiments'], 'Use a config with experiments.held_out')
    columns = cfg['metadata']
    require([columns[key] for key in ['id_column', 'class_column', 'family_column']]
            == ['sequence_id', f"{cfg['system']}_class", f"{cfg['system']}_family"],
            'Unsupported held-out metadata columns')
    settings = cfg['experiments']['held_out']
    config = merge(json.loads(default_config('analysis.json').read_text()), settings)
    if 'expected_counts' in settings:
        config['expected_counts'] = copy.deepcopy(settings['expected_counts'])
    config['seed'] = cfg['seed']
    config['metadata_columns'] = [columns[k] for k in ['id_column', 'class_column', 'family_column']]
    config['metadata'] = {role: columns['files'][source]
                          for role, source in [('train', 'train'), ('test', 'test'), ('held_out', 'unseen')]}
    config['models'] = {}
    routes = []
    for model, spec in settings['models'].items():
        route = spec['route']
        require(route in cfg['routes'], f'Unknown held-out route: {route}')
        routes.append(route)
        info = cfg['routes'][route]
        embeddings = {}
        roles = [('train', 'train'), ('held_out', 'unseen')]
        if spec['rejection']:
            roles.insert(1, ('test', 'test'))
        for role, source in roles:
            require(source in info['datasets'], f'{route} requires {source} input')
            dataset = info['datasets'][source]
            require(dataset['format'] == 'csv' and 'path' in dataset and 'paths' not in dataset,
                    'Held-out preserves the original single-file CSV reader')
            embeddings[role] = dataset['path']
        config['models'][model] = dict(dimension=info['dimensions'], rejection=spec['rejection'],
                                      embeddings=embeddings)
    require(len(set(routes)) == len(routes), 'Held-out models must map to distinct routes')
    config['external_embedding_roots'] = cfg.get('external_embedding_roots', [])
    config = load_config(config)
    order = list(config['models'])
    require(order.index(config['comparison']['baseline']) < order.index(config['comparison']['conditioned']),
            'Baseline must precede conditioned model for paired support differences')
    return config
