import copy
import json
from pathlib import Path
import tempfile
import unittest

from embedding_analysis.experiments.held_out.config import default_config, load_config
from embedding_analysis.experiments.held_out.results import Results, statistics_paths, validate_local_provenance, write_manifest
from embedding_analysis.experiments.held_out.validation import write_json


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(default_config("analysis.json"))

    def test_invalid_or_ignored_configuration_is_rejected(self):
        for key, value, message in [("selection", "other", "selection"),
                                     ("shared_scale", False, "scales"),
                                     ("family_count", 0, "family_count")]:
            config = copy.deepcopy(self.config)
            config["local"][key] = value
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                write_json(path, config)
                with self.assertRaisesRegex(ValueError, message):
                    load_config(path)

    def test_statistics_manifest_excludes_local_and_unrelated_files(self):
        paths = statistics_paths(self.config)
        self.assertIn("artifacts/scores/direct_nca/knn_held_out.csv.gz", paths)
        self.assertNotIn("tables/local_selected_families.csv", paths)
        self.assertTrue(all("local" not in name for name in paths))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / "artifacts/audit/status.json", {"status": "complete"})
            (output / "kept.txt").write_text("original")
            (output / "stale.txt").write_text("unrelated")
            write_manifest(output, "statistics", ["kept.txt"])
            results = Results(output, "statistics")
            self.assertEqual(results.path("kept.txt").read_text(), "original")
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                results.path("stale.txt")
            (output / "kept.txt").write_text("modified")
            with self.assertRaisesRegex(ValueError, "Modified"):
                results.path("kept.txt")

    def test_local_layout_can_change_but_inputs_and_model_mappings_cannot(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config = self.config
            local = copy.deepcopy(config)
            local["local"]["family_count"] = 3
            sources = {config["metadata"][role]: "sha" for role in ["train", "held_out"]}
            for model in config["comparison"].values():
                sources.update({config["models"][model]["embeddings"][role]: "sha"
                                for role in ["train", "held_out"]})
            for name, value in {
                "status": {"status": "complete"}, "local_status": {"status": "complete"},
                "result_manifest": {}, "local_result_manifest": {},
                "analysis_config": config, "local_config": local["local"],
                "local_analysis_config": local, "local_inputs": sources,
                "input_manifest": {key: {"sha256": value} for key, value in sources.items()},
            }.items():
                write_json(output / f"artifacts/audit/{name}.json", value)
            results = Results(output, "statistics", "local")
            _, settings = validate_local_provenance(results)
            self.assertEqual(settings["family_count"], 3)
            bad_sources = {**sources, next(iter(sources)): "different"}
            write_json(output / "artifacts/audit/local_inputs.json", bad_sources)
            with self.assertRaisesRegex(ValueError, "input mismatch"):
                validate_local_provenance(results)
            write_json(output / "artifacts/audit/local_inputs.json", sources)
            local["comparison"] = dict(baseline="l1_conditioned_nca", conditioned="direct_nca")
            write_json(output / "artifacts/audit/local_analysis_config.json", local)
            with self.assertRaisesRegex(ValueError, "comparison differs"):
                validate_local_provenance(results)
