"""Deterministic family-stratified calibration/evaluation assignment."""
import hashlib
import itertools
import pandas as pd

from .validation import require


def make_splits(metadata, seed=42):
    for a, b in itertools.combinations(metadata, 2):
        require(not set(metadata[a].sequence_id) & set(metadata[b].sequence_id), f"Overlapping {a}/{b} IDs")
    train, test, held = [metadata[s].copy() for s in ["train", "test", "held_out"]]
    known = set(train.cazy_family)
    require(not known & set(held.cazy_family), "Held-out families occur in training")
    require(set(held.cazy_class) <= set(train.cazy_class), "Held-out parent absent from training")
    test["role"] = "excluded_nonknown_test"
    test.loc[test.cazy_family.isin(known), "role"] = "known_evaluation"
    for _, group in test[test.cazy_family.isin(known)].groupby("cazy_family", sort=True):
        ordered = sorted(group.index, key=lambda i: hashlib.sha256(
            f"{seed}\t{test.loc[i, 'sequence_id']}".encode()).digest())
        test.loc[ordered[:len(ordered)//2], "role"] = "calibration"
    train["role"] = "reference"
    held["role"] = "held_out"
    frames = [train.assign(source_split="train"), test.assign(source_split="test"),
              held.assign(source_split="held_out")]
    manifest = pd.concat(frames, ignore_index=True)
    roles = {role: frame.sort_values("sequence_id").reset_index(drop=True)
             for role, frame in manifest.groupby("role", sort=True)}
    require(len(roles.get("calibration", [])) > 0, "Calibration split is empty")
    require(len(roles.get("known_evaluation", [])) > 0, "Known evaluation split is empty")
    return manifest, roles
