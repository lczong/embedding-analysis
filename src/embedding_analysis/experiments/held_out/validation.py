"""Input fingerprints and explicit validation that remains active under python -O."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def versions():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "faiss-cpu", "matplotlib", "Pillow", "adjustText"]
    return {"python": platform.python_version(), **{n: importlib.metadata.version(n) for n in names}}


def source_manifest():
    package = Path(__file__).parent
    sources = {p.name: digest(p) for p in sorted(package.glob("*.py"))}
    # Shared NAE scoring lives with the train-centroid workflow.
    return {**sources, "centroid/metrics.py": digest(package.parent / "centroid/metrics.py")}


def cached(path, binding):
    path = Path(path)
    stamp = path.with_suffix(path.suffix + ".json")
    if not path.is_file() or not stamp.is_file():
        return False
    record = json.loads(stamp.read_text())
    return record.get("binding") == binding and record.get("sha256") == digest(path)


def stamp_cache(path, binding):
    path = Path(path)
    write_json(path.with_suffix(path.suffix + ".json"), {"binding": binding, "sha256": digest(path)})
