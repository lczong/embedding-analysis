"""Create a hash-verified review archive without raw embeddings or distance caches."""
import importlib.metadata
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from .prepare import ROOT, OUTPUTS, CASES, read_json, digest, require


def package():
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    require(not subprocess.check_output(["git","status","--porcelain"]), "commit changes first")
    shutil.copyfile("docs/discovery-metrics-benchmark.md", ROOT/"README.md")
    folders = [ROOT/s/m for s,m in CASES]+[ROOT/name for name in ["tables","figures","rumen"]]
    files = [ROOT/"README.md", ROOT/"logs/tests.log", ROOT/"logs/paper.log"]
    for p in files[1:]:
        require("\nOK\n" in p.read_text(),str(p))
    for folder in folders:
        files.extend(sorted(p for p in folder.iterdir() if p.is_file()))
    manifest = dict(task="T017",commit=commit,baseline="c903b9a",seed=42,
                    native_dimensions=[1280,256],neighbors=10,quantile="higher",
                    grids=[[10,2],[15,1]],repeats=20,
                    packages={k:importlib.metadata.version(k) for k in
                              ["numpy","pandas","scipy","faiss-cpu","scikit-learn","matplotlib"]},
                    anchors={s+"/"+m:read_json(ROOT/s/m/"anchor.json") for s,m in CASES},
                    overlap=read_json(ROOT/"rumen/overlap.json"),
                    sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    index = ROOT/"manifest.json"
    index.write_text(json.dumps(manifest, indent=2))
    out = OUTPUTS/"handoff/t017_discovery_metrics_benchmark_20261217.zip"
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as bundle:
        for p in files+[index]:
            bundle.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(out) as bundle:
        require(bundle.testzip() is None,"zip CRC")
    checksum = digest(out)
    Path(str(out)+".sha256").write_text(f"{checksum}  {out.name}\n")
    print(commit,len(files),out,checksum)
