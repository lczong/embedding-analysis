"""Check every file and freeze an exclusive, path-scoped review delivery."""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from xml.etree import ElementTree

from PIL import Image
from pypdf import PdfReader

from ..held_out.validation import digest, require
from .inputs import ROOT

TAG = "t022_fig6_final_render"
ZIP = TAG + "_review_20261219.zip"
FORMATS = ("png", "pdf", "svg")


def clean(text):
    require(not re.search(r"NIE|2\s*U\s*[-−–]\s*1", text, re.I), "Legacy terminology in panel")


def check_triplet(stem):
    svg = ElementTree.parse(stem.with_suffix(".svg"))
    require(not svg.findall(".//{*}image"), f"Raster in SVG {stem}")
    text = "\n".join("".join(t.itertext()) for t in svg.findall(".//{*}text"))
    require(text.strip() and "Arial" in stem.with_suffix(".svg").read_text(), f"Missing SVG text {stem}")
    clean(text)
    pdf = PdfReader(stem.with_suffix(".pdf"))
    require(len(pdf.pages) == 1, "PDF page count")
    page = pdf.pages[0]
    resources = page["/Resources"]
    fonts = [str(v.get_object()["/BaseFont"]) for v in resources["/Font"].values()]
    require(fonts and all("Arial" in name for name in fonts), f"PDF font {stem} {fonts}")
    require(not list(page.images.keys()), f"Raster in PDF {stem}")
    # Dense panels reuse the same Form thousands of times. Verify each definition
    # is purely graphical before reading all page text without repeated Form calls.
    objects = resources["/XObject"] if "/XObject" in resources else {}
    for ref in objects.values():
        obj = ref.get_object()
        require(obj["/Subtype"] == "/Form" and not re.search(rb"\b(BT|Do|BI)\b", obj.get_data()),
                f"Unexpected nested PDF content {stem}")
    if objects:
        content = page.get_contents()
        content.operations = [(args, op) for args, op in content.operations if op != b"Do"]
        from pypdf.generic import NameObject
        page[NameObject("/Contents")] = content
    pdf_text = page.extract_text()
    require(pdf_text.strip(), f"No PDF text {stem}")
    clean(pdf_text)
    with Image.open(stem.with_suffix(".png")) as im:
        require(all(abs(n - 300) < .01 for n in im.info["dpi"]), "Wrong PNG dpi")
        size = im.size
        im.verify()
    if "isolation_curves" in stem.parts:
        for label in ["Known calibration acceptance (%)", "Held-out isolation rate (%)", "AUROC", "R95 (%)"]:
            require(label in text, f"Missing curve label {label}")
    if "local_tsne" in str(stem.parent.name) and stem.name != "legend":
        n = 3 if "3col" in stem.parent.name else 2
        for label in ["t-SNE 1", "t-SNE 2", "NAE ", " · R95 ", " · y "]:
            require(text.count(label) == n, f"Missing {label} in {stem}")
        require(pdf_text.count("NAE ") == n and pdf_text.count("R95 ") == n, "Missing PDF headers")
        require(("ESM2" in text) == (n == 3), "Local model columns")
    if "dual_distance" in stem.parent.name:
        require("non-target" not in text.lower() and "Known evaluation" in text, "Unexpected population")
    return dict(fonts=fonts, png_pixels=size, raster_layers=0, legacy_labels=0)


def inventory(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "manifest.json"}


def boundary(outputs, since):
    # Include the entire primary tree, allowing only this run's three delivery paths.
    excluded = (outputs / "_versions" / TAG, outputs / "handoff" / ZIP, outputs / "handoff" / (ZIP+".sha256"))
    command = ["find", str(outputs), str(outputs.parent/"paper")]
    for path in excluded:
        command.extend(["-path", str(path), "-prune", "-o"])
    command.extend(["-type", "f", "-newermt", since, "-print"])
    hits = subprocess.check_output(command, text=True).splitlines()
    require(not hits, f"Changed files outside delivery {hits[:5]}")
    return dict(command=command, files=hits)


def targets(outputs):
    dest = outputs / "_versions" / TAG
    archive = outputs / "handoff" / ZIP
    side = archive.with_suffix(".zip.sha256")
    for target in (dest, archive, side):
        require(target.resolve() == target and not target.is_symlink() and not target.exists(),
                f"Unsafe or existing destination {target}")
    return dest, archive, side


def release(stage, outputs):
    require(stage.parent == (ROOT/".cache").resolve() and stage.name.startswith("t022-"), "Unexpected stage")
    manifest = json.loads((stage / "manifest.json").read_text())
    require(str(outputs) == manifest["inputs_root"] and inventory(stage) == manifest["artifacts_sha256"],
            "Staged files changed")
    for path, expected in manifest["inputs_sha256"].items():
        require(digest(path) == expected, f"Source changed {path}")
    dest, archive, side = targets(outputs)
    boundary(outputs, manifest["since"])
    shutil.copytree(stage, dest)
    require(inventory(dest) == manifest["artifacts_sha256"], "Copied files differ")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(dest.parent))
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "CRC failure")
        expected = {**manifest["artifacts_sha256"], "manifest.json": digest(dest / "manifest.json")}
        require(len(z.namelist()) == len(expected), "Archive member count")
        for key, value in expected.items():
            require(hashlib.sha256(z.read(f"{TAG}/{key}")).hexdigest() == value, f"ZIP mismatch {key}")
    with side.open("x") as f:
        f.write(f"{digest(archive)}  {archive.name}\n")
    subprocess.run(["sha256sum", "-c", side.name], cwd=archive.parent, check=True)
    print(boundary(outputs, manifest["since"]))
    print(side.read_text(), archive.stat().st_size, len(expected))
