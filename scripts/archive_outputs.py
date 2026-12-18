"""
Describe a set of outputs so that a paper can point at them.

    python scripts/archive_outputs.py <paper> <output-subdir> [<output-subdir> ...] [--zenodo-doi 10.5281/zenodo.NNNN]

Walks ``$ASHVINI_OUTPUT_DIR/<output-subdir>`` (see ashvini/paths.py), computes the size and SHA-256 of every file, and writes
``papers/<paper>/data_manifest.json``. Commit that file; keep the data itself outside the repository. Upload the same directories to
Zenodo (a zip per subdirectory is enough) and pass the DOI, so a reader can download the data and check it against the manifest:

    python scripts/archive_outputs.py --verify <paper> <directory-with-the-downloaded-data>
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ashvini.paths import output_root  # noqa: E402


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paper")
    ap.add_argument("subdirs", nargs="+", help="directories under the output root (or, with --verify, the directory to check)")
    ap.add_argument("--zenodo-doi", default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    manifest_path = REPO / "papers" / a.paper / "data_manifest.json"

    if a.verify:
        base = Path(a.subdirs[0])
        manifest = json.loads(manifest_path.read_text())
        bad = [f["path"] for f in manifest["files"] if not (base / f["path"]).is_file() or sha256(base / f["path"]) != f["sha256"]]
        print("OK: all files match" if not bad else "MISMATCH or missing:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)

    root = output_root()
    files = []
    for sub in a.subdirs:
        for p in sorted((root / sub).rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                files.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    manifest = {"paper": a.paper, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "zenodo_doi": a.zenodo_doi, "files": files}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(files)} files, {sum(f['bytes'] for f in files) / 1e6:.1f} MB -> {manifest_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
