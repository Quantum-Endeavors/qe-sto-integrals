#!/usr/bin/env python3
"""Look for secrets in a container image before it is published.

    python3 tools/scan_image.py IMAGE            scan an image of the local Docker
    python3 tools/scan_image.py --push IMAGE     the same, then `docker push` it if it is clean
    python3 tools/scan_image.py --layout DIR     scan an unpacked OCI layout (buildx type=oci,tar=false)

Reads every layer, so a file that a later layer deletes is found too, and the image's configuration
(environment, labels, build history). Two checks: file names that hold credentials, and gitleaks on the
contents with the rules of .gitleaks.toml. Not searched: the contents of compiled files and of installed
Python packages (gitleaks skips them). Prints where a secret is, never its value. Exit code 1: found
something, or could not read everything.

Needs gitleaks: `brew install gitleaks`, or `go install github.com/zricethezav/gitleaks/v8@v8.30.1`.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / ".gitleaks.toml"

CREDENTIAL_FILES = re.compile(
    r"""(?:^|/)(?:
        etc/ssh/ssh_host_\w+_key
      | id_(?:rsa|dsa|ecdsa|ed25519)
      | \.env(?:\.(?!example$|sample$|template$)[^/]+)?
      | \.aws/credentials
      | \.docker/config\.json
      | \.config/gh/hosts\.yml
      | \.config/vastai/vast_api_key | \.vast_api_key
      | \.kube/config
      | \.netrc | \.git-credentials | \.pypirc | \.pgpass
    )$""",
    re.VERBOSE,
)


def blobs(root: Path) -> tuple[list[Path], list[Path]]:
    """The configuration and layer files of an unpacked image (OCI layout, or an older `docker save`)."""
    configs, layers = [], []
    if (root / "index.json").exists():
        todo = json.loads((root / "index.json").read_text())["manifests"]
        while todo:
            path = root / "blobs" / todo.pop()["digest"].replace(":", "/")
            manifest = json.loads(path.read_text())
            todo += manifest.get("manifests", [])
            if "layers" in manifest:
                configs.append(root / "blobs" / manifest["config"]["digest"].replace(":", "/"))
                layers += [root / "blobs" / layer["digest"].replace(":", "/") for layer in manifest["layers"]]
    else:
        for manifest in json.loads((root / "manifest.json").read_text()):
            configs.append(root / manifest["Config"])
            layers += [root / layer for layer in manifest["Layers"]]
    if not layers:
        raise SystemExit("no layers found: not an image?")
    return list(dict.fromkeys(configs)), list(dict.fromkeys(layers))


def suffix(path: Path) -> str:
    """The ending gitleaks needs to open the blob (it goes by name)."""
    with path.open("rb") as f:
        head = f.read(262)
    if head[:2] == b"\x1f\x8b":
        return ".tar.gz"
    if head[257:262] == b"ustar":
        return ".tar"
    if head[:1] == b"{":  # an attestation
        return ".json"
    if not head.strip(b"\0"):  # an empty layer
        return ".tar"
    raise SystemExit(f"{path.name}: unknown layer format, cannot scan it")


def credential_files(layer: Path) -> list[str]:
    with tarfile.open(layer, "r|*") as tar:
        return [m.name for m in tar if m.isreg() and m.size and CREDENTIAL_FILES.search(m.name)]


def scan(root: Path) -> list[str]:
    """What was found in the unpacked image at ``root``, one line each."""
    configs, layers = blobs(root)
    found = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        view, report = Path(tmp, "image"), Path(tmp, "report.json")
        view.mkdir()
        for i, path in enumerate(configs):
            os.link(path, view / f"config-{i}.json")
        names = {}
        for i, path in enumerate(layers):
            names[f"layer-{i}{suffix(path)}"] = path.name
            os.link(path, view / f"layer-{i}{suffix(path)}")
        gitleaks = subprocess.Popen(
            ["gitleaks", "dir", ".", "--config", CONFIG, "--max-archive-depth", "2", "--redact", "--no-banner",
             "--log-level", "fatal", "--exit-code", "0", "--report-format", "json", "--report-path", report],
            cwd=view,
        )  # fmt: skip
        for name in names:
            if not name.endswith(".json"):
                found += [f"credential file: /{f}  (layer {names[name]})" for f in credential_files(view / name)]
        if gitleaks.wait() != 0:
            raise SystemExit("gitleaks failed")
        for hit in json.loads(report.read_text()):
            blob, _, inner = hit["File"].partition("!")
            where = f"/{inner}  (layer {names[blob]})" if inner else "image configuration" if blob not in names else blob
            found.append(f"{hit['RuleID']}: {where}, line {hit['StartLine']}")
    return sorted(set(found))


def image_id(image: str) -> str:
    out = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], check=True, stdout=subprocess.PIPE)
    return out.stdout.decode().strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?")
    parser.add_argument("--layout", type=Path, metavar="DIR")
    parser.add_argument("--push", action="store_true", help="docker push IMAGE if it is clean")
    args = parser.parse_args()
    if bool(args.image) == bool(args.layout) or (args.push and not args.image):
        parser.error("give IMAGE or --layout DIR (--push needs IMAGE)")
    if not shutil.which("gitleaks"):
        raise SystemExit("gitleaks is not installed: brew install gitleaks")

    if args.layout:
        found = scan(args.layout)
    else:
        scanned = image_id(args.image)
        with tempfile.TemporaryDirectory() as tmp:
            save = subprocess.Popen(["docker", "save", args.image], stdout=subprocess.PIPE)
            subprocess.run(["tar", "-xf", "-", "-C", tmp], stdin=save.stdout, check=True)
            if save.wait() != 0:
                raise SystemExit("docker save failed")
            found = scan(Path(tmp))

    if found:
        print("Secrets found, do not publish this image:", *found, sep="\n  ")
        return 1
    print("No secrets found.")
    if args.push:
        if image_id(args.image) != scanned:
            raise SystemExit(f"{args.image} changed during the scan; run this again")
        subprocess.run(["docker", "push", args.image], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
