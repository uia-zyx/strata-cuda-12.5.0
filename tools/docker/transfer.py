#!/usr/bin/env python3
"""Move a Strata CUDA 12.5 image AND its persistent model volume between hosts.

Python standard library + Docker CLI only. The server must be stopped before export.
This script is for transferring data, not for launching Strata.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_IMAGE = "strata:cuda12.5.0-a40"
VOLUME = "strata-cuda125_strata-data"
ROOT = Path(__file__).resolve().parents[2]


def docker(*args):
    subprocess.check_call(["docker"] + list(args))


def output(*args):
    return subprocess.check_output(["docker"] + list(args), universal_newlines=True).strip()


def checksum(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def ensure_stopped(volume):
    # A running application can change large files during tar and corrupt the backup.
    rows = output("ps", "--filter", "volume=" + volume, "--format", "{{.ID}}")
    if rows:
        raise RuntimeError("Containers are using " + volume + ". Run docker compose down (without -v) before transferring.")


def export_bundle(folder, image, volume):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("image.tar", "data.tar.gz", "manifest.json", "compose.release.yaml", "compose.offline.yaml", "transfer.py", ".env"):
        if (folder / name).exists():
            raise RuntimeError("Refusing to overwrite " + str(folder / name))
    output("image", "inspect", image, "--format", "{{.Id}}")
    output("volume", "inspect", volume, "--format", "{{.Name}}")
    ensure_stopped(volume)
    print("Saving Docker image...")
    docker("save", "-o", str(folder / "image.tar"), image)
    print("Archiving persistent volume offline...")
    docker("run", "--rm", "--network", "none", "--entrypoint", "/bin/tar",
           "-v", volume + ":/data:ro", "-v", str(folder) + ":/bundle",
           image, "-C", "/data", "-czf", "/bundle/data.tar.gz", ".")
    manifest = {
        "format": 1,
        "image": image,
        "volume": volume,
        "sha256": {name: checksum(folder / name) for name in ("image.tar", "data.tar.gz")},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(str(ROOT / "compose.release.yaml"), str(folder / "compose.release.yaml"))
    shutil.copyfile(str(ROOT / "compose.offline.yaml"), str(folder / "compose.offline.yaml"))
    shutil.copyfile(str(ROOT / "tools/docker/transfer.py"), str(folder / "transfer.py"))
    (folder / ".env").write_text(
        "STRATA_IMAGE=" + image + "\nSTRATA_OFFLINE=1\n", encoding="utf-8")
    print("Export complete:", folder)
    print("Transfer the WHOLE folder. Image and model data have SHA256 checksums.")


def import_bundle(folder):
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != 1 or manifest.get("volume") != VOLUME:
        raise RuntimeError("Unsupported or unexpected volume manifest.")
    image = manifest.get("image")
    if not isinstance(image, str) or not image or image.startswith("-"):
        raise RuntimeError("Invalid image tag in manifest.")
    for name in ("image.tar", "data.tar.gz"):
        want = manifest["sha256"].get(name, "")
        if checksum(folder / name) != want:
            raise RuntimeError("Checksum mismatch: " + name)
    # Refuse to overwrite an existing volume, including one created by compose.
    try:
        output("volume", "inspect", VOLUME, "--format", "{{.Name}}")
    except subprocess.CalledProcessError:
        pass
    else:
        raise RuntimeError("Volume " + VOLUME + " already exists. Import on a clean host or move the existing volume first.")
    print("Loading Docker image...")
    docker("load", "-i", str(folder / "image.tar"))
    output("image", "inspect", image, "--format", "{{.Id}}")
    docker("volume", "create", VOLUME)
    try:
        docker("run", "--rm", "--network", "none", "--entrypoint", "/bin/tar",
               "-v", VOLUME + ":/data", "-v", str(folder) + ":/bundle:ro",
               image, "-C", "/data", "-xzf", "/bundle/data.tar.gz")
    except BaseException:
        print("Import failed; inspect " + VOLUME + " before retrying.", file=sys.stderr)
        raise
    print("Import complete. Start from the bundle folder:")
    print("  docker compose -f compose.release.yaml -f compose.offline.yaml up -d --pull never")
    print("  http://127.0.0.1:8791/#/models")
    print("A compatible host NVIDIA driver and working Docker GPU runtime are still required.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action")
    exp = modes.add_parser("export", help="stop Strata, then save image and model volume")
    exp.add_argument("folder", type=Path)
    exp.add_argument("--image", default=DEFAULT_IMAGE)
    exp.add_argument("--volume", default=VOLUME)
    imp = modes.add_parser("import", help="verify and restore bundle on another host without a network")
    imp.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export_bundle(args.folder, args.image, args.volume)
    elif args.action == "import":
        import_bundle(args.folder)
    else:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        print("Transfer failed:", exc, file=sys.stderr)
        sys.exit(1)
