"""Create an isolated ROI-deletion acceptance copy without duplicating the 5 GB RAW."""
from __future__ import annotations

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    source = os.path.abspath(sys.argv[1])
    target = os.path.abspath(sys.argv[2])
    if os.path.exists(target):
        raise SystemExit("Target already exists: %s" % target)
    os.makedirs(target)
    for name in ("project.json", "roi", "rock_model", "annotations", "models", "ase_runs"):
        src = os.path.join(source, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(target, name))
        elif os.path.isfile(src):
            shutil.copy2(src, os.path.join(target, name))
    src_dataset = os.path.join(source, "dataset")
    dst_dataset = os.path.join(target, "dataset")
    os.makedirs(dst_dataset)
    for name in os.listdir(src_dataset):
        src = os.path.join(src_dataset, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dataset, name))
    manifest_path = os.path.join(dst_dataset, "dataset_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest["path"] = os.path.abspath(os.path.join(
        source, "dataset", os.path.basename(manifest["path"])))
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(os.path.abspath(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
