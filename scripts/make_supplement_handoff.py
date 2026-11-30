"""Build the single M0 supplementary handoff package (identity + ROI import fixtures).

Read-only with respect to all source materials: no re-segmentation, no fixture rebuild,
no daily project. Produces exactly one run directory under exports/handoff:

    M0_supplement_v1/
      M0_supplement.zip
      SUPPLEMENT_INDEX.json          (member list and source identity)

ZIP layout:
    M0_supplement/README.md
    M0_supplement/manifest.json
    M0_supplement/identity/IDENTITY_SUPPLEMENT.json|md
    M0_supplement/fixtures/roi_import_v1/...   (dataset and two fixtures)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO1 = os.path.abspath(os.path.join(ROOT, os.pardir))
HANDOFF_ROOT = os.path.join(DEMO1, "exports", "handoff")
FIXTURE_ROOT = os.path.join(DEMO1, "exports", "fixtures", "roi_import_v1")
OUT_DIR = os.path.join(HANDOFF_ROOT, "M0_supplement_v1")
ZIP_NAME = "M0_supplement.zip"


def _read(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _write(path, payload):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def member_entry(rel, source, purpose):
    return {"relative_path": rel, "purpose": purpose,
            "bytes": os.path.getsize(source)}


def build(identity_dir: str) -> dict:
    if os.path.isdir(OUT_DIR):
        raise SystemExit("Supplementary package directory already exists and no duplicate generation: %s" % OUT_DIR)
    identity_json = os.path.join(identity_dir, "IDENTITY_SUPPLEMENT.json")
    identity_md = os.path.join(identity_dir, "IDENTITY_SUPPLEMENT.md")
    for required in (identity_json, identity_md,
                     os.path.join(FIXTURE_ROOT, "fixtures_summary.json")):
        if not os.path.isfile(required):
            raise SystemExit("Missing source material: %s" % required)
    identity = _read(identity_json)
    fixtures = _read(os.path.join(FIXTURE_ROOT, "fixtures_summary.json"))
    old_pkg = identity["package"]

    members = []
    staging = os.path.join(OUT_DIR, "_staging", "M0_supplement")
    os.makedirs(os.path.join(staging, "identity"), exist_ok=False)
    os.makedirs(os.path.join(staging, "fixtures"), exist_ok=False)

    for src, rel_dir, purpose in (
            (identity_json, "identity", "Supplementary record of the old structural package associated with identity (JSON)"),
            (identity_md, "identity", "Additional identity records (readable notes)")):
        dst = os.path.join(staging, rel_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        members.append(member_entry("M0_supplement/%s/%s" % (rel_dir, os.path.basename(src)),
                                    dst, purpose))

    fixture_target = os.path.join(staging, "fixtures", "roi_import_v1")
    shutil.copytree(FIXTURE_ROOT, fixture_target,
                    ignore=shutil.ignore_patterns("__pycache__", "*.sha256"))
    for dirpath, _, filenames in os.walk(fixture_target):
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = "M0_supplement/" + os.path.relpath(full, staging).replace(os.sep, "/")
            purpose = "Synthetic ROI import fixture"
            members.append(member_entry(rel, full, purpose))

    readme = os.path.join(staging, "README.md")
    with open(readme, "x", encoding="utf-8", newline="\n") as f:
        f.write("# M0 Supplemental Handheld (IDC + Non-Rectangular ROI Importer Plugin) \n \n")
        f.write("_Other Organiser %s （ UTC ） \n \n" % datetime.now(timezone.utc).isoformat())
        f.write("#1. Original package identity \n \n")
        f.write("- Old package: `%s ’ \n" % old_pkg["path"])
        f.write("- bundle_id / schema：`%s` / `%s`\n"
                % (old_pkg["bundle_id"], old_pkg["schema_version"]))
        f.write("## 2. M0 Window with daily Distinction of items \n \n")
        f.write("- M0 original structure package ROI:Z= [936,1064), source index `%s ’ \n"
                % identity["identity"]["source_index"]["bbox_zyx_half_open"])
        f.write("- ** This supplementary package does not contain daily projects** (daily is Z = [936,1000), which is an independent acceptance project,"
                "M0 results may not be used with \n \n.")
        f.write("#3. Combination of nature and semantics \n \n")
        f.write("- Packages based on composite volume (32 x 48 x 40 uint16, spacing 1e-5/1.2e-5/1.5e-5 m),"
                "Status ` import_test_fixture_not_scientific_segmentation `。 \n")
        f.write("- ` roi_mask `： ROI Valid vivos (round/quadrilateral) XY Squeeze out, Z. Half-open; 1 = ROI Inside. \n")
        f.write("- ` sample_envelope `： ROI It’s... XY (a) Surrounding prism (imported external connection), 1 = inside the package;"
                "It’s not the boundary of the sample that was measured. \n")
        f.write("-** Rules for the intersection of valid domain extraction**: need to meet the statistical use of ROI and the package "
                "`roi_mask = = 1 AND sample_envelope = 1 `; separate ROI statistically used `roi_mask ’,"
                "Roundup/Connect Box Statistics ` sample_envelope `The two denominators may not be confused. \n")
        f.write("- Z is always half-opened `[z_start, z_end] ’; all arrays are ZYX/C, local encircling box coordinates,"
                "Absolute Index = `bbox_origin_index_zyx + Local Index ’. \n \n")
        f.write("#4. List of members \n \n")
        f.write("| Relative path | Use | Bytes |\n|---|---|---|\n")
        for m in members:
            f.write("| `%s` | %s | %d |\n"
                    % (m["relative_path"], m["purpose"], m["bytes"]))
        f.write("\n did not perform cross-transmission transfer: `transfer_performed = false ’. \n")

    manifest = {
        "schema": "ctpro.handoff.m0_supplement/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "M0 old package identity supplement + two non-rectan ROI import folders",
        "association": {
            "package_path": old_pkg["path"],
            "bundle_id": old_pkg["bundle_id"],
            "package_schema_version": old_pkg["schema_version"],
            "sample_id": identity["identity"]["sample_id"],
            "dataset_id": identity["identity"]["dataset_id"],
            "project_id": identity["identity"]["project_id"],
            "roi_ids": identity["identity"]["roi_ids"],
            "m0_z_half_open": identity["identity"]["source_index"]["bbox_zyx_half_open"],
            "daily_project_excluded": True,
            "daily_z_half_open": [936, 1000],
        },
        "fixture_semantics": {
            "status": "import_test_fixture_not_scientific_segmentation",
            "synthetic": True,
            "roi_mask": "1=inside ROI (XY extruded, Z half-open)",
            "sample_envelope": "1=inside XY bounding prism of the ROI (import envelope, not measured)",
            "valid_domain_rule": "roi_mask AND sample_envelope for joint analysis",
            "denominators": "use roi_voxels for ROI statistics, envelope_voxels for envelope/bbox statistics; never mix",
        },
        "fixtures": fixtures["fixtures"],
        "members": members,
        "transfer_performed": False,
    }
    manifest_path = os.path.join(staging, "manifest.json")
    _write(manifest_path, manifest)
    members.append(member_entry("M0_supplement/manifest.json", manifest_path,
                                "List of supplementary packages (source identity, members, and semantics)"))
    members.append(member_entry("M0_supplement/README.md", readme,
                                "Supplementary package descriptions (excluding daily Item)"))

    zip_path = os.path.join(OUT_DIR, ZIP_NAME)
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, _, filenames in os.walk(staging):
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                arc = os.path.relpath(full, os.path.dirname(staging)).replace(os.sep, "/")
                zf.write(full, arc)
    shutil.rmtree(os.path.join(OUT_DIR, "_staging"))

    index = {
        "schema": "ctpro.handoff.m0_supplement.index/1",
        "zip_path": zip_path,
        "zip_bytes": os.path.getsize(zip_path),
        "members": sorted(members, key=lambda m: m["relative_path"]),
        "transfer_performed": False,
    }
    index_path = os.path.join(OUT_DIR, "SUPPLEMENT_INDEX.json")
    _write(index_path, index)
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity-dir", required=True)
    index = build(parser.parse_args().identity_dir)
    print(json.dumps({"zip_path": index["zip_path"], "zip_bytes": index["zip_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
