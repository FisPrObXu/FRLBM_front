"""Write a legacy identity supplement for an already frozen structure package.

The frozen package is never modified. The supplement links the package fingerprint
to the original project / dataset / ROI identity so B can associate existing results
without recomputation.

Usage::

    .venv\\Scripts\\python.exe scripts\\write_identity_supplement.py ^
        --project examples\\27C18R_pilot_128_v112 ^
        --package examples\\27C18R_pilot_128_v112\\structure_export ^
        --out-dir exports\\handoff\\<run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ctpro_workbench.core.dataset import DatasetManifest  # noqa: E402
from ctpro_workbench.core.structure_export import infer_sample_id  # noqa: E402


def _read(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_supplement(project_dir: str, package_dir: str) -> dict:
    project_dir = os.path.abspath(project_dir)
    package_dir = os.path.abspath(package_dir)
    project = _read(os.path.join(project_dir, "project.json"))
    manifest = DatasetManifest.load(os.path.join(project_dir, "dataset",
                                                 "dataset_manifest.json"))
    roi_files = project.get("rois", {}).get("files", [])
    rois = [_read(os.path.join(project_dir, rel)) for rel in roi_files
            if os.path.isfile(os.path.join(project_dir, rel))]
    pkg_manifest = _read(os.path.join(package_dir, "manifest.json"))
    pkg_metadata = _read(os.path.join(package_dir, "metadata.json"))
    pkg_roi = _read(os.path.join(package_dir, "roi.json"))
    checksums = os.path.join(package_dir, "checksums.sha256")
    if not os.path.isfile(checksums):
        raise SystemExit("The package is missing checksums. sha256: %s" % package_dir)
    existing_identity = pkg_metadata.get("identity")
    dataset_id = manifest.dataset_id
    sample_id, sample_source = infer_sample_id(
        manifest.path, project.get("name", ""), dataset_id)
    doc = {
        "schema": "ctpro.identity_supplement/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": ("Add sample/dataset/project/ROI identity and source index to the frozen structural package."
                    "Enables the B-end to relate existing results without having to recalculate; no document in the package is modified."),
        "package": {
            "path": package_dir,
            "bundle_id": pkg_manifest.get("bundle_id"),
            "schema_version": pkg_manifest.get("schema_version"),
            "created_at": pkg_manifest.get("created_at"),
            "checksums_sha256": _sha256(checksums),
            "verification_present": os.path.isfile(os.path.join(package_dir,
                                                                "verification.json")),
            "identity_embedded_in_package": existing_identity,
        },
        "identity": {
            "sample_id": sample_id,
            "sample_id_source": sample_source,
            "sample_id_note": ("A has no separate sample registration form; sample_id is the extrapolation value,"
                               "This does not represent SEM sample number."),
            "dataset_id": dataset_id,
            "dataset_id_is_generic_default": dataset_id in ("", "dataset"),
            "project_id": project.get("project_id"),
            "project_name": project.get("name"),
            "project_dir": project_dir,
            "roi_ids": [r.get("roi_id") for r in rois],
            "source_index": {
                "bbox_zyx_half_open": pkg_roi.get("bbox_zyx_half_open"),
                "z_convention": pkg_roi.get("z_convention"),
                "rois": [{"roi_id": r.get("roi_id"), "name": r.get("name"),
                          "shape_kind": r.get("shape_kind"),
                          "params": r.get("params"),
                          "z_start": r.get("z_start"), "z_end": r.get("z_end")}
                         for r in rois],
            },
        },
        "dataset": {
            "path": manifest.path,
            "format": manifest.format,
            "shape_zyx": list(manifest.shape),
            "dtype": manifest.dtype,
            "endianness": manifest.endianness,
            "header_bytes": manifest.header_bytes,
            "spacing_m_xyz": list(manifest.spacing_m_xyz),
            "spacing_evidence": manifest.spacing_evidence,
            "origin_evidence": manifest.origin_evidence,
            "direction_evidence": manifest.direction_evidence,
            "sha256": manifest.sha256,
            "bytes": os.path.getsize(manifest.path) if os.path.isfile(manifest.path) else None,
        },
        "association_note": ("B-end can first verify old packages with this record checksums_sha256, then use source_index "
                             "Positions the same window in the original volume; no partitioning or recalculation is required."),
        "not_modified": ["structure_export/manifest.json", "structure_export/metadata.json",
                         "structure_export/arrays/*", "structure_export/geometry.vti"],
    }
    return doc


def render_markdown(doc: dict) -> str:
    ident = doc["identity"]
    ds = doc["dataset"]
    pkg = doc["package"]
    lines = [
        "# Back-up IDs for the old package",
        "",
        doc["purpose"],
        "",
        "# Package Associated",
        "",
        "- Package path: `%s ’" % pkg["path"],
        "- bundle_id / schema：`%s` / `%s`" % (pkg["bundle_id"], pkg["schema_version"]),
        "- ` checksums . sha256 `The ’ SHA256 ：` %s `" % pkg["checksums_sha256"],
        "- Package already contains identity: `%s ’" % bool(pkg["identity_embedded_in_package"]),
        "",
        "Identity",
        "",
        "- sample_id: `%s ’ (source `%s ’; %s)" % (
            ident["sample_id"], ident["sample_id_source"], ident["sample_id_note"]),
        "- dataset_id: `%s ’ (General Default: `%s ’)" % (
            ident["dataset_id"], ident["dataset_id_is_generic_default"]),
        "- project_id / name：`%s` / `%s`" % (ident["project_id"], ident["project_name"]),
        "- roi_ids：`%s`" % ", ".join(str(v) for v in ident["roi_ids"]),
        "",
        "# Source Index",
        "",
        "- Original encirclement box (Z semi-open): `%s ’" % ident["source_index"]["bbox_zyx_half_open"],
        "-Z Promise: `%s ’" % ident["source_index"]["z_convention"],
        "",
        "# Data sets",
        "",
        "- RAW：`%s`（%s B）" % (ds["path"], ds["bytes"]),
        "- shape ZYX ：` %s `， dtype ` %s `, byte order ` %s `， header ` %s `" % (
            ds["shape_zyx"], ds["dtype"], ds["endianness"], ds["header_bytes"]),
        "- spacing ：` %s m`, evidence ` %s `； origin ` %s `； direction ` %s `" % (
            ds["spacing_m_xyz"], ds["spacing_evidence"], ds["origin_evidence"],
            ds["direction_evidence"]),
        "",
        "# Description",
        "",
        "- %s" % doc["association_note"],
        "- Unmodified file: %s" % ", ".join("`%s`" % p for p in doc["not_modified"]),
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--package", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    doc = build_supplement(args.project, args.package)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "IDENTITY_SUPPLEMENT.json")
    md_path = os.path.join(out_dir, "IDENTITY_SUPPLEMENT.md")
    if os.path.exists(json_path):
        raise SystemExit("Additional records exist, overwrite: %s" % json_path)
    with open(json_path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(md_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(render_markdown(doc))
    print(json.dumps({"supplement_json": json_path, "supplement_md": md_path,
                      "package_checksums_sha256": doc["package"]["checksums_sha256"],
                      "identity": doc["identity"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
