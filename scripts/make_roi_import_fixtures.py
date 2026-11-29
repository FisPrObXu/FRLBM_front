"""Create two small ROI import fixtures (circle and quadrilateral XY extrusions).

These are **import test fixtures for B**, not scientific segmentation results:
the volume is synthetic, there is no CT intensity claim, no mineral and no porosity.
The point is to exercise non-rectangular ROI import, Z half-open ranges, mask
semantics, source coordinates and statistics denominators.

Usage::

    .venv\\Scripts\\python.exe scripts\\make_roi_import_fixtures.py

Output: ``research/workflow/exports/fixtures/roi_import_v1`` (created once; existing
directory is verified and left untouched instead of being overwritten).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ctpro_workbench.core.roi import ROI  # noqa: E402

DEFAULT_OUT = os.path.abspath(os.path.join(ROOT, os.pardir, "exports", "fixtures",
                                           "roi_import_v1"))
SHAPE_ZYX = (32, 48, 40)
SPACING_M = (1.0e-5, 1.2e-5, 1.5e-5)  # x, y, z (anisotropic on purpose)
FIXTURES = (
    {
        "fixture_id": "circle_xy_extrusion",
        "roi": dict(roi_id="fx_circle", name="circle_xy_extrusion",
                    shape_kind="ellipse",
                    params={"cx": 20.0, "cy": 24.0, "rx": 10.0, "ry": 10.0},
                    z_start=6, z_end=20, color="#5dade2",
                    notes="Circle XY crowds out ROI; import test folder, non-scientific partitioning."),
    },
    {
        "fixture_id": "quad_xy_extrusion",
        "roi": dict(roi_id="fx_quad", name="quad_xy_extrusion",
                    shape_kind="polygon",
                    params={"points": [[8.0, 8.0], [34.0, 12.0],
                                       [30.0, 38.0], [10.0, 32.0]]},
                    z_start=10, z_end=28, color="#f5b041",
                    notes="XY crowds out ROI; import test kits, non-scientific partition results."),
    },
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def synthetic_volume() -> np.ndarray:
    nz, ny, nx = SHAPE_ZYX
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx]
    base = 2000 + 150 * zz + 12 * yy + 6 * xx
    blob1 = 900 * np.exp(-(((xx - 20) ** 2 + (yy - 24) ** 2 + (zz - 12) ** 2) / 40.0))
    blob2 = 700 * np.exp(-(((xx - 30) ** 2 + (yy - 16) ** 2 + (zz - 22) ** 2) / 25.0))
    arr = np.clip(base + blob1 + blob2, 0, 65535).astype(np.uint16)
    return arr


def _write_raw(path, array):
    with open(path, "xb") as f:
        f.write(np.ascontiguousarray(array).tobytes(order="C"))
    return {"bytes": os.path.getsize(path), "sha256": _sha256(path)}


def build_fixtures(out_root: str) -> dict:
    out_root = os.path.abspath(out_root)
    if os.path.isdir(out_root) and os.listdir(out_root):
        raise SystemExit("A folder directory exists and is not empty. Override: %s" % out_root)
    os.makedirs(os.path.join(out_root, "dataset"), exist_ok=True)
    nz, ny, nx = SHAPE_ZYX

    raw_dir = os.path.join(out_root, "dataset")
    raw_path = os.path.join(raw_dir, "synthetic_32x48x40.uint16.raw")
    volume = synthetic_volume()
    raw_rec = _write_raw(raw_path, volume)
    dataset = {
        "schema_version": "fixture/1",
        "dataset_id": "SYNTH_ROI_FIXTURE",
        "sample_id_note": ("sample_id is used only for packaging marking,"
                           "CT/SEM sample number may not be used."),
        "path": os.path.join("dataset", os.path.basename(raw_path)),
        "format": "raw",
        "dtype": "uint16",
        "endianness": "little",
        "header_bytes": 0,
        "shape_zyx": list(SHAPE_ZYX),
        "order": "C",
        "axis_order": "ZYX",
        "spacing_m_xyz": list(SPACING_M),
        "spacing_evidence": "synthetic_assumed",
        "origin_m_xyz": [0.0, 0.0, 0.0],
        "origin_evidence": "synthetic",
        "direction": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "direction_evidence": "synthetic_identity",
        "value_range": [0.0, 65535.0],
        "raw": raw_rec,
        "purpose": "ROI Import Test Kit; not for any scientific conclusion.",
    }
    with open(os.path.join(raw_dir, "dataset_manifest.json"), "x",
              encoding="utf-8", newline="\n") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
        f.write("\n")

    fixtures_out = []
    for spec in FIXTURES:
        roi = ROI(**spec["roi"])
        x0, y0, x1, y1 = roi.bbox_xy((1, ny, nx))
        mask_xy = roi.mask_bbox(ny, nx)
        nz_roi = roi.z_end - roi.z_start
        if nz_roi <= 0:
            raise SystemExit("Z Semi-Associated Illegal: %s" % spec["fixture_id"])
        roi_mask = np.repeat(mask_xy[None, :, :], nz_roi, axis=0).astype(np.uint8)
        envelope = np.ones_like(roi_mask, dtype=np.uint8)
        fdir = os.path.join(out_root, spec["fixture_id"])
        os.makedirs(fdir, exist_ok=False)
        roi_rec = _write_raw(os.path.join(fdir, "roi_mask.u8.raw"), roi_mask)
        env_rec = _write_raw(os.path.join(fdir, "sample_envelope.u8.raw"), envelope)
        shape = [int(nz_roi), int(y1 - y0), int(x1 - x0)]
        roi_voxels = int(roi_mask.sum())
        envelope_voxels = int(envelope.sum())
        area = int(mask_xy.sum())
        doc = {
            "schema": "ctpro.roi_import_fixture/1",
            "fixture_id": spec["fixture_id"],
            "status": "import_test_fixture_not_scientific_segmentation",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": ("circle_xy_extrusion" if roi.shape_kind == "ellipse"
                     else "polygon_xy_extrusion"),
            "roi": roi.to_dict(),
            "z_convention": "half_open [z_start, z_end)",
            "shape_zyx": shape,
            "bbox_origin_index_zyx": [int(roi.z_start), int(y0), int(x0)],
            "bbox_parent_xy": {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)},
            "parent_shape_zyx": list(SHAPE_ZYX),
            "spacing_m_xyz": list(SPACING_M),
            "spacing_evidence": "synthetic_assumed",
            "coordinate_note": ("The array is the parent ROI surrounding the local cropping of the box;"
                                "Absolute position = bbox_origin_index_zyx + local index;"
                                "spacing is a composite setup, only for import testing."),
            "arrays": {
                "roi_mask.u8.raw": {
                    "semantic": "1=inside ROI (ellipse/polygon XY extruded over Z half-open)",
                    "dtype": "uint8", "endianness": "not_applicable",
                    "axis_order": "ZYX", "order": "C", "shape_zyx": shape,
                    "labels": {"0": "outside_roi", "1": "inside_roi"}, **roi_rec,
                },
                "sample_envelope.u8.raw": {
                    "semantic": ("1=inside the XY bounding prism of the ROI definition "
                                 "(circumscribed import envelope, not a measured sample boundary)"),
                    "dtype": "uint8", "endianness": "not_applicable",
                    "axis_order": "ZYX", "order": "C", "shape_zyx": shape,
                    "labels": {"0": "outside_envelope", "1": "inside_envelope"}, **env_rec,
                },
            },
            "denominators": {
                "roi_voxels": roi_voxels,
                "envelope_voxels": envelope_voxels,
                "bbox_voxels": int(np.prod(shape)),
                "roi_fraction_of_bbox": round(roi_voxels / float(np.prod(shape)), 6),
                "roi_fraction_of_envelope": round(roi_voxels / float(envelope_voxels), 6),
                "xy_area_voxels_per_slice": area,
                "z_slices": int(nz_roi),
                "note": ("The statistical denominator must be clearly selected: ROI Internal statistics roi_voxels ；"
                         "envelope_voxels for encircling boxes/container statistics; not to be mixed."),
            },
            "dataset": {"manifest": "../dataset/dataset_manifest.json",
                        "dataset_id": dataset["dataset_id"],
                        "raw_sha256": raw_rec["sha256"]},
            "not_included": ["CT intensity crop", "mineral labels", "porosity",
                             "permeability", "flow assignment"],
            "purpose": "Imports ROI for B-end validation; not a new scientific partition.",
        }
        with open(os.path.join(fdir, "fixture.json"), "x", encoding="utf-8",
                  newline="\n") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
            f.write("\n")

        # read-back verification: definition -> mask must round-trip byte-exact
        read_back = np.fromfile(os.path.join(fdir, "roi_mask.u8.raw"),
                                dtype=np.uint8).reshape(shape)
        expected = np.repeat(mask_xy[None, :, :], nz_roi, axis=0).astype(np.uint8)
        if not np.array_equal(read_back, expected):
            raise SystemExit("Compression error: %s" % spec["fixture_id"])
        fixtures_out.append({"fixture_id": spec["fixture_id"], "dir": fdir,
                             "shape_zyx": shape, "roi_voxels": roi_voxels,
                             "envelope_voxels": envelope_voxels,
                             "roi_sha256": roi_rec["sha256"]})

    readme = os.path.join(out_root, "README.md")
    with open(readme, "x", encoding="utf-8", newline="\n") as f:
        f.write("# ROI Import Test Kit (roi_import_v1) \n \n")
        f.write("`%s ’, shape ZYX = %s, spacing = %s m (synthetic_assumed). \n \n"
                % (dataset["path"], list(SHAPE_ZYX), list(SPACING_M)))
        f.write("♪ And I’m gonna be ♪ ♪ And I’m gonna be ♪ shape ZYX | ROI Body, thiope, thiope, thi, thi, thi. \n")
        f.write("|---|---|---|---|---|---|\n")
        for item in fixtures_out:
            kind = "Circle XY Squeeze" if item["fixture_id"].startswith("circle") else "XY squeezed out a quadrilateral"
            f.write("| ` %s ` | %s | %s | %d | %d ⁇  Semi-open; ’ roi_mask ` 1= ROI I don’t think so."
                    "` sample_envelope `Yes ROI It’s... XY ♪ Surrounding the prisms ♪ \n"
                    % (item["fixture_id"], kind, item["shape_zyx"],
                       item["roi_voxels"], item["envelope_voxels"]))
        f.write("\n statistical denominator: ROI statistically used `roi_voxels ’, encirclement box/portfolio statistically used `envelope_voxels ’,"
                "The two cannot be used intermingled. \n \n")
        f.write("** These kits are imported test data and are not scientificly separated** and do not contain greyscale, mineral, pore or flow conclusions. \n")

    summary = {"out_root": out_root,
               "dataset_manifest": os.path.join(raw_dir, "dataset_manifest.json"),
               "raw_sha256": raw_rec["sha256"],
               "fixtures": fixtures_out, "readme": readme,
               "checksums": os.path.join(out_root, "checksums.sha256")}
    with open(os.path.join(out_root, "fixtures_summary.json"), "x", encoding="utf-8",
              newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    checksum_lines = []
    for dirpath, _, filenames in os.walk(out_root):
        for name in sorted(filenames):
            if name == "checksums.sha256":
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, out_root).replace(os.sep, "/")
            checksum_lines.append("%s  %s" % (_sha256(full), rel))
    with open(os.path.join(out_root, "checksums.sha256"), "x", encoding="ascii",
              newline="\n") as f:
        f.write("\n".join(checksum_lines) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    summary = build_fixtures(args.out_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
