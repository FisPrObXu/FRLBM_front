"""Solver-neutral export: multi-array VTI, uint8 RAW, maps, manifest, checksums, previews.

Two VTI flavours are produced by the legacy ``export_project`` path:
  * ``geometry.vti``          - multi-array (pore, labels, porosity, K) for inspection;
  * ``openlb/geometry.vti``   - single scalar Float32 ``ctpro_pore`` for OpenLB.

``write_vti`` now defaults to VTK XML inline binary (base64); ASCII remains
readable for historical packages.  The v1.3.1 structure delivery does not
generate geometry VTI unless explicitly requested.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import zlib
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import connectivity as conn
from .labels import FLOW_LABELS, RockModel
from .roi import ROI

VTK_UINT8 = "UInt8"
VTK_UINT16 = "UInt16"
VTK_FLOAT32 = "Float32"


class ExportError(RuntimeError):
    pass


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_png(path: str, rgb: np.ndarray) -> None:
    """Minimal 8-bit RGB PNG writer (stdlib only) to avoid an image dependency."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ExportError("PNG requires HxWx3 uint8")
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "xb") as f:
        f.write(png)


def _extent(shape_zyx: Sequence[int]) -> Tuple[str, int, int, int]:
    nz, ny, nx = (int(v) for v in shape_zyx)
    return "0 %d 0 %d 0 %d" % (nx - 1, ny - 1, nz - 1), nx, ny, nz


def _ascii_values(array: np.ndarray, decimals: Optional[int]) -> Iterable[bytes]:
    """Yield text chunks (no trailing separator) for one flattened C-order array."""
    flat = np.ascontiguousarray(array).reshape(-1)
    chunk = 1 << 20
    for start in range(0, flat.size, chunk):
        seg = flat[start:start + chunk]
        if seg.dtype == np.uint8:
            yield b" ".join(str(int(v)).encode() for v in seg.tolist())
        else:
            digits = 9 if decimals is None else int(decimals)
            fmt = "%%.%dg" % digits
            yield b" ".join((fmt % float(v)).encode() for v in seg.tolist())


def _binary_array_payload(array: np.ndarray, vtk_type: str) -> bytes:
    dtype = {VTK_UINT8: "<u1", VTK_UINT16: "<u2", VTK_FLOAT32: "<f4"}.get(vtk_type)
    if dtype is None:
        raise ExportError("Unsupported VTI array type: %s" % vtk_type)
    raw = np.ascontiguousarray(array, dtype=np.dtype(dtype)).tobytes()
    # VTK XML binary DataArray: an unsigned 64-bit byte count followed by the
    # raw little-endian payload, base64 encoded inline.
    return base64.b64encode(struct.pack("<Q", len(raw)) + raw)


def write_vti(path: str, arrays: Dict[str, Tuple[np.ndarray, str]],
              shape_zyx: Sequence[int], spacing_m_xyz: Sequence[float],
              origin_m_xyz: Sequence[float] = (0.0, 0.0, 0.0),
              decimals: int = 9, binary: bool = True) -> None:
    """Single Piece / PointData VTI with one or more scalar arrays.

    The default is VTK XML inline ``binary`` (base64) so the geometry file is
    much smaller and faster than the historical ASCII representation.  ASCII
    output remains available for compatibility and old files remain readable.
    """
    extent, nx, ny, nz = _extent(shape_zyx)
    dx, dy, dz = (float(v) for v in spacing_m_xyz)
    names = list(arrays)
    if not names:
        raise ExportError("At least one array.")
    for name, (arr, _) in arrays.items():
        if tuple(arr.shape) != tuple(int(v) for v in shape_zyx):
            raise ExportError("%s shape %s does not match %s" % (name, arr.shape, tuple(shape_zyx)))
    header_type = ' header_type="UInt64"' if binary else ""
    with open(path, "xb") as f:
        f.write(b'<?xml version="1.0"?>\n')
        f.write(('<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian"%s>\n'
                 % header_type).encode("ascii"))
        f.write(('<ImageData WholeExtent="%s" Origin="%.12g %.12g %.12g" '
                 'Spacing="%.12g %.12g %.12g">\n'
                 % (extent, float(origin_m_xyz[0]), float(origin_m_xyz[1]),
                    float(origin_m_xyz[2]), dx, dy, dz)).encode("ascii"))
        f.write(('<Piece Extent="%s"><PointData Scalars="%s">\n'
                 % (extent, names[0])).encode("ascii"))
        for name in names:
            arr, vtk_type = arrays[name]
            fmt = "binary" if binary else "ascii"
            f.write(('<DataArray type="%s" Name="%s" NumberOfComponents="1" format="%s">'
                     % (vtk_type, name, fmt)).encode("ascii"))
            if binary:
                f.write(_binary_array_payload(arr, vtk_type))
            else:
                first = True
                for chunk in _ascii_values(arr, None if vtk_type == VTK_UINT8 else decimals):
                    if not first:
                        f.write(b" ")
                    f.write(chunk)
                    first = False
            f.write(b"</DataArray>\n")
        f.write(b"</PointData><CellData/></Piece></ImageData></VTKFile>\n")
        f.flush()
        os.fsync(f.fileno())


def write_vti_single(path: str, array: np.ndarray, name: str,
                     shape_zyx: Sequence[int], spacing_m_xyz: Sequence[float],
                     vtk_type: str = VTK_FLOAT32, decimals: int = 9,
                     binary: bool = True) -> None:
    write_vti(path, {name: (array, vtk_type)}, shape_zyx, spacing_m_xyz,
              decimals=decimals, binary=binary)


def write_raw(path: str, array: np.ndarray) -> None:
    arr = np.ascontiguousarray(array)
    if arr.dtype == np.uint8:
        payload = arr.tobytes()
    elif arr.dtype == np.uint16:
        payload = arr.astype("<u2").tobytes()
    elif arr.dtype == np.int16:
        payload = arr.astype("<i2").tobytes()
    elif arr.dtype == np.uint32:
        payload = arr.astype("<u4").tobytes()
    else:
        payload = arr.astype("<f4").tobytes()
    with open(path, "xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def read_vti_arrays(path: str) -> Dict[str, np.ndarray]:
    """Read back an ASCII VTI written by this module (verification helper)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    image = root.find("ImageData")
    if image is None:
        raise ExportError("VTI Missing ImageData: %s" % path)
    pieces = image.findall("Piece")
    if len(pieces) != 1:
        raise ExportError("VTI must be the right Piece: %s" % path)
    extent = [int(v) for v in pieces[0].get("Extent").split()]
    nx = extent[1] - extent[0] + 1
    ny = extent[3] - extent[2] + 1
    nz = extent[5] - extent[4] + 1
    header_type = root.get("header_type", "UInt32")
    out = {}
    for arr in pieces[0].findall("PointData/DataArray"):
        fmt = arr.get("format", "ascii")
        dtype = {"UInt8": np.uint8, "Float32": np.float32, "Float64": np.float64,
                 "UInt16": np.uint16, "Int16": np.int16}.get(arr.get("type"))
        if dtype is None:
            raise ExportError("Unsupported Readback Type %s" % arr.get("type"))
        if fmt == "ascii":
            values = np.fromstring(arr.text or "", sep=" ").astype(dtype)
        elif fmt == "binary":
            raw = base64.b64decode((arr.text or "").strip(), validate=False)
            header = 8 if header_type == "UInt64" else 4
            if len(raw) < header:
                raise ExportError("VTI binary Head missing: %s" % arr.get("Name"))
            size = int.from_bytes(raw[:header], "little")
            payload = raw[header:header + size]
            if len(payload) != size:
                raise ExportError("Data incomplete for VTI binary: %s" % arr.get("Name"))
            values = np.frombuffer(payload, dtype=np.dtype(dtype).newbyteorder("<"))
        else:
            raise ExportError("Only ascii/binary backread received %s" % fmt)
        if values.size != nx * ny * nz:
            raise ExportError("The number of VTI values does not match %s: %d! = %d"
                              % (arr.get("Name"), values.size, nx * ny * nz))
        out[arr.get("Name")] = values.reshape((nz, ny, nx)).copy()
    return out


def _label_rgb(labels: np.ndarray, color_map: Dict[int, Tuple[int, int, int]],
               default: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    rgb = np.zeros(labels.shape + (3,), dtype=np.uint8)
    rgb[...] = np.array(default, dtype=np.uint8)
    for value, color in color_map.items():
        rgb[labels == value] = np.array(color, dtype=np.uint8)
    return rgb


def export_package(out_dir: str, *, shape_zyx: Sequence[int],
                   spacing_m_xyz: Sequence[float],
                   origin_m_xyz: Sequence[float],
                   spacing_evidence: str,
                   dataset_manifest_path: str,
                   dataset_sha256: Optional[str],
                   rois: List[ROI],
                   model: RockModel,
                   rock_labels: np.ndarray,
                   flow_labels: np.ndarray,
                   maps: Dict[str, np.ndarray],
                   roi_mask: np.ndarray,
                   gray: np.ndarray,
                   created_by: str = "ctpro_workbench") -> Dict:
    """Write the full solver-neutral package and return a summary dict."""
    if os.path.exists(out_dir):
        raise ExportError("Export directory already exists, please use a new directory: %s" % out_dir)
    os.makedirs(os.path.join(out_dir, "openlb"))
    os.makedirs(os.path.join(out_dir, "preview"))
    shape = tuple(int(v) for v in shape_zyx)
    for name, arr in (("rock_labels", rock_labels), ("flow_labels", flow_labels),
                      ("roi_mask", roi_mask), ("gray", gray)):
        if tuple(arr.shape) != shape:
            raise ExportError("%s shape %s does not match %s" % (name, arr.shape, shape))

    pore_u8 = (flow_labels == 10).astype(np.uint8)
    porosity = maps["porosity"].astype(np.float32)
    kxx, kyy, kzz = (maps[k].astype(np.float32) for k in ("kxx", "kyy", "kzz"))
    evidence = maps["evidence_code"].astype(np.uint8)
    pore_evidence = maps.get("pore_evidence_code")
    if pore_evidence is None:
        pore_evidence = np.where(pore_u8 > 0, np.uint8(1), np.uint8(0)).astype(np.uint8)
    pore_evidence = np.asarray(pore_evidence, dtype=np.uint8)

    files: List[str] = []

    def add(rel: str) -> str:
        files.append(rel)
        return os.path.join(out_dir, rel)

    write_raw(add("pore_u8.raw"), pore_u8)
    write_raw(add("rock_phase_labels.raw"), rock_labels)
    write_raw(add("flow_model_labels.raw"), flow_labels)
    write_raw(add("porosity_map.raw"), porosity)
    k_stack = np.stack([kxx, kyy, kzz], axis=-1)
    write_raw(add("permeability_map.raw"), k_stack)
    write_raw(add("evidence_code.raw"), evidence)
    write_raw(add("pore_evidence_code.raw"), pore_evidence)

    write_vti(add("geometry.vti"), {
        "ctpro_pore": (pore_u8.astype(np.float32), VTK_FLOAT32),
        "rock_phase_label": (rock_labels, VTK_UINT8),
        "flow_model_label": (flow_labels, VTK_UINT8),
        "porosity": (porosity, VTK_FLOAT32),
        "kxx": (kxx, VTK_FLOAT32),
        "kyy": (kyy, VTK_FLOAT32),
        "kzz": (kzz, VTK_FLOAT32),
        "pore_evidence": (pore_evidence, VTK_UINT8),
    }, shape, spacing_m_xyz, origin_m_xyz)
    write_vti_single(os.path.join(out_dir, "openlb", "geometry.vti"),
                     pore_u8.astype(np.float32), "ctpro_pore", shape, spacing_m_xyz)
    files.append("openlb/geometry.vti")

    report = conn.connectivity_report(pore_u8.astype(bool), spacing_m_xyz)
    thickness = conn.local_thickness(pore_u8.astype(bool), spacing_m_xyz)
    report["local_thickness"] = conn.thickness_summary(thickness, pore_u8.astype(bool))

    nx, ny, nz = shape[2], shape[1], shape[0]
    dx, dy, dz = (float(v) for v in spacing_m_xyz)
    flow_colors = {10: (86, 190, 220), 20: (245, 176, 65), 30: (88, 214, 141),
                   40: (120, 130, 140), 50: (236, 112, 99)}
    phase_colors = {}
    for phase in model.phases:
        try:
            phase_colors[phase.phase_id] = tuple(
                int(phase.color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            phase_colors[phase.phase_id] = (200, 200, 200)
    slices = {
        "xy": int(shape[0] // 2),
        "xz": int(shape[1] // 2),
        "yz": int(shape[2] // 2),
    }
    previews = {}
    for tag, index in slices.items():
        if tag == "xy":
            fl = flow_labels[index]
            rl = rock_labels[index]
            rr = roi_mask[index]
        elif tag == "xz":
            fl = flow_labels[:, index, :]
            rl = rock_labels[:, index, :]
            rr = roi_mask[:, index, :]
        else:
            fl = flow_labels[:, :, index]
            rl = rock_labels[:, :, index]
            rr = roi_mask[:, :, index]
        flow_rgb = _label_rgb(fl, flow_colors)
        phase_rgb = _label_rgb(rl, phase_colors)
        flow_rgb[~rr] = (28, 28, 30)
        phase_rgb[~rr] = (28, 28, 30)
        p_flow = add("preview/flow_labels_%s_%03d.png" % (tag, index))
        p_phase = add("preview/rock_phases_%s_%03d.png" % (tag, index))
        _write_png(p_flow, flow_rgb)
        _write_png(p_phase, phase_rgb)
        previews[tag] = [os.path.basename(p_flow), os.path.basename(p_phase)]

    def save_json(rel: str, payload: Dict) -> None:
        path = add(rel)
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")

    save_json("roi.json", {
        "schema_version": "1.1",
        "rois": [roi.to_dict() for roi in rois],
        "z_convention": "half_open [z_start, z_end)",
        "resampled": False,
    })
    save_json("segmentation.json", {
        "schema_version": "1.1",
        "model": model.to_dict(),
        "label_dtype": "uint8",
        "background_id": 0,
        "background_meaning": "outside_roi",
        "flow_labels": FLOW_LABELS,
    })
    def _entry(rel: str, dtype: str, unit: str, components, labels=None,
               endianness: str = "not_applicable") -> Dict:
        full = os.path.join(out_dir, rel)
        shape_with_components = list(shape) + ([components] if isinstance(components, int)
                                               and components > 1 else [])
        entry = {
            "path": rel,
            "shape_zyx": list(shape),
            "shape_including_components": shape_with_components,
            "dtype": dtype,
            "endianness": endianness,
            "axis_order": "ZYX",
            "order": "C",
            "linear_index": "x fastest, then y, then z",
            "components": components if isinstance(components, int) else components,
            "unit": unit,
            "bytes": os.path.getsize(full),
            "sha256": sha256_file(full),
        }
        if labels is not None:
            entry["labels"] = labels
        return entry

    array_contract = {
        "pore_u8.raw": _entry("pore_u8.raw", "uint8", "1 (binary indicator)", 1,
                              {"0": "solid_or_not_flowable",
                               "1": "resolved_pore_candidate"}),
        "rock_phase_labels.raw": _entry("rock_phase_labels.raw", "uint8", "label_id", 1,
                                        {"0": "outside_roi"}),
        "flow_model_labels.raw": _entry("flow_model_labels.raw", "uint8", "label_id", 1,
                                        {str(k): v for k, v in FLOW_LABELS.items()}),
        "porosity_map.raw": _entry("porosity_map.raw", "float32", "fraction", 1,
                                   endianness="little"),
        "permeability_map.raw": _entry("permeability_map.raw", "float32", "m2", 3,
                                       endianness="little"),
        "evidence_code.raw": _entry("evidence_code.raw", "uint8", "code", 1,
                                    {"0": "unknown_or_geometry_solved", "1": "assumed",
                                     "2": "inferred", "3": "measured"}),
        "pore_evidence_code.raw": _entry(
            "pore_evidence_code.raw", "uint8", "code", 1,
            {"0": "not_pore", "1": "algorithm_candidate_unvalidated",
             "2": "user_confirmed", "3": "sem_eds_supported"}),
        "geometry.vti": {
            "path": "geometry.vti",
            "format": "VTK ImageData, single Piece, PointData, binary",
            "arrays": {"ctpro_pore": "Float32", "rock_phase_label": "UInt8",
                       "flow_model_label": "UInt8", "porosity": "Float32",
                       "kxx": "Float32", "kyy": "Float32", "kzz": "Float32",
                       "pore_evidence": "UInt8"},
            "shape_zyx": list(shape),
            "origin_m_xyz": [float(v) for v in origin_m_xyz],
            "spacing_m_xyz": [dx, dy, dz],
            "bytes": os.path.getsize(os.path.join(out_dir, "geometry.vti")),
            "sha256": sha256_file(os.path.join(out_dir, "geometry.vti")),
        },
        "openlb/geometry.vti": {
            "path": "openlb/geometry.vti",
            "format": "VTK ImageData, single Piece, PointData, binary",
            "arrays": {"ctpro_pore": "Float32"},
            "note": "Only a single bar to import OpenLB; the multi-pore media properties are found in the same name package RAW and metadata.",
            "bytes": os.path.getsize(os.path.join(out_dir, "openlb", "geometry.vti")),
            "sha256": sha256_file(os.path.join(out_dir, "openlb", "geometry.vti")),
        },
    }

    pore_status = maps.get("pore_status") or (
        "candidate_unvalidated" if pore_u8.any() else "no_pore_assigned")

    save_json("flow_assignment.json", {
        "schema_version": "1.1",
        "resolution_rule": "priority_then_region_id",
        "overlap_voxels": int(maps.get("overlap_voxels", 0)),
        "assignment_snapshot": maps.get("snapshot"),
        "maps": {
            "porosity_map.raw": {"dtype": "float32", "shape_zyx": list(shape),
                                 "unit": "fraction", "nan_meaning": "not_assigned"},
            "permeability_map.raw": {"dtype": "float32", "shape_zyx": list(shape) + [3],
                                     "component_order": ["kxx", "kyy", "kzz"],
                                     "unit": "m2", "nan_meaning": "not_assigned"},
            "evidence_code.raw": {"dtype": "uint8",
                                  "codes": {"0": "unknown_or_geometry_solved",
                                            "1": "assumed", "2": "inferred", "3": "measured"}},
            "pore_evidence_code.raw": {"dtype": "uint8",
                                       "codes": {"0": "not_pore",
                                                 "1": "algorithm_candidate_unvalidated",
                                                 "2": "user_confirmed",
                                                 "3": "sem_eds_supported"}},
        },
        "pore_status": pore_status,
        "summary": maps.get("summary", {}),
        "diagnostics": maps.get("diagnostics", []),
    })
    save_json("uncertainty.json", {
        "schema_version": "1.1",
        "flow_model_labels": FLOW_LABELS,
        "uncertain_voxels": int(np.count_nonzero(flow_labels == 50)),
        "pore_status": pore_status,
        "pore_candidate_unvalidated_voxels": int(np.count_nonzero(
            (pore_evidence == 1))),
        "pore_confirmed_voxels": int(np.count_nonzero(pore_evidence >= 2)),
        "note": ("UNCERTAIN bodyin does not participate in the conclusion of a single permeability rate; pore candidates are not validated manually or SEM/EDS"
                 "confirmed cannot be expressed."),
    })
    save_json("connectivity_report.json", report)
    save_json("metadata.json", {
        "schema_version": "1.1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": created_by,
        "array_layout": {
            "axis_order": "ZYX",
            "order": "C",
            "linear_index": "x fastest, then y, then z",
            "dtype": {"pore_u8.raw": "uint8", "rock_phase_labels.raw": "uint8",
                      "flow_model_labels.raw": "uint8",
                      "pore_evidence_code.raw": "uint8",
                      "porosity_map.raw": "float32-le",
                      "permeability_map.raw": "float32-le"},
        },
        "array_contract": array_contract,
        "physical_coordinates": {
            "origin_m_xyz": [float(v) for v in origin_m_xyz],
            "origin_convention": "export-local first voxel center (ROI bbox origin)",
            "origin_evidence": "unknown_absolute_in_source_volume",
            "spacing_m_xyz": [dx, dy, dz],
            "spacing_evidence": spacing_evidence,
            "direction": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "direction_evidence": "unknown_assumed_identity",
            "axis_order": "ZYX",
            "node_span_m_xyz": [(nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz],
            "voxel_support_size_m_xyz": [nx * dx, ny * dy, nz * dz],
            "unit_status": spacing_evidence,
        },
        "shape_zyx": list(shape),
        "spacing_m_xyz": [dx, dy, dz],
        "spacing_evidence": spacing_evidence,
        "origin_m_xyz": [float(v) for v in origin_m_xyz],
        "node_span_m_xyz": [(nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz],
        "voxel_support_size_m_xyz": [nx * dx, ny * dy, nz * dz],
        "resampled": False,
        "dataset_manifest": os.path.relpath(dataset_manifest_path, out_dir),
        "dataset_sha256": dataset_sha256,
        "pore_status": pore_status,
        "pore_evidence_codes": {"0": "not_pore", "1": "algorithm_candidate_unvalidated",
                                "2": "user_confirmed", "3": "sem_eds_supported"},
        "overlap_voxels": int(maps.get("overlap_voxels", 0)),
        "counts": {
            "total_voxels": int(np.prod(shape)),
            "roi_voxels": int(np.count_nonzero(roi_mask)),
            "pore_voxels": int(pore_u8.sum()),
            "pore_candidate_unvalidated_voxels": int(np.count_nonzero(pore_evidence == 1)),
            "pore_confirmed_voxels": int(np.count_nonzero(pore_evidence >= 2)),
            "flow_label_counts": {str(k): int(v) for k, v in
                                  zip(*np.unique(flow_labels, return_counts=True))},
            "rock_label_counts": {str(k): int(v) for k, v in
                                  zip(*np.unique(rock_labels, return_counts=True))},
        },
        "status": {
            "EXPORT_VALID": "pending_verification",
            "IMPORT_VALID": "not_tested",
            "GEOMETRY_VALID": "not_tested",
            "CONVERGED": "not_tested",
            "PORE_VALIDATED": ("candidate_only" if pore_status != "validated"
                               else "validated_by_recorded_evidence"),
        },
        "previews": previews,
        "scientific_notes": [
            "CT is not equal to mineral identity; category name attenuation class / mineral candidate.",
            "Algorithm recognition, artificial grant and independent authentication are recorded separately: algorithm/ manual/ validation.",
            "The K of RESOLVED_VOID is solved by geometric flow and is not given a value in this package.",
            "Untested/ SEM Mark the marked king as assumed 。",
            "NO_SPAN does not mean that the rock is not permeable.",
        ],
    })

    manifest_files = []
    for rel in files:
        full = os.path.join(out_dir, rel)
        manifest_files.append({"path": rel, "bytes": os.path.getsize(full),
                               "sha256": sha256_file(full)})
    mesh_manifest = {
        "schema_version": "1.1",
        "bundle_id": os.path.basename(os.path.normpath(out_dir)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "shape_zyx": list(shape),
        "spacing_m_xyz": [dx, dy, dz],
        "spacing_evidence": spacing_evidence,
        "arrays": {
            "geometry.vti": ["ctpro_pore", "rock_phase_label", "flow_model_label",
                             "porosity", "kxx", "kyy", "kzz", "pore_evidence"],
            "openlb/geometry.vti": ["ctpro_pore"],
        },
        "array_contract": {rel: {"dtype": (rec.get("dtype") or rec.get("format")),
                                 "unit": rec.get("unit"),
                                 "components": rec.get("components"),
                                 "sha256": rec["sha256"], "bytes": rec["bytes"]}
                           for rel, rec in array_contract.items()},
        "physical_coordinates": {
            "origin_m_xyz": [float(v) for v in origin_m_xyz],
            "origin_evidence": "unknown_absolute_in_source_volume",
            "spacing_m_xyz": [dx, dy, dz],
            "spacing_evidence": spacing_evidence,
            "axis_order": "ZYX",
        },
        "pore_status": pore_status,
        "overlap_voxels": int(maps.get("overlap_voxels", 0)),
        "files": manifest_files,
        "probes": [],
        "export_validation": "pending_verification",
        "openlb_import_status": "not_tested_on_A",
        "path_convention": "relative to bundle root; no absolute paths",
    }
    with open(os.path.join(out_dir, "mesh_manifest.json"), "x",
              encoding="utf-8", newline="\n") as f:
        json.dump(mesh_manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    checksum_lines = ["%s  %s" % (rec["sha256"], rec["path"]) for rec in manifest_files]
    with open(os.path.join(out_dir, "checksums.sha256"), "x",
              encoding="ascii", newline="\n") as f:
        f.write("\n".join(checksum_lines) + "\n")
    return {"out_dir": out_dir, "files": len(manifest_files) + 2,
            "pore_voxels": int(pore_u8.sum()), "connectivity": report,
            "manifest": os.path.join(out_dir, "mesh_manifest.json")}


def verify_package(out_dir: str) -> Dict:
    """Read every file back and compare against RAWs; return a verification report."""
    errors: List[str] = []
    with open(os.path.join(out_dir, "mesh_manifest.json"), "r", encoding="utf-8-sig") as f:
        man = json.load(f)
    for rec in man["files"]:
        path = os.path.join(out_dir, rec["path"])
        if not os.path.isfile(path):
            errors.append("Missing document: %s" % rec["path"])
            continue
        if os.path.getsize(path) != rec["bytes"]:
            errors.append("Unmatched size: %s" % rec["path"])
        if sha256_file(path) != rec["sha256"]:
            errors.append("sha256 does not match: %s" % rec["path"])
    with open(os.path.join(out_dir, "metadata.json"), "r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    shape = tuple(meta["shape_zyx"])
    raw_pore = np.fromfile(os.path.join(out_dir, "pore_u8.raw"), dtype=np.uint8).reshape(shape)
    geom = read_vti_arrays(os.path.join(out_dir, "geometry.vti"))
    checks = {
        "geometry_has_all_arrays": set(geom) == {"ctpro_pore", "rock_phase_label",
                                                 "flow_model_label", "porosity",
                                                 "kxx", "kyy", "kzz", "pore_evidence"},
        "vti_pore_matches_raw": bool(np.array_equal(geom["ctpro_pore"].astype(np.uint8), raw_pore)),
        "openlb_single_scalar": None,
        "pore_values_binary": bool(np.isin(np.unique(raw_pore), (0, 1)).all()),
    }
    openlb = read_vti_arrays(os.path.join(out_dir, "openlb", "geometry.vti"))
    checks["openlb_single_scalar"] = (set(openlb) == {"ctpro_pore"}
                                      and np.array_equal(openlb["ctpro_pore"].astype(np.uint8),
                                                         raw_pore))
    rock = np.fromfile(os.path.join(out_dir, "rock_phase_labels.raw"),
                       dtype=np.uint8).reshape(shape)
    flow = np.fromfile(os.path.join(out_dir, "flow_model_labels.raw"),
                       dtype=np.uint8).reshape(shape)
    checks["labels_independent_arrays"] = not np.shares_memory(rock, flow)
    checks["flow_labels_from_raw"] = bool(np.array_equal(flow, geom["flow_model_label"]))
    checks["rock_labels_from_raw"] = bool(np.array_equal(rock, geom["rock_phase_label"]))
    pore_evidence = np.fromfile(os.path.join(out_dir, "pore_evidence_code.raw"),
                                dtype=np.uint8).reshape(shape)
    checks["pore_evidence_matches_vti"] = bool(np.array_equal(
        pore_evidence, geom["pore_evidence"]))
    checks["pore_evidence_consistent"] = bool(
        np.array_equal(pore_evidence > 0, raw_pore.astype(bool)))
    checks["pore_not_auto_confirmed"] = bool(
        not (pore_evidence >= 2).any() or meta.get("pore_status") in
        ("validated", "partially_validated"))
    contract = meta.get("array_contract", {})
    contract_ok = True
    for rel, rec in contract.items():
        if "sha256" not in rec:
            continue
        full = os.path.join(out_dir, rel.replace("/", os.sep))
        if not os.path.isfile(full) or sha256_file(full) != rec["sha256"]:
            contract_ok = False
            break
    checks["array_contract_hashes"] = contract_ok
    checks["metadata_declares_dtype_axis_unit"] = bool(
        contract and all(("dtype" in rec and "axis_order" in rec and "unit" in rec)
                         for rel, rec in contract.items() if rel.endswith(".raw")))
    porosity = np.fromfile(os.path.join(out_dir, "porosity_map.raw"),
                           dtype="<f4").reshape(shape)
    checks["porosity_from_raw"] = bool(np.allclose(
        np.nan_to_num(porosity, nan=-1.0),
        np.nan_to_num(geom["porosity"], nan=-1.0), atol=1e-6))
    k = np.fromfile(os.path.join(out_dir, "permeability_map.raw"),
                    dtype="<f4").reshape(shape + (3,))
    checks["permeability_components"] = bool(k.shape[-1] == 3)
    checks["checksums_present"] = os.path.isfile(os.path.join(out_dir, "checksums.sha256"))
    for key, ok in checks.items():
        if ok is False:
            errors.append("Verify failed: %s" % key)
    result = {"package": out_dir, "checks": checks, "errors": errors,
              "all_ok": not errors,
              "counts_verified": {"pore_voxels": int(raw_pore.sum())}}
    with open(os.path.join(out_dir, "verification.json"), "x",
              encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return result
