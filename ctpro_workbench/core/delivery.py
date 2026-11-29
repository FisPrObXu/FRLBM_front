"""Shared export delivery helpers: explicit ROI subsets, content signatures,
and a small append-only index used to reuse unchanged deliveries.

The index is not a scientific authority.  A cached record is reused only after
the ZIP hash and sidecar (and the directory verification, when retained) still
match; otherwise a new delivery is built without touching the old one.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence

from .roi import ROI, ROISet


def make_roi_subset(project, roi_ids: Sequence[str]) -> ROISet:
    """Return a copy of selected ROIs with ``visible=True`` for export.

    UI visibility is a display state and must not change export science.
    """
    wanted = [str(v) for v in roi_ids]
    if not wanted:
        raise ValueError("Export ROI list is empty")
    by_id = {roi.roi_id: roi for roi in project.rois.rois}
    missing = [roi_id for roi_id in wanted if roi_id not in by_id]
    if missing:
        raise ValueError("ROI found: %s" % ", ".join(missing))
    out = ROISet(project.dataset_manifest.shape)
    for roi_id in wanted:
        roi = ROI.from_dict(by_id[roi_id].to_dict())
        roi.visible = True
        out.add(roi)
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_hydraulic_projection(path: str) -> str:
    """Hash hydraulic evidence without volatile updated_at/timestamp fields.

    A missing mapping file and an empty mapping are equivalent scientific
    states: opening/exporting a project may create the metadata file.
    """
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as handle:
                doc = json.load(handle)
        except Exception:  # noqa: BLE001
            doc = {}
    else:
        doc = {}
    volatile = {"updated_at", "created_at", "timestamp"}
    default_meta = {
        "evidence_type": "unknown",
        "evidence_source": "unspecified",
        "spatial_scale": "unresolved",
        "notes": "",
    }

    def stable_meta(meta: Dict) -> Dict:
        return {k: v for k, v in meta.items()
                if k not in volatile and k != "label_provenance"}

    domains = {}
    for key, meta in (doc.get("domains") or {}).items():
        normalized = stable_meta(dict(meta or {}))
        if normalized == default_meta:
            continue
        domains[key] = normalized
    projection = {
        "domains": domains,
        "assignments": [
            {k: v for k, v in rec.items() if k not in volatile}
            for rec in (doc.get("assignments") or [])
        ],
        "clear_history_index": doc.get("clear_history_index", 0),
        "clear_history": [
            {k: v for k, v in rec.items() if k not in volatile}
            for rec in (doc.get("clear_history") or [])
        ],
    }
    canonical = json.dumps(projection, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _stable_segmentation_projection(model) -> Dict:
    """Scientific segmentation definition without derived recount fields.

    ``voxel_count``/``volume_fraction`` are recomputed by the GUI and can
    change without a scientific edit; they must not force a duplicate export.
    """
    projection = model.to_dict()
    projection.pop("created_at", None)
    phases = []
    for phase in projection.get("phases") or []:
        item = dict(phase)
        item.pop("voxel_count", None)
        item.pop("volume_fraction", None)
        phases.append(item)
    projection["phases"] = phases
    return projection


def content_signature(project, rois: ROISet, *, options: Optional[Dict] = None,
                      format_version: str = "ctpro.structure_delivery/1") -> Dict:
    """Hash the scientific inputs and export options, not display state."""
    hyd_codes = project.hydraulic_codes_file
    hyd_mapping = project.hydraulic_mapping_file
    stable_options = {k: v for k, v in copy.deepcopy(options or {}).items()
                      if k != "keep_directory"}
    if isinstance(stable_options.get("roi_ids"), (list, tuple)):
        stable_options["roi_ids"] = sorted(str(v) for v in stable_options["roi_ids"])
    roi_payload = sorted((roi.to_dict() for roi in rois.rois),
                         key=lambda item: str(item.get("roi_id", "")))
    payload = {
        "format_version": format_version,
        "project_id": project.project_id,
        "dataset": {
            "path": os.path.abspath(project.dataset_manifest.path),
            "sha256": project.dataset_manifest.sha256,
            "shape_zyx": list(project.dataset_manifest.shape),
            "spacing_m_xyz": list(project.dataset_manifest.spacing_m_xyz),
            "origin_m_xyz": list(project.dataset_manifest.origin_m_xyz),
            "direction": [list(row) for row in project.dataset_manifest.direction],
            "source_guid": project.dataset_manifest.source_guid,
        },
        "rois": roi_payload,
        "segmentation": _stable_segmentation_projection(project.model),
        "hydraulic": {
            "codes_sha256": _sha256_file(hyd_codes) if os.path.isfile(hyd_codes) else None,
            # mapping JSON rewrites updated_at on every save; hash its stable
            # evidence projection instead of the volatile file bytes.
            "mapping_stable_sha256": _stable_hydraulic_projection(hyd_mapping),
        },
        "options": stable_options,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str).encode("utf-8")
    return {
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "payload": payload,
    }


def index_path(root: str) -> str:
    return os.path.join(os.path.abspath(root), "_delivery_index.json")


def load_index(root: str) -> List[Dict]:
    path = index_path(root)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except Exception:  # noqa: BLE001
        return []
    items = payload.get("deliveries") if isinstance(payload, dict) else payload
    return list(items or [])


def save_index(root: str, items: Iterable[Dict]) -> None:
    os.makedirs(os.path.abspath(root), exist_ok=True)
    path = index_path(root)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"schema": "ctpro.delivery_index/1",
                   "updated_at": datetime.now(timezone.utc).isoformat(),
                   "deliveries": list(items)},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def validate_record(record: Dict) -> bool:
    zip_path = record.get("zip_path")
    if not zip_path or not os.path.isfile(zip_path):
        return False
    expected = str(record.get("zip_sha256") or "")
    if not expected or _sha256_file(zip_path) != expected:
        return False
    sidecar = str(record.get("sidecar_path") or (zip_path + ".sha256"))
    if not os.path.isfile(sidecar):
        return False
    try:
        with open(sidecar, "r", encoding="ascii") as handle:
            if expected not in handle.read():
                return False
    except Exception:  # noqa: BLE001
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if zf.testzip() is not None:
                return False
            names = zf.namelist()
            required = ("manifest.json", "checksums.sha256", "verification.json")
            for name in required:
                if not any(entry.endswith("/" + name) or entry == name
                           for entry in names):
                    return False
            ver_entry = next((entry for entry in names
                              if entry.endswith("/verification.json")
                              or entry == "verification.json"), None)
            if ver_entry is not None and not json.loads(
                    zf.read(ver_entry).decode("utf-8-sig")).get("all_ok"):
                return False
    except Exception:  # noqa: BLE001
        return False
    package_dir = record.get("package_dir")
    if package_dir:
        verification = os.path.join(package_dir, "verification.json")
        if not os.path.isfile(verification):
            return False
        try:
            with open(verification, "r", encoding="utf-8-sig") as handle:
                if not json.load(handle).get("all_ok"):
                    return False
        except Exception:  # noqa: BLE001
            return False
    return True


def find_reusable(root: str, signature: str,
                  options: Optional[Dict] = None) -> Optional[Dict]:
    # ``keep_directory`` governs local retention only; it is not part of the
    # scientific content and must not prevent reuse of an identical delivery.
    def content_options(payload: Optional[Dict]) -> Dict:
        out = {k: v for k, v in (payload or {}).items()
               if k != "keep_directory"}
        if isinstance(out.get("roi_ids"), (list, tuple)):
            out["roi_ids"] = sorted(str(v) for v in out["roi_ids"])
        return out

    wanted = content_options(options)
    for record in reversed(load_index(root)):
        if record.get("signature") != signature:
            continue
        if record.get("status") != "complete":
            continue
        if wanted and any(content_options(record.get("options")).get(k) != v
                          for k, v in wanted.items()):
            continue
        if validate_record(record):
            return record
    return None


def new_record(*, signature: str, label: str, roi_ids: Sequence[str],
               options: Dict, run_dir: str, zip_path: str, sidecar_path: str,
               zip_sha256: str, zip_bytes: int,
               package_dir: Optional[str]) -> Dict:
    return {
        "schema": "ctpro.structure_delivery/1",
        "signature": signature,
        "label": label,
        "roi_ids": list(roi_ids),
        "options": dict(options),
        "run_dir": run_dir,
        "zip_path": zip_path,
        "sidecar_path": sidecar_path,
        "zip_sha256": zip_sha256,
        "zip_bytes": int(zip_bytes),
        "package_dir": package_dir,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "transfer_performed": False,
    }
