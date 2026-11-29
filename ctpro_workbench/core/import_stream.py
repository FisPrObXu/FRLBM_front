"""STREAMED_IMPORT of a whole Dragonfly Channel or large bbox.

The bridge is asked for one bounded chunk at a time.  The destination RAW is
preallocated and written in core coordinates; no total-voxel import cap exists.
Resource limits are expressed as chunk size, free disk space and a resumable
journal, not as an arbitrary maximum volume.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence

import numpy as np

from .dataset import DatasetManifest
from .resources import ChunkPlan, choose_chunk_shape, measure_budget, output_capacity_check
from .streaming import RawArrayWriter, TaskJournal, sha256_file, write_json_atomic
from .dragonfly_import import validate_bbox


class StreamImportError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _direction_or_identity(rows) -> tuple:
    if isinstance(rows, (list, tuple)) and len(rows) == 3:
        try:
            return tuple(tuple(float(v) for v in row) for row in rows)
        except (TypeError, ValueError):
            pass
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _direction_evidence(channel: Dict) -> str:
    value = str(channel.get("direction_evidence") or "")
    return "measured" if value.startswith("measured") else "unknown"


def import_streamed_channel(target_dir: str, name: str, channel: Dict,
                            bbox: Sequence, client, *,
                            chunk_voxels: Optional[int] = 16_000_000,
                            time_index: int = 0,
                            resume: bool = False,
                            progress_callback=None,
                            cancel_event=None) -> Dict:
    shape = tuple(int(v) for v in (channel.get("shape_zyx") or []))
    if len(shape) != 3:
        raise StreamImportError("Channel missing complete shape_zyx")
    validate_bbox(bbox, shape)
    (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
    local_shape = (z1 - z0, y1 - y0, x1 - x0)
    dtype = str(channel.get("dtype_name") or "")
    if dtype not in ("uint8", "uint16", "uint32", "float32"):
        raise StreamImportError("Unsupported Import dtype: %r" % dtype)
    t_size = int(channel.get("t_size") or 1)
    time_index = int(time_index)
    if t_size < 1:
        raise StreamImportError("Channel t_size Invalid: %r" % channel.get("t_size"))
    if not (0 <= time_index < t_size):
        raise StreamImportError("Time point t= %d exceeding 0.0.%d" % (time_index, t_size - 1))
    spacing = channel.get("spacing_xyz_m") or {}
    try:
        spacing_xyz = tuple(float(spacing[k]) for k in ("x", "y", "z"))
    except Exception as exc:  # noqa: BLE001
        raise StreamImportError("Channel Missing spacing_xyz_m") from exc
    origin = channel.get("origin_xyz_m")
    if origin is None or len(origin) != 3:
        origin_xyz, origin_ev = (0.0, 0.0, 0.0), "unknown"
    else:
        origin_xyz, origin_ev = tuple(float(v) for v in origin), "measured"
    target_dir = os.path.abspath(target_dir)
    if os.path.exists(os.path.join(target_dir, "project.json")):
        raise StreamImportError("Item Exists: %s" % target_dir)
    raw_path = os.path.join(target_dir, "dataset", "source_dragonfly.raw")
    raw_bytes = int(np.prod(local_shape, dtype=np.int64) * np.dtype(dtype).itemsize)
    output_capacity_check(target_dir, raw_bytes, reserve_fraction=0.10)
    budget = measure_budget(target_dir)
    chunk = choose_chunk_shape(local_shape, budget, np.dtype(dtype).itemsize + 64,
                               requested=None)
    if chunk_voxels is not None and int(chunk_voxels) > 0:
        while int(np.prod(chunk, dtype=np.int64)) > int(chunk_voxels) and max(chunk) > 1:
            c = list(chunk)
            c[int(np.argmax(c))] = max(1, c[int(np.argmax(c))] // 2)
            chunk = tuple(c)
    else:
        # AUTO must still be a bounded bridge transfer, not a whole-channel read.
        auto_limit = 32_000_000
        while int(np.prod(chunk, dtype=np.int64)) > auto_limit and max(chunk) > 1:
            c = list(chunk)
            c[int(np.argmax(c))] = max(1, c[int(np.argmax(c))] // 2)
            chunk = tuple(c)
    plan = ChunkPlan(local_shape, chunk, (0, 0, 0), np.dtype(dtype).itemsize)
    journal = TaskJournal(os.path.join(target_dir, "dataset", "import_journal.json"),
                          total_chunks=plan.count,
                          parameters={"kind": "streamed_import",
                                      "source_guid": channel.get("guid"),
                                      "source_time_index": time_index,
                                      "source_t_size": t_size,
                                      "bbox": [list(v) for v in bbox],
                                      "chunk_voxels": chunk_voxels,
                                      "plan": plan.to_dict()})
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    existing = os.path.isfile(raw_path)
    if existing and not resume:
        raise StreamImportError("Target RAW already exists, denied: %s" % raw_path)
    writer = RawArrayWriter(raw_path, local_shape, dtype, endianness="<",
                            create=not existing, journal=journal)
    first_meta = None
    bytes_written = 0
    try:
        for idx in plan.chunks():
            if cancel_event is not None and cancel_event.is_set():
                raise StreamImportError("User Cancel Import")
            if journal.is_complete(idx):
                continue
            core = plan.core_bounds(idx)
            req_bbox = [[z0 + core[0][0], z0 + core[0][1]],
                        [y0 + core[1][0], y0 + core[1][1]],
                        [x0 + core[2][0], x0 + core[2][1]]]
            result = client.request("export_channel_subset", {
                "guid": channel["guid"], "bbox_zyx_half_open": req_bbox,
                "t_index": time_index,
                "request_id": uuid.uuid4().hex,
                "max_chunk_voxels": int(np.prod(
                    [b[1] - b[0] for b in req_bbox], dtype=np.int64)),
            }, timeout=300.0)["result"]
            meta = result["meta"]
            src = os.path.join(result["out_dir"], meta.get("array_file", "subset.raw"))
            if not os.path.isfile(src):
                raise StreamImportError("Bridge block missing RAW: %s" % src)
            if os.path.getsize(src) != int(meta.get("bytes", -1)):
                raise StreamImportError("Bridge blocks do not match: %s" % src)
            if sha256_file(src) != meta.get("sha256"):
                raise StreamImportError("Bridge block SHA256 does not match: %s" % src)
            block = np.fromfile(src, dtype=np.dtype(dtype).newbyteorder("<")).reshape(
                core[0][1] - core[0][0], core[1][1] - core[1][0], core[2][1] - core[2][0])
            writer.write_core(idx, block, plan)
            bytes_written += int(block.nbytes)
            if first_meta is None:
                first_meta = meta
            shutil.rmtree(result["out_dir"], ignore_errors=True)
            journal.flush()
            if progress_callback is not None:
                progress_callback({
                    "completed": journal.completed_count,
                    "total": plan.count,
                    "chunk_index": list(idx),
                    "bytes_written": bytes_written,
                    "total_bytes": raw_bytes,
                    "chunk_voxels": int(np.prod(block.shape, dtype=np.int64)),
                })
    except StreamImportError as exc:
        journal.finish(status="cancelled" if "Cancel" in str(exc) else "failed")
        raise
    except Exception:
        journal.finish(status="failed")
        raise
    finally:
        writer.close()
    if journal.completed_count != plan.count:
        journal.finish(status="partial")
        raise StreamImportError("Current import not completed: %d / %d with resume = True"
                                % (journal.completed_count, plan.count))
    journal.finish(status="complete")
    raw_sha = sha256_file(raw_path)
    shifted_origin = (origin_xyz[0] + x0 * spacing_xyz[0],
                      origin_xyz[1] + y0 * spacing_xyz[1],
                      origin_xyz[2] + z0 * spacing_xyz[2])
    manifest = DatasetManifest(
        dataset_id=str(channel.get("title") or name),
        path=raw_path, format="raw", dtype=dtype, endianness="<",
        header_bytes=0, shape_zyx=local_shape, order="C",
        spacing_m_xyz=spacing_xyz, spacing_evidence="measured",
        origin_m_xyz=shifted_origin, origin_evidence=origin_ev,
        direction_evidence=_direction_evidence(channel),
        direction=_direction_or_identity(channel.get("direction_xyz")),
        unit=str(channel.get("data_unit") or "intensity"),
        notes=("STREAMED_IMPORT; Source GUID = %s; Source bbox ZYX = %s; Source shape ZYX = %s; "
               "Source t=%d / %d; block import, with no aggregate prime limit."
               % (channel.get("guid"), bbox, list(shape), time_index, t_size)),
        sha256=raw_sha, source_bytes=os.path.getsize(raw_path),
        source_kind="dragonfly_channel", source_guid=str(channel.get("guid") or ""),
        source_title=str(channel.get("title") or ""),
        source_bbox_zyx_half_open=(z0, z1, y0, y1, x0, x1), source_shape_zyx=shape,
        source_dtype=dtype, source_byte_order=str(channel.get("endianness") or "<"),
        source_shape_xyz=tuple(int((channel.get("shape_xyz") or {}).get(k) or
                                 shape[{"x": 2, "y": 1, "z": 0}[k]])
                               for k in ("x", "y", "z")),
        source_t_size=t_size, source_t_index=time_index,
        import_scope="full_channel" if (z0, y0, x0) == (0, 0, 0) and
        (z1, y1, x1) == shape else "bbox",
        import_mode="STREAMED_IMPORT", chunk_voxels=chunk_voxels,
        total_bytes=raw_bytes, raw_file_size=os.path.getsize(raw_path),
        metadata_evidence="dragonfly_channel_info_and_bridge_subset_meta",
        import_status="complete")
    manifest.validate()
    os.makedirs(os.path.join(target_dir, "dataset"), exist_ok=True)
    write_json_atomic(os.path.join(target_dir, "dataset", "source_import.json"), {
        "schema": "ctpro.import.streamed/1", "created_at": _now(),
        "source_guid": channel.get("guid"), "source_title": channel.get("title"),
        "source_t_index": time_index, "source_t_size": t_size,
        "source_bbox_zyx_half_open": [list(v) for v in bbox],
        "shape_zyx": list(local_shape), "dtype": dtype,
        "spacing_xyz_m": dict(zip(("x", "y", "z"), spacing_xyz)),
        "origin_xyz_m": list(shifted_origin), "raw_sha256": raw_sha,
        "raw_file_size": os.path.getsize(raw_path), "total_bytes": raw_bytes,
        "chunk_plan": plan.to_dict(), "chunk_voxels": chunk_voxels,
        "first_bridge_meta": first_meta,
        "source_modified": False,
    })
    return {"target": target_dir, "manifest": manifest, "raw_sha256": raw_sha,
            "plan": plan.to_dict(), "journal": {"status": "complete",
                                                "completed": journal.completed_count}}
