"""Read-only FRReact consumer for A-side structure packages.

The A-side package is a contract, not a solver input.  This reader verifies the
declared array shapes, data types and file integrity and exposes read-only memory maps for the
FRReact handoff.  It never rewrites the package or infers mineral identity from
labels.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Iterable, Optional

import numpy as np


class FRReactReadError(RuntimeError):
    pass


def _json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _sha256(path: str, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_structure_package(package_dir: str, *, verify_hashes: bool = True
                           ) -> Dict:
    root = os.path.abspath(package_dir)
    manifest_path = os.path.join(root, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FRReactReadError("Missing manifest. json: %s" % manifest_path)
    manifest = _json(manifest_path)
    shape = tuple(int(v) for v in (manifest.get("shape_zyx") or []))
    if len(shape) != 3 or min(shape) <= 0:
        raise FRReactReadError("manifest.shape_zyx Illegal: %r" % (shape,))
    contract = manifest.get("array_contract") or {}
    arrays = {}
    checks = {}
    for rel, entry in contract.items():
        rel = str(rel).replace("\\", "/")
        path = os.path.join(root, rel.replace("/", os.sep))
        if not os.path.isfile(path):
            raise FRReactReadError("Missing array: %s" % path)
        dtype = np.dtype(entry.get("dtype") or "uint8").newbyteorder("<")
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        actual_bytes = os.path.getsize(path)
        if actual_bytes != expected_bytes:
            raise FRReactReadError("%s Bytes %d! %d"
                                 % (rel, actual_bytes, expected_bytes))
        if verify_hashes:
            actual_sha = _sha256(path)
            declared = str(entry.get("sha256") or "").lower()
            if declared and actual_sha.lower() != declared:
                raise FRReactReadError("%s SHA256 does not match" % rel)
            checks[rel] = {"sha256": actual_sha, "ok": True}
        arrays[rel] = np.memmap(path, dtype=dtype, mode="r", shape=shape,
                                order="C")
    # Minimum scientific contract checks; labels are categorical, not mineral
    # identities and not permeability.
    rock = arrays.get("arrays/rock_phase_labels.uint8.raw")
    pore = arrays.get("arrays/pore_candidate.uint8.raw")
    roi = arrays.get("arrays/roi_mask.uint8.raw")
    labels = {}
    if rock is not None:
        values, counts = np.unique(np.asarray(rock), return_counts=True)
        labels = {int(v): int(c) for v, c in zip(values, counts)}
    pore_binary = bool(pore is not None
                       and np.isin(np.unique(np.asarray(pore)), [0, 1]).all())
    roi_binary = bool(roi is not None
                      and np.isin(np.unique(np.asarray(roi)), [0, 1]).all())
    return {
        "schema": "frlbm.structure_readback/1",
        "package": root,
        "manifest_schema": manifest.get("schema_version"),
        "identity": manifest.get("identity") or {},
        "shape_zyx": list(shape),
        "spacing_m_xyz": manifest.get("spacing_m_xyz"),
        "physical_coordinates": manifest.get("physical_coordinates") or {},
        "arrays": sorted(arrays),
        "hashes_verified": bool(verify_hashes),
        "array_checks": checks,
        "rock_label_counts": labels,
        "pore_candidate_binary": pore_binary,
        "roi_mask_binary": roi_binary,
        "all_ok": bool(arrays) and pore_binary and roi_binary,
        "note": ("Read-back only; labels are algorithmic categories/candidates and are not mineral-defined names or measured penetration rates."),
    }
