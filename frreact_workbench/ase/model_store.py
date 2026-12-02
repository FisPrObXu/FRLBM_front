"""Active-model lifecycle for 3D-ASE.

Only one active model is published at a time.  Training/active-learning rounds
reuse the same project ``models`` directory; temporary model files live in a
task-specific ``.tmp`` directory and are removed after a successful atomic
publish.  A single previous active model may be retained as a checkpoint, never
a new project directory per round.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .rf import RFModel, _sha256


class ModelLibraryError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelLibrary:
    def __init__(self, project_root: str):
        self.root = os.path.join(os.path.abspath(project_root), "models")
        self.models_dir = os.path.join(self.root, "versions")
        self.tmp_dir = os.path.join(self.root, ".tmp")
        self.active_path = os.path.join(self.root, "active_model.json")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.tmp_dir, exist_ok=True)

    def active(self) -> Optional[Dict]:
        if not os.path.isfile(self.active_path):
            return None
        with open(self.active_path, "r", encoding="utf-8-sig") as handle:
            return json.load(handle)

    def load_active(self) -> RFModel:
        doc = self.active()
        if not doc:
            raise ModelLibraryError("No active 3D-ASE model exists for the project")
        model_dir = os.path.join(self.root, doc["relative_dir"])
        model = RFModel.load(model_dir)
        if doc.get("model_sha256") and _sha256(os.path.join(model_dir, "model.joblib")) \
                != doc["model_sha256"]:
            raise ModelLibraryError("active model SHA256 does not match the list")
        return model

    def publish(self, model: RFModel, *, config: Optional[Dict] = None,
                metrics: Optional[Dict] = None, keep_previous: bool = True) -> Dict:
        model_id = "rf_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        tmp = os.path.join(self.tmp_dir, model_id)
        os.makedirs(tmp, exist_ok=False)
        try:
            saved = model.save(tmp, extra={"config": config, "metrics": metrics})
            version_dir = os.path.join(self.models_dir, model_id)
            if os.path.exists(version_dir):
                raise ModelLibraryError("Model version directory already exists: %s" % version_dir)
            os.replace(tmp, version_dir)
        finally:
            if os.path.isdir(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
        doc = {
            "schema": "ctpro.ase.model_library/1",
            "active_model_id": model_id,
            "relative_dir": os.path.relpath(version_dir, self.root).replace("\\", "/"),
            "published_at": _now(),
            "model_sha256": saved["sha256"],
            "classes": model.classes,
            "feature_names": model.feature_names,
            "config": config or {},
            "metrics": metrics or {},
            "active_is_only_scientific_model": True,
        }
        tmp_active = self.active_path + ".tmp." + uuid.uuid4().hex[:8]
        with open(tmp_active, "x", encoding="utf-8", newline="\n") as handle:
            json.dump(doc, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_active, self.active_path)
        self.cleanup(keep_previous=keep_previous)
        return doc

    def cleanup(self, keep_previous: bool = True) -> Dict:
        """Remove stale temp dirs and versions except active (+ one previous)."""
        active = self.active() or {}
        active_id = active.get("active_model_id")
        versions = sorted(d for d in os.listdir(self.models_dir)
                          if os.path.isdir(os.path.join(self.models_dir, d)))
        keep = {active_id} if active_id else set()
        if keep_previous and active_id:
            previous = [v for v in versions if v != active_id]
            if previous:
                keep.add(previous[-1])
        removed = []
        for name in versions:
            if name not in keep:
                shutil.rmtree(os.path.join(self.models_dir, name), ignore_errors=True)
                removed.append(name)
        removed_tmp = []
        if os.path.isdir(self.tmp_dir):
            for name in os.listdir(self.tmp_dir):
                path = os.path.join(self.tmp_dir, name)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                removed_tmp.append(name)
        return {"kept": sorted(k for k in keep if k), "removed_versions": removed,
                "removed_tmp": removed_tmp}

    def list_versions(self) -> List[Dict]:
        active = self.active() or {}
        out = []
        for name in sorted(os.listdir(self.models_dir)):
            path = os.path.join(self.models_dir, name)
            if not os.path.isdir(path):
                continue
            manifest = os.path.join(path, "model_manifest.json")
            item = {"model_id": name, "active": name == active.get("active_model_id"),
                    "path": path}
            if os.path.isfile(manifest):
                with open(manifest, "r", encoding="utf-8-sig") as handle:
                    doc = json.load(handle)
                item.update({"classes": doc.get("classes"),
                             "n_features": doc.get("n_features"),
                             "created_at": doc.get("created_at")})
            out.append(item)
        return out
