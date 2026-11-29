"""CPU Random Forest classifier for 3D-ASE.

Random Forest remains on the CPU by design: the paper-backed workflow uses
GPU/CPU multiscale feature extraction followed by a CPU scikit-learn forest.
This keeps the classifier deterministic, inspectable and portable, while the
expensive neighborhood features are accelerated with CuPy when available.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np

MODEL_SCHEMA = "ctpro.ase.rf_model/1"


class RFError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RFModel:
    model: object
    feature_names: List[str]
    classes: List[str]
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.feature_names = [str(v) for v in self.feature_names]
        self.classes = [str(v) for v in self.classes]
        if self.model is None:
            raise RFError("RF model cannot be empty")
        if len(set(self.classes)) != len(self.classes):
            raise RFError("Category name duplicated")

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise RFError("Characteristic matrix shape does not match: %s, aspiration (N, %d)"
                          % (x.shape, len(self.feature_names)))
        return np.asarray(self.model.predict_proba(x), dtype=np.float32)

    def predict(self, features: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(features)
        return np.asarray(self.classes, dtype=object)[np.argmax(proba, axis=1)]

    def uncertainty(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.predict_proba(features)
        eps = 1e-12
        entropy = -np.sum(p * np.log(np.maximum(p, eps)), axis=1)
        max_entropy = np.log(max(2, p.shape[1]))
        entropy_norm = np.clip(entropy / max_entropy, 0.0, 1.0)
        if p.shape[1] > 1:
            ordered = np.sort(p, axis=1)
            margin = ordered[:, -1] - ordered[:, -2]
        else:
            margin = np.ones(p.shape[0], dtype=np.float32)
        return {"entropy": entropy_norm.astype(np.float32),
                "margin": margin.astype(np.float32),
                "confidence": np.max(p, axis=1).astype(np.float32),
                "proba": p}

    def evaluate(self, features: np.ndarray, labels: Sequence[str]) -> Dict:
        y_true = np.asarray(labels, dtype=object)
        y_pred = self.predict(features)
        if y_true.shape[0] != y_pred.shape[0]:
            raise RFError("The number of evaluated labels is not consistent with the projected number")
        classes = sorted(set(y_true.tolist()) | set(self.classes))
        confusion = {c: {d: 0 for d in classes} for c in classes}
        for t, p in zip(y_true.tolist(), y_pred.tolist()):
            confusion[str(t)][str(p)] += 1
        correct = int(np.sum(y_true == y_pred))
        recalls = {}
        for c in classes:
            total = sum(confusion[c].values())
            recalls[c] = (confusion[c].get(c, 0) / total) if total else None
        return {"n": int(y_true.size), "accuracy": (correct / y_true.size)
                if y_true.size else None, "confusion": confusion,
                "recall": recalls}

    def save(self, model_dir: str, extra: Optional[Dict] = None) -> Dict:
        """Atomically publish a model directory (model.joblib + manifest)."""
        try:
            import joblib
        except Exception as exc:  # noqa: BLE001
            raise RFError("Save RF requires joblib: %s" % exc)
        os.makedirs(model_dir, exist_ok=True)
        tmp = os.path.join(model_dir, ".tmp_%s" % uuid.uuid4().hex[:8])
        os.makedirs(tmp, exist_ok=False)
        model_path = os.path.join(tmp, "model.joblib")
        joblib.dump(self.model, model_path, compress=3)
        manifest = {
            "schema": MODEL_SCHEMA,
            "created_at": _now(),
            "feature_names": list(self.feature_names),
            "classes": list(self.classes),
            "n_features": len(self.feature_names),
            "model_file": "model.joblib",
            "model_bytes": os.path.getsize(model_path),
            "metadata": dict(self.metadata),
        }
        if extra:
            manifest["extra"] = dict(extra)
        with open(os.path.join(tmp, "model_manifest.json"), "x",
                  encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        # Replace only the two known model files; leave other models untouched.
        for name in ("model.joblib", "model_manifest.json"):
            os.replace(os.path.join(tmp, name), os.path.join(model_dir, name))
        os.rmdir(tmp)
        return {"model_dir": os.path.abspath(model_dir), "manifest": manifest,
                "sha256": _sha256(os.path.join(model_dir, "model.joblib"))}

    @classmethod
    def load(cls, model_dir: str) -> "RFModel":
        try:
            import joblib
        except Exception as exc:  # noqa: BLE001
            raise RFError("Loading RF requires joblib: %s" % exc)
        manifest_path = os.path.join(model_dir, "model_manifest.json")
        with open(manifest_path, "r", encoding="utf-8-sig") as handle:
            manifest = json.load(handle)
        if manifest.get("schema") != MODEL_SCHEMA:
            raise RFError("Model schema incompatibility: %s" % manifest.get("schema"))
        model_path = os.path.join(model_dir, manifest.get("model_file", "model.joblib"))
        model = joblib.load(model_path)
        return cls(model=model, feature_names=manifest["feature_names"],
                   classes=manifest["classes"], metadata=manifest.get("metadata", {}))


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def train_random_forest(features: np.ndarray, labels: Sequence[str],
                        feature_names: Sequence[str],
                        n_estimators: int = 100,
                        max_depth: Optional[int] = None,
                        min_samples_leaf: int = 1,
                        class_weight: Optional[str] = "balanced_subsample",
                        random_state: int = 0,
                        n_jobs: int = -1,
                        sample_weight: Optional[Sequence[float]] = None,
                        metadata: Optional[Dict] = None) -> RFModel:
    if n_estimators < 1:
        raise RFError("n_estimators must > = 1")
    try:
        from sklearn.ensemble import RandomForestClassifier
    except Exception as exc:  # noqa: BLE001
        raise RFError("scikit - learn: %s" % exc)
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=object)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise RFError("Characteristic matrix does not match label number: %s vs %s" % (x.shape, y.shape))
    if x.shape[1] != len(feature_names):
        raise RFError("The number of feature names does not match the number of matrix columns")
    if x.shape[0] < 2 or len(set(y.tolist())) < 2:
        raise RFError("Training requires at least two samples and two categories")
    fit_weight = None
    if sample_weight is not None:
        fit_weight = np.asarray(sample_weight, dtype=np.float32)
        if fit_weight.shape[0] != x.shape[0] or not np.isfinite(fit_weight).all() \
                or (fit_weight <= 0).any():
            raise RFError("sample_weight must match the sample number and be positive.")
    model = RandomForestClassifier(
        n_estimators=int(n_estimators), max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf), class_weight=class_weight,
        random_state=int(random_state), n_jobs=int(n_jobs))
    model.fit(x, y, sample_weight=fit_weight)
    meta = dict(metadata or {})
    meta.update({"n_estimators": int(n_estimators), "n_samples": int(x.shape[0]),
                 "n_features": int(x.shape[1]), "trained_at": _now(),
                 "class_counts": {str(c): int(np.sum(y == c))
                                  for c in sorted(set(y.tolist()))}})
    return RFModel(model=model, feature_names=list(feature_names),
                   classes=[str(v) for v in model.classes_], metadata=meta)
