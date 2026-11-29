"""Project persistence following 04_DATA_SCHEMA_AND_ACCEPTANCE.md."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from .dataset import DatasetManifest, Volume
from .flow import FlowAssignment
from .labels import RockModel
from .roi import ROI, ROISet

SCHEMA_VERSION = "1.1"
APP_NAME = "ctpro_workbench"  # historical on-disk identifier; product name is FRLBM
APP_VERSION = "1.5.0"


class ProjectError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


@dataclass
class Project:
    root_dir: str
    name: str
    dataset_manifest: DatasetManifest
    rois: ROISet
    model: RockModel
    flow: FlowAssignment
    project_id: str = field(default_factory=lambda: "proj_" + uuid.uuid4().hex[:10])
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    export_records: List[Dict] = field(default_factory=list)
    view3d: Dict = field(default_factory=dict)
    hydraulic: Optional[object] = field(default=None, repr=False)
    notes: str = ""
    unsupported_features: List[str] = field(default_factory=lambda: [
        "regional_minima_partial_volume",
        "unet_segmentation",
        "two_phase_shan_chen",
        "geochemistry_solver",
    ])

    # -- paths -----------------------------------------------------------
    @property
    def project_file(self) -> str:
        return os.path.join(self.root_dir, "project.json")

    @property
    def dataset_file(self) -> str:
        return os.path.join(self.root_dir, "dataset", "dataset_manifest.json")

    @property
    def roi_dir(self) -> str:
        return os.path.join(self.root_dir, "roi")

    @property
    def rock_model_dir(self) -> str:
        return os.path.join(self.root_dir, "rock_model")

    @property
    def export_dir(self) -> str:
        return os.path.join(self.root_dir, "export")

    @property
    def annotations_file(self) -> str:
        return os.path.join(self.root_dir, "annotations", "annotations.jsonl")

    @property
    def hydraulic_codes_file(self) -> str:
        return os.path.join(self.rock_model_dir, "hydraulic_domain_codes.uint8.raw")

    @property
    def hydraulic_mapping_file(self) -> str:
        return os.path.join(self.rock_model_dir, "hydraulic_domain_mapping.json")

    def hydraulic_map(self):
        """Return the project's lazy hydraulic-domain map (no full RAM copy)."""
        if self.hydraulic is None:
            from .hydraulic import HydraulicDomainMap
            self.hydraulic = HydraulicDomainMap(
                self.dataset_manifest.shape, codes_path=self.hydraulic_codes_file,
                mapping_path=self.hydraulic_mapping_file)
        return self.hydraulic

    @property
    def models_dir(self) -> str:
        return os.path.join(self.root_dir, "models")

    @property
    def ase_runs_dir(self) -> str:
        return os.path.join(self.root_dir, "ase_runs")

    def annotation_store(self):
        from ..ase.annotations import AnnotationStore
        return AnnotationStore(self.annotations_file, self.dataset_manifest.shape)

    def model_library(self):
        from ..ase.model_store import ModelLibrary
        return ModelLibrary(self.root_dir)

    # -- persistence -----------------------------------------------------
    def save(self) -> None:
        self.updated_at = _now()
        os.makedirs(self.root_dir, exist_ok=True)
        os.makedirs(self.roi_dir, exist_ok=True)
        os.makedirs(self.rock_model_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.annotations_file), exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.ase_runs_dir, exist_ok=True)
        self.dataset_manifest.save(self.dataset_file)
        roi_files = []
        existing = {f for f in os.listdir(self.roi_dir) if f.endswith(".json")} \
            if os.path.isdir(self.roi_dir) else set()
        keep = set()
        for index, roi in enumerate(self.rois.rois, start=1):
            fname = "roi_%03d_%s.json" % (index, roi.roi_id)
            keep.add(fname)
            _write_json(os.path.join(self.roi_dir, fname), roi.to_dict())
            roi_files.append("roi/" + fname)
        for stale in existing - keep:
            os.remove(os.path.join(self.roi_dir, stale))
        _write_json(os.path.join(self.rock_model_dir, "segmentation.json"),
                    {"schema_version": SCHEMA_VERSION,
                     "model": self.model.to_dict(),
                     "flow_labels": 10})
        _write_json(os.path.join(self.rock_model_dir, "flow_assignment.json"),
                    self.flow.to_dict())
        _write_json(os.path.join(self.rock_model_dir, "uncertainty.json"), {
            "schema_version": SCHEMA_VERSION,
            "uncertain_phase_ids": [p.phase_id for p in self.model.phases
                                    if self.model.default_flow_for(p) == 50],
            "note": "The UNCERTAIN scenario needs to be solved separately and not integrated into a single king.",
        })
        if self.hydraulic is not None:
            self.hydraulic.save()
        _write_json(self.project_file, {
            "schema_version": SCHEMA_VERSION,
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "app": {"name": APP_NAME, "version": APP_VERSION},
            "dataset": {"manifest": "dataset/dataset_manifest.json"},
            "rois": {"dir": "roi", "files": roi_files,
                     "z_convention": "half_open[z_start,z_end)"},
            "rock_model": {
                "segmentation": "rock_model/segmentation.json",
                "flow_assignment": "rock_model/flow_assignment.json",
                "uncertainty": "rock_model/uncertainty.json",
                "hydraulic_codes": "rock_model/hydraulic_domain_codes.uint8.raw",
                "hydraulic_mapping": "rock_model/hydraulic_domain_mapping.json",
                "arrays": {
                    "rock_phase_labels": "rock_model/rock_phase_labels.raw",
                    "flow_model_labels": "rock_model/flow_model_labels.raw",
                    "porosity_map": "rock_model/porosity_map.raw",
                    "permeability_map": "rock_model/permeability_map.raw",
                },
            },
            "export": {"dir": "export"},
            "ase": {
                "annotations": "annotations/annotations.jsonl",
                "models": "models",
                "runs": "ase_runs",
                "status": "available",
                "model_library": "models/active_model.json",
                "note": ("3D-ASE is an algorithm candidate and is not a mineral designation;"
                         "Uncertainty is a normalized display of RF entropy, not material error."),
            },
            "view3d": self.view3d,
            "deliverables": {
                "primary": "structure_data_package",
                "primary_export_dir": "structure_export",
                "flow_assignment_status": "migration_draft_not_required_for_A",
                "flow_assignment_owner": "machine_B",
                "note": ("A End delivery structure data (greyscale/package/ROIZZmask/structured partition/pollow candidate/coordinate/parameter/evidence/Hashi);"
                         "The material, boundary conditions and solver material is mapped by the B end."),
            },
            "export_records": self.export_records,
            "unsupported_features": self.unsupported_features,
            "notes": self.notes,
        })

    @classmethod
    def load(cls, root_dir: str) -> "Project":
        project_file = os.path.join(root_dir, "project.json")
        if not os.path.isfile(project_file):
            raise ProjectError("Not a valid project directory (missing project. json): %s" % root_dir)
        doc = _read_json(project_file)
        if doc.get("schema_version") != SCHEMA_VERSION:
            raise ProjectError("Project schema_version incompatibility: %s" % doc.get("schema_version"))
        manifest = DatasetManifest.load(os.path.join(root_dir, doc["dataset"]["manifest"]))
        if not os.path.isabs(manifest.path):
            manifest.path = os.path.abspath(os.path.join(root_dir, manifest.path))
        rois = ROISet(manifest.shape)
        roi_files = doc.get("rois", {}).get("files", [])
        items = []
        for rel in roi_files:
            path = os.path.join(root_dir, rel)
            if os.path.isfile(path):
                items.append(_read_json(path))
        rois.load_list(items)
        seg = _read_json(os.path.join(root_dir, doc["rock_model"]["segmentation"]))
        payload = seg.get("model", seg)
        model = RockModel.from_dict(payload)
        flow_doc = _read_json(os.path.join(root_dir, doc["rock_model"]["flow_assignment"]))
        flow = FlowAssignment.from_dict(flow_doc)
        hydraulic = None
        hyd = doc.get("rock_model", {})
        if hyd.get("hydraulic_codes") or hyd.get("hydraulic_mapping"):
            from .hydraulic import HydraulicDomainMap
            hydraulic = HydraulicDomainMap(
                manifest.shape,
                codes_path=os.path.join(root_dir, hyd.get(
                    "hydraulic_codes", "rock_model/hydraulic_domain_codes.uint8.raw")),
                mapping_path=os.path.join(root_dir, hyd.get(
                    "hydraulic_mapping", "rock_model/hydraulic_domain_mapping.json")))
        return cls(root_dir=root_dir, name=doc.get("name", os.path.basename(root_dir)),
                   dataset_manifest=manifest, rois=rois, model=model, flow=flow,
                   hydraulic=hydraulic,
                   project_id=doc.get("project_id", ""),
                   created_at=doc.get("created_at", _now()),
                   updated_at=doc.get("updated_at", _now()),
                   export_records=doc.get("export_records", []),
                   view3d=doc.get("view3d", {}) or {},
                   notes=doc.get("notes", ""),
                   unsupported_features=[f for f in doc.get("unsupported_features", [])
                                         if f != "random_forest_gui_training"])

    # -- derived data ----------------------------------------------------
    def save_rock_model_arrays(self, arrays: Dict[str, np.ndarray]) -> List[str]:
        os.makedirs(self.rock_model_dir, exist_ok=True)
        written = []
        for name, arr in arrays.items():
            path = os.path.join(self.rock_model_dir, name + ".raw")
            if os.path.exists(path):
                os.remove(path)  # derived cache inside the project, regenerated
            if arr.dtype == np.uint8:
                arr.astype(np.uint8).tofile(path)
            else:
                np.ascontiguousarray(arr, dtype="<f4").tofile(path)
            _write_json(os.path.join(self.rock_model_dir, name + ".meta.json"), {
                "shape_zyx": list(arr.shape),
                "dtype": "uint8" if arr.dtype == np.uint8 else "float32-le",
                "axis_order": "ZYX", "order": "C",
            })
            written.append(path)
        return written

    def add_export_record(self, summary: Dict) -> None:
        counts = summary.get("counts") or {}
        verified = summary.get("verified")
        if verified is None:
            verified = summary.get("verification", {}).get("all_ok")
        self.export_records.append({
            "exported_at": _now(),
            "dir": summary.get("out_dir") or summary.get("dir"),
            "files": summary.get("files"),
            "pore_voxels": summary.get("pore_voxels",
                                       counts.get("pore_candidate_voxels")),
            "verified": bool(verified),
            "package_kind": summary.get("package_kind", "openlb_exchange_package"),
        })

    def volume(self):
        if self.dataset_manifest.format == "linked":
            from .linked import LinkedChannelVolume
            import json
            with open(self.dataset_manifest.path, "r", encoding="utf-8-sig") as handle:
                descriptor = json.load(handle)
            return LinkedChannelVolume(self.dataset_manifest, descriptor)
        return Volume(self.dataset_manifest)


def create_project(root_dir: str, name: str, manifest: DatasetManifest,
                   model: Optional[RockModel] = None) -> Project:
    if os.path.exists(os.path.join(root_dir, "project.json")):
        raise ProjectError("Item Exists: %s" % root_dir)
    rois = ROISet(manifest.shape)
    if model is None:
        model = RockModel(phases=[], boundary_algorithm="multi_otsu")
    return Project(root_dir=root_dir, name=name, dataset_manifest=manifest,
                   rois=rois, model=model, flow=FlowAssignment())
