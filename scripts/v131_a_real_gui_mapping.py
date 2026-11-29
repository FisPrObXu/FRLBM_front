"""v1.3.1 A-side real-sample GUI mapping and structure-package acceptance.

This operates on the formal project ``projects/55R-1W109-111`` only.  It does
not create or copy a synthetic fixture, and it does not touch the previous
structure package.  A unique new package directory is created by the GUI.

Run in a desktop session (not offscreen)::

    .venv\\Scripts\\python.exe scripts\\v131_a_real_gui_mapping.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_FONTDIR",
                      os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import ctpro_workbench as cw  # noqa: E402
from ctpro_workbench.core.export import sha256_file  # noqa: E402
from ctpro_workbench.core.hydraulic import (DOMAIN_IDS, HYDRAULIC_DOMAINS,
                                            PROVENANCE_NAMES, flatten_bbox_zyx)
from ctpro_workbench.core.labels import build_rock_labels  # noqa: E402
from ctpro_workbench.core.pipeline import compute_structure_region  # noqa: E402
from ctpro_workbench.core.project import Project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402

PROJECT_DIR = os.path.join(ROOT, "projects", "55R-1W109-111")
EXPECTED_ID = "proj_94f30430da"
EXPECTED_GUID = "FF88AAE8DFDF4604B8ABA81EEE53FEC1CxvChannel"
RESULT = os.path.join(ROOT, "results", "v131_a_real_acceptance.json")
SHOTS = os.path.join(ROOT, "docs", "assets")


def wait(app, ms=500):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def annotation_phase_counts(project, region):
    labels = np.asarray(region["rock_labels"])
    by_label = defaultdict(Counter)
    for stroke in project.annotation_store().strokes:
        for x, y, z in stroke.voxels:
            if 0 <= z < labels.shape[0] and 0 <= y < labels.shape[1] \
                    and 0 <= x < labels.shape[2]:
                by_label[stroke.label][int(labels[z, y, x])] += 1
    return {label: {int(k): int(v) for k, v in sorted(counts.items())}
            for label, counts in by_label.items()}


def hash_tree(package_dir):
    checks = {}
    for rel in ("arrays/hydraulic_domain_labels.uint8.raw",
                "arrays/hydraulic_domain_provenance.uint8.raw",
                "hydraulic_domain_mapping.json",
                "arrays/rock_phase_labels.uint8.raw",
                "arrays/pore_candidate.uint8.raw",
                "arrays/roi_mask.uint8.raw",
                "arrays/envelope.uint8.raw",
                "arrays/roi_gray.uint16.raw",
                "manifest.json", "metadata.json", "checksums.sha256",
                "verification.json"):
        path = os.path.join(package_dir, rel.replace("/", os.sep))
        checks[rel] = {"exists": os.path.isfile(path),
                       "bytes": os.path.getsize(path) if os.path.isfile(path) else None,
                       "sha256": sha256_file(path) if os.path.isfile(path) else None}
    return checks


def main():
    os.makedirs(SHOTS, exist_ok=True)
    if os.path.abspath(PROJECT_DIR) != os.path.abspath(
            os.path.join(ROOT, "projects", "55R-1W109-111")):
        raise RuntimeError("The formal project path is not 55R-1W109-111")
    project = Project.load(PROJECT_DIR)
    if project.project_id != EXPECTED_ID:
        raise RuntimeError("Formal item project_id does not match: %s" % project.project_id)
    if project.dataset_manifest.source_guid != EXPECTED_GUID:
        raise RuntimeError("Formal project source does not match GUID")
    if tuple(project.dataset_manifest.shape_zyx) != (200, 200, 200):
        raise RuntimeError("Formal item shape does not match")
    if cw.__version__ != "1.3.1":
        raise RuntimeError("Current code version is not v1 3: %s" % cw.__version__)
    if any("hydraulic" in name for name in os.listdir(project.rock_model_dir)):
        raise RuntimeError("Formal items already have hydraulic files; this round is stopped to avoid overlaying")

    old_packages = sorted(
        os.path.join(project.root_dir, name)
        for name in os.listdir(project.root_dir)
        if name.startswith("structure_export_")
        and os.path.isdir(os.path.join(project.root_dir, name)))
    if not old_packages:
        raise RuntimeError("Lack of existing structural packages for formal projects; historical packages could not be confirmed")

    region = compute_structure_region(project.volume(), project.rois, project.model)
    shape = tuple(int(v) for v in region["shape_zyx"])
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    rock_region = np.asarray(region["rock_labels"], dtype=np.uint8)
    roi_bool = np.asarray(region["roi_mask"], dtype=bool)
    class_counts = {int(k): int(v) for k, v in
                    zip(*np.unique(rock_region[roi_bool], return_counts=True))}
    ann_counts = annotation_phase_counts(project, region)
    pre_state = {
        "app_version": cw.__version__,
        "project_dir": project.root_dir,
        "project_id": project.project_id,
        "dataset_id": project.dataset_manifest.dataset_id,
        "source_guid": project.dataset_manifest.source_guid,
        "shape_zyx": list(shape),
        "spacing_m_xyz": list(project.dataset_manifest.spacing_m_xyz),
        "roi": [{"roi_id": r.roi_id, "name": r.name,
                 "bbox_zyx_half_open": list(r.bbox_zyx(project.dataset_manifest.shape))}
                for r in project.rois],
        "roi_voxel_count": int(roi_bool.sum()),
        "envelope_voxel_count": int(np.asarray(region["envelope"]).sum()),
        "pore_candidate_voxel_count": int(np.asarray(region["pore_candidate"]).sum()),
        "class_counts_in_roi": {str(k): v for k, v in class_counts.items()},
        "annotation_strokes": len(project.annotation_store().strokes),
        "annotation_labels": project.annotation_store().counts(),
        "annotation_phase_counts": ann_counts,
        "hydraulic_files_before": [],
        "old_packages": [{"path": p,
                          "verification_sha256": sha256_file(
                              os.path.join(p, "verification.json"))
                          if os.path.isfile(os.path.join(p, "verification.json"))
                          else None} for p in old_packages],
    }

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    window = mw.WorkbenchWindow(project)
    window.resize(1600, 1000)
    window.show()
    wait(app, 900)
    result = {
        "schema": "ctpro.v131.a_real_acceptance/1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "qt_platform": QApplication.platformName(),
        "pre_state": pre_state,
        "mapping_assignments": [],
        "checks": {},
        "screenshots": [],
    }

    # Real GUI mapping.  The low/mid attenuation classes remain UNCERTAIN:
    # real manual strokes support the class label but provide no resolved-void
    # or K/phi evidence.  The high-attenuation class is recorded only as a
    # manual working hypothesis, never as a mineral identity.
    mapping_specs = [
        {
            "phase_id": 1, "domain_id": 5,
            "evidence_type": "manual_ct_pore_candidate_unresolved",
            "notes": ("Real annotations: Pore candidate strokes support this "
                      "attenuation class, but RESOLVED_VOID is not confirmed. "
                      "Kept UNCERTAIN; no SEM/EDS."),
        },
        {
            "phase_id": 2, "domain_id": 5,
            "evidence_type": "manual_ct_attenuation_B_unresolved",
            "notes": ("Real Attenuation B strokes map to this class; no hydraulic "
                      "evidence or SEM/EDS. Kept UNCERTAIN."),
        },
        {
            "phase_id": 3, "domain_id": 5,
            "evidence_type": "manual_ct_attenuation_A_unresolved",
            "notes": ("Real Attenuation A strokes map to this class; a few C "
                      "strokes also touch it. Kept UNCERTAIN."),
        },
        {
            "phase_id": 4, "domain_id": 4,
            "evidence_type": "manual_ct_high_attenuation_solid_hypothesis",
            "notes": ("Real Attenuation C strokes and high attenuation support "
                      "a manual IMPERMEABLE_SOLID working hypothesis; not a "
                      "mineral identity and not SEM/EDS confirmed."),
        },
    ]
    window.right_tabs.setCurrentIndex(
        [window.right_tabs.tabText(i) for i in range(window.right_tabs.count())]
        .index("Hydraulic Domains"))
    for spec in mapping_specs:
        phase_id = int(spec["phase_id"])
        phase_index = window.hyd_phase_combo.findData(phase_id)
        if phase_index < 0:
            raise RuntimeError("GUI Not Found phase_id = %s" % phase_id)
        window.hyd_phase_combo.setCurrentIndex(phase_index)
        window.select_entire_hydraulic_class()
        wait(app, 350)
        if window.hyd_selection is None or not window.hyd_selection.any():
            raise RuntimeError("phase %s is empty" % phase_id)
        domain_id = int(spec["domain_id"])
        window.hyd_domain_combo.setCurrentIndex(
            window.hyd_domain_combo.findData(domain_id))
        window.hyd_provenance_combo.setCurrentIndex(
            window.hyd_provenance_combo.findData(1))
        window.hyd_confirm_void.setChecked(False)
        window.hyd_evidence_type.setText(spec["evidence_type"])
        window.hyd_evidence_source.setText(
            "real project annotations.jsonl + GUI review; no SEM/EDS")
        window.hyd_spatial_scale.setText("voxel")
        window.hyd_notes.setText(spec["notes"])
        selected_voxels = int(window.hyd_selection.sum())
        window.apply_hydraulic_selection()
        wait(app, 250)
        record = project.hydraulic_map().assignments[-1]
        result["mapping_assignments"].append({
            "phase_id": phase_id,
            "phase_name": window._phase_name(phase_id),
            "domain_id": domain_id,
            "domain_name": HYDRAULIC_DOMAINS[domain_id],
            "selected_voxels": selected_voxels,
            "record": record,
        })
        result["checks"]["phase_%d_selected" % phase_id] = {
            "voxels": selected_voxels,
            "domain_id": domain_id,
        }

    window.grab().save(os.path.join(SHOTS, "v131_01_real_hydraulic_mapping.png"))
    result["screenshots"].append("docs/assets/v131_01_real_hydraulic_mapping.png")

    # Save through the real window, then reopen from disk.
    window.save_project()
    wait(app, 500)
    window.close()
    wait(app, 300)
    reopened = Project.load(PROJECT_DIR)
    reopened_map = reopened.hydraulic_map()
    reopened_labels = reopened_map.labels_for_bbox(bbox)
    reopened_prov = reopened_map.provenance_for_bbox(bbox)
    reopened_counts = {int(k): int(v) for k, v in
                       zip(*np.unique(reopened_labels[roi_bool], return_counts=True))}
    result["checks"]["reopen"] = {
        "hydraulic_codes_file": os.path.isfile(reopened.hydraulic_codes_file),
        "hydraulic_mapping_file": os.path.isfile(reopened.hydraulic_mapping_file),
        "assignment_count": len(reopened_map.assignments),
        "labels_counts_in_roi": {str(k): v for k, v in reopened_counts.items()},
        "provenance_max": int(reopened_prov.max()),
    }
    if reopened_counts.get(4, 0) != int(class_counts.get(4, 0)):
        raise RuntimeError("Unmatched domain4 count with phase4")
    if reopened_counts.get(5, 0) != sum(int(class_counts.get(k, 0))
                                        for k in (1, 2, 3)):
        raise RuntimeError("Reopening domain5 count does not match phase1-3")

    window2 = mw.WorkbenchWindow(reopened)
    window2.resize(1600, 1000)
    window2.show()
    wait(app, 800)
    window2.right_tabs.setCurrentIndex(
        [window2.right_tabs.tabText(i) for i in range(window2.right_tabs.count())]
        .index("Hydraulic Domains"))
    window2.grab().save(os.path.join(SHOTS, "v131_02_real_reopened.png"))
    result["screenshots"].append("docs/assets/v131_02_real_reopened.png")

    # Export exactly one new package through the GUI.  The pre-existing package
    # remains untouched and is identified by its verification hash above.
    before = set(old_packages)
    with patch.object(mw.QFileDialog, "getExistingDirectory",
                      return_value=reopened.root_dir):
        window2.export_structure()
    wait(app, 700)
    new_packages = sorted(
        os.path.join(reopened.root_dir, name)
        for name in os.listdir(reopened.root_dir)
        if name.startswith("structure_export_")
        and os.path.isdir(os.path.join(reopened.root_dir, name)))
    created = sorted(set(new_packages) - before)
    if len(created) != 1:
        raise RuntimeError("GUI did not generate the only new package: %s" % created)
    package = created[0]
    summary = window2.last_structure_export
    result["package"] = package
    result["checks"]["export"] = {
        "gui_summary_files": summary.get("files"),
        "verification_all_ok": bool(summary.get("verification", {}).get("all_ok")),
        "verification_errors": summary.get("verification", {}).get("errors", []),
        "hydraulic_domain_status": summary.get("hydraulic_domain_status"),
        "new_package_count": len(created),
        "old_packages_unchanged_count": len(old_packages),
    }
    if not result["checks"]["export"]["verification_all_ok"]:
        raise RuntimeError("Structure package correction failed")

    # Independent readback: compare hydraulic labels and mapping counts.
    with open(os.path.join(package, "hydraulic_domain_mapping.json"),
              "r", encoding="utf-8-sig") as handle:
        mapping = json.load(handle)
    mapping_counts = {int(r["hydraulic_domain_id"]): int(r["voxel_count"])
                      for r in mapping.get("domains", [])}
    actual_counts = {int(k): int(v) for k, v in
                     zip(*np.unique(reopened_labels[roi_bool], return_counts=True))}
    if any(actual_counts.get(k, 0) != v for k, v in mapping_counts.items()):
        raise RuntimeError("mapping counts are not consistent with body-by-case arrays")
    if mapping.get("roi_voxel_count") != int(roi_bool.sum()):
        raise RuntimeError("mapping ROI count is inconsistent")
    result["checks"]["independent"] = {
        "mapping_counts": {str(k): v for k, v in mapping_counts.items()},
        "array_counts": {str(k): v for k, v in actual_counts.items()},
        "mapping_roi_voxels": mapping.get("roi_voxel_count"),
        "array_roi_voxels": int(roi_bool.sum()),
        "hydraulic_labels_dtype": "uint8",
        "hydraulic_provenance_dtype": "uint8",
    }
    result["array_sha256"] = hash_tree(package)
    result["checks"]["old_package_unchanged"] = {
        "path": old_packages[0],
        "verification_sha256_now": sha256_file(
            os.path.join(old_packages[0], "verification.json")),
        "verification_sha256_before": pre_state["old_packages"][0][
            "verification_sha256"],
    }
    result["checks"]["old_package_unchanged"]["unchanged"] = (
        result["checks"]["old_package_unchanged"]["verification_sha256_now"]
        == result["checks"]["old_package_unchanged"][
            "verification_sha256_before"])
    if not result["checks"]["old_package_unchanged"]["unchanged"]:
        raise RuntimeError("Old package verification. json Change")

    # Package must not contain K, phi or boundary-condition fields.
    with open(os.path.join(package, "metadata.json"), "r",
              encoding="utf-8-sig") as handle:
        metadata = json.load(handle)
    result["checks"]["scientific_boundaries"] = {
        "flow_parameters_included": metadata.get("flow_parameters_included"),
        "requires_porosity_or_permeability":
            metadata.get("requires_porosity_or_permeability"),
        "pore_status": metadata.get("status", {}).get("PORE_VALIDATED"),
        "hydraulic_mapping_present": os.path.isfile(
            os.path.join(package, "hydraulic_domain_mapping.json")),
    }
    window2.close()
    wait(app, 200)

    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    with open(RESULT, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
