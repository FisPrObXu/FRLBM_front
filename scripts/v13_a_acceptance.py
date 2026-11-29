"""v1.3 A-side acceptance on a copy of a real project.

The script never edits the source project.  It copies the project to
``artifacts/v13_acceptance``, applies smart selections and hydraulic domains
through the real Qt window, saves/reopens, exports a streamed structure package
with independent readback, and writes hashes/evidence.

Run in a desktop session (not offscreen)::

    .venv\\Scripts\\python.exe scripts\\v13_a_acceptance.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_FONTDIR",
                      os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ctpro_workbench.core.dataset import DatasetManifest  # noqa: E402
from ctpro_workbench.core.export import sha256_file  # noqa: E402
from ctpro_workbench.core.hydraulic import flatten_bbox_zyx  # noqa: E402
from ctpro_workbench.core.project import Project  # noqa: E402
from ctpro_workbench.core.structure_stream import export_structure_stream  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402

SOURCE = os.path.join(ROOT, "projects", "55R-1W109-111")
OUT = os.path.join(ROOT, "artifacts", "v13_acceptance")
SHOTS = os.path.join(OUT, "shots")


def wait(app, ms=400):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def main():
    os.makedirs(SHOTS, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT, "run_" + stamp)
    os.makedirs(run_dir, exist_ok=False)
    copy_dir = os.path.join(run_dir, "project_55R_copy")
    shutil.copytree(SOURCE, copy_dir)
    dm_path = os.path.join(copy_dir, "dataset", "dataset_manifest.json")
    dm = DatasetManifest.load(dm_path)
    source_dataset_sha256 = sha256_file(dm.path)
    dm.path = os.path.join(copy_dir, "dataset", os.path.basename(dm.path))
    dm.save(dm_path)
    project = Project.load(copy_dir)

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    window = mw.WorkbenchWindow(project)
    window.resize(1600, 1000)
    window.show()
    wait(app, 800)

    evidence = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "qt_platform": QApplication.platformName(),
        "source_project": SOURCE,
        "source_dataset_sha256": source_dataset_sha256,
        "project_copy": copy_dir,
        "checks": {},
        "screenshots": [],
        "not_verified": [],
    }
    try:
        labels = [window.right_tabs.tabText(i) for i in range(window.right_tabs.count())]
        evidence["checks"]["hydraulic_tab_present"] = "Hydraulic Domains" in labels
        window.right_tabs.setCurrentIndex(labels.index("Hydraulic Domains"))
        wait(app, 300)

        # 1) Entire attenuation class -> one hydraulic domain.
        phase_index = window.hyd_phase_combo.findData(1)
        window.hyd_phase_combo.setCurrentIndex(phase_index)
        window.select_entire_hydraulic_class()
        wait(app, 500)
        evidence["checks"]["entire_class"] = {
            "voxels": int(window.hyd_selection.sum()),
            "label": window.hyd_selection_label.text(),
            "phase_id": int(window.hyd_selection_phase),
        }
        window.hyd_domain_combo.setCurrentIndex(
            window.hyd_domain_combo.findData(2))
        window.hyd_provenance_combo.setCurrentIndex(
            window.hyd_provenance_combo.findData(1))
        window.hyd_evidence_type.setText("pore_fraction_estimate")
        window.hyd_evidence_source.setText("acceptance_script")
        window.hyd_spatial_scale.setText("voxel")
        window.grab().save(os.path.join(SHOTS, "01_hydraulic_selection.png"))
        evidence["screenshots"].append("01_hydraulic_selection.png")
        window.apply_hydraulic_selection()
        wait(app, 800)

        # 2) Click a 3-D component of another attenuation class, then apply a
        #    different hydraulic domain; this proves class -> domain is not 1:1.
        window.hyd_phase_combo.setCurrentIndex(window.hyd_phase_combo.findData(4))
        region = window._hydraulic_region()
        phase = np.asarray(region["rock_labels"]) == 4
        roi = np.asarray(region["roi_mask"], dtype=bool)
        coords = np.argwhere(phase & roi)
        evidence["checks"]["phase4_voxels"] = int((phase & roi).sum())
        if len(coords):
            lz, ly, lx = (int(v) for v in coords[0])
            bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
            x, y, z = bbox[4] + lx, bbox[2] + ly, bbox[0] + lz
            window.sliders["z"].setValue(z)
            display_y = window.volume.shape[1] - 1 - y \
                if window.axis_up.isChecked() else y
            window.begin_hydraulic_component_pick()
            window.on_slice_clicked("z", {"x": x, "y": display_y})
            wait(app, 500)
            evidence["checks"]["component_selection"] = {
                "voxels": int(window.hyd_selection.sum()) if window.hyd_selection is not None else 0,
                "seed_xyz": [x, y, z],
            }
            window.hyd_domain_combo.setCurrentIndex(
                window.hyd_domain_combo.findData(5))
            window.hyd_evidence_type.setText("unresolved_scale")
            window.hyd_evidence_source.setText("acceptance_script")
            window.hyd_spatial_scale.setText("unresolved")
            window.apply_hydraulic_selection()
            wait(app, 500)
        else:
            evidence["checks"]["component_selection"] = {"voxels": 0}

        # 3) Local correction: erase an existing selected voxel via brush path.
        if window.hyd_selection is not None and window.hyd_selection.any():
            before = int(window.hyd_selection.sum())
            zz, yy, xx = (int(v) for v in np.argwhere(window.hyd_selection)[0])
            bbox = window.hyd_selection_bbox
            window._hydraulic_edit_mode = "erase"
            window._apply_hydraulic_brush_voxels(
                [(bbox[4] + xx, bbox[2] + yy, bbox[0] + zz)])
            evidence["checks"]["local_correction"] = {
                "before": before, "after": int(window.hyd_selection.sum())}
            window._hydraulic_edit_mode = None
        else:
            evidence["checks"]["local_correction"] = {"before": 0, "after": 0}
        window.grab().save(os.path.join(SHOTS, "02_hydraulic_applied.png"))
        evidence["screenshots"].append("02_hydraulic_applied.png")

        # 4) Save and reopen the copy.
        project.save()
        root = project.root_dir
        window.close()
        wait(app, 300)
        reopened = Project.load(root)
        reopened_map = reopened.hydraulic_map()
        evidence["checks"]["save_reopen"] = {
            "hydraulic_file": os.path.isfile(reopened.hydraulic_codes_file),
            "mapping_file": os.path.isfile(reopened.hydraulic_mapping_file),
            "assignments": len(reopened_map.assignments),
        }
        window2 = mw.WorkbenchWindow(reopened)
        window2.resize(1600, 1000)
        window2.show()
        wait(app, 700)
        window2.right_tabs.setCurrentIndex(
            [window2.right_tabs.tabText(i)
             for i in range(window2.right_tabs.count())].index("Hydraulic Domains"))
        window2.grab().save(os.path.join(SHOTS, "03_reopened.png"))
        evidence["screenshots"].append("03_reopened.png")
        window2.close()
        wait(app, 200)

        # 5) Export a streamed A-side package and verify its independent arrays.
        pkg = os.path.join(run_dir, "structure_export_v13")
        summary = export_structure_stream(pkg, reopened)
        evidence["checks"]["export"] = {
            "all_ok": bool(summary["verification"]["all_ok"]),
            "errors": summary["verification"]["errors"],
            "hydraulic_domain_status": summary.get("hydraulic_domain_status"),
            "hydraulic_mapping_sha256": summary.get("hydraulic_mapping_sha256"),
            "files": summary.get("files"),
        }
        mapping_path = os.path.join(pkg, "hydraulic_domain_mapping.json")
        if os.path.isfile(mapping_path):
            evidence["checks"]["mapping_sha256_recomputed"] = sha256_file(mapping_path)
        labels_path = os.path.join(pkg, "arrays", "hydraulic_domain_labels.uint8.raw")
        if os.path.isfile(labels_path):
            evidence["checks"]["hydraulic_array_sha256"] = sha256_file(labels_path)
        evidence["package"] = pkg
    finally:
        try:
            window.close()
        except Exception:  # noqa: BLE001
            pass
        evidence["finished_at"] = datetime.now(timezone.utc).isoformat()
        with open(os.path.join(run_dir, "acceptance.json"), "x",
                  encoding="utf-8", newline="\n") as handle:
            json.dump(evidence, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
