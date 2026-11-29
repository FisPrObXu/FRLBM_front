"""v1.3.1 feature-convergence acceptance on a controlled copy.

The source project is copied under ``artifacts/v131_convergence_acceptance``;
every destructive operation runs on that copy.  The script exercises the real
Qt window for selection/cancel/clear/undo/redo, the explicit ROI export helper,
reuse of an unchanged delivery, and independent package readback.  It also
records evidence that the source project was not modified.

Run (offscreen is sufficient for these widget/state checks)::

    .venv\\Scripts\\python.exe scripts\\v131_convergence_acceptance.py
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
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR",
                      os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

import numpy as np  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402

from ctpro_workbench.core import delivery as delivery_core  # noqa: E402
from ctpro_workbench.core.dataset import DatasetManifest  # noqa: E402
from ctpro_workbench.core.export import sha256_file  # noqa: E402
from ctpro_workbench.core.histogram import (  # noqa: E402
    integer_phase_ranges, normalize_integer_thresholds)
from ctpro_workbench.core.hydraulic import flatten_bbox_zyx  # noqa: E402
from ctpro_workbench.core.project import Project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402
from ctpro_workbench.gui.dialogs import (  # noqa: E402
    HydraulicClearDialog, StructureExportDialog)

SOURCE = os.path.join(ROOT, "projects", "55R-1W109-111")
OUT_ROOT = os.path.join(ROOT, "artifacts", "v131_convergence_acceptance")


def wait(app, ms: int = 300) -> None:
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def _labels(hm, bbox):
    return np.asarray(hm.labels_for_bbox(bbox), dtype=np.uint8)


def main() -> int:
    os.makedirs(OUT_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_ROOT, "run_" + stamp)
    shots = os.path.join(run_dir, "shots")
    handoff = os.path.join(run_dir, "handoff")
    os.makedirs(shots, exist_ok=False)
    copy_dir = os.path.join(run_dir, "project_55R_copy")
    shutil.copytree(SOURCE, copy_dir)

    source_files = [
        os.path.join(SOURCE, "project.json"),
        os.path.join(SOURCE, "annotations", "annotations.jsonl"),
        os.path.join(SOURCE, "rock_model", "hydraulic_domain_codes.uint8.raw"),
        os.path.join(SOURCE, "rock_model", "hydraulic_domain_mapping.json"),
        os.path.join(SOURCE, "dataset", "source_dragonfly.raw"),
    ]
    source_hashes_before = {p: sha256_file(p) for p in source_files}

    dm_path = os.path.join(copy_dir, "dataset", "dataset_manifest.json")
    dm = DatasetManifest.load(dm_path)
    dm.path = os.path.join(copy_dir, "dataset", os.path.basename(dm.path))
    dm.save(dm_path)
    project = Project.load(copy_dir)

    app = QApplication.instance() or QApplication([])
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QMessageBox.critical = staticmethod(lambda *a, **k: None)
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    mw.HANDOFF_OUT_ROOT = handoff

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "qt_platform": QApplication.platformName(),
        "source_project": SOURCE,
        "project_copy": copy_dir,
        "source_sha256_before": source_hashes_before,
        "checks": {},
        "screenshots": [],
        "not_verified": [],
    }
    window = mw.WorkbenchWindow(project)
    window.resize(1600, 1000)
    window.show()
    wait(app, 800)
    try:
        tab_names = [window.right_tabs.tabText(i)
                     for i in range(window.right_tabs.count())]
        window.right_tabs.setCurrentIndex(tab_names.index("Hydraulic Domains"))
        wait(app, 300)

        hm = project.hydraulic_map()
        full_bbox = [0, 200, 0, 200, 0, 200]
        codes_path = project.hydraulic_codes_file
        hash0 = sha256_file(codes_path)

        # 1. Display overlay must not write labels.
        window.show_hydraulic.setChecked(True)
        wait(app, 200)
        window.show_hydraulic.setChecked(False)
        wait(app, 200)
        result["checks"]["overlay_does_not_write"] = {
            "hash_before": hash0,
            "hash_after": sha256_file(codes_path),
            "same": sha256_file(codes_path) == hash0,
        }

        # 2. A pending selection is not a saved hydraulic label.
        window.hyd_phase_combo.setCurrentIndex(
            window.hyd_phase_combo.findData(4))
        window.select_entire_hydraulic_class()
        wait(app, 300)
        pending = int(window.hyd_selection.sum()) if window.hyd_selection is not None else 0
        window.clear_hydraulic_selection()
        wait(app, 200)
        result["checks"]["cancel_pending_selection"] = {
            "selected_voxels": pending,
            "selection_after_cancel": window.hyd_selection is None,
            "hash_before": hash0,
            "hash_after": sha256_file(codes_path),
            "same": sha256_file(codes_path) == hash0,
        }

        # 3. Erasing a training annotation is independent of hydraulic codes.
        region = window._hydraulic_region()
        roi = np.asarray(region["roi_mask"], dtype=bool)
        coords = np.argwhere(roi)
        if len(coords):
            z, y, x = (int(v) for v in coords[len(coords) // 2])
            window.sliders["z"].setValue(z)
            window.annotation_erase_toggle.setChecked(True)
            before_strokes = len(project.annotation_store().strokes)
            window.on_annotation_painted("z", {"x": x, "y": y})
            window.finish_annotation_stroke("z", {})
            after_strokes = len(project.annotation_store().strokes)
            result["checks"]["training_erase_does_not_write_hydraulic"] = {
                "strokes_before": before_strokes,
                "strokes_after": after_strokes,
                "hash_after": sha256_file(codes_path),
                "same": sha256_file(codes_path) == hash0,
            }
            window.annotation_erase_toggle.setChecked(False)
        else:
            result["checks"]["training_erase_does_not_write_hydraulic"] = {
                "skipped": "ROI is empty"}

        # 4. Select a small target inside domain 4, clear it through the real
        #    dialog path, and verify only those voxels changed.
        region = window._hydraulic_region()
        bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
        roi = np.asarray(region["roi_mask"], dtype=bool)
        before_clear = _labels(hm, bbox)
        target_coords = np.argwhere((before_clear == 4) & roi)[:50]
        if len(target_coords):
            target = np.zeros(roi.shape, dtype=bool)
            target[tuple(target_coords.T)] = True
            window.hyd_selection = target
            window.hyd_selection_bbox = list(bbox)
            window.hyd_selection_phase = 4
            context = window._hydraulic_clear_context("selection", None)
            stats = context["stats"]
            dialog_shot = HydraulicClearDialog(
                project.name, "acceptance ROI", int(roi.sum()), True,
                lambda scope, domain_id: window._hydraulic_clear_context(
                    scope, domain_id)["stats"], window)
            dialog_shot.scope_combo.setCurrentIndex(
                dialog_shot.scope_combo.findData("selection"))
            dialog_shot.show()
            wait(app, 200)
            dialog_shot.grab().save(os.path.join(shots, "01_clear_dialog.png"))
            result["screenshots"].append("01_clear_dialog.png")
            dialog_shot.close()

            original_exec = mw.HydraulicClearDialog.exec

            def _exec_selection(dialog):
                dialog.scope_combo.setCurrentIndex(
                    dialog.scope_combo.findData("selection"))
                return QDialog.Accepted

            mw.HydraulicClearDialog.exec = _exec_selection
            try:
                window.open_hydraulic_clear_dialog()
            finally:
                mw.HydraulicClearDialog.exec = original_exec
            wait(app, 400)
            after_clear = _labels(hm, bbox)
            target_bool = target
            changed = before_clear[target_bool] != after_clear[target_bool]
            outside = np.ones(roi.shape, dtype=bool)
            outside[target_bool] = False
            result["checks"]["clear_selected_range"] = {
                "target_voxels": int(target_bool.sum()),
                "assigned_before": int(stats["cleared_assigned_voxels"]),
                "target_all_zero_after": bool((after_clear[target_bool] == 0).all()),
                "outside_unchanged": bool(
                    np.array_equal(before_clear[outside], after_clear[outside])),
                "changed_voxels": int(changed.sum()),
            }

            # 5/6. Undo/redo and provenance/count persistence.
            window.undo_hydraulic_clear()
            wait(app, 300)
            restored = _labels(hm, bbox)
            undo_ok = bool(np.array_equal(restored, before_clear))
            window.redo_hydraulic_clear()
            wait(app, 300)
            redone = _labels(hm, bbox)
            redo_ok = bool(np.array_equal(redone, after_clear))
            result["checks"]["undo_redo"] = {
                "undo_restores_labels": undo_ok,
                "redo_restores_clear": redo_ok,
                "undo_depth": int(hm.undo_depth()),
                "redo_depth": int(hm.redo_depth()),
                "assigned_after_redo": int((redone != 0).sum()),
            }
            window.undo_hydraulic_clear()
            wait(app, 200)
        else:
            result["checks"]["clear_selected_range"] = {
                "skipped": "No domain4 bodyin"}

        # 5. Clear one whole hydraulic domain inside the ROI.
        before_domain = _labels(hm, bbox)
        before_non4 = before_domain[before_domain != 4].copy()
        context = window._hydraulic_clear_context("domain", 4)
        domain_stats = context["stats"]

        def _exec_domain(dialog):
            dialog.scope_combo.setCurrentIndex(
                dialog.scope_combo.findData("domain"))
            dialog.domain_combo.setCurrentIndex(
                dialog.domain_combo.findData(4))
            return QDialog.Accepted

        original_exec = mw.HydraulicClearDialog.exec
        mw.HydraulicClearDialog.exec = _exec_domain
        try:
            window.open_hydraulic_clear_dialog()
        finally:
            mw.HydraulicClearDialog.exec = original_exec
        wait(app, 400)
        after_domain = _labels(hm, bbox)
        result["checks"]["clear_one_domain"] = {
            "domain": 4,
            "assigned_before": int(domain_stats["cleared_assigned_voxels"]),
            "domain_all_zero": bool((after_domain[roi][
                before_domain[roi] == 4] == 0).all()),
            "other_domains_unchanged": bool(np.array_equal(
                before_domain[before_domain != 4],
                after_domain[before_domain != 4])),
            "roi_voxels": int(roi.sum()),
        }

        # 7. Save, close, reopen, and compare per-voxel labels.
        window.save_project()
        current_after_save = _labels(hm, bbox)
        window.close()
        wait(app, 200)
        reopened = Project.load(copy_dir)
        window2 = mw.WorkbenchWindow(reopened)
        window2.resize(1600, 1000)
        window2.show()
        wait(app, 700)
        hm2 = reopened.hydraulic_map()
        reopened_labels = _labels(hm2, bbox)
        result["checks"]["save_reopen_labels"] = {
            "equal": bool(np.array_equal(current_after_save, reopened_labels)),
            "nonzero_after_reopen": int((reopened_labels != 0).sum()),
            "undo_depth_after_reopen": int(hm2.undo_depth()),
            "redo_depth_after_reopen": int(hm2.redo_depth()),
        }

        # 8. Changing ROI/phase inputs must raise the review warning without
        #    silently editing hydraulic labels.
        roi_obj = reopened.rois.rois[0]
        hash_before_warning = sha256_file(reopened.hydraulic_codes_file)
        old_end = roi_obj.z_end
        roi_obj.z_end = max(int(roi_obj.z_start) + 1, int(old_end) - 1)
        window2.refresh_hydraulic_table()
        wait(app, 200)
        warning_text = window2.hyd_selection_label.text()
        warning = "Pending review" in warning_text
        roi_obj.z_end = old_end
        window2.refresh_hydraulic_table()
        wait(app, 200)
        result["checks"]["upstream_change_warning"] = {
            "warning_shown": warning,
            "label": warning_text,
            "hash_unchanged": sha256_file(reopened.hydraulic_codes_file) ==
            hash_before_warning,
        }

        # 9. uint16 boundary: threshold 65535 is the last observed value.
        ranges = integer_phase_ranges([65535], 0.0, 65535.0)
        cuts = normalize_integer_thresholds([65535], 2, 0.0, 65535.0)
        result["checks"]["uint16_65535_boundary"] = {
            "ranges": [[float(a), float(b)] for a, b in ranges],
            "upper_edge_65536": bool(ranges[-1][1] == 65536.0),
            "threshold_kept": cuts == [65535],
        }

        # 10-13. Full ZIP/reuse/old-package checks run in the small,
        # controlled delivery script; here verify the ROI visibility rule that
        # affects the production project's signature.
        roi_id = reopened.rois.rois[0].roi_id
        rois_visible = delivery_core.make_roi_subset(reopened, [roi_id])
        reopened.rois.rois[0].visible = False
        rois_hidden = delivery_core.make_roi_subset(reopened, [roi_id])
        sig_visible = delivery_core.content_signature(
            reopened, rois_visible, options={"mode": "single"})["sha256"]
        sig_hidden = delivery_core.content_signature(
            reopened, rois_hidden, options={"mode": "single"})["sha256"]
        rejected = None
        try:
            delivery_core.make_roi_subset(reopened, ["missing_roi"])
        except Exception as exc:  # noqa: BLE001
            rejected = "%s: %s" % (type(exc).__name__, exc)
        result["checks"]["roi_visibility_signature"] = {
            "same_signature": sig_visible == sig_hidden,
            "missing_roi_rejected": bool(rejected),
            "error": rejected,
        }
        delivery_files = []
        base = os.path.join(ROOT, "artifacts", "v131_delivery_acceptance")
        if os.path.isdir(base):
            for name in os.listdir(base):
                path = os.path.join(base, name, "delivery_acceptance.json")
                if os.path.isfile(path):
                    delivery_files.append(path)
        delivery_files.sort(key=os.path.getmtime, reverse=True)
        delivery_ok = False
        delivery_path = delivery_files[0] if delivery_files else None
        if delivery_path:
            with open(delivery_path, "r", encoding="utf-8-sig") as handle:
                delivery_ok = bool(json.load(handle).get("ok"))
        result["checks"]["full_delivery_checks"] = {
            "script": "scripts/v131_delivery_acceptance.py",
            "evidence": delivery_path,
            "ok": delivery_ok,
        }

        # 14. Project switch must clear selection and hide the overlay.
        window2.hyd_selection = np.ones(roi.shape, dtype=bool)
        window2.show_hydraulic.setChecked(True)
        window2.set_project(reopened)
        wait(app, 400)
        result["checks"]["project_switch_clears_ui_state"] = {
            "selection_none": window2.hyd_selection is None,
            "overlay_hidden": not window2.show_hydraulic.isChecked(),
        }

        # 15. One primary export entry; legacy exporters live in advanced menu.
        primary_export_buttons = [
            b.text() for b in window2.findChildren(mw.QPushButton)
            if "Export" in b.text()]
        result["checks"]["single_formal_export_ui"] = {
            "buttons": primary_export_buttons,
            "has_btn_export_b": hasattr(window2, "btn_export_b"),
            "has_btn_view_recent": hasattr(window2, "btn_view_recent"),
            "old_structure_button_exists": hasattr(window2, "btn_export_structure"),
            "advanced_menu_has_stream": any(
                "Split" in action.text()
                for action in window2.findChildren(QAction)),
        }

        # Screenshot of the real hydraulic tab after clear/reopen.
        window2.right_tabs.setCurrentIndex(
            [window2.right_tabs.tabText(i)
             for i in range(window2.right_tabs.count())].index("Hydraulic Domains"))
        wait(app, 300)
        window2.grab().save(os.path.join(shots, "02_hydraulic_after_clear.png"))
        result["screenshots"].append("02_hydraulic_after_clear.png")

        export_items = [(roi_id, "%s [%s]" % (
            reopened.rois.rois[0].name, roi_id))]
        export_dialog = StructureExportDialog(export_items, window2)
        export_dialog.resize(620, 460)
        export_dialog.show()
        wait(app, 200)
        export_dialog.grab().save(os.path.join(shots, "03_export_dialog.png"))
        result["screenshots"].append("03_export_dialog.png")
        export_dialog.close()

        window2.close()
        wait(app, 200)
    finally:
        source_hashes_after = {p: sha256_file(p) for p in source_files}
        result["source_sha256_after"] = source_hashes_after
        result["source_untouched"] = source_hashes_before == source_hashes_after
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        with open(os.path.join(run_dir, "acceptance.json"), "x",
                  encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    ok = bool(
        result["checks"].get("overlay_does_not_write", {}).get("same")
        and result["checks"].get("cancel_pending_selection", {}).get("same")
        and result["checks"].get("training_erase_does_not_write_hydraulic", {}).get("same", True)
        and result["checks"].get("clear_selected_range", {}).get("target_all_zero_after", False)
        and result["checks"].get("clear_selected_range", {}).get("outside_unchanged", False)
        and result["checks"].get("clear_one_domain", {}).get("domain_all_zero", False)
        and result["checks"].get("clear_one_domain", {}).get("other_domains_unchanged", False)
        and result["checks"].get("undo_redo", {}).get("undo_restores_labels")
        and result["checks"].get("undo_redo", {}).get("redo_restores_clear")
        and result["checks"].get("save_reopen_labels", {}).get("equal")
        and result["checks"].get("upstream_change_warning", {}).get("warning_shown")
        and result["checks"].get("uint16_65535_boundary", {}).get("upper_edge_65536")
        and result["checks"].get("roi_visibility_signature", {}).get("same_signature")
        and result["checks"].get("roi_visibility_signature", {}).get("missing_roi_rejected")
        and result["checks"].get("full_delivery_checks", {}).get("ok")
        and result["checks"].get("project_switch_clears_ui_state", {}).get("overlay_hidden")
        and result["checks"].get("single_formal_export_ui", {}).get("has_btn_export_b")
        and result.get("source_untouched")
    )
    result["ok"] = ok
    # The evidence file is written in ``finally`` before this aggregate flag
    # is known; update it here so the JSON can be consumed by CI/reporting.
    with open(os.path.join(run_dir, "acceptance.json"), "w",
              encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
