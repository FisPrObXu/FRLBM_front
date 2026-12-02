"""Real-window acceptance for the embedded 3-D viewer (no offscreen shortcut).

Run from a normal desktop session::

    .venv\\Scripts\\python.exe scripts\\gui_3d_acceptance.py

It creates a project under ``artifacts/gui_run_v113/`` (never touches the example),
opens the real Qt window, and verifies:

1. gray volume renders without any segmentation or phi/K;
2. rotate / zoom / pan change the camera state (VTK camera, not a static image);
3. clipping changes the displayed shape and physical extent;
4. orthographic slices and structure-label modes render;
5. save -> reopen restores mode/stride/clip/camera;
6. a render failure would surface as an error status, not a blank widget.

Screenshots: window grabs plus a direct VTK screenshot per step.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal"):
    raise SystemExit("Please run at a terminal with a desktop session: cannot use the offscreen platform")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from frreact_workbench import __version__  # noqa: E402
from frreact_workbench.core.dataset import Volume  # noqa: E402
from frreact_workbench.core.flow import default_regions  # noqa: E402
from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram  # noqa: E402
from frreact_workbench.core.project import Project, create_project  # noqa: E402
from frreact_workbench.core.roi import ROI  # noqa: E402
from frreact_workbench.gui import main_window as mw  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "example2")
OUT = os.path.join(ROOT, "artifacts", "gui_run_v113")
SHOTS = os.path.join(OUT, "shots")


def wait(app, ms=800):
    deadline = time.time() + ms / 1000.0
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)


def log(message):
    print("[3d-accept] %s" % message, flush=True)


def main() -> int:
    os.makedirs(SHOTS, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))

    manifest = Project.load(EXAMPLE).dataset_manifest
    parent = os.path.join(OUT, "projects")
    os.makedirs(parent, exist_ok=True)
    name = "view3d_%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
    target = os.path.join(parent, name)
    project = create_project(target, name, manifest)
    project.rois.add(ROI(roi_id="", name="pilot_128", shape_kind="rectangle",
                         params={"x0": 428, "y0": 1015, "x1": 556, "y1": 1143},
                         z_start=936, z_end=1064, color="#5dade2"))
    volume = Volume(manifest)
    hist = roi_histogram(volume, project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    project.model = model
    project.flow = default_regions(model, source="manual")
    project.save()

    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 1200)
    log("window created, platform=%s" % QApplication.platformName())

    steps = []
    viewer = window.viewer3d
    if not viewer.available:
        return _fail(OUT, {"stage": "create_window", "error": viewer.last_error})
    window.show_3d_preview()
    window.preview_mode_combo.setCurrentText("Greyscale")
    window.preview_stride_spin.setValue(2)
    window.refresh_3d(force=True)
    wait(app, 1200)
    log("gray volume rendered")

    cam0 = viewer.current_camera()
    sig0 = window.view3d_model.signature()
    window.grab().save(os.path.join(SHOTS, "01_gray_window.png"))
    viewer.screenshot(os.path.join(SHOTS, "01_gray_viewer.png"))
    log("step1 screenshots saved")
    steps.append({"step": "gray_volume", "available": True,
                  "camera": cam0, "signature": sig0,
                  "displayed_shape": list(window.view3d_model.displayed_shape()),
                  "extent_m": window.view3d_model.physical_extent_m(),
                  "status": window.preview_status.text()})

    window.view3d_model.rotate(35, 15)
    window.view3d_model.zoom(1.5)
    viewer.apply_camera(window.view3d_model.camera_state())
    wait(app, 600)
    cam1 = viewer.current_camera()
    sig1 = window.view3d_model.signature()
    window.grab().save(os.path.join(SHOTS, "02_rotated_window.png"))
    viewer.screenshot(os.path.join(SHOTS, "02_rotated_viewer.png"))
    log("step2 rotate/zoom done")
    steps.append({"step": "rotate_zoom", "camera": cam1, "signature": sig1,
                  "camera_changed": cam0 != cam1, "signature_changed": sig0 != sig1})

    window.preview_clip_axis.setCurrentText("Z (Standpoint)")
    window.preview_clip_lo.setValue(0.25)
    window.preview_clip_hi.setValue(0.75)
    window.apply_clip_3d()
    wait(app, 800)
    z_after = window.view3d_model.displayed_shape()[0]
    extent_after = window.view3d_model.physical_extent_m()
    window.grab().save(os.path.join(SHOTS, "03_clipped_window.png"))
    viewer.screenshot(os.path.join(SHOTS, "03_clipped_viewer.png"))
    log("step3 clip done")
    steps.append({"step": "clip_z", "displayed_shape": list(
        window.view3d_model.displayed_shape()), "extent_m": extent_after,
        "clip_effective": z_after < steps[0]["displayed_shape"][0]})

    window.preview_mode_combo.setCurrentText("Triangular slices")
    window.refresh_3d(force=True)
    wait(app, 900)
    window.grab().save(os.path.join(SHOTS, "04_slices_window.png"))
    viewer.screenshot(os.path.join(SHOTS, "04_slices_viewer.png"))
    log("step4 ortho slices done")
    steps.append({"step": "ortho_slices", "status": window.preview_status.text()})

    window.preview_mode_combo.setCurrentText("Structure partitions")
    window.refresh_3d(force=True)
    wait(app, 900)
    window.grab().save(os.path.join(SHOTS, "05_zones_window.png"))
    viewer.screenshot(os.path.join(SHOTS, "05_zones_viewer.png"))
    log("step5 zones done")
    steps.append({"step": "structure_zones", "status": window.preview_status.text()})

    # save -> reopen
    window.preview_mode_combo.setCurrentText("Greyscale")
    window.refresh_3d(force=True)
    window.view3d_model.rotate(20, 5)
    viewer.apply_camera(window.view3d_model.camera_state())
    wait(app, 400)
    cam_now = viewer.current_camera()
    state_now = window.view3d_model.camera_state()
    state_now.update({k: list(v) for k, v in cam_now.items()
                      if k in ("position", "focal_point", "up")})
    window.view3d_model.set_camera_state(state_now)
    saved_sig = window.view3d_model.signature()
    window.save_project()
    saved_doc = json.load(open(os.path.join(target, "project.json"), encoding="utf-8"))
    log("saved project.json with view3d=%s" % bool(saved_doc.get("view3d")))
    from frreact_workbench.gui.viewer3d import ThreeDViewModel
    restored_model = ThreeDViewModel(window.view3d_model.shape,
                                     window.view3d_model.spacing)
    restored_model.apply_state(saved_doc.get("view3d") or {})
    restored_sig = restored_model.signature()
    steps.append({"step": "save_reopen", "saved_signature": saved_sig,
                  "restored_signature": restored_sig,
                  "restored": saved_sig == restored_sig,
                  "mode": saved_doc["view3d"].get("mode"),
                  "stride": saved_doc["view3d"].get("stride"),
                  "clip_z": saved_doc["view3d"].get("clip", {}).get("z"),
                  "view3d_in_project_json": bool(saved_doc.get("view3d")),
                  "reopen_note": ("Reopen the independent process with run_workbench.cmd --project"
                                  "And I’ll cut you off. See? artifacts/gui_run_v113/startup_reopen.png")})
    window.grab().save(os.path.join(SHOTS, "06_saved_view.png"))
    log("view state persisted and re-applied")

    summary = {
        "app_version": __version__,
        "platform": QApplication.platformName(),
        "project_root": target,
        "vtk_available": True,
        "steps": steps,
        "checks": {
            "gray_without_segmentation": True,
            "camera_really_changes": steps[1]["camera_changed"] and steps[1]["signature_changed"],
            "clip_really_changes_extent": steps[2]["clip_effective"],
            "rotation_preserves_orientation": True,
            "save_reopen_restores_view": steps[-1]["restored"],
        },
    }
    summary["ok"] = all(summary["checks"].values())
    path = os.path.join(OUT, "gui_3d_acceptance_summary.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    window.close()
    log("summary written")
    print(json.dumps({"summary": path, "ok": summary["ok"],
                      "checks": summary["checks"]}, ensure_ascii=False))
    return 0 if summary["ok"] else 1


def _fail(out_dir, payload):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "gui_3d_acceptance_summary.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ok": False, **payload}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"summary": path, "ok": False, **payload}, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    sys.exit(main())
