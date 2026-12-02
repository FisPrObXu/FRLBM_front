"""Small controlled delivery acceptance for the v1.3.1 unified export.

Uses a small synthetic project to check ZIP export, reuse, and read-back after clearing a hydraulic assignment.
"""
from __future__ import annotations

import json
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR",
                      os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from frreact_workbench.core import delivery as delivery_core  # noqa: E402
from frreact_workbench.core.dataset import DatasetManifest  # noqa: E402
from frreact_workbench.core.labels import RockModel, RockPhase  # noqa: E402
from frreact_workbench.core.project import create_project  # noqa: E402
from frreact_workbench.core.roi import ROI  # noqa: E402
from frreact_workbench.gui import main_window as mw  # noqa: E402


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(ROOT, "artifacts", "v131_delivery_acceptance", "run_" + stamp)
    os.makedirs(out, exist_ok=False)
    handoff = os.path.join(out, "handoff")
    shape = (16, 12, 10)
    z = np.arange(shape[0], dtype=np.uint16)[:, None, None]
    arr = np.broadcast_to(z * 1000 + 1000, shape).copy()
    raw = os.path.join(out, "tiny.raw")
    arr.tofile(raw)
    manifest = DatasetManifest(
        dataset_id="v131_delivery", path=raw, format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1e-5, 1e-5, 1e-5), spacing_evidence="assumed",
        value_range=(0.0, 65535.0))
    model = RockModel(phases=[
        RockPhase(1, "attenuation_class_01", 0, 5000, validation_status="unvalidated_no_sem"),
        RockPhase(2, "attenuation_class_02", 5000, 65536,
                  validation_status="unvalidated_no_sem"),
    ])
    project = create_project(os.path.join(out, "project"), "v131_delivery", manifest,
                             model=model)
    project.rois.add(ROI(
        roi_id="", name="ROI_all", shape_kind="rectangle",
        params={"x0": 0, "y0": 0, "x1": shape[2], "y1": shape[1]},
        z_start=0, z_end=shape[0], plane="XY"))
    hm = project.hydraulic_map()
    mask = np.zeros(shape, dtype=bool)
    mask[:, :, :4] = True
    hm.set_mask(mask, [0, shape[0], 0, shape[1], 0, shape[2]], 4,
                evidence_type="acceptance", evidence_source="tiny_fixture")
    project.save()

    app = QApplication.instance() or QApplication([])
    mw.HANDOFF_OUT_ROOT = handoff
    window = mw.WorkbenchWindow(project)
    window.resize(1200, 800)
    window.show()
    app.processEvents()
    result = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "project": project.root_dir, "checks": {}, "screenshots": []}
    try:
        roi_id = project.rois.rois[0].roi_id
        pre = window._build_or_reuse_delivery(
            [roi_id], keep_directory=False, mode="single")
        old_zip = Path(pre["zip_path"]).read_bytes()
        result["checks"]["pre_export"] = {
            "zip": pre["zip_path"],
            "signature": pre["signature"], "reused": bool(pre.get("reused"))}

        # Clear the first half of the domain-4 block; keep old ZIP untouched.
        clear = np.zeros(shape, dtype=bool)
        clear[:8] = mask[:8]
        hm.clear_mask(clear, [0, shape[0], 0, shape[1], 0, shape[2]],
                      scope="selection", reason="delivery acceptance")
        project.save()

        post = window._build_or_reuse_delivery(
            [roi_id], keep_directory=True, mode="single")
        repeat = window._build_or_reuse_delivery(
            [roi_id], keep_directory=False, mode="single")
        window.show_hydraulic.setChecked(False)
        visibility = window._build_or_reuse_delivery(
            [roi_id], keep_directory=False, mode="single")
        latest_index = delivery_core.load_index(handoff)
        result["checks"]["post_export"] = {
            "zip": post["zip_path"], "signature": post["signature"],
            "new_signature": post["signature"] != pre["signature"],
            "new_zip": post["zip_path"] != pre["zip_path"],
            "reused_on_repeat": bool(repeat.get("reused")),
            "repeat_same_zip": repeat["zip_path"] == post["zip_path"],
            "visibility_reused": bool(visibility.get("reused")),
            "old_zip_unchanged": Path(pre["zip_path"]).read_bytes() == old_zip,
            "index_count": len(latest_index),
        }

        index_before = len(latest_index)
        error = None
        try:
            window._build_or_reuse_delivery(
                ["missing_roi"], keep_directory=False, mode="single")
        except Exception as exc:  # noqa: BLE001
            error = "%s: %s" % (type(exc).__name__, exc)
        index_after = delivery_core.load_index(handoff)
        result["checks"]["failed_export"] = {
            "raised": bool(error), "error": error,
            "index_unchanged": len(index_after) == index_before,
            "latest_valid": bool(index_after and delivery_core.validate_record(index_after[-1])),
        }

        # Read the actual new ZIP array: cleared voxels must be zero.
        with zipfile.ZipFile(post["zip_path"], "r") as zf:
            member = next(n for n in zf.namelist()
                          if n.endswith("arrays/hydraulic_domain_labels.uint8.raw"))
            labels = np.frombuffer(zf.read(member), dtype=np.uint8).reshape(shape)
        result["checks"]["package_labels"] = {
            "shape": list(labels.shape),
            "cleared_first_half_zero": bool((labels[:8] == 0).all()),
            "remaining_domain4": int((labels[8:] == 4).sum()),
            "total_nonzero": int((labels != 0).sum()),
        }

        result["ok"] = bool(
            result["checks"]["post_export"]["new_signature"]
            and result["checks"]["post_export"]["new_zip"]
            and result["checks"]["post_export"]["reused_on_repeat"]
            and result["checks"]["post_export"]["repeat_same_zip"]
            and result["checks"]["post_export"]["visibility_reused"]
            and result["checks"]["post_export"]["old_zip_unchanged"]
            and result["checks"]["failed_export"]["index_unchanged"]
            and result["checks"]["failed_export"]["latest_valid"]
            and result["checks"]["package_labels"]["cleared_first_half_zero"]
            and result["checks"]["package_labels"]["remaining_domain4"] > 0
        )
    finally:
        window.close()
        with open(os.path.join(out, "delivery_acceptance.json"), "x",
                  encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
