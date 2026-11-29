"""Generate the real 60R dark-region comparison package.

Executed methods:
- global/native threshold (`[0, 13312]`);
- one Otsu threshold computed inside the ROI (NOT an adaptive spatial method);
- native connected components on the threshold ROI.

The interactive Histographic / manual / Random Forest steps are intentionally
not synthesized.  Their status is recorded as NOT_VERIFIED unless a real native
result is read back later.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core.project import Project

DEFAULT_PROJECT = os.path.join(ROOT, "projects", "60R-1W98-101")
BASE_NAME = "ROI_60R_center_300"
OUT_ROOT = os.path.join(ROOT, "artifacts", "frlbm_native")


def utc():
    return datetime.now(timezone.utc).isoformat()


def project_bbox(project, roi):
    source = project.dataset_manifest.source_bbox_zyx_half_open or [0, 0, 0, 0, 0, 0]
    return ((int(roi.z_start) - 0, int(roi.z_end) - 0),
            (int(roi.params.get("y0", 0)), int(roi.params.get("y1", 0))),
            (int(roi.params.get("x0", 0)), int(roi.params.get("x1", 0))))


def roi_mask_in_base(roi, base_bbox, base_shape, volume_shape):
    z0, z1 = base_bbox[0]
    y0, y1 = base_bbox[1]
    x0, x1 = base_bbox[2]
    nz, ny, nx = volume_shape
    out = np.zeros(base_shape, dtype=bool)
    rz0, rz1 = roi.z_bounds(volume_shape)
    zs, ze = max(z0, rz0), min(z1, rz1)
    for z in range(zs, ze):
        m = roi.mask_at_z(z, ny, nx, nz)
        out[z - z0] = m[y0:y1, x0:x1]
    return out


def mask_stats(mask, bbox):
    count = int(mask.sum())
    if count == 0:
        return {"voxel_count": 0}
    zz, yy, xx = np.nonzero(mask)
    z0, y0, x0 = bbox[0][0], bbox[1][0], bbox[2][0]
    return {
        "voxel_count": count,
        "bbox_zyx_half_open_local": [
            [int(zz.min()), int(zz.max()) + 1],
            [int(yy.min()), int(yy.max()) + 1],
            [int(xx.min()), int(xx.max()) + 1],
        ],
        "bbox_zyx_half_open_project": [
            [int(z0 + zz.min()), int(z0 + zz.max()) + 1],
            [int(y0 + yy.min()), int(y0 + yy.max()) + 1],
            [int(x0 + xx.min()), int(x0 + xx.max()) + 1],
        ],
        "centroid_zyx_project": [
            float(z0 + zz.mean()), float(y0 + yy.mean()), float(x0 + xx.mean()),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    args = parser.parse_args()
    project = Project.load(args.project)
    volume = project.volume()
    base = next((r for r in project.rois if r.name == BASE_NAME), None)
    if base is None:
        raise RuntimeError("Missing %s" % BASE_NAME)
    threshold = next((r for r in project.rois if r.name == "native_threshold_0_13312"), None)
    otsu = next((r for r in project.rois if r.name == "native_otsu_0_16640"), None)
    component = next((r for r in project.rois if r.name.startswith("native_component_label_")), None)
    if not threshold or not otsu or not component:
        raise RuntimeError("Missing primary result ROI; run run_full_60r_native_sample.py first")
    bbox = project_bbox(project, base)
    (z0, z1), (y0, y1), (x0, x1) = bbox
    shape = (z1 - z0, y1 - y0, x1 - x0)
    gray = np.asarray(volume.read(z0, z1, y0, y1, x0, x1), dtype=np.uint16)
    masks = {
        "base": roi_mask_in_base(base, bbox, shape, volume.shape),
        "threshold_0_13312": roi_mask_in_base(threshold, bbox, shape, volume.shape),
        "otsu_single_threshold": roi_mask_in_base(otsu, bbox, shape, volume.shape),
        "component_top": roi_mask_in_base(component, bbox, shape, volume.shape),
    }
    # ensure the ROI is exactly the requested local block
    if masks["base"].sum() != int(np.prod(shape)):
        raise RuntimeError("base ROI is not a full 300 ⁇ 3 analysis field")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT_ROOT, "dark60r_" + stamp)
    os.makedirs(out, exist_ok=False)
    stats = {}
    for name, mask in masks.items():
        stats[name] = mask_stats(mask, bbox)
        vals = gray[mask]
        if vals.size:
            stats[name].update({
                "gray_min": int(vals.min()), "gray_max": int(vals.max()),
                "gray_mean": float(vals.mean()),
                "gray_p05": float(np.percentile(vals, 5)),
                "gray_p50": float(np.percentile(vals, 50)),
                "gray_p95": float(np.percentile(vals, 95)),
            })
    total = int(np.prod(shape))
    stats["fractions_of_roi"] = {
        name: float(mask.sum() / total) for name, mask in masks.items()
    }
    stats["overlap"] = {
        "threshold_and_otsu": int((masks["threshold_0_13312"] & masks["otsu_single_threshold"]).sum()),
        "threshold_and_component": int((masks["threshold_0_13312"] & masks["component_top"]).sum()),
        "otsu_only": int((masks["otsu_single_threshold"] & ~masks["threshold_0_13312"]).sum()),
    }

    # 2-D overlays: center XY, XZ, YZ; raw gray + outlines.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cz, cy, cx = (s // 2 for s in shape)
    slices = {
        "xy": (gray[cz], masks["threshold_0_13312"][cz], masks["otsu_single_threshold"][cz],
               masks["component_top"][cz], "Z=%d" % (z0 + cz)),
        "xz": (gray[:, cy, :], masks["threshold_0_13312"][:, cy, :],
               masks["otsu_single_threshold"][:, cy, :],
               masks["component_top"][:, cy, :], "Y=%d" % (y0 + cy)),
        "yz": (gray[:, :, cx], masks["threshold_0_13312"][:, :, cx],
               masks["otsu_single_threshold"][:, :, cx],
               masks["component_top"][:, :, cx], "X=%d" % (x0 + cx)),
    }
    for key, (raw, th, ot, co, title) in slices.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        axes[0].imshow(raw, cmap="gray", origin="upper")
        axes[0].set_title("Raw CT / " + title)
        axes[0].axis("off")
        axes[1].imshow(raw, cmap="gray", origin="upper")
        # outlines, not filled masks, to retain raw CT underneath
        for mask, color, label in ((th, "#ff4d4d", "threshold [0,13312]"),
                                   (ot, "#00d4ff", "ROI single Otsu"),
                                   (co, "#ffe066", "component label")):
            if mask.any():
                axes[1].contour(mask.astype(float), levels=[0.5], colors=[color],
                                linewidths=1.2)
                axes[1].plot([], [], color=color, label=label)
        axes[1].legend(loc="lower right", fontsize=7)
        axes[1].set_title("Native-result outlines")
        axes[1].axis("off")
        fig.savefig(os.path.join(out, "overlay_%s.png" % key), dpi=180)
        plt.close(fig)

    # 3-D point-cloud structure image.  This deliberately uses matplotlib
    # rather than an off-screen VTK window, because the latter can crash in a
    # headless/non-interactive Windows session.  It is a display sampling, not
    # a resampled output array.
    surface_status = "not_generated"
    try:
        stride = max(1, int(round((total / 120000.0) ** (1.0 / 3.0))))
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        for mask, color, name in ((masks["threshold_0_13312"], "#e74c3c", "threshold [0,13312]"),
                                  (masks["component_top"], "#f1c40f", "component label")):
            zz, yy, xx = np.nonzero(mask)
            if zz.size:
                ax.scatter(xx[::stride], yy[::stride], zz[::stride],
                           s=0.25, c=color, alpha=0.45, label=name)
        ax.set_xlabel("X voxel")
        ax.set_ylabel("Y voxel")
        ax.set_zlabel("Z voxel")
        ax.set_box_aspect((shape[2], shape[1], shape[0]))
        ax.legend(loc="upper right", fontsize=7)
        ax.set_title("60R dark-region native masks (display sampling stride=%d)" % stride)
        fig.savefig(os.path.join(out, "3d_threshold_component.png"), dpi=180,
                    bbox_inches="tight")
        plt.close(fig)
        separate = {}
        for key, mask, color, step in (
                ("threshold", masks["threshold_0_13312"], "#e74c3c", stride),
                ("component", masks["component_top"], "#d4ac0d", 1)):
            fig_one = plt.figure(figsize=(7, 6))
            ax_one = fig_one.add_subplot(111, projection="3d")
            zz, yy, xx = np.nonzero(mask)
            if zz.size:
                ax_one.scatter(xx[::step], yy[::step], zz[::step],
                               s=0.8 if key == "component" else 0.25,
                               c=color, alpha=0.55)
            ax_one.set_xlabel("X voxel")
            ax_one.set_ylabel("Y voxel")
            ax_one.set_zlabel("Z voxel")
            ax_one.set_box_aspect((shape[2], shape[1], shape[0]))
            ax_one.set_title(("Threshold [0,13312]" if key == "threshold"
                              else "Largest native component (label 435)") +
                             " / display stride=%d" % step)
            path = os.path.join(out, "3d_%s.png" % key)
            fig_one.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig_one)
            separate[key] = path
        surface_status = "generated_mpl_pointcloud; stride=%d" % stride
    except Exception as exc:  # noqa: BLE001
        surface_status = "%s: %s" % (type(exc).__name__, exc)

    result = {
        "schema": "frlbm.dark60r/1",
        "created_at": utc(),
        "project": project.root_dir,
        "source": {
            "channel_guid": project.dataset_manifest.source_guid,
            "raw": project.dataset_manifest.path,
            "raw_sha256": project.dataset_manifest.sha256,
            "shape_zyx_full": project.dataset_manifest.shape_zyx,
            "roi_name": BASE_NAME,
            "roi_bbox_zyx": bbox,
            "voxel_count": total,
            "spacing_m_xyz": project.dataset_manifest.spacing_m_xyz,
            "source_origin_m_xyz": project.dataset_manifest.origin_m_xyz,
            "roi_first_voxel_origin_m_xyz": [
                project.dataset_manifest.origin_m_xyz[0] + x0 * project.dataset_manifest.spacing_m_xyz[0],
                project.dataset_manifest.origin_m_xyz[1] + y0 * project.dataset_manifest.spacing_m_xyz[1],
                project.dataset_manifest.origin_m_xyz[2] + z0 * project.dataset_manifest.spacing_m_xyz[2],
            ],
            "direction_evidence": project.dataset_manifest.direction_evidence,
        },
        "methods": {
            "global_threshold": {
                "status": "executed_by_dragonfly_native",
                "range": [0, 13312],
                "roi_id": threshold.roi_id,
                "dragonfly_guid": threshold.dragonfly_roi_guid,
            },
            "roi_single_otsu": {
                "status": "executed_by_dragonfly_native",
                "range": [0, 16640],
                "roi_id": otsu.roi_id,
                "dragonfly_guid": otsu.dragonfly_roi_guid,
                "note": "single Otsu threshold inside the ROI; not spatially adaptive",
            },
            "histographic_segmentation": {
                "status": "NOT_VERIFIED",
                "note": "native tool input prepared; user histogram/brush operation not executed",
            },
            "manual_guided": {
                "status": "NOT_VERIFIED",
                "note": "Point&Click/Snap/foreground-background manual operation not executed",
            },
            "random_forest_or_wizard": {
                "status": "NOT_VERIFIED",
                "note": "requires native training/model selection and user labels",
            },
        },
        "stats": stats,
        "figures": {
            "overlay_xy": os.path.join(out, "overlay_xy.png"),
            "overlay_xz": os.path.join(out, "overlay_xz.png"),
            "overlay_yz": os.path.join(out, "overlay_yz.png"),
            "3d": os.path.join(out, "3d_threshold_component.png"),
            "3d_threshold": separate.get("threshold"),
            "3d_component": separate.get("component"),
            "3d_status": surface_status,
        },
        "note": ("Primary threshold and ROI single Otsu are the result of a binary space;"
                 "Local Otsu It is not a spatial adaptation threshold. Histographic / Man/ RF No fictional results."),
    }
    with open(os.path.join(out, "dark60r_comparison.json"), "x",
              encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
