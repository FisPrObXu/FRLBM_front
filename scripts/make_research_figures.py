"""Create the four reproducible A-side research figures from a structure package.

Input is the exported structure package (not the raw whole volume):
  arrays/roi_gray.uint16.raw, arrays/rock_phase_labels.uint8.raw,
  arrays/roi_mask.uint8.raw, arrays/pore_candidate.uint8.raw, geometry.vti

Outputs are PNG + CSV + figure_notes.md + summary JSON. The XY map is explicitly
labelled as a candidate fraction, not measured porosity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", required=True,
                        help="structure_export directory containing arrays/ and metadata.json")
    parser.add_argument("--out", default=None,
                        help="output directory (default: <export>/figures)")
    parser.add_argument("--slice", type=int, default=None,
                        help="Z index for the 2-D panel; default middle")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    export = os.path.abspath(args.export)
    out = os.path.abspath(args.out or os.path.join(export, "figures"))
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.load(open(os.path.join(export, "metadata.json"), encoding="utf-8"))
    shape = tuple(int(v) for v in meta["shape_zyx"])
    spacing = tuple(float(v) for v in meta["physical_coordinates"]["spacing_m_xyz"])
    arrays = os.path.join(export, "arrays")
    gray = np.fromfile(os.path.join(arrays, "roi_gray.uint16.raw"), dtype="<u2").reshape(shape)
    rock = np.fromfile(os.path.join(arrays, "rock_phase_labels.uint8.raw"), dtype=np.uint8).reshape(shape)
    roi = np.fromfile(os.path.join(arrays, "roi_mask.uint8.raw"), dtype=np.uint8).reshape(shape) > 0
    pore = np.fromfile(os.path.join(arrays, "pore_candidate.uint8.raw"), dtype=np.uint8).reshape(shape) > 0
    z = int(args.slice if args.slice is not None else shape[0] // 2)
    if not (0 <= z < shape[0]):
        raise SystemExit("slice Crossing Border: %s" % z)

    # Fig. 1 style: CT gray, attenuation labels, ROI overlay.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    im0 = axes[0].imshow(gray[z], cmap="gray", origin="lower")
    axes[0].set_title("CT gray (raw intensity)")
    fig.colorbar(im0, ax=axes[0], shrink=0.7)
    im1 = axes[1].imshow(rock[z], cmap="tab10", vmin=0, vmax=10, origin="lower")
    axes[1].set_title("Structure partition (algorithmic labels)")
    fig.colorbar(im1, ax=axes[1], shrink=0.7)
    axes[2].imshow(gray[z], cmap="gray", origin="lower")
    axes[2].contour(roi[z].astype(float), levels=[0.5], colors=["#f1c40f"], linewidths=1.2)
    axes[2].set_title("ROI boundary overlay")
    for ax in axes:
        ax.set_xlabel("X index")
        ax.set_ylabel("Y index")
    fig.savefig(os.path.join(out, "fig1_style_ct_partition_roi.png"), dpi=args.dpi)
    plt.close(fig)

    # Fig. 7 style: per-slice candidate fraction inside ROI.
    roi_z = roi.reshape(shape[0], -1).sum(axis=1).astype(np.int64)
    pore_z = pore.reshape(shape[0], -1).sum(axis=1).astype(np.int64)
    fraction = np.divide(pore_z, roi_z, out=np.zeros(shape[0], dtype=float),
                         where=roi_z > 0)
    csv7 = os.path.join(out, "fig7_candidate_fraction_by_z.csv")
    np.savetxt(csv7, np.column_stack([np.arange(shape[0]), roi_z, pore_z, fraction]),
               delimiter=",", header="z,roi_voxels,pore_candidate_voxels,candidate_fraction",
               comments="", fmt=["%d", "%d", "%d", "%.8f"])
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.plot(np.arange(shape[0]), fraction, color="#2e86c1", lw=1.2)
    ax.set_xlabel("Z slice index")
    ax.set_ylabel("Pore-candidate fraction in ROI")
    ax.set_ylim(0, max(0.01, float(fraction.max()) * 1.08))
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(out, "fig7_style_candidate_fraction_by_z.png"), dpi=args.dpi)
    plt.close(fig)

    # Fig. 13 style: XY map of candidate fraction through Z (not measured porosity).
    roi_xy = roi.sum(axis=0).astype(np.int64)
    pore_xy = pore.sum(axis=0).astype(np.int64)
    frac_xy = np.divide(pore_xy, roi_xy, out=np.zeros_like(roi_xy, dtype=float),
                        where=roi_xy > 0)
    csv13 = os.path.join(out, "fig13_candidate_fraction_xy.csv")
    np.savetxt(csv13, frac_xy, delimiter=",", fmt="%.8f",
               header="candidate_fraction_xy[Y,X] (pore_candidate/roi through Z)",
               comments="")
    fig, ax = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
    im = ax.imshow(frac_xy, origin="lower", cmap="viridis", vmin=0,
                   vmax=max(0.01, float(frac_xy.max())))
    ax.set_xlabel("X index")
    ax.set_ylabel("Y index")
    ax.set_title("Candidate fraction through Z (not measured porosity)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="candidate voxels / ROI voxels")
    fig.savefig(os.path.join(out, "fig13_style_candidate_fraction_xy.png"), dpi=args.dpi)
    plt.close(fig)

    # Fig. 2 style: 3-D structure surfaces from the exported VTI.
    vti = os.path.join(export, "geometry.vti")
    if not os.path.isfile(vti):
        raise SystemExit(
            "This package does not contain geometry. vti (v1.3.1 by default not generated);"
            "Please tick ”Export to B...” as ”Addition” geometry . vti ”and CLI It’s-- geometry - vti Re-export: %s"
            % vti)
    import pyvista as pv
    grid = pv.read(vti)
    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    colors = ["#5dade2", "#f5b041", "#58d68d", "#af7ac5", "#ec7063", "#48c9b0"]
    for index, label in enumerate(sorted(int(v) for v in np.unique(rock) if int(v) > 0)):
        part = grid.threshold((label, label), scalars="rock_phase_label")
        if part.n_points:
            plotter.add_mesh(part, color=colors[index % len(colors)],
                             opacity=0.55, smooth_shading=True,
                             label="attenuation_class_%d" % label)
    plotter.add_axes()
    plotter.add_legend(bcolor="white")
    plotter.camera_position = "iso"
    plotter.show_grid()
    plotter.screenshot(os.path.join(out, "fig2_style_3d_structure.png"))
    plotter.close()

    notes = (
        "# Figure notes (draft, A side)\n\n"
        "Fig. 1 style: raw CT gray, algorithmic attenuation/structure labels and ROI boundary. "
        "Labels are not mineral identities. Source: %s; slice Z=%d; spacing=%s m.\n\n"
        "Fig. 7 style: pore-candidate fraction per Z slice inside the ROI. "
        "Candidate status is algorithmic and unvalidated; this is not measured porosity.\n\n"
        "Fig. 13 style: candidate fraction per XY column integrated through Z; "
        "again a candidate statistic, not measured porosity or permeability.\n\n"
        "Fig. 2 style: 3-D surfaces of exported structure labels; color is a rendering choice.\n"
        % (export, z, list(spacing))
    )
    with open(os.path.join(out, "figure_notes.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(notes)
    summary = {
        "export": export, "out": out, "slice_zyx": z, "shape_zyx": list(shape),
        "spacing_m_xyz": list(spacing),
        "files": sorted(os.listdir(out)),
        "csv": [csv7, csv13],
        "inputs_sha256": {name: sha256(os.path.join(arrays, name))
                          for name in ("roi_gray.uint16.raw", "rock_phase_labels.uint8.raw",
                                       "roi_mask.uint8.raw", "pore_candidate.uint8.raw")},
        "note": "Candidate fractions only; no measured porosity, permeability or mineral name.",
    }
    with open(os.path.join(out, "figure_summary.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"out": out, "files": summary["files"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
