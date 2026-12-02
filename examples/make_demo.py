"""Create a small, deterministic micro-CT practice project."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from frreact_workbench.core.dataset import DatasetManifest
from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram
from frreact_workbench.core.project import create_project
from frreact_workbench.core.roi import ROI


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New project directory")
    args = parser.parse_args()

    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shape = (32, 48, 48)
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    outside = (x - 24) ** 2 + (y - 24) ** 2 > 19 ** 2
    inclusion = (z - 16) ** 2 + (y - 24) ** 2 + (x - 24) ** 2 < 10 ** 2
    intensity = np.where(outside, 1200, np.where(inclusion, 9600, 4800))
    noise = np.random.default_rng(42).integers(-40, 41, size=shape)
    raw_path = root / "volume.uint16.raw"
    np.asarray(intensity + noise, dtype="<u2").tofile(raw_path)

    manifest = DatasetManifest(
        dataset_id="synthetic_demo",
        path=str(raw_path),
        format="raw",
        dtype="uint16",
        endianness="<",
        header_bytes=0,
        shape_zyx=shape,
        order="C",
        spacing_m_xyz=(1e-5, 1e-5, 1e-5),
        spacing_evidence="assumed",
        value_range=(0.0, 10000.0),
        notes="Synthetic intensities for software practice.",
    )
    project = create_project(str(root), "Synthetic CT Demo", manifest)
    project.rois.add(ROI(
        roi_id="",
        name="Demo cuboid",
        shape_kind="rectangle",
        params={"x0": 3, "y0": 3, "x1": 45, "y1": 45},
        z_start=2,
        z_end=30,
    ))
    histogram = roi_histogram(project.volume(), project.rois, bins=256)
    project.model, _ = build_model_from_histogram(histogram, classes=3, method="multi_otsu")
    manifest.path = raw_path.name
    project.save()
    print(f"Created demo project at {root}")


if __name__ == "__main__":
    main()
