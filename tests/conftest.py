import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frreact_workbench.core.dataset import DatasetManifest  # noqa: E402


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture()
def synthetic_volume(tmp_path):
    """Non-cubic synthetic RAW with three attenuation levels."""
    shape = (12, 20, 16)  # Z, Y, X
    rng = np.random.default_rng(0)
    arr = np.empty(shape, dtype=np.uint16)
    arr[:4] = 1200
    arr[4:8] = 2400
    arr[8:] = 3600
    arr = np.clip(arr.astype(np.int32) + rng.integers(-30, 31, size=shape), 0, 65535)
    arr = arr.astype(np.uint16)
    path = tmp_path / "synthetic.raw"
    arr.tofile(path)
    manifest = DatasetManifest(
        dataset_id="synthetic",
        path=str(path),
        format="raw",
        dtype="uint16",
        endianness="<",
        header_bytes=0,
        shape_zyx=shape,
        order="C",
        spacing_m_xyz=(1.15e-5, 1.15e-5, 1.15e-5),
        spacing_evidence="assumed",
        value_range=(0.0, 65535.0))
    return {"path": str(path), "shape": shape, "array": arr, "manifest": manifest}


@pytest.fixture()
def demo_project(tmp_path, synthetic_volume):
    from frreact_workbench.core.project import create_project
    from frreact_workbench.core.roi import ROI

    project = create_project(str(tmp_path / "proj"), "synthetic_demo",
                             synthetic_volume["manifest"])
    project.rois.add(ROI(roi_id="", name="ROI_A", shape_kind="rectangle",
                         params={"x0": 2, "y0": 3, "x1": 12, "y1": 15},
                         z_start=1, z_end=10))
    project.save()
    return project
