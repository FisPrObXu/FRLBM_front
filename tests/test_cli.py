"""CLI end-to-end test on the synthetic dataset (no real RAW needed)."""
import json
import os

import numpy as np
import pytest

from frreact_workbench import cli


def test_cli_make_example_inspect_export(tmp_path, synthetic_volume, capsys):
    raw = synthetic_volume["path"]
    project_dir = tmp_path / "cli_example"
    code = cli.main([
        "make-example", "--raw", raw, "--dataset-id", "synthetic",
        "--shape", "12", "20", "16", "--dtype", "uint16",
        "--spacing-mm", "0.01", "0.01", "0.01", "--spacing-evidence", "assumed",
        "--value-range", "0", "65535",
        "--roi-origin", "1", "2", "1", "--roi-size", "8",
        "--out", str(project_dir), "--name", "cli_synthetic",
        "--mark-lowest-void",
    ])
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["verification_ok"] is True
    assert os.path.isfile(os.path.join(project_dir, "project.json"))
    assert os.path.isfile(os.path.join(project_dir, "analysis",
                                       "histogram_recommendation.json"))
    assert os.path.isfile(os.path.join(project_dir, "export", "verification.json"))

    code = cli.main(["inspect", "--project", str(project_dir)])
    assert code == 0
    info = json.loads(capsys.readouterr().out)
    assert info["dataset"]["shape_zyx"] == [12, 20, 16]
    assert len(info["rois"]) == 1
    assert len(info["phases"]) == 3

    export_dir = tmp_path / "cli_export"
    code = cli.main(["export", "--project", str(project_dir), "--out", str(export_dir)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["verification_ok"] is True
    assert summary["pore_voxels"] > 0


def test_cli_default_does_not_assign_pore(tmp_path, synthetic_volume, capsys):
    project_dir = tmp_path / "cli_default"
    code = cli.main([
        "make-example", "--raw", synthetic_volume["path"], "--dataset-id", "s",
        "--shape", "12", "20", "16", "--dtype", "uint16",
        "--spacing-mm", "0.01", "0.01", "0.01", "--value-range", "0", "65535",
        "--roi-origin", "1", "2", "1", "--roi-size", "8",
        "--out", str(project_dir), "--name", "default",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pore_voxels"] == 0
    doc = json.loads((project_dir / "export" / "flow_assignment.json").read_text(encoding="utf-8"))
    assert doc["pore_status"] == "no_pore_assigned"
    assert all(r["flow_model"] != "RESOLVED_VOID" for r in doc["diagnostics"])


def test_cli_histogram(tmp_path, synthetic_volume, capsys):
    project_dir = tmp_path / "cli_hist"
    cli.main([
        "make-example", "--raw", synthetic_volume["path"], "--dataset-id", "s",
        "--shape", "12", "20", "16", "--dtype", "uint16",
        "--spacing-mm", "0.01", "0.01", "0.01", "--value-range", "0", "65535",
        "--roi-origin", "1", "2", "1", "--roi-size", "8",
        "--out", str(project_dir), "--name", "hist",
    ])
    capsys.readouterr()
    code = cli.main(["histogram", "--project", str(project_dir), "--classes", "3"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] > 0
    assert len(payload["multi_otsu"]["thresholds"]) == 2
