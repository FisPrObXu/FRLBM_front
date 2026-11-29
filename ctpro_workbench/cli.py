"""Headless/CLI entry points for CTPro v1.3 Workbench."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .core.dataset import DatasetManifest, Volume, sha256_file
from .core.flow import Permeability, FlowRegion, FlowAssignment, default_regions
from .core.histogram import Histogram, recommend
from .core.labels import RockModel
from .core.pipeline import (build_model_from_histogram, compute_region, export_project,
                            roi_histogram)
from .core.project import Project, create_project
from .core.roi import ROI, ROISet
from .core.structure_export import export_structure_package
from .core import backend as backend_probe
from .core import dragonfly_bridge


def _manifest_from_args(args) -> DatasetManifest:
    spacing = [float(v) for v in args.spacing_mm]
    man = DatasetManifest(
        dataset_id=args.dataset_id,
        path=os.path.abspath(args.raw),
        format="raw",
        dtype=args.dtype,
        endianness="<" if args.endian == "little" else ">",
        header_bytes=int(args.header),
        shape_zyx=tuple(int(v) for v in args.shape),
        order="C",
        spacing_m_xyz=tuple(v * 0.001 for v in spacing),
        spacing_evidence=args.spacing_evidence,
        origin_evidence="unknown",
        direction_evidence="unknown",
        notes="CLI input; origin/direction not marked.")
    man.validate()
    return man


def cmd_init_dataset(args) -> int:
    man = _manifest_from_args(args)
    body = open(man.path, "rb").read(4096) if os.path.exists(man.path) else b""
    man.save(args.out)
    print(json.dumps({"manifest": os.path.abspath(args.out),
                      "shape_zyx": list(man.shape),
                      "expected_bytes": man.expected_bytes,
                      "source_bytes": os.path.getsize(man.path) if os.path.exists(man.path) else None},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_init_project(args) -> int:
    man = DatasetManifest.load(args.manifest)
    if not os.path.isabs(man.path):
        man.path = os.path.abspath(os.path.join(os.path.dirname(args.manifest), man.path))
    if args.parent or args.name:
        if not (args.parent and args.name):
            raise SystemExit("--parent and --name must be provided simultaneously")
        target = os.path.join(os.path.abspath(args.parent), args.name)
        if os.path.exists(target):
            raise SystemExit("Destination directory already exists: %s" % target)
        project = create_project(target, args.name, man)
    elif args.out:
        project = create_project(os.path.abspath(args.out), args.name or "ctpro_project", man)
    else:
        raise SystemExit("Please provide --out, or both --parent and --name")
    project.save()
    print(json.dumps({"project": project.root_dir,
                      "created_subfolder": bool(args.parent)}, ensure_ascii=False))
    return 0


def cmd_export_structure(args) -> int:
    project = Project.load(args.project)
    histogram = None
    rois = None
    if getattr(args, "roi", None):
        from .core.delivery import make_roi_subset
        rois = make_roi_subset(project, args.roi)
    summary = export_structure_package(
        os.path.abspath(args.out), project, histogram=histogram, rois=rois,
        include_geometry=bool(getattr(args, "geometry_vti", False)))
    project.add_export_record({
        "out_dir": summary["out_dir"], "files": summary["files"],
        "pore_voxels": summary["counts"]["pore_candidate_voxels"],
        "verified": bool(summary["verification"]["all_ok"]),
        "package_kind": "structure_data_package"})
    project.save()
    print(json.dumps({"structure_package": summary["out_dir"],
                      "files": summary["files"],
                      "roi_voxels": summary["counts"]["roi_voxels"],
                      "pore_candidate_voxels": summary["counts"]["pore_candidate_voxels"],
                      "verification_ok": summary["verification"]["all_ok"],
                      "flow_parameters_included": False},
                     ensure_ascii=False, indent=2))
    return 0 if summary["verification"]["all_ok"] else 1


def cmd_example(args) -> int:
    """Build the real-data 128^3 pilot example project (read-only source)."""
    root = os.path.abspath(args.out)
    if os.path.exists(os.path.join(root, "project.json")):
        raise SystemExit("Example item already exists: %s" % root)
    man = _manifest_from_args(args)
    man.value_range = tuple(float(v) for v in args.value_range) if args.value_range else None
    volume = Volume(man)
    project = create_project(root, args.name, man)
    z0, y0, x0 = (int(v) for v in args.roi_origin)
    z1, y1, x1 = z0 + args.roi_size, y0 + args.roi_size, x0 + args.roi_size
    roi = ROI(roi_id="", name="pilot_128", shape_kind="rectangle",
              params={"x0": x0, "y0": y0, "x1": x1, "y1": y1},
              z_start=z0, z_end=z1, color="#5dade2",
              notes="128 ⁇ 3 Primary Resolution pilot window; source is consistent with 20261107_181008 export.")
    project.rois.add(roi)
    hist = roi_histogram(volume, project.rois, bins=4096)
    model, rec = build_model_from_histogram(hist, classes=3, method="multi_otsu")
    project.model = model
    if args.mark_lowest_void:
        lowest = model.sorted_phases()[0]
        model.set_flow(lowest.phase_id, 10)
        lowest.candidate_name = "attenuation_class_1_void_candidate"
        lowest.notes = ("Marked by a visible command line switch as a pore candidate; still unvalidated_no_sem,"
                        "Requires manual or SEM/EDS After independent verification confirmed 。")
        project.flow = default_regions(model, source="explicit_cli_flag")
    else:
        project.flow = default_regions(model)
    project.notes = ("Example items: RAW generated by memmap read-only; spacing is inferred;"
                     "Threshold values are recommended from Multi - Otsu for comparison only.")
    project.save()
    summary = export_project(project, os.path.join(root, "export"))
    project.add_export_record(summary)
    structure_summary = export_structure_package(
        os.path.join(root, "structure_export"), project,
        histogram={"bins": int(hist.counts.size),
                   "range": [float(hist.lo), float(hist.hi)],
                   "counts": hist.counts.tolist()})
    project.add_export_record({
        "out_dir": structure_summary["out_dir"],
        "files": structure_summary["files"],
        "pore_voxels": structure_summary["counts"]["pore_candidate_voxels"],
        "verified": bool(structure_summary["verification"]["all_ok"]),
        "package_kind": "structure_data_package"})
    project.save()
    analysis_dir = os.path.join(root, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    with open(os.path.join(analysis_dir, "histogram_recommendation.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"project": root, "export": os.path.join(root, "export"),
                      "structure_export": structure_summary["out_dir"],
                      "structure_verification_ok": structure_summary["verification"]["all_ok"],
                      "pore_candidate_voxels": structure_summary["counts"]["pore_candidate_voxels"],
                      "pore_voxels": summary.get("pore_voxels"),
                      "verification_ok": summary["verification"]["all_ok"],
                      "thresholds": [round(t, 2) for t in rec["suggested_thresholds"]],
                      "roi": roi.to_dict()}, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect(args) -> int:
    project = Project.load(args.project)
    volume = project.volume()
    print(json.dumps({"project": project.root_dir, "name": project.name,
                      "dataset": volume.describe(),
                      "rois": [r.to_dict() for r in project.rois.rois],
                      "phases": [p.to_dict() for p in project.model.phases],
                      "flow_regions": len(project.flow.regions),
                      "export_records": project.export_records},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_export(args) -> int:
    project = Project.load(args.project)
    summary = export_project(project, os.path.abspath(args.out),
                             allow_anisotropic_average=args.allow_anisotropic_average)
    project.add_export_record(summary)
    project.save()
    print(json.dumps({"export": summary.get("out_dir"),
                      "files": summary.get("files"),
                      "pore_voxels": summary.get("pore_voxels"),
                      "verification_ok": summary["verification"]["all_ok"]},
                     ensure_ascii=False, indent=2))
    return 0 if summary["verification"]["all_ok"] else 1


def cmd_histogram(args) -> int:
    project = Project.load(args.project)
    volume = project.volume()
    hist = roi_histogram(volume, project.rois, bins=args.bins)
    rec = recommend(hist, classes=args.classes, gmm_components=args.classes)
    print(json.dumps({"total": hist.total, "gray_range": [hist.lo, hist.hi],
                      "multi_otsu": rec.get("multi_otsu"),
                      "gmm": rec.get("gmm"),
                      "peaks": rec.get("peaks")}, ensure_ascii=False, indent=2))
    return 0


def cmd_dragonfly_probe(args) -> int:
    status = backend_probe.probe(check_bridge=not args.no_bridge)
    print(json.dumps(status.to_dict(), ensure_ascii=False, indent=2))
    if args.strict and not status.session_established:
        return 2
    return 0


def cmd_dragonfly_bridge_info(args) -> int:
    if args.new:
        client = dragonfly_bridge.BridgeClient(create=True)
    else:
        status = backend_probe.bridge_status(probe=False)
        exchange = status.get("exchange_dir")
        if not exchange:
            client = dragonfly_bridge.BridgeClient(create=True)
        else:
            client = dragonfly_bridge.BridgeClient(exchange_dir=exchange)
    status = client.status(probe=not args.no_probe)
    print(json.dumps({
        "state": status.get("state"),
        "detail": status.get("detail"),
        "exchange_dir": client.exchange_dir,
        "host_script": dragonfly_bridge.host_script_path(),
        "load_command": client.load_command,
        "session_established": status.get("session_established", False),
        "host": status.get("host"),
        "handshake": status.get("handshake"),
        "note": "Put! load_command Paste whole line to Dragonfly Main window Python The console is executed once.",
    }, ensure_ascii=False, indent=2))
    return 0


def _ase_config_from_args(args):
    from .ase.features import FeatureConfig
    from .ase.pipeline import ASEConfig
    sigmas = tuple(float(v) for v in (args.sigmas or [1.0, 2.0, 4.0]))
    return ASEConfig(
        feature=FeatureConfig(sigma_voxels=sigmas,
                              include_hessian=bool(getattr(args, "hessian", False))),
        n_estimators=int(getattr(args, "n_estimators", 100)),
        backend=str(getattr(args, "backend", "auto")),
        chunk_zyx=tuple(args.chunk) if getattr(args, "chunk", None) else None,
        seed=int(getattr(args, "seed", 0)),
        workers=int(getattr(args, "workers", 1)))


def cmd_ase_train(args) -> int:
    from .ase.pipeline import train_from_annotations
    project = Project.load(args.project)
    store = project.annotation_store()
    if len(store.items) < 2:
        raise SystemExit("Insufficient labelling; at least two labels are required (recommended for multiple space blocks per class)")
    cfg = _ase_config_from_args(args)
    result = train_from_annotations(project.volume(), store, cfg)
    library = project.model_library()
    published = library.publish(result["model"], config=cfg.to_dict(),
                                metrics=result["metrics"],
                                keep_previous=not args.no_previous)
    print(json.dumps({"active_model": published,
                      "samples": result["samples"],
                      "split_counts": result["split_counts"],
                      "metrics": result["metrics"],
                      "backend": result["backend_info"],
                      "note": "The category is an algorithm candidate; the indicator is not a mineral or permeability validation."},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_ase_predict(args) -> int:
    from .ase.pipeline import predict_volume
    project = Project.load(args.project)
    model = project.model_library().load_active()
    cfg = _ase_config_from_args(args)
    if args.out:
        out = os.path.abspath(args.out)
    else:
        from datetime import datetime
        out = os.path.join(project.ase_runs_dir,
                            "predict_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    summary = predict_volume(project.volume(), model, cfg, out,
                             rois=project.rois if len(project.rois) else None,
                             resume=bool(args.resume))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_ase_query(args) -> int:
    from .ase.pipeline import active_learning_query
    query = active_learning_query(args.prediction_dir, max_queries=args.max_queries,
                                  min_distance_zyx=args.min_distance,
                                  entropy_threshold=args.entropy_threshold)
    if args.out:
        with open(args.out, "x", encoding="utf-8") as handle:
            json.dump(query, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(query, ensure_ascii=False, indent=2))
    return 0


def cmd_ase_status(args) -> int:
    from .ase.gpu import cupy_status
    project = Project.load(args.project)
    library = project.model_library()
    store = project.annotation_store()
    print(json.dumps({"project": project.root_dir, "cuda": cupy_status(),
                      "annotations": {"count": len(store.items),
                                      "counts": store.counts()},
                      "active_model": library.active(),
                      "versions": library.list_versions()},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_export_structure_stream(args) -> int:
    from .core.structure_stream import export_structure_stream
    project = Project.load(args.project)
    summary = export_structure_stream(os.path.abspath(args.out), project,
                                      resume=bool(args.resume))
    project.add_export_record({
        "out_dir": summary["out_dir"], "files": summary["files"],
        "pore_voxels": summary["counts"]["pore_candidate_voxels"],
        "verified": bool(summary["verification"]["all_ok"]),
        "package_kind": "structure_data_package_streamed"})
    project.save()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["verification"]["all_ok"] else 1


def cmd_dragonfly_bridge_call(args) -> int:
    exchange = args.exchange
    if not exchange:
        exchange = backend_probe.bridge_status(probe=False).get("exchange_dir")
    if not exchange:
        raise SystemExit("No bridge session yet available; first execute dragonfly - bridge - info - new")
    client = dragonfly_bridge.BridgeClient(exchange_dir=exchange)
    try:
        payload = json.loads(args.args_json) if args.args_json else {}
    except json.JSONDecodeError as exc:
        raise SystemExit("--args - json is not a valid JSON: %s" % exc)
    try:
        result = client.request(args.action, payload, timeout=args.timeout)
    except dragonfly_bridge.BridgeError as exc:
        print(json.dumps({"ok": False, "action": args.action,
                          "error": getattr(exc, "error", {"message": str(exc)}),
                          "attempts": getattr(exc, "attempts", [])},
                         ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"ok": True, "action": args.action,
                      "request_id": result.get("request_id"),
                      "result": result.get("result"),
                      "attempts": result.get("attempts"),
                      "completed_at": result.get("completed_at")},
                     ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ctpro_workbench",
                                     description="CTPro v1.1 Workbench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_dataset_args(p):
        p.add_argument("--raw", required=True)
        p.add_argument("--dataset-id", default="dataset")
        p.add_argument("--shape", nargs=3, type=int, required=True, metavar=("NZ", "NY", "NX"))
        p.add_argument("--dtype", default="uint16")
        p.add_argument("--endian", choices=["little", "big"], default="little")
        p.add_argument("--header", type=int, default=0)
        p.add_argument("--spacing-mm", nargs=3, type=float, default=[0.0115081] * 3)
        p.add_argument("--spacing-evidence", default="inferred",
                       choices=["measured", "inferred", "assumed", "unknown"])

    p_init_ds = sub.add_parser("init-dataset", help="Writing dataset_manifest.json")
    add_dataset_args(p_init_ds)
    p_init_ds.add_argument("--out", required=True)
    p_init_ds.set_defaults(func=cmd_init_dataset)

    p_init = sub.add_parser("init-project", help="Create empty items from manifest")
    p_init.add_argument("--manifest", required=True)
    p_init.add_argument("--out", default=None, help="Directly specify the project directory (compatible with the old usage)")
    p_init.add_argument("--parent", default=None, help="parent directories; working with --name to create automatic child folders")
    p_init.add_argument("--name", default=None)
    p_init.set_defaults(func=cmd_init_project)

    p_example = sub.add_parser("make-example", help="Generates and export genuine 128 ⁇ 3 pilot example items")
    add_dataset_args(p_example)
    p_example.add_argument("--out", required=True)
    p_example.add_argument("--name", default="27C18R_pilot_128")
    p_example.add_argument("--roi-origin", nargs=3, type=int, default=[936, 1015, 428],
                           metavar=("Z", "Y", "X"))
    p_example.add_argument("--roi-size", type=int, default=128)
    p_example.add_argument("--value-range", nargs=2, type=float, default=None)
    p_example.add_argument("--mark-lowest-void", action="store_true",
                           help="Visible marking of the lowest greyscale as a pore candidate (default unmarked; still unverified)")
    p_example.set_defaults(func=cmd_example)

    p_inspect = sub.add_parser("inspect", help="Print Project Summary")
    p_inspect.add_argument("--project", required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    p_export = sub.add_parser("export", help="Export OpenLB exchange (removal)")
    p_export.add_argument("--project", required=True)
    p_export.add_argument("--out", required=True)
    p_export.add_argument("--allow-anisotropic-average", action="store_true")
    p_export.set_defaults(func=cmd_export)

    p_struct = sub.add_parser("export-structure", help="Export Structure Data Package (A Master Delivery)")
    p_struct.add_argument("--project", required=True)
    p_struct.add_argument("--out", required=True)
    p_struct.add_argument("--roi", action="append", default=None,
                          help="Export only specified ROI (repeated; default all ROI without hidden display)")
    p_struct.add_argument("--geometry-vti", action="store_true",
                          help="Extra Generate Binary geometry. vti (Default Close, B-end Read RAW)")
    p_struct.set_defaults(func=cmd_export_structure)

    p_struct_stream = sub.add_parser(
        "export-structure-stream",
        help="Export large ROI / complete Channel structure package (no aggregate base ceiling)")
    p_struct_stream.add_argument("--project", required=True)
    p_struct_stream.add_argument("--out", required=True)
    p_struct_stream.add_argument("--resume", action="store_true")
    p_struct_stream.set_defaults(func=cmd_export_structure_stream)

    def add_ase_args(p):
        p.add_argument("--project", required=True)
        p.add_argument("--backend", choices=["auto", "cpu", "gpu", "cuda"],
                       default="auto")
        p.add_argument("--sigmas", nargs="+", type=float, default=[1.0, 2.0, 4.0],
                       help="Characteristic scales (physicotons); not equivalent to physical scales")
        p.add_argument("--n-estimators", type=int, default=100)
        p.add_argument("--chunk", nargs=3, type=int, default=None,
                       metavar=("NZ", "NY", "NX"))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=1,
                       help="CPU feature/projection worker number; GPU always single device flow")

    p_ase_train = sub.add_parser("ase-train", help="3D multiscale random forest")
    add_ase_args(p_ase_train)
    p_ase_train.add_argument("--no-previous", action="store_true",
                             help="Only active models will be retained, and no previous version of checkpoint will be retained")
    p_ase_train.set_defaults(func=cmd_ase_train)

    p_ase_pred = sub.add_parser("ase-predict", help="Predict Classes and Uncertainty")
    add_ase_args(p_ase_pred)
    p_ase_pred.add_argument("--out", default=None)
    p_ase_pred.add_argument("--resume", action="store_true")
    p_ase_pred.set_defaults(func=cmd_ase_predict)

    p_ase_query = sub.add_parser("ase-query", help="Generate high uncertainty active learning query points")
    p_ase_query.add_argument("--prediction-dir", required=True)
    p_ase_query.add_argument("--max-queries", type=int, default=64)
    p_ase_query.add_argument("--min-distance", type=int, default=8)
    p_ase_query.add_argument("--entropy-threshold", type=int, default=None)
    p_ase_query.add_argument("--out", default=None)
    p_ase_query.set_defaults(func=cmd_ase_query)

    p_ase_status = sub.add_parser("ase-status", help="Check CUDA, label and active model")
    p_ase_status.add_argument("--project", required=True)
    p_ase_status.set_defaults(func=cmd_ase_status)

    p_hist = sub.add_parser("histogram", help="ROI Histogram and recommended threshold")
    p_hist.add_argument("--project", required=True)
    p_hist.add_argument("--bins", type=int, default=4096)
    p_hist.add_argument("--classes", type=int, default=3)
    p_hist.set_defaults(func=cmd_histogram)

    p_df = sub.add_parser("dragonfly-probe", help="Dragonfly capability/process/bridge session detection (read-only)")
    p_df.add_argument("--no-bridge", action="store_true", help="Skip the bridge handshake.")
    p_df.add_argument("--strict", action="store_true", help="Return code 2 when no session is created")
    p_df.set_defaults(func=cmd_dragonfly_probe)

    p_bi = sub.add_parser("dragonfly-bridge-info", help="Show/create bridge session and only load commands")
    p_bi.add_argument("--new", action="store_true", help="New Bridge Session")
    p_bi.add_argument("--no-probe", action="store_true", help="Read-only, no handshake.")
    p_bi.set_defaults(func=cmd_dragonfly_bridge_info)

    p_bc = sub.add_parser("dragonfly-bridge-call", help="Call a fixed action through the bridge.")
    p_bc.add_argument("--action", required=True, choices=list(dragonfly_bridge.ALLOWED_ACTIONS))
    p_bc.add_argument("--args-json", default=None)
    p_bc.add_argument("--exchange", default=None)
    p_bc.add_argument("--timeout", type=float, default=30.0)
    p_bc.set_defaults(func=cmd_dragonfly_bridge_call)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
