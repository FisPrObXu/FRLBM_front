"""Migrate research/demo1 to research/workflow and rewrite project-local paths.

Safety:
  * refuses if the target exists, is not a directory, or is on a different volume
    when an atomic rename is possible;
  * never deletes source data;
  * skips binaries, virtual environments, caches, PDFs and large RAW volumes;
  * writes a migration manifest with every rewritten text file.

Run with ``--apply`` only after closing the GUI, Dragonfly operations and any
process whose working directory is inside the source tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

TEXT_EXTENSIONS = {
    ".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini",
    ".cfg", ".txt", ".cmd", ".bat", ".ps1", ".html", ".css", ".js", ".ts",
    ".code-workspace", ".xml", ".csv", ".log",
}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", "node_modules", ".tmp_pdf_tools",
             "artifacts", "exports", "data", "results"}
SKIP_SUFFIXES = {".raw", ".npy", ".npz", ".vti", ".vtp", ".tif", ".tiff",
                 ".png", ".jpg", ".jpeg", ".pdf", ".zip", ".7z", ".exe", ".dll",
                 ".pyd", ".joblib", ".pickle", ".pkl", ".db", ".sqlite"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def clone_tree(source: Path, target: Path) -> dict:
    """Hardlink large immutable files and copy small text files.

    Used when the source directory root is held open by an editor: Windows denies
    a directory rename, but hardlinks create a complete target tree on the same
    volume without duplicating multi-GB raw/PDF data.  Text files are copied so
    rewriting the target cannot mutate the retained source.
    """
    os.makedirs(target, exist_ok=False)
    hardlinked = 0
    copied = 0
    skipped = 0
    bytes_linked = 0
    bytes_copied = 0
    for base, dirs, names in os.walk(source):
        dirs[:] = [d for d in dirs if d not in
                   {".venv", "venv", ".git", "__pycache__", ".pytest_cache",
                    ".mypy_cache", ".ruff_cache", "node_modules", ".tmp_pdf_tools",
                    ".tmp"}]
        rel = Path(base).relative_to(source)
        dest_dir = target / rel
        dest_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = Path(base) / name
            dst = dest_dir / name
            try:
                size = src.stat().st_size
            except OSError:
                skipped += 1
                continue
            is_text = src.suffix.lower() in TEXT_EXTENSIONS and size <= 8 * 1024 * 1024
            if is_text:
                shutil.copy2(src, dst)
                copied += 1
                bytes_copied += size
            else:
                try:
                    os.link(src, dst)
                    hardlinked += 1
                    bytes_linked += size
                except OSError:
                    shutil.copy2(src, dst)
                    copied += 1
                    bytes_copied += size
    return {"strategy": "hardlink_clone", "hardlinked_files": hardlinked,
            "copied_files": copied, "skipped_files": skipped,
            "bytes_hardlinked": bytes_linked, "bytes_copied": bytes_copied}


def inventory(root: Path) -> dict:
    files = 0
    total = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            path = Path(base) / name
            try:
                files += 1
                total += path.stat().st_size
            except OSError:
                pass
    return {"files": files, "bytes": total}


def rewrite_text(root: Path, old: str, new: str) -> list:
    changed = []
    old_variants = {old, old.replace("\\", "/"), old.replace("/", "\\"),
                    old.replace("\\", "\\\\")}
    new_variant = new
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            path = Path(base) / name
            if path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            if path.stat().st_size > 8 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            updated = text
            for variant in old_variants:
                updated = updated.replace(variant, new_variant)
            if updated != text:
                before = sha256(path)
                path.write_text(updated, encoding="utf-8", newline="\n")
                changed.append({"path": str(path.relative_to(root)).replace("\\", "/"),
                                "sha256_before": before,
                                "sha256_after": sha256(path)})
    return changed


def rewrite_one(path: Path, old: str, new: str) -> dict:
    if not path.is_file():
        return {"path": str(path), "status": "missing"}
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {"path": str(path), "status": "not_utf8"}
    updated = text
    for variant in {old, old.replace("\\", "/"), old.replace("/", "\\"),
                    old.replace("\\", "\\\\")}:
        updated = updated.replace(variant, new)
    if updated == text:
        return {"path": str(path), "status": "unchanged"}
    before = sha256(path)
    path.write_text(updated, encoding="utf-8", newline="\n")
    return {"path": str(path), "status": "rewritten",
            "sha256_before": before, "sha256_after": sha256(path)}


def external_paths(source: Path, target: Path) -> list:
    workspace = source.parents[1] / "Dragonfly.code-workspace"
    profile = Path(os.environ.get("APPDATA", "")) / "CTPro" / "machine_profile.yaml"
    plugin = (Path(os.environ.get("LOCALAPPDATA", "")) / "Comet" /
              "Dragonfly2025.1" / "pythonUserExtensions" / "Plugins" /
              "CTProBridge" / "CTProBridge.py")
    paths = [workspace, profile, plugin]
    github = source.parents[1] / ".github"
    if github.is_dir():
        paths += [p for p in github.rglob("*.md") if p.is_file()]
        paths += [p for p in github.rglob("*.json") if p.is_file()]
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--rewrite-only", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument("--strategy", choices=["auto", "rename", "clone"],
                        default="auto",
                        help="auto first attempt at atom renaming; use clone when locked by editor (hard link)")
    args = parser.parse_args(argv)
    source = Path(args.source).resolve()
    target = Path(args.target).resolve()
    if not source.is_dir():
        raise SystemExit("Source directory does not exist: %s" % source)
    if target.exists() and not args.rewrite_only:
        raise SystemExit("Target already exists, denied: %s" % target)
    strategy = "rewrite_only" if args.rewrite_only else args.strategy
    clone_result = None
    if not args.rewrite_only:
        if source.drive.lower() != target.drive.lower():
            raise SystemExit("Source and target are not in the same volume; script does not execute cross-volume large directory copy")
        plan = {"source": str(source), "target": str(target),
                "source_inventory": inventory(source),
                "same_volume": True, "strategy": strategy,
                "created_at": now()}
        if not args.apply:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        if strategy in ("auto", "rename"):
            try:
                os.rename(source, target)
                strategy = "atomic_rename"
            except PermissionError:
                if strategy == "rename":
                    raise
                strategy = "hardlink_clone"
                clone_result = clone_tree(source, target)
        if strategy == "clone":
            strategy = "hardlink_clone"
            clone_result = clone_tree(source, target)
        elif strategy == "hardlink_clone" and clone_result is None:
            clone_result = clone_tree(source, target)
    elif not target.is_dir():
        raise SystemExit("rewrite - only requires target directory to exist: %s" % target)
    changed = rewrite_text(target, str(source), str(target))
    external = [] if args.skip_external else [
        rewrite_one(path, str(source), str(target))
        for path in external_paths(source, target)
    ]
    manifest = {
        "schema": "ctpro.path_migration/1",
        "created_at": now(),
        "source": str(source), "target": str(target),
        "strategy": strategy,
        "source_retained": strategy == "hardlink_clone",
        "clone_result": clone_result,
        "rewrite_count": len(changed) + sum(1 for x in external
                                             if x.get("status") == "rewritten"),
        "rewritten_files": changed,
        "external_files": external,
        "notes": ("The absolute path in venv will not be safely repaired in text rewrite; after migration, recreate. venv."
                  "History reports, raw data and PDF are not rewrited."),
    }
    manifest_path = target / "PATH_MIGRATION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
    print(json.dumps({"migrated": str(target), "rewritten": len(changed),
                      "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
