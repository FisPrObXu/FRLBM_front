"""Render FRReact v1.5.0 Markdown documents and archive prior PDFs."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ARCHIVE = DOCS / "archive"

TARGETS = [
    ("user-guide.md", "user-guide.pdf", "FRReact Workbench User Guide", "Version 1.5.0"),
    ("quick-start.md", "quick-start.pdf", "FRReact Workbench Quick Start", "Version 1.5.0"),
    ("parameters.md", "parameters.pdf", "FRReact Workbench Parameters", "Version 1.5.0"),
    ("checklist.md", "checklist.pdf", "FRReact Workbench Manual Verification", "Version 1.5.0"),
    ("validation.md", "validation.pdf", "Review an Included Example", "Version 1.5.0"),
]


def page_count(path: Path) -> int | None:
    data = path.read_bytes()
    counts = [int(v) for v in re.findall(rb"/Count\s+(\d+)", data)]
    return max(counts) if counts else None


def main() -> int:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    manifest = []
    for md_name, pdf_name, title, subtitle in TARGETS:
        old = DOCS / pdf_name
        if old.is_file():
            archived = ARCHIVE / pdf_name
            if not archived.exists():
                shutil.copy2(old, archived)
        command = [
            sys.executable, str(ROOT / "scripts" / "render_manual_pdf.py"),
            "--md", str(DOCS / md_name),
            "--pdf", str(DOCS / pdf_name),
            "--title", title,
            "--subtitle", subtitle,
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError("PDF render failed for %s\n%s\n%s"
                               % (md_name, result.stdout, result.stderr))
        pdf = DOCS / pdf_name
        manifest.append({
            "markdown": str(DOCS / md_name),
            "pdf": str(pdf),
            "bytes": pdf.stat().st_size,
            "pages": page_count(pdf),
            "title": title,
            "archived_previous": str(ARCHIVE / pdf_name)
            if (ARCHIVE / pdf_name).exists() else None,
            "stdout": result.stdout.strip().splitlines(),
        })
        print("RENDERED", pdf_name, pdf.stat().st_size, page_count(pdf))
    out = DOCS / "v150_render_manifest.json"
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"schema": "frlbm.docs.render/1", "documents": manifest},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("MANIFEST", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
