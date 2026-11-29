#!/usr/bin/env python
"""Render CTPro Markdown handbooks to HTML and PDF without external Python packages.

The HTML renderer intentionally supports the Markdown subset used by the CTPro
manual: headings, paragraphs, lists, fenced code, tables, blockquotes, images,
bold, inline code and links. PDF printing uses the installed Microsoft Edge in
headless mode. This is a documentation build tool, not part of the CTPro GUI.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
       font-size: 10.3pt; line-height: 1.62; color: #1b1b1b; margin: 0; }
.cover { height: 250mm; display: flex; flex-direction: column;
         justify-content: center; page-break-after: always; padding: 16mm; }
.cover .kicker { font-size: 13pt; color: #1d5c87; letter-spacing: 1px; }
.cover h1 { font-size: 30pt; line-height: 1.25; margin: 10mm 0 6mm;
            border: none; color: #12344d; }
.cover .subtitle { font-size: 14pt; color: #3b5568; margin-bottom: 18mm; }
.cover .meta { font-size: 11pt; color: #455a64; line-height: 1.9; }
.cover .rule { height: 4px; width: 55mm; background: #1d5c87; margin: 8mm 0 14mm; }
.cover .notice { margin-top: 18mm; padding: 5mm; background: #f3f7fa;
                 border-left: 4px solid #6b8fa5; font-size: 9.5pt; color: #334e5e; }
h1 { font-size: 21pt; color: #12344d; border-bottom: 2px solid #1d5c87;
     padding-bottom: 2mm; margin: 0 0 5mm; page-break-before: always; }
h1:first-of-type { page-break-before: auto; }
h2 { font-size: 15pt; color: #16496b; margin: 7mm 0 3mm; page-break-after: avoid; }
h3 { font-size: 12.2pt; color: #245c7d; margin: 5mm 0 2mm; page-break-after: avoid; }
p { margin: 0 0 2.4mm; text-align: justify; }
ul, ol { margin: 0 0 3mm 0; padding-left: 7mm; }
li { margin: 0.6mm 0; }
blockquote { margin: 3mm 0; padding: 2.5mm 4mm; background: #f3f7fa;
             border-left: 4px solid #6b8fa5; color: #334e5e; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #eef2f5; padding: 0.3mm 1mm; border-radius: 2px; }
pre { background: #f5f7f9; border: 1px solid #d8e0e5; border-radius: 3px;
      padding: 3mm; white-space: pre-wrap; word-break: break-word;
      font-size: 8.6pt; line-height: 1.45; page-break-inside: avoid; }
pre code { background: transparent; padding: 0; font-size: 8.6pt; }
table { width: 100%; border-collapse: collapse; margin: 2.5mm 0 4mm;
        font-size: 8.5pt; line-height: 1.45; page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { background: #e8eff4; color: #12344d; text-align: left; font-weight: 700;
     border: 0.6pt solid #b9c9d4; padding: 1.6mm 1.8mm; }
td { border: 0.6pt solid #c9d5dd; padding: 1.4mm 1.8mm; vertical-align: top; }
figure { margin: 4mm 0 5mm; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 150mm; border: 0.6pt solid #c9d5dd; }
figcaption { font-size: 8.8pt; color: #526773; margin-top: 1.5mm; }
a { color: #145d8a; text-decoration: none; }
hr { border: none; border-top: 0.8pt solid #c9d5dd; margin: 5mm 0; }
.small { font-size: 8.8pt; color: #526773; }
"""


def inline(text: str) -> str:
    text = html.escape(text, quote=False)
    tokens: list[str] = []

    def stash(value: str) -> str:
        tokens.append(value)
        return f"\x00{len(tokens) - 1}\x00"

    text = re.sub(
        r"`([^`]+)`",
        lambda m: stash(f"<code>{m.group(1)}</code>"),
        text,
    )
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: stash(
            f'<img src="{html.escape(m.group(2), quote=True)}" alt="{html.escape(m.group(1))}">'
        ),
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(
            f'<a href="{html.escape(m.group(2), quote=True)}">{m.group(1)}</a>'
        ),
        text,
    )
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    for index, token in enumerate(tokens):
        text = text.replace(f"\x00{index}\x00", token)
    return text


def is_table_separator(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(markdown: str) -> str:
    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    index = 0
    in_code = False
    code: list[str] = []
    list_kind: str | None = None
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph = []

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            out.append(f"</{list_kind}>")
            list_kind = None

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if in_code:
            if stripped.startswith("```"):
                out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
                code = []
                in_code = False
            else:
                code.append(line)
            index += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            close_list()
            in_code = True
            index += 1
            continue

        if not stripped:
            flush_paragraph()
            close_list()
            index += 1
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            close_list()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            index += 1
            continue

        if stripped in ("---", "***", "___"):
            flush_paragraph()
            close_list()
            out.append("<hr>")
            index += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            close_list()
            quote: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip()[1:].lstrip())
                index += 1
            out.append("<blockquote>" + inline(" ".join(quote)) + "</blockquote>")
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph()
            close_list()
            alt = html.escape(image_match.group(1))
            src = html.escape(image_match.group(2), quote=True)
            out.append(
                f'<figure><img src="{src}" alt="{alt}">'
                f"<figcaption>{alt}</figcaption></figure>"
            )
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and is_table_separator(lines[index + 1]):
            flush_paragraph()
            close_list()
            header = split_row(stripped)
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_row(lines[index]))
                index += 1
            out.append("<table><thead><tr>")
            out.extend(f"<th>{inline(c)}</th>" for c in header)
            out.append("</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>")
                out.extend(f"<td>{inline(c)}</td>" for c in row)
                out.append("</tr>")
            out.append("</tbody></table>")
            continue

        ordered = re.match(r"^\d+\.\s+(.*)$", stripped)
        unordered = re.match(r"^[-*]\s+(.*)$", stripped)
        if ordered or unordered:
            flush_paragraph()
            kind = "ol" if ordered else "ul"
            if list_kind != kind:
                close_list()
                out.append(f"<{kind}>")
                list_kind = kind
            out.append(f"<li>{inline((ordered or unordered).group(1))}</li>")
            index += 1
            continue

        close_list()
        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    close_list()
    if in_code:
        out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
    return "\n".join(out)


def build_html(markdown_path: Path, title: str, subtitle: str) -> str:
    body = convert(markdown_path.read_text(encoding="utf-8"))
    # The first H1 is replaced by the cover title.
    body = re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.S)
    cover = f"""
<div class="cover">
  < div class = ”kicker ” > CTProA peer </ div >
  <div class="rule"></div>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">{html.escape(subtitle)}</div>
  <div class="meta">
    Software version: CTProWorkbenchZXZv1.1.4 < br >
    Applicable environment: Windows 10/11 Dragonfly 2025.1< br >
    Document dates: 2026-11-09
  </div>
  < div class =” notice ”’This handbook is not dependent on VS Code 、 Agent or the user of the programming environment. The evidence boundary for the greyscale category, the pore candidate and the mineral name must be kept in the text.</ div >
</div>
"""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body>{cover}{body}</body></html>
"""


def find_edge() -> Path:
    for candidate in EDGE_CANDIDATES:
        if candidate.is_file():
            return candidate
    found = shutil.which("msedge")
    if found:
        return Path(found)
    raise FileNotFoundError("Microsoft Edge not found")


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    edge = find_edge()
    with tempfile.TemporaryDirectory(prefix="ctpro_edge_") as profile:
        command = [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    if result.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(
            f"Edge PDF failed: rc={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--md", required=True)
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--subtitle", default="")
    args = parser.parse_args()

    md_path = Path(args.md).resolve()
    pdf_path = Path(args.pdf).resolve()
    html_path = md_path.with_suffix(".render.html")
    html_path.write_text(
        build_html(md_path, args.title, args.subtitle), encoding="utf-8"
    )
    try:
        render_pdf(html_path, pdf_path)
    finally:
        html_path.unlink(missing_ok=True)
    print(f"PDF={pdf_path}")
    print(f"BYTES={pdf_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
