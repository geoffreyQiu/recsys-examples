"""Render the project results Markdown with its relative images and portable PDF links."""
import argparse
import logging
from posixpath import normpath
from pathlib import Path
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import markdown
from weasyprint import CSS, HTML

REMOTE = ("https://github.com/geoffreyQiu/recsys-examples/blob/"
          "hstu-kv-rdma-poc/examples/hstu-poc/")

CSS_TEXT = """
@page {
  size: A4 landscape;
  margin: 13mm 16mm 13mm;
  @top-right { content: "HSTU  /  REMOTE HISTORY KV"; color: #697f88;
               font: 7pt "DejaVu Sans"; letter-spacing: .65pt; }
  @bottom-right { content: counter(page); color: #577480; font: 8pt "DejaVu Sans"; }
}
body { font: 10pt/1.42 "DejaVu Sans",sans-serif; color: #172f3b; margin: 0; }
h1, h2, h3 { color: #153e50; line-height: 1.16; margin: .65em 0 .33em; break-after: avoid; }
h1 { font-size: 22pt; } h2 { font-size: 16pt; } h3 { font-size: 13pt; }
section { break-before: page; } section:first-child { break-before: auto; }
section > :first-child { margin-top: 0; }
a { color: #166584; text-decoration: none; }
p { margin: .48em 0; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; line-height: 1.33;
        margin: .7em 0; }
th, td { text-align: left; padding: 4pt 6pt; vertical-align: top; border-bottom: .5pt solid #cfdbde; }
th { color: #123d4b; background: #e9f0f2; font-weight: bold; }
tr { break-inside: avoid; }
img { display: block; width: auto; height: auto; max-width: 99%; max-height: 115mm; margin: 1mm auto; }
img[src$="candidates-m-b4.png"] { max-width: 92%; max-height: 72mm; }
img[src$="cost-per-user.png"] { max-height: 60mm; }
img[src$="breakeven.png"] { max-height: 65mm; }
img[src$="best-impl.png"] { max-height: 131mm; }
img[src$="fastest-of-three.png"] { max-height: 131mm; }
img[src$="m-b4-speed.png"] { max-height: 114mm; }
"""


def render(project, remote):
    src = project / "docs/results.md"
    body = ElementTree.Element("main")
    for section in src.read_text().split("\n---\n"):
        fragment = markdown.markdown(section, extensions=["tables", "fenced_code", "sane_lists", "toc"])
        body.append(ElementTree.fromstring("<section>" + fragment + "</section>"))
    # Keep Markdown paths checkout-relative. External PDF links should also work
    # on a colleague's machine, independently of where this PDF was generated.
    for node in body.iter("a"):
        target = urlsplit(node.attrib["href"])
        if target.scheme or not target.path:
            continue
        normalized = (Path("docs") / target.path).as_posix()
        normalized = normpath(normalized)
        if normalized == ".." or normalized.startswith("../") or normalized.startswith("/"):
            raise ValueError(f"File link outside the POC: {target.path}")
        url = remote.rstrip("/") + "/" + quote(normalized)
        if target.fragment:
            url += "#" + target.fragment
        node.set("href", url)
    for node in body.iter("img"):
        if not (src.parent / node.attrib["src"]).is_file():
            raise FileNotFoundError(node.attrib["src"])
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<title>Remote history KV for HSTU inference</title></head><body>'
            + ElementTree.tostring(body, encoding="unicode", method="html") + "</body></html>")
    document = HTML(string=html, base_url=src.parent.as_uri() + "/").render(stylesheets=[CSS(string=CSS_TEXT)])
    if len(document.pages) != len(body):
        raise ValueError(f"Expected one page per section ({len(body)}); rendered {len(document.pages)}")
    dst = src.with_suffix(".pdf")
    document.write_pdf(dst)
    print(f"{dst} ({len(document.pages)} pages)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--remote", default=REMOTE, help="Git browser URL for the root of the POC")
    args = parser.parse_args()
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    render(args.project.resolve(), args.remote)
