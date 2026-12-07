"""Build PDFs from the Markdown files in report/ (default: report.md -> report.pdf).

Markdown -> styled HTML (python-markdown) -> PDF (headless Chrome or Edge print).
Re-run after editing:

    python report/build_pdf.py                                # report.pdf
    python report/build_pdf.py report/presentation_script.md  # presentation_script.pdf

Script conventions: a paragraph starting with **NAME:** is a speaker line, a blockquote
starting with **SHOW** is an on-screen cue, *[text in brackets]* is a stage direction,
and an image whose alt text is "thumb" is drawn as a small thumbnail.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]

CSS = """
@page { size: Letter; margin: 0.9in 0.95in 0.9in 0.95in;
        @bottom-center { content: counter(page); font: 9pt "Segoe UI", sans-serif; color: #6b6a66; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Cambria, "Times New Roman", serif; font-size: 10.5pt; line-height: 1.45;
       font-variant-numeric: lining-nums;
       color: #1a1a19; margin: 0; }
h1, h2, h3 { font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #0b0b0b; line-height: 1.2;
             break-after: avoid; }
h1 { font-size: 20pt; font-weight: 600; margin: 0 0 6pt; }
h2 { font-size: 14pt; font-weight: 600; margin: 20pt 0 6pt; padding-bottom: 3pt;
     border-bottom: 1px solid #d6d5d0; }
h3 { font-size: 11.5pt; font-weight: 600; margin: 14pt 0 4pt; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }
.byline { text-align: left; color: #52514e; margin-bottom: 10pt; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; border-left: 3px solid #2a78d6; background: #f3f6fb;
             color: #2b2b2a; }
blockquote p { margin: 0 0 4pt; text-align: left; }
blockquote p:last-child { margin-bottom: 0; }
blockquote.draft { border-left-color: #eb6834; background: #fdf3ee; font-size: 9.5pt; }
ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
li { margin-bottom: 3pt; }
li p { margin-bottom: 3pt; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt; background: #f2f1ee;
       padding: 0 2pt; border-radius: 2px; }
pre { background: #f2f1ee; padding: 6pt 9pt; border-radius: 3px; font-size: 9pt; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; margin: 6pt auto 10pt; font-size: 8.4pt; line-height: 1.3;
        break-inside: avoid; font-family: "Segoe UI", Calibri, Arial, sans-serif; }
th, td { padding: 3pt 5pt; border-bottom: 1px solid #e4e3df; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #8a8985; font-weight: 600; }
tr:last-child td { border-bottom: 1.5px solid #8a8985; }
td:not(:first-child) { white-space: nowrap; }
p:has(+ table), p:has(+ figure) { break-after: avoid; }
table:has(+ p > em:only-child) { break-after: avoid; }
table + p:has(> em:only-child) { break-before: avoid; font-size: 9pt; color: #52514e; }
figure { margin: 10pt 0 10pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 3.6in; }
figure.wide img { max-height: none; }
figcaption { font-size: 9pt; color: #52514e; text-align: left; margin-top: 3pt; line-height: 1.35; }
hr { border: none; border-top: 1px solid #d6d5d0; margin: 10pt 0; }
strong { font-weight: 700; }
/* presentation script */
p.line { text-align: left; margin: 0 0 6pt; padding: 1pt 0 1pt 9pt; border-left: 3px solid #8a8985; }
p.line .who { display: inline-block; min-width: 58pt; font: 600 8.5pt "Segoe UI", Arial, sans-serif;
              letter-spacing: 0.04em; color: #0b0b0b; }
p.who-avery { border-left-color: #2a78d6; }
p.who-illango { border-left-color: #eb6834; }
p.who-sivan { border-left-color: #1baf7a; }
blockquote.cue { border-left: 3px solid #52514e; background: #f2f1ee; font-family: "Segoe UI", Arial, sans-serif;
                 font-size: 9pt; break-inside: avoid; }
blockquote.cue p { margin-bottom: 2pt; }
blockquote.cue figure { margin: 4pt 0 0; text-align: left; }
img.thumb { max-height: 1.55in !important; max-width: 60% !important; border: 1px solid #d6d5d0; }
.cue-inline { font-family: "Segoe UI", Arial, sans-serif; font-size: 8.5pt; color: #6b6a66; font-style: normal; }
h3 + blockquote { break-before: avoid; }
"""


def to_html(md_text: str) -> str:
    body = markdown.markdown(md_text, extensions=["tables", "sane_lists"], output_format="html5")
    # image paragraph + following italic "Figure N." paragraph -> <figure> with <figcaption>
    body = re.sub(
        r'<p>(<img [^>]+>)</p>\s*<p><em>(Figure \d+\..*?)</em></p>',
        lambda m: f'<figure class="{"wide" if "examples_" in m.group(1) or "recommend_" in m.group(1) else ""}">'
                  f'{m.group(1)}<figcaption>{m.group(2)}</figcaption></figure>',
        body, flags=re.S)
    body = re.sub(r'<p>(<img [^>]+>)</p>', r'<figure>\1</figure>', body)
    # byline right under the title, draft notice styling
    body = re.sub(r'(</h1>\s*)<p>', r'\1<p class="byline">', body, count=1)
    body = body.replace("<blockquote>\n<p><strong>DRAFT.", '<blockquote class="draft">\n<p><strong>DRAFT.', 1)
    # presentation-script conventions (no effect on the report)
    body = re.sub(r"<p><strong>([A-Z][A-Z ]+):</strong>\s*",
                  lambda m: f'<p class="line who-{m.group(1).split()[0].lower()}"><span class="who">{m.group(1)}</span>',
                  body)
    body = body.replace("<blockquote>\n<p><strong>SHOW", '<blockquote class="cue">\n<p><strong>SHOW')
    body = re.sub(r"<em>\[(.*?)\]</em>", r'<span class="cue-inline">[\1]</span>', body, flags=re.S)
    body = body.replace('alt="thumb"', 'alt="" class="thumb"')
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def find_browser():
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("Chrome/Edge not found; open report/report.html in a browser and print to PDF instead.")


def build(src: Path):
    html, pdf = src.with_suffix(".html"), src.with_suffix(".pdf")
    html.write_text(to_html(src.read_text(encoding="utf-8")), encoding="utf-8")
    cmd = [find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
           "--allow-file-access-from-files", f"--print-to-pdf={pdf}", html.as_uri()]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print(f"wrote {pdf}")


def main():
    for src in [Path(a).resolve() for a in sys.argv[1:]] or [HERE / "report.md"]:
        build(src)


if __name__ == "__main__":
    main()
