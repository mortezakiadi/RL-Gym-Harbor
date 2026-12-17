"""Turns a captured terminal session (plain text) into a terminal-window PNG.

Used for every screenshot in docs/screenshots/. The text is the real output of
the commands, captured with `cmd > file 2>&1` during the lab run. This script:
  1. masks AWS account IDs, ARNs and EKS endpoint IDs (never published)
  2. highlights the lines that matter (regexes given with --hl)
  3. draws it as a dark terminal window and screenshots it with headless Chrome

Usage:
  python tools/render_terminal.py capture.txt out.png --title "kubectl ..." --hl "Complete" --hl "gvisor"
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import tempfile

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MASKS = [
    (re.compile(r"arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:[^\s\"',}]+"), "arn:aws:<masked>"),
    (re.compile(r"\b\d{12}\b"), "<account-id>"),
    (re.compile(r"\b[A-F0-9]{32}\b"), "<endpoint-id>"),
]


def mask(text):
    for rx, rep in MASKS:
        text = rx.sub(rep, text)
    return text


def render(src, out, title, highlights, width):
    raw = mask(open(src).read().rstrip("\n"))
    hls = [re.compile(h) for h in highlights]
    rows = []
    for line in raw.splitlines():
        cls = "cmd" if line.startswith("$ ") else ""
        if any(h.search(line) for h in hls):
            cls += " hl"
        rows.append(f'<div class="l {cls}">{html.escape(line) or "&nbsp;"}</div>')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#e9edf2;font-family:Menlo,Monaco,monospace}}
.win{{margin:18px;border-radius:10px;overflow:hidden;box-shadow:0 8px 28px rgba(0,0,0,.28);background:#1e2127;display:inline-block;min-width:{width - 60}px}}
.bar{{background:#32363e;padding:9px 12px;display:flex;align-items:center;gap:8px}}
.dot{{width:12px;height:12px;border-radius:50%}}
.t{{color:#c8ccd4;font-size:13px;margin-left:10px;font-family:-apple-system,Helvetica,sans-serif}}
.body{{padding:12px 16px 16px;font-size:13px;line-height:1.45;color:#d7dae0;white-space:pre}}
.cmd{{color:#98c379;font-weight:bold}}
.hl{{background:rgba(229,192,123,.20);border-left:3px solid #e5c07b;margin-left:-8px;padding-left:5px;color:#fff}}
</style></head><body><div class="win"><div class="bar">
<span class="dot" style="background:#ff5f56"></span><span class="dot" style="background:#ffbd2e"></span>
<span class="dot" style="background:#27c93f"></span><span class="t">{html.escape(title)}</span></div>
<div class="body">{''.join(rows)}</div></div></body></html>"""
    tmp = tempfile.mkdtemp()
    page_path = os.path.join(tmp, "p.html")
    open(page_path, "w").write(page)
    height = 90 + 19 * (len(rows) + 2)
    prof = os.path.join(tmp, "profile")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}",
                    "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={width},{height}",
                    f"--screenshot={os.path.abspath(out)}", "--virtual-time-budget=3000",
                    "file://" + page_path], check=True, capture_output=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--title", default="terminal")
    ap.add_argument("--hl", action="append", default=[])
    ap.add_argument("--width", type=int, default=1200)
    a = ap.parse_args()
    render(a.src, a.out, a.title, a.hl, a.width)
