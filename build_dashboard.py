"""Build the self-contained carer dashboard.

Reads results/summary.json (written by run_pipeline.py) and writes dashboard/index.html.
The output has no external dependencies and works offline.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent


def main():
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    template = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    # Escape "</" so no value can terminate the inline <script> block early.
    payload = json.dumps(summary, ensure_ascii=False).replace("</", "<\\/")
    html = template.replace("/*__DATA__*/null", payload)
    assert "/*__DATA__*/" not in html, "placeholder not replaced"
    out = ROOT / "dashboard" / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
