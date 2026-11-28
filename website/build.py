"""Build the static replay from measured, independently recounted numeric outputs."""

import base64
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
DIST = WEB / "dist"
METHODS = ["released", "masked-last", "unmasked-real", "stable"]
NAMES = ["Released call shape", "Mask + last position", "No mask + real token", "Mask + real token"]


def table(headers, rows, caption):
    head = "".join(f'<th scope="col">{html.escape(str(value))}</th>' for value in headers)
    body = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            tag = "th" if index == 0 else "td"
            scope = ' scope="row"' if index == 0 else ""
            cells.append(f"<{tag}{scope}>{html.escape(str(value))}</{tag}>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><caption>{html.escape(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main():
    summary = json.loads((ROOT / "results/summary.json").read_text())
    validation = json.loads((ROOT / "results/local-validation.json").read_text())
    sample = json.loads((ROOT / "results/sample-manifest.json").read_text())
    records = json.loads((ROOT / "results/scores.json").read_text())
    if validation["differences"] != 0 or summary["score_count"] != 4352:
        raise ValueError("A complete recounted result is required")
    DIST.mkdir(exist_ok=True)
    downloads = DIST / "downloads"
    downloads.mkdir(exist_ok=True)
    data = json.dumps({"sample": sample, "records": records, "summary": summary}, separators=(",", ":"), allow_nan=False) + "\n"
    (DIST / "data.json").write_text(data)
    data_hash = hashlib.sha256(data.encode()).hexdigest()[:12]
    app = (WEB / "app.js").read_text().replace("DATA_VERSION", data_hash)
    app_hash = hashlib.sha256(app.encode()).hexdigest()[:12]
    (DIST / "app.js").write_text(app)
    styles = (WEB / "style.css").read_text()
    title_font = base64.b64encode((WEB / "fonts/instrument-serif/instrument-serif-normal-400-latin.woff2").read_bytes()).decode("ascii")
    styles = styles.replace('url("fonts/instrument-serif/instrument-serif-normal-400-latin.woff2")', f'url("data:font/woff2;base64,{title_font}")')
    content = (WEB / "template.html").read_text().replace("/* STYLES */", styles).replace("<!-- EDITOR -->", (WEB / "editor.html").read_text()).replace("APP_VERSION", app_hash)
    selected = {row["id"]: row for row in sample["selected"]}
    first = [selected[key] for key in sample["schedules"]["hash"][:8]]
    width = max(row["length"] for row in first)
    ribbons = []
    for row in first:
        fraction = 100 * row["length"] / width
        ribbons.append(f'<div class="ribbon-row" style="--length:{fraction:.8f}%"><span>Row {row["id"]}</span><span class="ribbon-track"><span class="ribbon-fill"></span><span class="ribbon-cursor"></span></span><span class="token-count">{row["length"]}</span></div>')
    content = content.replace("<!-- HERO_RIBBONS -->", "".join(ribbons))
    primary = summary["primary"]
    before, after = primary["baseline"], primary["corrected"]
    reduction = 100 * (1 - after["mean"] / before["mean"]) if before["mean"] else 0
    headline = "The adapter met the fixed target." if primary["status"] == "passed" else "The fixed target was missed." if primary["status"] == "missed" else "The baseline was already stable."
    content = content.replace("<!-- RESULT_HEADLINE -->", headline)
    copy = f'In the documented BF16 replacement (right padding, GSM8K probe), mean absolute score drift changed from {before["mean"]:.6f} to {after["mean"]:.6f} against the singleton anchor. That is a {reduction:.2f}% reduction in this constructed batching experiment. Pooling the last real token without a mask also has zero observed drift on this side.'
    content = content.replace("<!-- PRIMARY_COPY -->", copy)
    panel = []
    for name, value, corrected in [("Released call shape", before, False), ("Mask + real token", after, True)]:
        panel.append(f'<div class="primary-row{" corrected" if corrected else ""}"><div class="primary-top"><span>{name}</span><strong class="primary-value">{value["mean"]:.6f}</strong></div><div class="primary-bar" aria-hidden="true"><span style="width:{100 * value["mean"]:.8f}%"></span></div><p class="quiet">{value["flips"]}/128 threshold flips · p95 drift {value["p95"]:.6f}</p></div>')
    content = content.replace("<!-- PRIMARY_CHART -->", "".join(panel))
    content = content.replace("<!-- PRIMARY_FOOT -->", '<p>Full 0–1 absolute-drift axis. Exact values remain visible when a bar is very small.</p><p>Fixed target: mean drift ≤0.01 and ≥90% reduction. 64 cases × two schedules.</p>')
    rows = []
    for group in summary["groups"]:
        name = NAMES[METHODS.index(group["method"])]
        rows.append([f'{group["probe"]} / {group["side"]} / {name}', group["n"], f'{group["mean"]:.8f}', f'{group["median"]:.8f}', f'{group["p95"]:.8f}', f'{group["max"]:.8f}', group["flips"]])
    content = content.replace("<!-- GROUP_TABLE -->", table(["Probe / padding / adapter", "Scheduled n", "Mean drift", "Median", "p95", "Max", "Flips"], rows, "All prespecified score-drift summaries, each against its own singleton probe anchor"))
    content = content.replace("<!-- RUN_COUNTS -->", f'{summary["forward_passes"]} actual backbone forwards, {summary["item_forwards"]} item evaluations and {summary["representations"]:,} saved vectors produced {summary["score_count"]:,} scores. Forward time was {summary["model_forward_seconds"]:.2f}s in one local run; this is not a serving-throughput comparison.')
    content = content.replace("<!-- VALIDATION_COPY -->", f'The independent checker recounted {validation["numeric_summaries"]} summary cells, all {validation["public_scores"]:,} public scores, ordered forward metadata, batch coverage and frozen hashes with zero differences. Local vector/probe parity checked {validation["local_vector_probe_parity"]["scores"]:,} scores.')
    if "<!-- " in content and any(token in content for token in ["<!-- HERO_", "<!-- PRIMARY_", "<!-- RESULT_", "<!-- GROUP_"]):
        raise ValueError("Unresolved measured-content marker")
    (DIST / "index.html").write_text(content)
    (DIST / ".nojekyll").write_text("")
    (DIST / "favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="4" fill="#f4f1ea"/><path d="M5 8h22M5 16h16M5 24h10" fill="none" stroke="#292b28" stroke-width="2"/><path d="M23 12v8M17 20v8" stroke="#974228" stroke-width="3"/></svg>')
    shutil.copytree(WEB / "fonts", DIST / "fonts", dirs_exist_ok=True)
    for name in ["PROTOCOL.md", "AMENDMENTS.md", "FINDINGS.md", "SOURCE_COVERAGE.md"]:
        shutil.copy2(ROOT / name, downloads / name)
    for name in ["summary.json", "local-validation.json", "sample-manifest.json", "forwards.json", "scores.json", "descriptive.json", "descriptive-validation-local.json"]:
        shutil.copy2(ROOT / "results" / name, downloads / name)
    figures = DIST / "figures"
    figures.mkdir(exist_ok=True)
    anchor_scores = {row["id"]: row["scores"]["gsm8k"] for row in records if row["method"] == "singleton"}
    dots = []
    for row in records:
        if row["side"] == "right" and row["method"] in ["released", "stable"]:
            color = "#974228" if row["method"] == "released" else "#536544"
            cx = 88 + 536 * anchor_scores[row["id"]]
            cy = 292 - 240 * row["scores"]["gsm8k"]
            if row["method"] == "stable":
                dots.append(f'<rect x="{cx-3:.5f}" y="{cy-3:.5f}" width="6" height="6" fill="{color}" opacity=".8"/>')
            else:
                dots.append(f'<circle cx="{cx:.5f}" cy="{cy:.5f}" r="3" fill="{color}" opacity=".8"/>')
    ticks = ''.join(f'<line x1="88" x2="624" y1="{292-240*v}" y2="{292-240*v}" stroke="#c8c9bc"/><text x="72" y="{297-240*v}" text-anchor="end">{v:g}</text><text x="{88+536*v}" y="318" text-anchor="middle">{v:g}</text>' for v in [0,.5,1])
    figure = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 405" role="img"><title>BF16 replacement: right-padding GSM8K probe scores against singleton anchors</title><desc>128 scheduled evaluations per adapter,64 repeated subjects. Rust circles show the released call shape; moss squares show mask plus real-token pooling. Invariance does not establish correctness.</desc><style>text{font:14px sans-serif;fill:#292b28}</style><rect width="680" height="405" fill="#f4f1ea"/><text x="88" y="24">Batched score</text>' + ticks + '<line x1="88" y1="292" x2="624" y2="52" stroke="#5b6058" stroke-dasharray="5 5"/>' + ''.join(dots) + '<text x="624" y="350" text-anchor="end">Singleton score</text><text x="88" y="380">Rust circles: released shape · Moss squares: mask + real token</text></svg>'
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "figures/primary-score-scatter.svg").write_text(figure)
    (figures / "primary-score-scatter.svg").write_text(figure)
    public_files = [ROOT / name for name in ["README.md", "PROTOCOL.md", "FINDINGS.md", "SOURCE_COVERAGE.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "QUALITY.md", "UI-SPEC.md", "freeze.json", "AMENDMENTS.md", "amendment-freeze.json", "requirements.txt", "requirements-check.txt"]]
    for directory, pattern in [("src", "*.py"), ("scripts", "*.py"), ("tests", "*.py"), ("results", "*.json"), ("website", "*.html"), ("website", "*.css"), ("website", "*.js"), ("website", "*.py")]:
        public_files.extend((ROOT / directory).glob(pattern))
    public_files.append(WEB / "UI-REVIEW.md")
    public_files.extend((WEB / "fonts").rglob("*"))
    public_files.extend((ROOT / "figures").glob("*.svg"))
    with zipfile.ZipFile(downloads / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(public_files)):
            if not path.is_file() or path == ROOT / "results/validation.json":
                continue
            relative = path.relative_to(ROOT)
            assert not set(relative.parts) & {"qa", "source", "papers", "analysis", "dist", ".venv", "__pycache__"}
            entry = zipfile.ZipInfo(str(relative), (2026, 11, 28, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    print(f'Built all 64 cases, {len(records):,} representations and {len(rows)} summaries; primary {primary["status"]}')


if __name__ == "__main__":
    main()
