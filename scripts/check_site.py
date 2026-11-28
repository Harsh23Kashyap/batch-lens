"""Check the saved-data site and exported source boundary without model access."""

import hashlib
import json
import zipfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website/dist"
summary = json.loads((ROOT / "results/summary.json").read_text())
data = json.loads((WEB / "data.json").read_text())
assert data["summary"] == summary
assert data["records"] == json.loads((ROOT / "results/scores.json").read_text())
assert len(data["sample"]["selected"]) == 64 and len(data["records"]) == 1088
run = json.loads((ROOT / "results/run-manifest.json").read_text())
for name, digest in run["files"].items():
    assert hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest() == digest, name
assert summary["environment"]["dtype"] == "bfloat16"


def inspect(value):
    if isinstance(value, dict):
        assert not set(value) & {"prompt", "question", "reasoning", "completion", "tokens", "label", "answer"}
        for item in value.values():
            inspect(item)
    elif isinstance(value, list):
        for item in value:
            inspect(item)


inspect(data)
page = (WEB / "index.html").read_text()


class Page(HTMLParser):
    ids = []

    def handle_starttag(self, tag, attrs):
        item = dict(attrs)
        if "id" in item:
            self.ids.append(item["id"])


parsed = Page()
parsed.feed(page)
assert parsed.ids.count("ui-page-styles") == 1
assert len(parsed.ids) == len(set(parsed.ids))
assert "0.088271" in page and "BF16" in page and "FP16 numerical failure" in page
assert 'querySelector("head > style")' not in page
assert 'id="scatter"' in page and 'aria-label="Batch scores against singleton scores"' in page
assert 'id="editor-area"' in page and 'aria-describedby="editor-help"' in page
assert 'if (e.key === "Tab" && !e.shiftKey)' in page
assert not any(token in page for token in ["<!-- PRIMARY_", "<!-- RESULT_", "<!-- HERO_", "APP_VERSION"])
assert "DATA_VERSION" not in (WEB / "app.js").read_text()
with zipfile.ZipFile(WEB / "downloads/source.zip") as archive:
    names = archive.namelist()
    assert len(names) == len(set(names))
    assert {"PROTOCOL.md", "AMENDMENTS.md", "freeze.json", "amendment-freeze.json", "results/local-validation.json"} <= set(names)
    for name in names:
        path = Path(name)
        assert not path.is_absolute() and ".." not in path.parts
        assert not set(path.parts) & {"source", "analysis", "papers", "qa", ".venv", ".git", "__pycache__"}
        assert path.suffix not in {".pt", ".npz", ".safetensors", ".pdf"}
        assert name != "results/validation.json"
print(f'Site and source boundary:64cases,1088representations,{len(names)}allowlisted ZIP members, no raw text/weights/vectors')
