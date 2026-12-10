"""Offline checks for the files served by PhotoHandler."""

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit

import pytest


WEB = Path(__file__).resolve().parents[1] / "photosearch" / "web"
STATIC_ROUTES = {"/app.js", "/manifest.webmanifest", "/icon.svg"}
HTML_FILES = ("index.html", "login.html", "picker.html")
REQUIRED_FILES = {*HTML_FILES, *(route.removeprefix("/") for route in STATIC_ROUTES)}
IMPORT = re.compile(
    r"""\b(?:from\s*|import\s*(?:\(\s*)?)['"]((?:https?://|//|\.{0,2}/)[^'"\s]+)['"]""",
    re.IGNORECASE,
)
CSS_REFERENCE = re.compile(
    r"""(?:@import\s*|url\(\s*)['"]?((?:https?://|//)[^'"\s;)]+)""",
    re.IGNORECASE,
)
SCRIPT_REFERENCE = re.compile(
    r"""(?:\.(?:src|href)\s*=|setAttribute\(\s*['"](?:src|href)['"]\s*,)\s*['"]((?:https?://|//)[^'"]+)['"]""",
    re.IGNORECASE,
)


class WebResources(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.references = []
        self.module_sources = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.references.extend(
            value for name, value in attrs if name in {"src", "href", "action", "poster"} and value
        )
        if tag == "script" and attributes.get("type") == "module":
            self.module_sources.append(attributes.get("src"))

    handle_startendtag = handle_starttag


def assert_local(reference):
    parsed = urlsplit(reference)
    assert not parsed.scheme and not parsed.netloc, reference


def test_required_static_files():
    assert all((WEB / name).is_file() for name in REQUIRED_FILES)
    assert WebResources(WEB / "index.html").module_sources == ["/app.js"]


def test_html_references_exist_and_are_served():
    for name in HTML_FILES:
        for reference in WebResources(WEB / name).references:
            assert_local(reference)
            path = urlsplit(reference).path
            if path in {"", "/"}:
                continue
            route = "/" + path.lstrip("/")
            assert route in STATIC_ROUTES, reference
            assert (WEB / route.removeprefix("/")).is_file()


def test_manifest_references_exist_and_are_served():
    manifest = json.loads((WEB / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["start_url"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["icons"]
    for icon in manifest["icons"]:
        assert_local(icon["src"])
        assert icon["src"] in STATIC_ROUTES
        assert (WEB / icon["src"].removeprefix("/")).is_file()


def test_no_external_styles_or_script_resources():
    for path in WEB.rglob("*"):
        if path.suffix not in {".html", ".css", ".js", ".mjs"}:
            continue
        content = path.read_text(encoding="utf-8")
        if path.suffix in {".html", ".css"}:
            assert not re.search(r"@font-face\b", content, re.IGNORECASE), path
        imports = IMPORT.findall(content) if path.suffix in {".js", ".mjs"} else []
        for reference in (*CSS_REFERENCE.findall(content), *SCRIPT_REFERENCE.findall(content), *imports):
            assert_local(reference)
            assert "/" + reference.removeprefix("./").lstrip("/") in STATIC_ROUTES, reference
        if path.suffix in {".js", ".mjs"}:
            assert not re.search(r"""\bfetch\(\s*['"](?:https?://|//)""", content, re.IGNORECASE), path


def test_javascript_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node が利用できません")
    scripts = sorted([*WEB.rglob("*.js"), *WEB.rglob("*.mjs")])
    assert scripts
    for script in scripts:
        result = subprocess.run(
            [node, "--input-type=module", "--check"],
            input=script.read_text(encoding="utf-8"), text=True, capture_output=True, check=False,
        )
        assert result.returncode == 0, f"{script.name}: {result.stderr}"


def paper_palette(name):
    content = (WEB / name).read_text(encoding="utf-8")
    variables = re.findall(
        r"--([\w-]+):\s*light-dark\((#[0-9a-f]{6}),\s*(#[0-9a-f]{6})\);", content,
    )
    return {variable: (light, dark) for variable, light, dark in variables}


def luminance(color):
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
              for value in channels]
    return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def contrast(first, second):
    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_album_palette_contrast(theme):
    palette = paper_palette("index.html")
    login = paper_palette("login.html")
    required = {"paper", "surface", "ink", "line", "accent"}
    assert required | {"muted", "band"} <= palette.keys()
    assert all(palette[key][theme] == login[key][theme] for key in required)
    for foreground in ("ink", "muted", "accent"):
        for background in ("paper", "surface", "band"):
            ratio = contrast(palette[foreground][theme], palette[background][theme])
            # The accent only draws outlines over the tray band.
            minimum = 3 if (foreground, background) == ("accent", "band") else 4.5
            assert ratio >= minimum, (foreground, background, ratio)


def test_album_narrow_layout():
    content = (WEB / "index.html").read_text(encoding="utf-8")
    narrow = re.search(r"@media \(max-width: 38rem\) \{(.*?)^\}", content, re.M | re.S)[1]
    assert re.search(r"\.gallery, \.gallery\.justified\s*\{[^}]*repeat\(2, minmax\(0, 1fr\)\)", narrow)
    assert re.search(r"\.album-heading\s*\{[^}]*flex-wrap: wrap", content)
    assert re.search(r"\.tray\s*\{[^}]*position: fixed;[^}]*inset: auto 0 0", content)
    assert re.search(r"main\s*\{[^}]*padding-bottom: calc\(var\(--tray-height\)", content)


def test_album_results_and_model_comparison():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node が利用できません")
    harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function node(tag) {
  return {
    tag, children: [], dataset: {}, style: {setProperty() {}},
    classList: {toggle() {}},
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    addEventListener() {}, setAttribute() {}, querySelectorAll() { return []; }
  };
}
const nodes = new Map();
function getElementById(id) {
  if (!nodes.has(id)) nodes.set(id, node(id));
  return nodes.get(id);
}
for (const source of ['drive', 'photos']) {
  getElementById(source + '-link').content = {firstElementChild: {cloneNode: () => node('a')}};
}
getElementById('export-form').elements = {namedItem: node};
const stored = new Map([['photosearch.result-order', '"album"']]);
const document = {
  body: node('body'), documentElement: node('html'), getElementById,
  createElement: node, querySelector: node, addEventListener() {}
};
const context = vm.createContext({
  assert, document, URL, Option: class { constructor(text, value) { this.text = text; this.value = value; } },
  localStorage: {getItem: key => stored.get(key), setItem: (key, value) => stored.set(key, value)},
  matchMedia: () => ({addEventListener() {}}),
  getComputedStyle: () => ({backgroundColor: '#f1ece1'}),
  ResizeObserver: class { observe() {} }
});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
vm.runInContext(`
const makeRow = (rank, id, source, location, taken_at, folder_id) =>
  ({rank, id, source, location, taken_at, folder_id, score: 0.95, thumbnail: '/thumbs/abc.jpg'});
const rows = [
  makeRow(6, 'drive:b', 'drive', '別フォルダ/b.jpg', '2026-12-11T07:45:00Z'),
  makeRow(4, 'folder:c', 'folder', '旅行/c.jpg', '2026-12-11', 'other'),
  makeRow(2, 'drive:a', 'drive', 'a.jpg', '2026-12-11T08:10:00Z'),
  makeRow(5, 'photos:a', 'photos', 'a.jpg', null),
  makeRow(3, 'folder:b', 'folder', '旅行/sub/b.jpg', '2026-12-11T10:30:00+09:00', 'trip'),
  makeRow(1, 'folder:a', 'folder', '旅行/a.jpg', '2026:12:11 09:15:00', 'trip'),
  makeRow(7, 'folder:d', 'folder', '旅行/d.jpg', '2026:12:12 09:15:00', 'trip'),
  makeRow(8, 'folder:e', 'folder', 'e.jpg', undefined)
];
view = {kind: 'search', keys: ['clipstral'], text: '海', columns: [{model: 'clipstral', rows}]};
const column = () => $('results').children[0];
const rankText = gallery => Array.from(gallery.children, card => card.children[1].children[0].children[0].textContent);
renderResults();
const albums = Array.from(column().children).slice(1);
assert.deepEqual(albums.map(album => album.children[0].children.map(node => node.textContent).join('　')), [
  '旅行　2026.12.11 ・ 2 枚 ・ 最高 1 位',
  'Google ドライブ　2026.12.11 ・ 2 枚 ・ 最高 2 位',
  '旅行　2026.12.11 ・ 1 枚 ・ 最高 4 位',
  'Google フォト　撮影日なし ・ 1 枚 ・ 最高 5 位',
  '旅行　2026.12.12 ・ 1 枚 ・ 最高 7 位',
  'フォルダ　撮影日なし ・ 1 枚 ・ 最高 8 位'
]);
assert.deepEqual(albums.map(album => rankText(album.children[1])), [
  ['1 位', '3 位'], ['2 位', '6 位'], ['4 位'], ['5 位'], ['7 位'], ['8 位']
]);
assert.equal(albums[0].children[1].children[0].className, 'first-place');
assert.equal(albums[0].children[1].children[0].children[1].children[0].children[1].textContent, '09:15');
assert.deepEqual(visibleColumns[0].map(entry => entry.row.rank), [1, 3, 2, 6, 4, 5, 7, 8]);

$('result-order').value = 'rank';
$('result-order').onchange();
const ranks = ['1 位', '2 位', '3 位', '4 位', '5 位', '6 位', '7 位', '8 位'];
assert.equal(storageRead('result-order'), 'rank');
assert.deepEqual(rankText(column().children[1]), ranks);

$('result-order').value = 'album';
$('result-order').onchange();
view.keys.push('gemma');
view.columns.push({model: 'gemma', rows: rows.slice().reverse()});
renderResults();
assert.equal($('result-order').disabled, true);
assert.equal($('result-order').value, 'rank');
assert.equal(storageRead('result-order'), 'album');
for (const column of $('results').children) {
  assert.equal(column.children.length, 2);
  assert.equal(column.children[1].className, 'gallery');
  assert.deepEqual(rankText(column.children[1]), ranks);
}

view.kind = 'similar';
view.origin = {row: rows[5]};
view.keys.pop();
view.columns.pop();
renderResults();
assert.equal($('result-order').disabled, false);
assert.equal($('result-order').value, 'album');
assert.equal($('similar-bar').hidden, false);
assert.equal($('similar-origin').src, '/thumbs/abc.jpg');
assert.equal(column().children[1].className, 'album');
`, context);
"""
    result = subprocess.run(
        [node, "--input-type=commonjs", "-", str(WEB / "app.js")],
        input=harness, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
