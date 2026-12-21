"""Static asset serving regression: correct bytes, and not twice.

The labeler UI's files (index.html plus ~340KB of labeler.js and its helpers)
used to be read from disk and sent in full on every request. They are now cached
against the file's mtime and served with an ETag, so a browser that already has
the current version gets a 304 with no body — while still asking every time, so
a deploy is never missed.

Run: python scripts/test_static_assets.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#Stubs whatever of the CV and Google stacks is not installed, and gives
#tomcat.main a session secret. Must come before any tomcat import.
import _test_support  # noqa: F401

from aiohttp.test_utils import make_mocked_request

from tomcat import main as tomcat_main

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


def request(path: str = "/asset.js", **headers):
    return make_mocked_request("GET", path, headers=headers)


def main() -> int:
    workdir = Path(tempfile.mkdtemp(prefix="tomcat-assets-"))
    os.chdir(workdir)
    asset = workdir / "asset.js"

    def write(text: str) -> None:
        #newline="" so the CRLFs written here reach the file unchanged, matching
        #how labeler.js is actually stored.
        with asset.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)

    write("console.log('v1');\r\nconsole.log('two');\r\n")

    handler = tomcat_main._static_asset_route("asset.js", "application/javascript")
    missing = tomcat_main._static_asset_route(
        "gone.js", "application/javascript", missing_text="gone.js not found"
    )

    print("=" * 70)
    print("static asset serving regression tests")
    print("=" * 70)

    print("\n[1] a first request gets the file")
    resp = asyncio.run(handler(request()))
    check("status", 200, resp.status)
    #Read in text mode, so CRLF in the file goes out as LF, as it always has.
    check("newlines translated", b"console.log('v1');\nconsole.log('two');\n", resp.body)
    check("content type", "application/javascript; charset=utf-8",
          resp.headers["Content-Type"])
    check("revalidates every time", "no-cache", resp.headers["Cache-Control"])
    check("carries an ETag", True, resp.headers["ETag"].startswith('"'))
    check("omits Vary header", False, "Vary" in resp.headers)
    check("omits Access-Control-Allow-Credentials", False, "Access-Control-Allow-Credentials" in resp.headers)
    etag = resp.headers["ETag"]
    short_hash = etag.strip('"')[:12]

    print("\n[1b] versioned ?v=<hash> is immutable and omits CORS/Vary headers")
    resp_v = asyncio.run(
        handler(request(f"/asset.js?v={short_hash}", Origin="https://ui.catsofuta.org"))
    )
    check("versioned status", 200, resp_v.status)
    check("versioned immutable cache-control", "public, max-age=31536000, immutable", resp_v.headers["Cache-Control"])
    check("versioned carries ETag", etag, resp_v.headers["ETag"])
    check("versioned omits Vary", False, "Vary" in resp_v.headers)
    check("versioned omits ACAO", False, "Access-Control-Allow-Origin" in resp_v.headers)
    check("versioned omits ACAC", False, "Access-Control-Allow-Credentials" in resp_v.headers)
    resp_v_304 = asyncio.run(
        handler(request(f"/asset.js?v={short_hash}", **{"If-None-Match": etag}))
    )
    check("versioned 304 on matching ETag", 304, resp_v_304.status)
    check("versioned 304 keeps immutable cache-control", "public, max-age=31536000, immutable", resp_v_304.headers["Cache-Control"])
    check("versioned 304 omits Vary", False, "Vary" in resp_v_304.headers)

    print("\n[1c] stale or empty ?v= falls back to no-cache with 304 support")
    for stale_path in ("/asset.js?v=000000000000", "/asset.js?v="):
        resp_stale = asyncio.run(handler(request(stale_path, Origin="https://ui.catsofuta.org")))
        check(f"{stale_path} status", 200, resp_stale.status)
        check(f"{stale_path} no-cache", "no-cache", resp_stale.headers["Cache-Control"])
        check(f"{stale_path} omits Vary", False, "Vary" in resp_stale.headers)
        resp_stale_304 = asyncio.run(handler(request(stale_path, **{"If-None-Match": etag})))
        check(f"{stale_path} 304 on matching ETag", 304, resp_stale_304.status)
        check(f"{stale_path} 304 no-cache", "no-cache", resp_stale_304.headers["Cache-Control"])

    print("\n[2] a client that already has it gets no body")
    resp = asyncio.run(handler(request(**{"If-None-Match": etag})))
    check("not modified", 304, resp.status)
    check("no body", b"", resp.body or b"")
    check("same ETag returned", etag, resp.headers["ETag"])

    print("\n[3] a stale or absent ETag gets the file")
    for label, headers in [
        ("no header", {}),
        ("different etag", {"If-None-Match": '"0000"'}),
        ("empty header", {"If-None-Match": ""}),
    ]:
        resp = asyncio.run(handler(request(**headers)))
        check(label, 200, resp.status)

    print("\n[4] the forms a browser actually sends")
    resp = asyncio.run(handler(request(**{"If-None-Match": f"W/{etag}"})))
    check("weak validator matches", 304, resp.status)
    resp = asyncio.run(handler(request(**{"If-None-Match": f'"0000", {etag}'})))
    check("one of several matches", 304, resp.status)
    resp = asyncio.run(handler(request(**{"If-None-Match": "*"})))
    check("a wildcard matches", 304, resp.status)

    print("\n[5] editing the file changes the ETag")
    #Same length, so the change has to be caught by mtime rather than size.
    os.utime(asset, (0, 0))
    write("console.log('v2');\r\nconsole.log('two');\r\n")
    resp = asyncio.run(handler(request(**{"If-None-Match": etag})))
    check("old ETag no longer matches", 200, resp.status)
    check("new bytes served", b"console.log('v2');\nconsole.log('two');\n", resp.body)
    new_etag = resp.headers["ETag"]
    check("ETag changed", True, new_etag != etag)
    resp = asyncio.run(handler(request(**{"If-None-Match": new_etag})))
    check("new ETag matches", 304, resp.status)

    print("\n[6] the file is read from disk only when it changes")
    import builtins
    reads = {"count": 0}
    original = builtins.open

    def counting_open(*args, **kwargs):
        if args and str(args[0]).endswith("asset.js"):
            reads["count"] += 1
        return original(*args, **kwargs)

    builtins.open = counting_open
    try:
        for _ in range(5):
            asyncio.run(handler(request()))
        check("no re-reads while unchanged", 0, reads["count"])
        os.utime(asset, (1, 1))
        asyncio.run(handler(request()))
        check("one read after a change", 1, reads["count"])
    finally:
        builtins.open = original

    print("\n[7] a missing file is a 404 with its own message")
    resp = asyncio.run(missing(request("/gone.js")))
    check("status", 404, resp.status)
    check("message", "gone.js not found", resp.text)

    print("\n[8] the prefix is part of what is served")
    handler_with_prefix = tomcat_main._static_asset_route(
        "asset.js", "application/javascript", prefix=b"/*flags*/\n"
    )
    resp = asyncio.run(handler_with_prefix(request()))
    check("prefix leads the body", True, resp.body.startswith(b"/*flags*/\n"))

    print("\n[9] repo labeler-base.css is served and index.html lazy-loads labeler assets")
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)
    base_css_handler = tomcat_main._static_asset_route("labeler-base.css", "text/css")
    resp = asyncio.run(base_css_handler(request("/labeler-base.css")))
    check("labeler-base.css status", 200, resp.status)
    check("labeler-base.css content type", "text/css; charset=utf-8", resp.headers["Content-Type"])
    check("labeler-base.css has ETag", True, resp.headers["ETag"].startswith('"'))
    check("labeler-base.css has labeler rules", True, b"#labeler-container" in resp.body)
    resp_304 = asyncio.run(
        base_css_handler(request("/labeler-base.css", **{"If-None-Match": resp.headers["ETag"]}))
    )
    check("labeler-base.css 304 on matching ETag", 304, resp_304.status)

    index_html = (repo_root / "index.html").read_text(encoding="utf-8")
    check("index.html omits inline labeler CSS", False, "/* Image Labeler Dark Theme */" in index_html)
    check("index.html omits blocking labeler-theme.css link", False, '<link rel="stylesheet" href="labeler-theme.css' in index_html)
    check("index.html omits blocking labeler-api.js script", False, '<script src="labeler-api.js' in index_html)
    check("index.html omits blocking labeler-save-queue.js script", False, '<script src="labeler-save-queue.js' in index_html)
    check("index.html omits blocking labeler.js script", False, '<script src="labeler.js' in index_html)
    os.chdir(workdir)
    print("\n[9] index HTML stamps local CSS and JS references with content hashes")
    style = workdir / "style.css"
    style.write_text("body { color: #414B3B; }\n", encoding="utf-8")
    index_file = workdir / "index.html"
    index_file.write_text(
        '<!DOCTYPE html><html><head>\n'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">\n'
        '<link rel="stylesheet" href="style.css?v=manual">\n'
        '<script type="module">import "https://cdn.jsdelivr.net/npm/pkg/+esm";</script>\n'
        '</head><body>\n'
        '<a href="/about">About</a>\n'
        '<script src="asset.js"></script>\n'
        '<script src="missing-later.js"></script>\n'
        '</body></html>\n',
        encoding="utf-8",
    )
    index_handler = tomcat_main._stamped_html_route(
        "index.html",
        asset_prefixes={"asset.js": b"/*flags*/\n"},
        missing_text="index.html not found",
    )
    _, style_etag = tomcat_main._static_asset("style.css")
    _, asset_etag = tomcat_main._static_asset("asset.js", b"/*flags*/\n")
    style_v = style_etag.strip('"')[:12]
    asset_v = asset_etag.strip('"')[:12]

    resp = asyncio.run(index_handler(request("/")))
    html = resp.body.decode("utf-8")
    check("index status", 200, resp.status)
    check("index content type", "text/html; charset=utf-8", resp.headers["Content-Type"])
    check("index cache-control", "no-cache", resp.headers["Cache-Control"])
    check("style.css stamped (old ?v replaced)", True, f'href="style.css?v={style_v}"' in html)
    check("asset.js stamped with prefixed hash", True, f'src="asset.js?v={asset_v}"' in html)
    check("external font link untouched", True, 'href="https://fonts.googleapis.com/css2?family=Inter"' in html)
    check("anchor link untouched", True, '<a href="/about">About</a>' in html)
    check("missing asset left unstamped", True, 'src="missing-later.js"' in html)
    index_etag = resp.headers["ETag"]
    resp_304 = asyncio.run(index_handler(request("/", **{"If-None-Match": index_etag})))
    check("index 304 on matching ETag", 304, resp_304.status)

    print("\n[10] editing a referenced asset updates its ?v hash and invalidates index cache")
    os.utime(style, (0, 0))
    style.write_text("body { color: #8CA87C; }\n", encoding="utf-8")
    resp = asyncio.run(index_handler(request("/", **{"If-None-Match": index_etag})))
    html2 = resp.body.decode("utf-8")
    _, new_style_etag = tomcat_main._static_asset("style.css")
    new_style_v = new_style_etag.strip('"')[:12]
    check("old index ETag invalidated", 200, resp.status)
    check("style hash changed", True, new_style_v != style_v)
    check("new style hash stamped", True, f'href="style.css?v={new_style_v}"' in html2)
    check("unchanged asset hash kept", True, f'src="asset.js?v={asset_v}"' in html2)
    check("index ETag changed", True, resp.headers["ETag"] != index_etag)
    new_index_etag = resp.headers["ETag"]

    print("\n[11] stamped index performs zero disk reads while unchanged")
    html_reads = {"index": 0, "style": 0, "asset": 0}
    original_open = builtins.open

    def counting_index_open(*args, **kwargs):
        if args:
            target = str(args[0])
            if target.endswith("index.html"):
                html_reads["index"] += 1
            elif target.endswith("style.css"):
                html_reads["style"] += 1
            elif target.endswith("asset.js"):
                html_reads["asset"] += 1
        return original_open(*args, **kwargs)

    builtins.open = counting_index_open
    try:
        for _ in range(5):
            r = asyncio.run(index_handler(request("/", **{"If-None-Match": new_index_etag})))
            if r.status != 304:
                FAILURES.append("cached index 304")
        check("no index reads while unchanged", 0, html_reads["index"])
        check("no style reads while unchanged", 0, html_reads["style"])
        check("no asset reads while unchanged", 0, html_reads["asset"])

        os.utime(style, (2, 2))
        asyncio.run(index_handler(request("/")))
        check("index re-read once after style change", 1, html_reads["index"])
        check("style re-read once after style change", 1, html_reads["style"])
        check("unchanged asset not re-read", 0, html_reads["asset"])
    finally:
        builtins.open = original_open

    print("\n[12] missing HTML 404s and newly created referenced assets get stamped")
    missing_html = tomcat_main._stamped_html_route("absent.html", missing_text="absent.html not found")
    resp = asyncio.run(missing_html(request("/")))
    check("missing html 404", 404, resp.status)
    check("missing html message", "absent.html not found", resp.text)

    later = workdir / "missing-later.js"
    later.write_text("window.__later = true;\n", encoding="utf-8")
    _, later_etag = tomcat_main._static_asset("missing-later.js")
    later_v = later_etag.strip('"')[:12]
    resp = asyncio.run(index_handler(request("/")))
    check("created asset is now stamped", True, f'src="missing-later.js?v={later_v}"' in resp.body.decode("utf-8"))

    print("\n[13] repo-root index.html and extracted assets")
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)
    raw_index_bytes = (repo_root / "index.html").read_bytes()
    check("index.html under 20 KB", True, len(raw_index_bytes) < 20_000)
    raw_index_text = raw_index_bytes.decode("utf-8")
    check("no inline <style> blocks", False, "<style" in raw_index_text)

    repo_index_handler = tomcat_main._stamped_html_route(
        "index.html",
        asset_prefixes={"labeler.js": tomcat_main._labeler_feature_prefix()},
    )
    resp = asyncio.run(repo_index_handler(request("/")))
    served_html = resp.body.decode("utf-8")
    expected_assets = [
        ("app.css", "text/css", b""),
        ("labeler-base.css", "text/css", b""),
        ("labeler-theme.css", "text/css", b""),
        ("labeler-api.js", "application/javascript", b""),
        ("labeler-save-queue.js", "application/javascript", b""),
        ("labeler.js", "application/javascript", tomcat_main._labeler_feature_prefix()),
        ("app.js", "application/javascript", b""),
        ("app-auth.js", "application/javascript", b""),
    ]
    for filename, content_type, prefix in expected_assets:
        route = tomcat_main._static_asset_route(filename, content_type, prefix=prefix)
        r200 = asyncio.run(route(request(f"/{filename}", Origin="https://ui.catsofuta.org")))
        check(f"{filename} returns 200", 200, r200.status)
        check(f"{filename} unversioned no-cache", "no-cache", r200.headers["Cache-Control"])
        check(f"{filename} unversioned omits Vary", False, "Vary" in r200.headers)
        asset_etag = r200.headers["ETag"]
        r304 = asyncio.run(route(request(f"/{filename}", **{"If-None-Match": asset_etag})))
        check(f"{filename} returns 304", 304, r304.status)
        short_v = asset_etag.strip('"')[:12]
        check(f"index stamps {filename}", True, f"{filename}?v={short_v}" in served_html)
        rv200 = asyncio.run(
            route(request(f"/{filename}?v={short_v}", Origin="https://ui.catsofuta.org"))
        )
        check(f"{filename}?v= returns 200", 200, rv200.status)
        check(
            f"{filename}?v= immutable cache-control",
            "public, max-age=31536000, immutable",
            rv200.headers["Cache-Control"],
        )
        check(f"{filename}?v= omits Vary", False, "Vary" in rv200.headers)
        check(
            f"{filename}?v= omits ACAC",
            False,
            "Access-Control-Allow-Credentials" in rv200.headers,
        )

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
