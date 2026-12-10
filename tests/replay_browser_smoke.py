"""Optional Playwright smoke test of the opt-in localhost measured replay."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect
import cv2
import uvicorn

from workbench import arguments, create_app


@contextmanager
def server(bundle):
    args = ["--device", "cpu"]
    if bundle is not None:
        args += ["--measured-plate-replay", str(bundle)]
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    uv = uvicorn.Server(uvicorn.Config(create_app(arguments(args)), log_level="error"))
    thread = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        stop = time.monotonic() + 8
        while not uv.started:
            assert time.monotonic() < stop, "Local server did not start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        uv.should_exit = True
        thread.join(5)
        sock.close()


@contextmanager
def replay_only_cli(directory, bundle):
    cache = directory / "empty-cache"
    cache.mkdir()
    guard = directory / "network-guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import socket\n"
        "original = socket.socket.connect\n"
        "def connect(sock, address):\n"
        "    if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] != '127.0.0.1':\n"
        "        raise AssertionError('Unexpected outbound Python connection')\n"
        "    return original(sock, address)\n"
        "socket.socket.connect = connect\n"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "HOME": str(cache), "XDG_CACHE_HOME": str(cache),
           "HF_HOME": str(cache), "TORCH_HOME": str(cache), "PYTHONPATH": str(guard)}
    script = Path(__file__).resolve().parents[1] / "workbench.py"
    base = f"http://127.0.0.1:{port}"
    with subprocess.Popen([sys.executable, str(script), "--replay-only",
                           "--measured-plate-replay", str(bundle), "--port", str(port)], env=env) as process:
        try:
            stop = time.monotonic() + 8
            while True:
                assert time.monotonic() < stop and process.poll() is None, "Replay CLI did not start"
                try:
                    with urlopen(base, timeout=1) as response:
                        assert response.status == 200
                    break
                except OSError:
                    time.sleep(0.03)
            yield base
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        assert not list(cache.iterdir()), "Replay-only populated its empty cache"


def image(page, selector, asset, bundle, report):
    src = f"/api/measured-replay/image/{asset}"
    expect(page.locator(selector)).to_have_attribute("src", src)
    page.wait_for_function("""([selector, src]) => {
        const image = document.querySelector(selector);
        return image.currentSrc && new URL(image.currentSrc).pathname === src && image.complete
            && image.naturalWidth === 290 && image.naturalHeight === 82;
    }""", arg=[selector, src])
    digest = page.locator(selector).evaluate("""async image => {
        const raw = await (await fetch(image.currentSrc)).arrayBuffer();
        const hash = await crypto.subtle.digest("SHA-256", raw);
        return Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
    }""")
    assert digest == report["images"][asset]
    rendered = page.locator(selector).evaluate("""async image => {
        const canvas = document.createElement("canvas");
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        const context = canvas.getContext("2d");
        context.drawImage(image, 0, 0);
        const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
        const hash = await crypto.subtle.digest("SHA-256", rgba);
        return Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
    }""")
    reference = cv2.imread(str(bundle / f"{asset}.png"), cv2.IMREAD_COLOR)
    assert rendered == hashlib.sha256(cv2.cvtColor(reference, cv2.COLOR_BGR2RGBA).tobytes()).hexdigest()


def context(browser, base, width, touch):
    ctx = browser.new_context(viewport={"width": width, "height": 900},
                              has_touch=touch, is_mobile=touch, service_workers="block")
    blocked = []
    def route(request):
        if request.request.url.startswith(base + "/"):
            request.continue_()
        else:
            blocked.append(request.request.url)
            request.abort()
    ctx.route("**/*", route)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    return ctx, page, blocked, errors


def verify_case(page, name, bundle, report):
    row = report["cases"][name]
    assert not page.locator("details").evaluate("element => element.open")
    evidence = page.locator("#selection")
    expect(evidence).to_be_visible()
    expect(evidence).to_contain_text("Selected synthetic examples")
    expect(evidence).to_contain_text(
        f'{report["supported_improvements"]} of {report["supported_cases_searched"]} supported cases improved')
    expect(evidence).to_contain_text("not a real-world accuracy estimate")
    for count in ("first 7", "all 36"):
        expect(page.get_by_text(f"Reconstruction from {count} crops", exact=True)).to_be_visible()
    expect(page.locator("#verdict")).to_have_text("Needs review" if name == "recovery" else "Unreadable")
    expect(page.locator("#reason")).to_contain_text("No plate ID was accepted")
    for method, item in row["methods"].items():
        label = page.locator(f"#{method}-ocr-label")
        expect(label).to_be_visible()
        expect(label).to_have_text("OCR candidate" if name == "recovery" else "Diagnostic OCR")
        image(page, "#" + method, item["asset"], bundle, report)
        expect(page.locator("#" + method + "-ocr")).to_have_text(item["ocr"])
    image(page, "#raw", row["raw_crops"][0], bundle, report)


def verify_playback(page, touch, bundle, report):
    play = page.locator("#play")
    seek = page.get_by_role("slider", name="Seek raw crops")
    position = page.locator("#frame-position")
    activate = lambda control: control.tap() if touch else control.press("Enter")
    expect(play).to_have_text("Play")
    expect(position).to_have_text("Frame 3 of 36 · recorded index 2")
    activate(play)
    expect(play).to_have_text("Pause")
    expect(position).to_contain_text("recorded index 3")
    activate(play)
    expect(play).to_have_text("Play")
    frozen = page.locator("#frame").input_value()
    page.wait_for_timeout(800)
    expect(page.locator("#frame")).to_have_value(frozen)
    image(page, "#raw", f"recovery-raw-{int(frozen):02d}", bundle, report)

    activate(play)
    if touch:
        seek.tap(position={"x": 4, "y": 22})
    else:
        seek.press("Home")
    expect(play).to_have_text("Play")
    expect(seek).to_have_value("0")
    expect(position).to_have_text("Frame 1 of 36 · recorded index 0")
    image(page, "#raw", "recovery-raw-00", bundle, report)
    if not touch:
        expect(seek).to_be_focused()
        seek.press("ArrowRight")
        expect(position).to_contain_text("recorded index 1")
        image(page, "#raw", "recovery-raw-01", bundle, report)
        activate(page.locator("#previous"))
        expect(position).to_contain_text("recorded index 0")

    page.locator("#frame").select_option("34")
    expect(position).to_contain_text("recorded index 34")
    activate(play)
    expect(position).to_have_text("Frame 36 of 36 · recorded index 35")
    expect(play).to_have_text("Play")
    expect(play).to_have_attribute("aria-disabled", "true")
    page.wait_for_timeout(700)
    image(page, "#raw", "recovery-raw-35", bundle, report)

    page.locator("#frame").select_option("9")
    expect(position).to_contain_text("recorded index 9")
    activate(play)
    page.evaluate("""() => {
        Object.defineProperty(document, "hidden", {configurable: true, value: true});
        document.dispatchEvent(new Event("visibilitychange"));
        delete document.hidden;
    }""")
    expect(play).to_have_text("Play")
    expect(position).to_contain_text("recorded index 9")


def pick_case(page, name, touch=False, key=None):
    labels = {"recovery": "Mixed-smear recovery", "severe": "Identical severe smear"}
    selected = page.get_by_role("button", name=labels[name], exact=True)
    other = page.get_by_role("button", name=next(label for case, label in labels.items() if case != name))
    if key:
        selected.press(key)
        expect(selected).to_be_focused()
    elif touch:
        selected.tap()
    else:
        selected.click()
        expect(selected).to_be_focused()
    expect(selected).to_have_attribute("aria-pressed", "true")
    expect(other).to_have_attribute("aria-pressed", "false")
    expect(selected.locator(".case-marker")).to_be_visible()
    expect(other.locator(".case-marker")).to_be_hidden()
    expect(page.locator("#play")).to_have_text("Play")
    expect(page.locator("#frame")).to_have_value("0")


def verify_stale_frame(page, bundle, report, touch):
    delayed = []
    page.route("**/image/recovery-raw-20", lambda route: delayed.append(route))
    page.locator("#frame").select_option("20")
    page.wait_for_function("document.querySelector('#frame').value === '20'")
    stop = time.monotonic() + 3
    while not delayed:
        assert time.monotonic() < stop, "Expected a held image request"
        page.wait_for_timeout(20)
    expect(page.locator("#frame-position")).to_contain_text("recorded index 9")
    expect(page.locator("#raw")).to_have_attribute("src", "/api/measured-replay/image/recovery-raw-09")
    pick_case(page, "severe", touch=touch, key=None if touch else "Space")
    verify_case(page, "severe", bundle, report)
    delayed[0].fulfill(path=bundle / "recovery-raw-20.png")
    page.wait_for_timeout(150)
    image(page, "#raw", "severe-raw-00", bundle, report)
    expect(page.locator("#frame-position")).to_contain_text("recorded index 0")

    page.route("**/image/severe-raw-20", lambda route: route.fulfill(status=404))
    page.locator("#frame").select_option("20")
    expect(page.locator("#frame-error")).to_contain_text("Recorded index 20 could not load")
    expect(page.locator("#frame")).to_have_value("0")
    image(page, "#raw", "severe-raw-00", bundle, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--replay-only", action="store_true", help="Launch the actual replay-only CLI")
    parser.add_argument("--chromium", type=Path, help="Optional existing Chromium executable")
    parser.add_argument("--screenshots", type=Path, help="Optional existing output directory outside Git")
    options = parser.parse_args()
    bundle = options.bundle.resolve()
    report = json.loads((bundle / "manifest.json").read_text())
    assert report["cases"]["recovery"]["seed"] == 31051
    assert report["cases"]["severe"]["seed"] == 58043
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as p:
        # Keep Chromium's process sandbox enabled throughout.
        browser = p.chromium.launch(executable_path=options.chromium, chromium_sandbox=True)
        running = replay_only_cli(Path(temp), bundle) if options.replay_only else server(bundle)
        with running as base:
            for width, touch in ((1440, False), (390, True)):
                ctx, page, blocked, errors = context(browser, base, width, touch)
                page.goto(base + "/")
                if options.replay_only:
                    expect(page.get_by_role("heading", name="Measured plate replay")).to_be_visible()
                    expect(page.get_by_role("link", name="Vision Workbench")).to_have_count(0)
                    assert page.request.get(base + "/api/state").status == 404
                else:
                    expect(page.get_by_role("heading", name="Plate recognition")).to_be_visible()
                    expect(page.get_by_role("img", name="Current plate video frame")).to_be_visible()
                    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                    assert page.request.get(base + "/api/labels").status == 404
                    control = page.get_by_role("button", name="Freeze preview")
                    control.tap() if touch else control.press("Enter")
                    expect(page.get_by_role("button", name="Resume preview")).to_be_visible()
                    resume = page.get_by_role("button", name="Resume preview")
                    resume.tap() if touch else resume.press("Enter")
                    expect(control).to_be_visible()
                    entry = page.get_by_role("link", name="Measured plate replay")
                    entry.tap() if touch else entry.press("Enter")
                expect(page.locator("#replay")).to_be_visible()
                verify_case(page, "recovery", bundle, report)
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                if touch:
                    page.get_by_role("button", name="Next").tap()
                else:
                    page.get_by_role("button", name="Next").press("Enter")
                    expect(page.get_by_role("button", name="Next")).to_be_focused()
                image(page, "#raw", "recovery-raw-01", bundle, report)
                thumb = page.get_by_role("button", name="Inspect raw crop 2")
                thumb.tap() if touch else thumb.press("Enter")
                expect(page.locator("#frame")).to_be_focused()
                image(page, "#raw", "recovery-raw-02", bundle, report)
                verify_playback(page, touch, bundle, report)
                verify_stale_frame(page, bundle, report, touch)
                page.locator("#frame").select_option("34")
                page.locator("#next").tap() if touch else page.locator("#next").press("Enter")
                expect(page.locator("#next")).to_be_disabled()
                expect(page.locator("#frame")).to_be_focused()
                image(page, "#raw", "severe-raw-35", bundle, report)
                if touch and options.screenshots:
                    page.screenshot(path=options.screenshots / "measured-replay-mobile.png", full_page=True)
                if touch:
                    pick_case(page, "recovery", touch=True)
                    verify_case(page, "recovery", bundle, report)
                    pick_case(page, "severe", key="Space")
                    verify_case(page, "severe", bundle, report)
                page.locator("#frame").select_option("5")
                expect(page.locator("#frame-position")).to_contain_text("recorded index 5")
                page.locator("#play").press("Enter")
                expect(page.locator("#play")).to_have_text("Pause")
                pick_case(page, "recovery", key="Enter")
                verify_case(page, "recovery", bundle, report)
                assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                assert not blocked and not errors, (blocked, errors)
                if not touch and options.screenshots:
                    page.screenshot(path=options.screenshots / "measured-replay-desktop.png", full_page=True)
                ctx.close()
                print(f"{width}px: passed pixels, playback, seeking, delayed responses, focus, reflow and network assertions", flush=True)
        for bundle, expected in ((None, 404), (Path(temp) / "missing", 200)):
            with server(bundle) as base:
                ctx, page, blocked, errors = context(browser, base, 390, True)
                page.goto(base + "/")
                assert page.get_by_role("link", name="Measured plate replay").count() == int(expected == 200)
                asset_requests = []
                page.on("request", lambda request: asset_requests.append(request.url)
                        if "/api/measured-replay/image/" in request.url else None)
                assert page.goto(base + "/measured-plate-replay").status == expected
                if expected == 200:
                    expect(page.get_by_role("status")).to_contain_text("Measured replay unavailable")
                    expect(page.locator("#replay")).to_be_hidden()
                    assert page.get_by_role("button", name="Mixed-smear recovery").count() == 0
                    assert not asset_requests
                    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                assert not blocked and not errors, (blocked, errors)
                ctx.close()
        print("Opt-in 404 and missing-bundle fallback passed", flush=True)


if __name__ == "__main__":
    main()
