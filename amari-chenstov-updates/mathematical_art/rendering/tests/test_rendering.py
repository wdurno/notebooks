import io
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

from mathematical_art.rendering import render


@pytest.fixture
def scene_path(tmp_path):
    def lift(x, y):
        return [x, y, 0.7 * x * y]

    def path(radius, shift):
        return [lift(radius * math.exp(-i / 22) * math.cos(i / 4 + shift),
                     radius * math.exp(-i / 22) * math.sin(i / 4 + shift)) for i in range(31)]

    scene = {"schema": 1, "title": "The Chase", "subtitle": "Two policies in a changing wind",
             "description": "A renderer fixture, not a learned policy.", "projection": "Fisher surface fixture",
             "duration": 2, "intro": .2, "hold": .4, "meta": {"clock": "Fixture clock", "seed": 25},
             "shape": [25, 25], "vertices": [lift(x / 10, y / 10) for y in range(-12, 13) for x in range(-12, 13)],
             "tracks": [{"role": role, "label": label, "points": path(radius, shift),
                         "times": [i / 30 for i in range(31)], "sampleTimes": [i / 30 for i in range(0, 31, 5)],
                         **({"breaks": [19]} if role == "learner" else {})}
                        for role, label, radius, shift in (("learner", "Learner", 1.35, .4), ("teacher", "Teacher", 1.4, 0),
                                                           ("replica", "Learner 2", 1.25, .7))],
             "inset": {"label": "Recorded fixture / frozen checkpoint 25", "frames": [
                 {"tick": i, "x": .62 * math.sin(i / 20), "velocity": .035 * math.cos(i / 20),
                  "wind": .02 * math.cos(i / 24), "score": i // 24,
                  "rings": [[math.sin(j / 2) * .7, j - i, .18] for j in (24, 48, 72, 96, 120, 144) if j >= i]}
                 for i in range(145)]},
             "contour": {"times": [0, .5, 1], "points": [[lift(x + .08 * math.cos(i / 5), y + .08 * math.sin(i / 5))
                     for i in range(32)] for x, y, _ in path(1.35, .4)[::15]]},
             "captions": [{"start": .25, "end": .5, "text": "A display sample is not a new observation."}]}
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(scene))
    return path


def test_stale_scene_rejected(scene_path):
    blob, digest = render.load_scene(scene_path)
    assert render.load_scene(scene_path, digest)[0] == blob
    scene_path.write_bytes(blob + b"\n")
    with pytest.raises(ValueError, match="Scene hash mismatch"):
        render.load_scene(scene_path, digest)


@pytest.fixture
def playwright_env():
    module = pytest.importorskip("playwright.sync_api")
    try:
        render.assert_vendor()
    except ValueError:
        pytest.skip("Install pinned viewer assets with the setup command")
    executable = os.getenv("CROSSWIND_BROWSER") or shutil.which("google-chrome")
    with module.sync_playwright() as p:
        browser = render.launch_browser(p, executable, True)
        try:
            yield browser, executable
        finally:
            browser.close()


def _pixels(page, selector):
    return Image.open(io.BytesIO(page.locator(selector).screenshot())).convert("RGB")


def _seek(page, t):
    return page.evaluate("t => crosswind.seek(t)", t)


def test_browser_motion_camera_and_touch(scene_path, playwright_env):
    browser, _ = playwright_env
    with render.local_viewer(scene_path.read_bytes()) as origin:
        page = browser.new_page(viewport={"width": 1400, "height": 1060})
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append(error))
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, origin)
        assert not errors and all(url.startswith(origin + "/") for url in requests)
        page.get_by_role("button", name="Fixed", exact=True).click()
        start = _seek(page, .2)
        before = _pixels(page, "#world canvas")
        assert max(ImageStat.Stat(before).stddev) > 5
        middle = _seek(page, 1.12)
        assert start["camera"] == middle["camera"]
        assert start["heads"] != middle["heads"]
        assert ImageChops.difference(before, _pixels(page, "#world canvas")).getbbox()
        assert _seek(page, 1.8)["segments"][0] == 29  # A reset is never connected by a line.
        _seek(page, .75)
        assert page.locator("#caption").is_visible() and page.locator("#flight").is_visible()
        assert page.locator("#subtitle").is_hidden()
        page.get_by_role("button", name="Free", exact=True).click()
        free = _seek(page, .9)["camera"]
        box = page.locator("#world canvas").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 82, y + 44, steps=4)
        page.mouse.up()
        page.wait_for_function("v => JSON.stringify(crosswind.state().camera) !== JSON.stringify(v)", arg=free)
        page.get_by_role("button", name="Reset camera").click()
        assert page.evaluate("crosswind.state().camera") == pytest.approx(free)
        page.get_by_role("button", name="Cinema", exact=True).click()
        assert _seek(page, .35)["camera"] != _seek(page, 1.36)["camera"]
        _seek(page, .2)
        page.get_by_role("button", name="Next sample").click()
        assert page.evaluate("crosswind.state().index") == 1
        page.get_by_role("button", name="Previous sample").click()
        assert page.evaluate("crosswind.state().index") == 0
        page.get_by_role("button", name="Play", exact=True).click()
        page.wait_for_function("crosswind.state().elapsed > 0.35")
        page.get_by_role("button", name="Pause", exact=True).click()
        assert not page.evaluate("crosswind.state().playing")
        if target := os.getenv("CROSSWIND_TEST_STILLS"):
            _seek(page, 1.35)
            page.screenshot(path=str(Path(target) / "desktop.png"))
        page.close()

        page = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        render.ready_page(page, origin)
        _seek(page, 1.25)
        assert max(ImageStat.Stat(_pixels(page, "#inset")).stddev) > 5
        assert page.locator("body").evaluate("e => e.scrollWidth === innerWidth")
        header = page.locator("#heading").bounding_box()
        legend = page.locator("#legend").bounding_box()
        flight = page.locator("#flight").bounding_box()
        assert header["y"] + header["height"] < legend["y"]
        assert legend["y"] + legend["height"] < flight["y"]
        assert page.get_by_role("button", name="Free", exact=True).bounding_box()["height"] >= 44
        if target := os.getenv("CROSSWIND_TEST_STILLS"):
            page.screenshot(path=str(Path(target) / "phone.png"))
        page.get_by_role("button", name="Free", exact=True).tap()
        camera = page.evaluate("crosswind.state().camera")
        cdp = page.context.new_cdp_session(page)
        def touch(kind, points):
            cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y} for x, y in points]})
        touch("touchStart", [(145, 305)])
        touch("touchMove", [(218, 341)])
        touch("touchEnd", [])
        page.wait_for_function("v => JSON.stringify(crosswind.state().camera) !== JSON.stringify(v)", arg=camera)
        camera = page.evaluate("crosswind.state().camera")
        touch("touchStart", [(130, 300), (210, 300)])
        touch("touchMove", [(101, 318), (268, 318)])
        touch("touchEnd", [])
        page.wait_for_function("v => JSON.stringify(crosswind.state().camera) !== JSON.stringify(v)", arg=camera)
        slider = page.get_by_role("slider", name="Scrub film")
        box = slider.bounding_box()
        page.touchscreen.tap(box["x"] + .35 * box["width"], box["y"] + box["height"] / 2)
        assert .55 < page.evaluate("crosswind.state().elapsed") < .85
        page.close()


def test_silent_captioned_whitelabel_export(scene_path, playwright_env, tmp_path):
    _, executable = playwright_env
    if not all(shutil.which(command) for command in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and FFprobe are required")
    dest = tmp_path / "rendered"
    browser_arg = ["--browser", executable] if executable else []
    cmd = [sys.executable, "-m", "mathematical_art.rendering.render", "export", str(scene_path), str(dest),
           "--camera", "fixed", "--width", "360", "--fps", "8", "--burn-captions", "--whitelabel", "--software", *browser_arg]
    subprocess.run(cmd, check=True, timeout=90)
    assert (dest / "COMPLETED").exists()
    assert "00:00:00,500 --> 00:00:01,000" in (dest / "captions.srt").read_text()
    assert Image.open(dest / "poster.png").size == (360, 640)
    assert Image.open(dest / "contact.png").size == (556, 652)
    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["frame_count"] == 16 and manifest["whitelabel"] and manifest["burn_captions"]
    assert len({tuple(s["camera"]) for s in manifest["sampled_frames"]}) == 1
    assert len({s["index"] for s in manifest["sampled_frames"]}) > 2
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(dest / "film.mp4"), "-vf",
                                       "select=gte(n\\,14),scale=90:160", "-fps_mode", "passthrough", "-threads", "1",
                                       "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    stride = 90 * 160 * 3
    assert len(decoded) == 2 * stride
    first = Image.frombytes("RGB", (90, 160), decoded[:stride])
    last = Image.frombytes("RGB", (90, 160), decoded[stride:])
    assert max(ImageStat.Stat(ImageChops.difference(first, last)).mean) < .25
    assert subprocess.run(cmd, capture_output=True, timeout=10).returncode != 0
