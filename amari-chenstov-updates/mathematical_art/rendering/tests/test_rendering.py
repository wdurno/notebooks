import io
import json
import math
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

from mathematical_art.rendering import render
from mathematical_art.rendering.check_bundle import (
    TERRAIN_DEFAULT, _scrub_update, _terrain, _terrain_frame, check, offline_site,
)
from mathematical_art.rendering.descriptions import LANDSCAPE_KEYS, TERRAIN_KEYS, descriptions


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


def _landscape_scene(source, key):
    clock = [0, .15, .4, .55, .7, .85, 1]
    points = [[i / 3 - 1, .14 * math.sin(i), .16 * math.cos(i)] for i in range(len(clock))]
    gold = {"role": "learner", "label": "Recorded learner", "times": clock, "points": points}
    trend = {"role": "trend", "label": "Smoothed reference", "times": clock[:2] + clock[3:],
             "points": points[:2] + points[3:]}
    tracks = [gold]
    if key.endswith("-projection"):
        tracks.append({**gold, "role": "replica", "label": "Independent learner",
                       "points": [[x, y + .22, z] for x, y, z in points]})
    if "-smoothed-" in key:
        tracks = tracks + [trend] if key.endswith("-projection") else [trend]
    scene = {**source, "title": "Free Flight: The Landscape", "projection": key.split("-")[-1],
             "meta": {**source["meta"], "sceneKey": key, "surfaceCurvatureRange": 2},
             "shape": [4, 3], "vertices": [[x, y, .6 * x * y] for y in (-1, -.1, .2, 1) for x in (-1, 0, 1)],
             "surfaceMask": [[False, True, True]] + [[True] * 3 for _ in range(3)],
             "surfaceCellMask": [[True, False], [True, True], [True, True]],
             "surfaceCurvature": [[None] * 3, [-2, -1, 0], [-1, 0, 1], [0, 1, 2]],
             "clockTimes": clock, "surfaceReveal": [0, 1, 1, 6], "tracks": tracks,
             "descriptionSections": [{"heading": "What you are seeing", "text": f"Notes for {key}."}]}
    scene.pop("contour")
    return scene


def _landscape_zip(tmp_path, scene_path, *, missing=False):
    source = json.loads(scene_path.read_text())
    path = tmp_path / "landscapes.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in render.ASSETS:
            archive.write(render.HERE / name, f"assets/{name}")
        for file in render.VENDOR.rglob("*"):
            if file.is_file():
                archive.write(file, f"vendor/{file.relative_to(render.VENDOR)}")
        for key in LANDSCAPE_KEYS:
            scene = _landscape_scene(source, key)
            if missing:
                if key == "landscape-smoothed-metric":
                    continue
                scene["meta"]["landscapeUnavailable"] = {"landscape-smoothed-metric": "Held-out edge errors were too large."}
            archive.write(render.HERE / "index.html", f"{key}/index.html")
            archive.writestr(f"{key}/scene.json", json.dumps(scene))
    return path


def test_landscape_notes_are_preserved(scene_path):
    key = LANDSCAPE_KEYS[0]
    packet = _landscape_scene(json.loads(scene_path.read_text()), key)
    assert descriptions(key, packet, {}) is packet["descriptionSections"]
    assert descriptions("whole", packet, {}) is packet["descriptionSections"]
    with pytest.raises(ValueError, match="descriptionSections"):
        descriptions(key, {}, {})


@pytest.mark.parametrize("size", [(1280, 1000), (320, 740)])
def test_landscape_switches_reveal_clock_and_camera(scene_path, playwright_env, tmp_path, size):
    browser, _ = playwright_env
    mobile = size[0] < 600
    bundle = _landscape_zip(tmp_path, scene_path)
    with offline_site(bundle) as origin:
        page = browser.new_page(viewport={"width": size[0], "height": size[1]}, is_mobile=mobile, has_touch=mobile)
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, f"{origin}/landscape-observed-projection/")
        assert _seek(page, .2)["surfaceTriangles"] == 0
        assert _seek(page, .5)["surfaceTriangles"] == 4
        before = _pixels(page, "#world canvas")
        reveal = page.get_by_label("Full surface")
        reveal.check()
        assert page.evaluate("crosswind.state().surfaceTriangles") == 8
        assert ImageChops.difference(before, _pixels(page, "#world canvas")).getbbox()
        assert page.locator("#curvature-high").inner_text() == "+2"
        assert max(ImageStat.Stat(_pixels(page, "#world canvas")).stddev) > 5
        assert page.locator("body").evaluate("e => e.scrollWidth === innerWidth")

        page.get_by_role("button", name="Free", exact=True).click()
        _seek(page, .8)
        page.get_by_role("button", name="Smoothed", exact=True).click()
        assert page.evaluate("crosswind.state().elapsed") == .8
        assert page.evaluate("crosswind.state().mode") == "free"
        assert not page.evaluate("crosswind.state().playing")
        assert reveal.is_checked()
        page.get_by_role("button", name="Metric reconstruction", exact=True).click()
        assert page.locator("#legend").inner_text() == "Smoothed reference"
        assert "landscape-smoothed-metric" in page.locator("#description p").inner_text()
        assert _seek(page, .2 + .4 * 1.4)["heads"] == [None]
        page.get_by_role("button", name="Next sample").click()
        at_next = page.evaluate("crosswind.state()")
        assert at_next["index"] == 3 and at_next["heads"][0]
        assert at_next["segments"] == [1]
        page.get_by_role("button", name="Previous sample").click()
        assert page.evaluate("crosswind.state().index") == 2
        page.get_by_role("button", name="Recorded trail in Projection").click()
        assert page.evaluate("crosswind.state().view") == "landscape-smoothed-projection"
        assert "Recorded learner" in page.locator("#legend").inner_text()

        sequence = [
            ("metric", "landscape-smoothed-metric"), ("observed", "landscape-observed-metric"),
            ("projection", "landscape-observed-projection"), ("smoothed", "landscape-smoothed-projection"),
        ]
        for value, key in sequence:
            before, after = page.evaluate("""value => {
              if (!crosswind.state().playing) document.querySelector('#play').click();
              const before = crosswind.seek(.8);
              document.querySelector(`[data-strategy="${value}"], [data-centerline="${value}"]`).click();
              return [before, crosswind.state()];
            }""", value)
            assert after["view"] == key
            assert after["playing"] and after["mode"] == before["mode"] == "free"
            assert after["elapsed"] == before["elapsed"] and after["index"] == before["index"]

        page.get_by_role("button", name="Pause", exact=True).click()
        page.get_by_role("button", name="Cinema").click()
        assert _seek(page, .3)["cameraZoom"] > _seek(page, 1.6)["cameraZoom"]
        assert _seek(page, 1.7) == {**_seek(page, 1.9), "elapsed": 1.7}
        assert not errors and all(url.startswith(origin + "/") for url in requests)
        page.close()


def test_missing_metric_shows_diagnostic(scene_path, playwright_env, tmp_path):
    browser, _ = playwright_env
    with offline_site(_landscape_zip(tmp_path, scene_path, missing=True)) as origin:
        page = browser.new_page()
        render.ready_page(page, f"{origin}/landscape-smoothed-projection/")
        before = _seek(page, .9)
        page.get_by_role("button", name="Metric reconstruction", exact=True).click()
        assert page.evaluate("crosswind.state()") == before
        assert "Held-out edge errors" in page.get_by_role("status").all_text_contents()[-1]
        page.get_by_role("button", name="Observed", exact=True).click()
        page.get_by_role("button", name="Metric reconstruction", exact=True).click()
        assert page.evaluate("crosswind.state().view") == "landscape-observed-metric"
        assert page.locator("#view-status").is_hidden()
        page.close()


def _terrain_scene(source, key):
    _, period, degree, strategy = key.split("-")
    end = 200 if period == "acquisition" else 1000
    # The clocks intentionally differ by more than a scale factor between periods.
    clock = [(i / end) ** (1 if period == "acquisition" else 2) for i in range(end + 1)]
    points = [[.8 * math.sin(i / 45), .35 * math.cos(i / 45), -.22] for i in range(end + 1)]
    gold = {"role": "learner", "label": "Recorded learner", "times": clock, "points": points}
    cyan = {**gold, "role": "replica", "label": "Independent learner",
            "points": [[x, y - .4, z] for x, y, z in points]}
    fitted = {"role": "trend", "label": "Fitted route", "times": clock[:50] + clock[51:],
              "points": [[x, y, 0] for x, y, _ in points[:50] + points[51:]], "breaks": [50]}
    scene = {**source, "title": "Free Flight: The Terrain", "subtitle": f"{period.title()} / {degree.title()}",
             "projection": "Metric reconstruction" if strategy == "metric" else "Prediction projection",
             "duration": 20, "intro": 1, "hold": 1, "clockTimes": clock,
             "tracks": [fitted] if strategy == "metric" else [gold, cyan],
             "meta": {"sceneKey": key, "period": period, "surfaceCurvatureRange": 1.5},
             "surfaceSupport": [[5 <= x <= 19 and 4 <= y <= 20 for x in range(25)] for y in range(25)],
             "surfaceMask": [[x > 1 or y > 1 for x in range(25)] for y in range(25)],
             "surfaceCellMask": [[x != 12 or y != 12 for x in range(24)] for y in range(24)],
             "surfaceCurvature": [[.11 * (x - 12) for x in range(25)] for y in range(25)],
             "descriptionSections": [{"heading": "What you are seeing", "text": f"Notes for {key}."}]}
    for field in ("inset", "contour"):
        scene.pop(field)
    return scene


def _terrain_zip(tmp_path, source, *, missing=None):
    target = tmp_path / "terrain.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in render.ASSETS:
            archive.write(render.HERE / name, f"assets/{name}")
        for file in render.VENDOR.rglob("*"):
            if file.is_file():
                archive.write(file, f"vendor/{file.relative_to(render.VENDOR)}")
        for key in (*TERRAIN_KEYS, "landscape-observed-projection", "whole"):
            if key == missing:
                continue
            if key in TERRAIN_KEYS:
                scene = _terrain_scene(source, key)
                if missing:
                    scene["meta"]["terrainUnavailable"] = {missing: "Invalid reconstructed cells"}
            else:
                scene = source if key == "whole" else _landscape_scene(source, key)
            archive.write(render.HERE / "index.html", f"{key}/index.html")
            archive.writestr(f"{key}/scene.json", json.dumps(scene))
    return target


def test_terrain_notes_and_bundle_keys(scene_path, tmp_path):
    source = json.loads(scene_path.read_text())
    packet = _terrain_scene(source, TERRAIN_DEFAULT)
    assert descriptions(TERRAIN_DEFAULT, packet, {}) is packet["descriptionSections"]
    with pytest.raises(ValueError, match="descriptionSections"):
        descriptions(TERRAIN_DEFAULT, {}, {})
    path = tmp_path / "terrain-only.zip"
    with zipfile.ZipFile(path, "w") as output:
        output.writestr(f"{TERRAIN_DEFAULT}/scene.json", json.dumps(packet))
    with pytest.raises(ValueError, match="Missing terrain views"):
        check(path, None, None, require_terrain=True)


@pytest.mark.parametrize("size", [(1280, 1000), (320, 740)])
def test_offline_terrain_modes_clock_and_trail(scene_path, playwright_env, tmp_path, size):
    browser, _ = playwright_env
    mobile = size[0] < 600
    bundle = _terrain_zip(tmp_path, json.loads(scene_path.read_text()))
    with offline_site(bundle) as origin:
        page = browser.new_page(viewport=dict(zip(("width", "height"), size)), is_mobile=mobile, has_touch=mobile)
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, f"{origin}/{TERRAIN_DEFAULT}/")
        assert page.get_by_role("button", name="Quadratic").get_attribute("aria-pressed") == "true"
        assert page.locator("#support-key").is_visible() and page.locator("#curvature").is_visible()
        assert not page.locator("#flight").is_visible()
        target = os.getenv("CROSSWIND_TEST_STILLS")
        _terrain(page, TERRAIN_DEFAULT, size, Path(target) if target else None, False)

        page.get_by_role("button", name="Fixed", exact=True).click()
        on = _scrub_update(page, 200)
        pixels = _pixels(page, "#world canvas")
        cyan = page.get_by_label("Cyan", exact=True)
        assert on["heads"][0] and on["heads"][1] is None
        cyan.check()
        assert page.evaluate("crosswind.state().heads.every(Boolean)")
        trail = page.get_by_label("Trail", exact=True)
        trail.uncheck()
        assert cyan.is_checked() and not page.locator('#legend [data-role="replica"]').is_visible()
        off = page.evaluate("crosswind.state()")
        assert off["heads"] == [None, None] and off["segments"] == [0, 0]
        assert off["camera"] == on["camera"] and off["surfaceTriangles"] == on["surfaceTriangles"]
        assert ImageChops.difference(pixels, _pixels(page, "#world canvas")).getbbox()
        trail.check()
        assert page.evaluate("crosswind.state().heads.every(Boolean)")

        before, after = page.evaluate("""() => {
          document.querySelector('#play').click();
          const before = crosswind.state();
          document.querySelector('[data-strategy="metric"]').click();
          return [before, crosswind.state()];
        }""")
        assert before["playing"] and after["playing"] and before["elapsed"] == after["elapsed"]
        assert before["index"] == after["index"] and after["mode"] == "fixed"
        page.get_by_role("button", name="Pause", exact=True).click()
        assert not cyan.is_visible() and page.locator("#legend").inner_text() == "Fitted route"
        assert _scrub_update(page, 50)["heads"] == [None]
        page.get_by_role("button", name="Next sample").click()
        state = page.evaluate("crosswind.state()")
        assert state["index"] == 51 and state["heads"][0] and state["segments"] == [49]
        page.get_by_role("button", name="Previous sample").click()
        assert page.evaluate("crosswind.state().index") == 50
        page.get_by_role("button", name="Recorded trail in Projection").click()
        assert cyan.is_checked() and page.evaluate("crosswind.state().view") == "terrain-complete-quadratic-projection"

        page.get_by_role("button", name="Free", exact=True).click()
        page.locator("#world canvas").scroll_into_view_if_needed()
        camera = page.evaluate("crosswind.state().camera")
        box = page.locator("#world canvas").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        if mobile:
            cdp = page.context.new_cdp_session(page)
            for event, points in (("touchStart", [{"x": x, "y": y}]),
                                  ("touchMove", [{"x": x + 65, "y": y + 28}]), ("touchEnd", [])):
                cdp.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
        else:
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 65, y + 28, steps=4)
            page.mouse.up()
        page.wait_for_function("v => JSON.stringify(crosswind.state().camera) !== JSON.stringify(v)", arg=camera)
        _terrain_frame(page, "terrain-orbit", None)
        page.get_by_role("button", name="Reset camera").click()
        assert page.evaluate("crosswind.state().camera") == pytest.approx(camera)

        entries = {url.removeprefix(origin + "/").split("/")[0] for url in requests if url.endswith("/scene.json")}
        assert entries == set(TERRAIN_KEYS)
        assert not errors and all(url.startswith(origin + "/") for url in requests)
        render.ready_page(page, f"{origin}/whole/")
        assert not page.locator("#variants").is_visible() and page.locator("#flight").is_visible()
        page.close()


def test_standalone_terrain_film_frames(scene_path, playwright_env):
    browser, _ = playwright_env
    packet = _terrain_scene(json.loads(scene_path.read_text()), "terrain-acquisition-quadratic-metric")
    with render.local_viewer(json.dumps(packet).encode()) as origin:
        page = browser.new_page(viewport={"width": 360, "height": 640})
        requests = []
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, f"{origin}/?export=1&camera=fixed")
        for t, visible in ((.5, False), (1.0, True), (10, True), (19.49, True), (19.5, False), (20, False)):
            state = _seek(page, t)
            assert bool(state["heads"][0]) == visible and state["surfaceTriangles"] > 0
            assert page.locator("#legend span").is_visible() == visible
            assert not page.locator("#variants").is_visible() and not page.locator("#controls").is_visible()
            assert page.locator("#portrait").bounding_box()["height"] == 640
            assert page.locator("#heading").bounding_box()["height"] <= page.locator("#world").bounding_box()["y"]
            assert max(ImageStat.Stat(_pixels(page, "#world canvas")).stddev) > 1
        assert [url for url in requests if url.endswith("scene.json")] == [f"{origin}/scene.json"]
        page.close()


def test_unavailable_terrain_view_stays_on_accepted_update(scene_path, playwright_env, tmp_path):
    browser, _ = playwright_env
    missing = "terrain-acquisition-quadratic-metric"
    bundle = _terrain_zip(tmp_path, json.loads(scene_path.read_text()), missing=missing)
    with offline_site(bundle) as origin:
        page = browser.new_page()
        requests = []
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, f"{origin}/{TERRAIN_DEFAULT}/")
        before = _scrub_update(page, 80)
        page.get_by_role("button", name="Metric reconstruction", exact=True).click()
        assert page.evaluate("crosswind.state()") == before
        assert "Invalid reconstructed cells" in page.locator("#view-status").inner_text()
        assert not any(f"/{missing}/" in url for url in requests)
        page.get_by_role("button", name="Affine", exact=True).click()
        page.get_by_role("button", name="Metric reconstruction", exact=True).click()
        assert page.evaluate("crosswind.state().index") == 80
        assert page.locator("#view-status").is_hidden()
        page.close()


def test_silent_terrain_film_decoded(scene_path, playwright_env, tmp_path):
    _, executable = playwright_env
    if not all(shutil.which(command) for command in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and FFprobe are required")
    packet = _terrain_scene(json.loads(scene_path.read_text()), TERRAIN_DEFAULT)
    packet.update(duration=4, hold=.5, captions=[])
    source = tmp_path / "terrain.json"
    source.write_text(json.dumps(packet))
    dest = tmp_path / "terrain-film"
    browser_arg = ["--browser", executable] if executable else []
    subprocess.run([sys.executable, "-m", "mathematical_art.rendering.render", "export", str(source), str(dest),
                    "--camera", "fixed", "--width", "360", "--fps", "4", "--software", *browser_arg],
                   check=True, timeout=90)
    manifest = json.loads((dest / "manifest.json").read_text())
    states = manifest["sampled_frames"]
    assert manifest["frame_count"] == 16
    assert [bool(s["heads"][0]) for s in states] == [False, False, True, True, True, False]
    assert all(s["heads"][1] is None for s in states)
    assert len({tuple(s["camera"]) for s in states}) == 1
    assert len({s["surfaceTriangles"] for s in states}) == 1 and states[0]["surfaceTriangles"] > 0
    assert Image.open(dest / "poster.png").size == (360, 640)
    assert Image.open(dest / "contact.png").size == (556, 652)
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(dest / "film.mp4"), "-vf",
                                       "select=eq(n\\,0)+eq(n\\,12)+eq(n\\,15),crop=360:280:0:140",
                                       "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", "rgb24",
                                       "-f", "rawvideo", "-"])
    stride = 360 * 280 * 3
    assert len(decoded) == 3 * stride
    opening, traced, closing = [Image.frombytes("RGB", (360, 280), decoded[i:i + stride])
                                for i in range(0, len(decoded), stride)]
    hold_change = max(ImageStat.Stat(ImageChops.difference(opening, closing)).mean)
    trail_change = max(ImageStat.Stat(ImageChops.difference(opening, traced)).mean)
    assert max(ImageStat.Stat(opening).stddev) > 1 and trail_change > hold_change
