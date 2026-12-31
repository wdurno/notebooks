"""Check a delivered viewer ZIP on an isolated localhost origin."""

from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from threading import Thread
import zipfile

from PIL import Image, ImageStat
import io

from .render import launch_browser, ready_page
from .descriptions import LANDSCAPE_KEYS, TERRAIN_KEYS


ORIGINAL_KEYS = ("tracking", "whole", "sde-small", "whole-global", "sde", "sde-large", "adapter")
TERRAIN_DEFAULT = "terrain-acquisition-quadratic-projection"
GAIN_KEY = "directional-adaptation"
LIVING_KEY = "living-terrain"


@contextmanager
def offline_site(bundle):
    with tempfile.TemporaryDirectory() as temporary:
        with zipfile.ZipFile(bundle) as archive:
            for item in archive.namelist():
                p = Path(item)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("ZIP cannot escape the isolated site")
            archive.extractall(temporary)
        with ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: SimpleHTTPRequestHandler(
                *a, directory=temporary, **k)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()


def _frame(page, key, output, *, landscape=False):
    canvas = Image.open(io.BytesIO(page.locator("#world canvas").screenshot())).convert("RGB")
    assert max(ImageStat.Stat(canvas).stddev) > (1 if landscape else 5), f"{key}: blank 3D view"
    assert page.locator("body").evaluate("e => e.scrollWidth === innerWidth"), f"{key}: horizontal overflow"
    if output:
        output.mkdir(parents=True, exist_ok=True)
        page.locator("#portrait").screenshot(path=str(output / f"{key}.png"))
        if page.locator("#description h2").count():
            page.locator("#description").screenshot(path=str(output / f"{key}-notes.png"))


def _original(page, key, output):
    data = page.evaluate("""() => {
      crosswind.setCamera('fixed');
      const a = crosswind.seek(crosswind.duration * .23);
      const b = crosswind.seek(crosswind.duration * .68);
      return {a, b};
    }""")
    assert data["a"]["index"] < data["b"]["index"]
    assert data["a"]["camera"] == data["b"]["camera"]
    assert not page.locator("#variants").is_visible()
    headings = page.locator("#description h2").all_text_contents()
    if headings:
        assert headings == ["How the paths are made", "Where the geometry comes from", "The game"]
        notes = page.locator("#description p").all_text_contents()
        assert len(notes) == 3 and all(note.strip() for note in notes)
        assert "exact conditional Fisher" in notes[1]
        assert "Crosswind" in notes[2]
    _frame(page, key, output)


def _landscape_frame(page, key, output):
    notes = page.locator("#description p").all_text_contents()
    assert notes and all(note.strip() for note in notes), f"{key}: missing reader notes"
    _frame(page, key, output, landscape=True)


def _switch(page, selector, key, *, allow_unavailable=False):
    result = page.locator(selector).evaluate("""button => {
      const before = crosswind.state();
      button.click();
      return {before, after: crosswind.state(), unavailable: button.hasAttribute('data-unavailable')};
    }""")
    before, after = result["before"], result["after"]
    assert all(before[field] == after[field] for field in ("elapsed", "index", "mode", "playing"))
    if result["unavailable"]:
        assert allow_unavailable, f"{key}: {page.locator('#view-status').inner_text()}"
        assert after["view"] == before["view"] and page.locator("#view-status").is_visible()
        return False
    assert after["view"] == key
    return True


def _landscape(page, available, size, output, allow_unavailable):
    page.evaluate("""() => {
      crosswind.setCamera('free');
      crosswind.seek(crosswind.duration * .12);
    }""")
    if page.locator("#reveal").is_visible():
        page.get_by_label("Full surface").check()
    page.evaluate("crosswind.seek(crosswind.duration * .63)")
    _landscape_frame(page, f"{available}-{size[0]}", output)
    steps = [
        ('[data-centerline="smoothed"]', "landscape-smoothed-projection"),
        ('[data-strategy="metric"]', "landscape-smoothed-metric"),
        ('[data-centerline="observed"]', "landscape-observed-metric"),
        ('[data-strategy="projection"]', "landscape-observed-projection"),
    ]
    if allow_unavailable:
        _, center, strategy = available.split("-")
        other_center = "smoothed" if center == "observed" else "observed"
        other_strategy = "metric" if strategy == "projection" else "projection"
        steps = [(f'[data-centerline="{other_center}"]', f"landscape-{other_center}-{strategy}"),
                 (f'[data-strategy="{other_strategy}"]', f"landscape-{center}-{other_strategy}")]

    for selector, key in steps:
        page.evaluate("""() => {
          document.querySelector('#play').click();
          crosswind.seek(crosswind.duration * .55);
        }""")
        assert page.evaluate("crosswind.state().playing")
        changed = _switch(page, selector, key, allow_unavailable=allow_unavailable)
        page.evaluate("""() => {
          if (crosswind.state().playing) document.querySelector('#play').click();
          crosswind.seek(crosswind.duration * .63);
        }""")
        if changed:
            _landscape_frame(page, f"{key}-{size[0]}", output)
            if allow_unavailable:
                first, second = available.split("-")[1:]
                _switch(page, f'[data-centerline="{first}"]' if "centerline" in selector else
                        f'[data-strategy="{second}"]', available)


def _scrub_update(page, update):
    return page.locator("#scrub").evaluate("""(slider, update) => {
      slider.value = update;
      slider.dispatchEvent(new Event('input', {bubbles: true}));
      return crosswind.state();
    }""", update)


def _terrain_frame(page, key, output):
    assert page.locator("#description h2").count(), f"{key}: missing reader notes"
    assert page.evaluate("crosswind.state().surfaceTriangles > 0"), f"{key}: no terrain triangles"
    def bounds(selector):
        box = page.locator(selector).bounding_box()
        return box["y"], box["y"] + box["height"]

    canvas_top, canvas_bottom = bounds("#world canvas")
    assert bounds("#heading")[1] <= canvas_top, f"{key}: title overlaps terrain"
    assert canvas_bottom <= bounds("#annotations")[0], f"{key}: annotations overlap terrain"
    assert canvas_bottom <= bounds("#folio")[0], f"{key}: clock overlaps terrain"
    assert canvas_bottom <= bounds("#controls")[0], f"{key}: controls overlap terrain"
    _frame(page, key, output, landscape=True)


def _terrain(page, key, size, output, allow_unavailable):
    opening = page.evaluate("crosswind.state()")
    assert opening["mode"] == "free" and opening["index"] == 0
    assert not page.get_by_label("Cyan", exact=True).is_checked()
    assert page.get_by_label("Trail", exact=True).is_checked()
    page.get_by_label("Trail", exact=True).uncheck()
    off = _scrub_update(page, 180)
    assert off["surfaceTriangles"] == opening["surfaceTriangles"]
    assert not any(off["heads"]) and not any(off["segments"])
    _terrain_frame(page, f"{key}-{size[0]}-trail-off", output)
    page.get_by_label("Trail", exact=True).check()
    _terrain_frame(page, f"{key}-{size[0]}", output)
    if allow_unavailable:
        return  # Each available entry is checked directly when the gallery is partial.

    for selector, target in (
        ('[data-degree="affine"]', 'terrain-acquisition-affine-projection'),
        ('[data-strategy="metric"]', 'terrain-acquisition-affine-metric'),
        ('[data-degree="quadratic"]', 'terrain-acquisition-quadratic-metric'),
        ('[data-period="complete"]', 'terrain-complete-quadratic-metric'),
        ('[data-degree="affine"]', 'terrain-complete-affine-metric'),
        ('[data-strategy="projection"]', 'terrain-complete-affine-projection'),
        ('[data-degree="quadratic"]', 'terrain-complete-quadratic-projection'),
    ):
        page.locator(selector).click()
        state = page.evaluate("crosswind.state()")
        assert state["view"] == target and state["index"] == 180 and state["mode"] == "free"
        _terrain_frame(page, f"{target}-{size[0]}", output)
    assert _scrub_update(page, 650)["index"] == 650
    page.locator('[data-period="acquisition"]').click()
    assert page.evaluate("crosswind.state().index") == 200
    assert page.locator("#film-time").text_content() == "Update 200 / 200"
    page.locator('[data-period="complete"]').click()
    assert page.evaluate("crosswind.state().index") == 200
    assert page.locator("#film-time").text_content() == "Update 200 / 1000"


def _gain(page, key, size, output, _allow_unavailable):
    packet = page.evaluate("() => fetch('./scene.json').then(r => r.json())")
    last = len(packet["clockTimes"]) - 1
    opening = page.evaluate("crosswind.state()")
    assert opening["mode"] == "free" and opening["index"] == 0
    assert opening["surfaceTriangles"] > 0 and not page.locator("#variants").is_visible()
    assert page.locator("audio, video").count() == 0
    for update in (0, last // 2, last - 1, last):
        state = _scrub_update(page, update)
        assert state["index"] == update
        assert page.locator("#film-time").text_content() == f"Update {update} / {last}"
        for i, role in enumerate(("scalar", "matrix")):
            if update == last:
                assert state["responses"][i] is None
                continue
            response = state["responses"][i]
            expected = packet["gainResponse"][role][update]["semiaxes"]
            assert response["center"] == state["heads"][i + 1]
            assert response["semiaxes"] == expected
            assert response["point"] == (expected[0] == 0)
    page.get_by_role("button", name="Previous sample").click()
    assert page.evaluate("crosswind.state().index") == last - 1
    page.get_by_role("button", name="Next sample").click()
    assert page.evaluate("crosswind.state().index") == last

    snapshot = _scrub_update(page, last // 2)
    for i, label in enumerate(("Teacher trail", "B trail", "D trail")):
        control = page.get_by_label(label, exact=True)
        control.uncheck()
        hidden = page.evaluate("crosswind.state()")
        assert hidden["segments"] == [0 if j == i else n for j, n in enumerate(snapshot["segments"])]
        assert hidden["heads"] == snapshot["heads"] and hidden["responses"] == snapshot["responses"]
        control.check()
    toggle = page.get_by_label("Responses", exact=True)
    toggle.uncheck()
    assert page.evaluate("crosswind.state().responses") == [None, None]
    toggle.check()
    assert page.evaluate("crosswind.state().responses") == snapshot["responses"]
    assert page.locator("#gain-key").is_visible()
    _terrain_frame(page, f"{key}-{size[0]}", output)

    canvas = page.locator("#world canvas")
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    if size[0] < 600:
        cdp = page.context.new_cdp_session(page)
        for event, points in (("touchStart", [{"x": x, "y": y}]),
                              ("touchMove", [{"x": x + 60, "y": y + 20}]), ("touchEnd", [])):
            cdp.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
    else:
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 60, y + 20, steps=4)
        page.mouse.up()
    page.wait_for_function("prior => crosswind.state().camera.some((v,i) => v !== prior[i])", arg=snapshot["camera"])
    page.get_by_role("button", name="Play", exact=True).click()
    page.wait_for_function("prior => crosswind.state().index > prior", arg=snapshot["index"])
    if page.evaluate("crosswind.state().playing"):
        page.get_by_role("button", name="Pause", exact=True).click()
    assert not page.evaluate("crosswind.state().playing")


def _living(page, series, size, output):
    def state():
        return page.evaluate("crosswind.state()")

    def wait(scene_id):
        page.wait_for_function("id => crosswind.state().view === id", arg=scene_id)
        assert state()["surfaceTriangles"] > 0, scene_id

    def button(control, value):
        page.locator(f'#variants [data-{control}="{value}"]').click()

    detail = page.locator("#living-detail")

    def set_detail(index):
        detail.evaluate("""(e, i) => {
          e.value = i;
          e.dispatchEvent(new Event('input', {bubbles: true}));
        }""", index)

    opening = state()
    assert opening["view"] == series["default"] and opening["mode"] == "free" and opening["index"] == 0
    gold, white, cyan = [page.locator(f"#living-{name} input") for name in ("gold", "white", "cyan")]
    assert gold.is_checked() and white.is_checked() and not cyan.is_checked()
    _scrub_update(page, 150)
    if page.locator("#living-reference-end").is_visible():
        end = int(page.locator("#living-reference-end").inner_text().rstrip(".").split()[-1])
        if end < 200:
            terminal = _scrub_update(page, end + 1)
            assert terminal["heads"][1] is None
            _scrub_update(page, min(150, end))
    _terrain_frame(page, f"{LIVING_KEY}-{size[0]}-paths", output)
    if output and size[0] >= 600:
        page.locator("#portrait").screenshot(path=str(output / "poster.png"))
        page.locator("#living-controls").screenshot(path=str(output / "fidelity.png"))
    gold.uncheck()
    assert state()["heads"][0] is None and not state()["segments"][0]
    if white.is_visible():
        before = state()["segments"][1]
        white.uncheck()
        assert state()["heads"][1] is None and not state()["segments"][1]
        white.check()
        assert state()["segments"][1] == before and not state()["segments"][0]
        white.uncheck()
    assert not any(state()["heads"]) and not any(state()["segments"])
    _terrain_frame(page, f"{LIVING_KEY}-{size[0]}-bare", output)
    gold.check()
    if white.is_visible():
        white.check()

    # Orbit before switching; check both stored pose and actual canvas motion.
    canvas = page.locator("#world canvas")
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    snapshot = state()
    if size[0] >= 600:
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 55, y + 15, steps=3)
        page.mouse.up()
        page.mouse.wheel(0, -120)
    else:
        session = page.context.new_cdp_session(page)
        for event, points in (("touchStart", [{"x": x, "y": y}]),
                              ("touchMove", [{"x": x + 55, "y": y + 15}]), ("touchEnd", [])):
            session.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
        session.detach()
    page.wait_for_function("p => crosswind.state().camera.some((v,i) => Math.abs(v-p[i]) > 1e-5)", arg=snapshot["camera"])
    pose = state()

    for period in ("acquisition", "complete"):
        block = series["periods"][period]
        button("period", period)
        page.wait_for_function("p => crosswind.state().view.startsWith(p + '-')", arg=period)
        for method in ("projection", "metric"):
            stops = block["stops"]
            usable = [i for i, stop in enumerate(stops) if stop[method]]
            button("strategy", "projection")
            if state()["detail"] == "affine":
                page.locator("#living-affine").click()
            if usable:
                set_detail(usable[0])
                wait(stops[usable[0]]["projection"])
                button("strategy", method)
                for i in usable:
                    set_detail(i)
                    wait(stops[i][method])
                    view = state()
                    assert view["mode"] == pose["mode"] and view["index"] == pose["index"]
                    for key in ("camera", "cameraTarget"):
                        assert max(abs(a - b) for a, b in zip(view[key], pose[key])) < 1e-8, key
                    assert view["cameraZoom"] == pose["cameraZoom"]
                    assert view["fidelity"]["valid"] <= view["fidelity"]["eligible"]
                    assert page.locator("#fidelity-coverage").inner_text() == (
                        f"{view['fidelity']['valid']} / {view['fidelity']['eligible']}")
                    assert page.locator("#fidelity-reconstruction").inner_text() != ""
                    assert page.evaluate("() => document.body.scrollWidth === innerWidth")
                if method == "metric" and len(usable) < len(stops):
                    before = state()["view"]
                    set_detail(next(i for i in range(len(stops)) if i not in usable))
                    assert page.locator("#view-status").is_visible() and state()["view"] == before
            elif method == "metric" and block["affine"]["metric"]:
                page.locator("#living-affine").click()
                wait(block["affine"]["projection"])
                button("strategy", "metric")
                wait(block["affine"]["metric"])
                page.locator("#living-affine").click()
                assert page.locator("#view-status").is_visible()
                continue
            if block["affine"][method]:
                page.locator("#living-affine").click()
                wait(block["affine"][method])
                page.locator("#living-affine").click()
                wait(stops[usable[-1]][method])

    button("period", "complete")
    page.wait_for_function("crosswind.state().view.startsWith('complete-')")
    button("strategy", "projection")
    last = len(series["periods"]["complete"]["stops"]) - 1
    final_id = series["periods"]["complete"]["stops"][last]["projection"]
    if state()["detail"] == "affine":
        page.locator("#living-affine").click()
    set_detail(last)
    wait(final_id)
    _scrub_update(page, 700)
    button("period", "acquisition")
    page.wait_for_function("crosswind.state().view.startsWith('acquisition-')")
    assert state()["index"] == 200
    button("period", "complete")
    returned = min(last, len(series["periods"]["acquisition"]["stops"]) - 1)
    wait(series["periods"]["complete"]["stops"][returned]["projection"])
    set_detail(last)
    wait(final_id)
    last_id = final_id
    first_id = series["periods"]["complete"]["stops"][0]["projection"]
    _scrub_update(page, 75)
    page.get_by_role("button", name="Play", exact=True).click()
    if last:
        set_detail(0)
        wait(first_id)
        for i in (last, 0, last, 0, last):
            set_detail(i)
        wait(last_id)
        assert state()["playing"] and state()["index"] >= 75
    assert page.evaluate("crosswind.cache().cached <= crosswind.cache().limit && crosswind.cache().pending <= 2")
    page.get_by_role("button", name="Pause", exact=True).click()
    page.locator('[data-camera="fixed"]').click()
    assert state()["mode"] == "fixed"
    stepped = _scrub_update(page, 100)
    page.locator("#next").click()
    assert state()["index"] == stepped["index"] + 1
    page.locator("#prev").click()
    assert state()["index"] == stepped["index"]
    page.locator("#reset").click()
    page.reload()
    page.wait_for_function("window.crosswind?.ready === true")
    assert state()["view"] == last_id


def check(bundle, browser_path, output, *, require_landscape=False, require_originals=False,
          require_terrain=False, require_gain=False, require_living=False, allow_unavailable=False):
    with zipfile.ZipFile(bundle) as archive:
        files = set(archive.namelist())
        living = json.loads(archive.read(f"{LIVING_KEY}/series.json")) if f"{LIVING_KEY}/series.json" in files else None
    originals = [key for key in ORIGINAL_KEYS if f"{key}/scene.json" in files]
    landscape = [key for key in LANDSCAPE_KEYS if f"{key}/scene.json" in files]
    terrain = [key for key in TERRAIN_KEYS if f"{key}/scene.json" in files]
    gain = f"{GAIN_KEY}/scene.json" in files
    if require_living and not living:
        raise ValueError("Missing Living Terrain series")
    if require_gain and not gain:
        raise ValueError(f"Missing gain exhibit: {GAIN_KEY}")
    if require_originals and len(originals) != len(ORIGINAL_KEYS):
        raise ValueError(f"Missing original exhibits: {', '.join(set(ORIGINAL_KEYS) - set(originals))}")
    if landscape or require_landscape:
        if not allow_unavailable and len(landscape) != len(LANDSCAPE_KEYS):
            raise ValueError(f"Missing landscape views: {', '.join(set(LANDSCAPE_KEYS) - set(landscape))}")
        if not any(key.endswith("-projection") for key in landscape):
            raise ValueError("At least one landscape projection must be available")
    if terrain or require_terrain:
        if not allow_unavailable and len(terrain) != len(TERRAIN_KEYS):
            raise ValueError(f"Missing terrain views: {', '.join(key for key in TERRAIN_KEYS if key not in terrain)}")
        if TERRAIN_DEFAULT not in terrain:
            raise ValueError(f"Missing default terrain view: {TERRAIN_DEFAULT}")
    if not originals and not landscape and not terrain and not gain and not living:
        raise ValueError("No recognized scene JSONs in the bundle")

    from playwright.sync_api import sync_playwright

    with offline_site(bundle) as origin, sync_playwright() as engine:
        browser = launch_browser(engine, browser_path, True)
        try:
            jobs = [(key, (1280, 1000) if i % 2 else (390, 844), _original)
                    for i, key in enumerate(originals)]
            entries = landscape if allow_unavailable else landscape[:1]
            jobs += [(key, size, _landscape) for key in entries for size in ((1280, 1000), (390, 844))]
            entries = terrain if allow_unavailable else [TERRAIN_DEFAULT] if terrain else []
            jobs += [(key, size, _terrain) for key in entries for size in ((1280, 1000), (390, 844))]
            if gain:
                jobs += [(GAIN_KEY, size, _gain) for size in ((1280, 1000), (390, 844))]
            if living:
                jobs += [(LIVING_KEY, size, _living) for size in ((1280, 1000), (390, 844))]
            missing = {f"{origin}/{key}/scene.json" for key in (*LANDSCAPE_KEYS, *TERRAIN_KEYS)
                       if key not in landscape and key not in terrain}
            for key, size, verify in jobs:
                phone = size[0] < 600
                page = browser.new_page(viewport={"width": size[0], "height": size[1]},
                                        is_mobile=phone, has_touch=phone)
                errors, requests = [], []

                def response_failed(response):
                    if response.status >= 400 and not (
                        verify is not _original and allow_unavailable and response.status == 404 and response.url in missing
                    ):
                        errors.append(response.url)

                def request_failed(request):
                    if key == LIVING_KEY and "/scenes/" in request.url and request.failure == "net::ERR_ABORTED":
                        return  # Rapid reversals cancel irrelevant prefetches.
                    errors.append(request.url)

                try:
                    page.on("request", lambda request: requests.append(request.url))
                    page.on("requestfailed", request_failed)
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.on("response", response_failed)
                    if key == LIVING_KEY:
                        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort())
                    ready_page(page, f"{origin}/{key}/")
                    if verify is _original:
                        verify(page, key, output)
                    elif verify is _living:
                        verify(page, living, size, output)
                    else:
                        verify(page, key, size, output, allow_unavailable)
                    assert not errors and all(url.startswith(origin + "/") for url in requests), (errors, requests)
                    print(f"{key}: {size[0]} x {size[1]}, controls and offline assets verified")
                finally:
                    page.close()
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--browser", default=shutil.which("google-chrome"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--landscape", action="store_true", help="require the four Phase 7 landscape views")
    parser.add_argument("--terrain", action="store_true", help="require the eight Phase 8 terrain views")
    parser.add_argument("--originals", action="store_true", help="require all seven original exhibits")
    parser.add_argument("--gain", action="store_true", help="require the Phase 6 directional-adaptation exhibit")
    parser.add_argument("--living", action="store_true", help="require the Phase 9 Living Terrain exhibit")
    parser.add_argument("--allow-unavailable", action="store_true",
                        help="allow missing terrain or landscape views")
    args = parser.parse_args()
    check(args.bundle, args.browser, args.output, require_landscape=args.landscape,
          require_originals=args.originals, require_terrain=args.terrain, require_gain=args.gain,
          require_living=args.living, allow_unavailable=args.allow_unavailable)


if __name__ == "__main__":
    main()
