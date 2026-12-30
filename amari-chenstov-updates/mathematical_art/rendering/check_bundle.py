"""Check a delivered viewer ZIP on an isolated localhost origin."""

from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import argparse
from pathlib import Path
import shutil
import tempfile
from threading import Thread
import zipfile

from PIL import Image, ImageStat
import io

from .render import launch_browser, ready_page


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


def check(bundle, browser_path, output):
    from playwright.sync_api import sync_playwright

    with offline_site(bundle) as origin, sync_playwright() as engine:
        browser = launch_browser(engine, browser_path, True)
        try:
            for key, size in [("tracking", (390, 844)), ("whole", (1280, 1000)),
                              ("sde-small", (360, 740)), ("whole-global", (390, 844))]:
                page = browser.new_page(viewport={"width": size[0], "height": size[1]})
                path_errors = []
                page.on("requestfailed", lambda req: path_errors.append(req.url))
                page.on("response", lambda resp: path_errors.append(resp.url) if resp.status >= 400 else None)
                page.route("**/*", lambda route: route.continue_() if
                           route.request.url.startswith(origin + "/") else route.abort())
                ready_page(page, f"{origin}/{key}/")
                data = page.evaluate("""() => {
                  crosswind.setCamera('fixed');
                  const a = crosswind.seek(crosswind.duration * .23);
                  const b = crosswind.seek(crosswind.duration * .68);
                  return {a, b};
                }""")
                assert data["a"]["index"] < data["b"]["index"] and not path_errors
                assert data["a"]["camera"] == data["b"]["camera"]
                canvas = Image.open(io.BytesIO(page.locator("#world canvas").screenshot())).convert("RGB")
                assert max(ImageStat.Stat(canvas).stddev) > 5
                assert page.locator("body").evaluate("e => e.scrollWidth === innerWidth")
                headings = page.locator("#description h2").all_text_contents()
                if headings:
                    assert headings == ["How the paths are made",
                                        "Where the geometry comes from", "The game"]
                    notes = page.locator("#description p").all_text_contents()
                    assert len(notes) == 3 and all(note.strip() for note in notes)
                    assert "exact conditional Fisher" in notes[1]
                    assert "Crosswind" in notes[2]
                frame = page.locator("#portrait").screenshot()
                if output:
                    output.mkdir(parents=True, exist_ok=True)
                    (output / f"{key}.png").write_bytes(frame)
                    if headings:
                        page.locator("#description").screenshot(path=str(output / f"{key}-notes.png"))
                print(f"{key}: {size[0]} x {size[1]}, motion and offline assets verified")
                page.close()
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--browser", default=shutil.which("google-chrome"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check(args.bundle, args.browser, args.output)


if __name__ == "__main__":
    main()
