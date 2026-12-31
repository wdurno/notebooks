"""Serve portable Crosswind scenes and export their fixed-clock frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
ASSETS = ("index.html", "style.css", "scene.js", "viewer.js", "surface.js", "flight.js", "living.js")
THREE = (
    "three/-/three-0.180.0.tgz",
    "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144",
    ("LICENSE", "build/three.module.min.js", "build/three.core.min.js", "examples/jsm/controls/OrbitControls.js",
     "examples/jsm/lines/LineSegments2.js", "examples/jsm/lines/LineSegmentsGeometry.js", "examples/jsm/lines/LineMaterial.js"),
)
LUCIDE = (
    "lucide-static/-/lucide-static-0.544.0.tgz",
    "d9a02c0c521db920136414cdc916f365dd01db426c371735091eab61af9c94af",
    ("LICENSE", *(f"icons/{name}.svg" for name in ("play", "pause", "skip-back", "skip-forward", "rotate-ccw", "sliders-horizontal"))),
)


def install_vendor(three_archive: Path | None, lucide_archive: Path | None) -> None:
    VENDOR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=VENDOR) as temp:
        for archive, (url, digest, files), prefix in (
            (three_archive, THREE, Path()), (lucide_archive, LUCIDE, Path("lucide")),
        ):
            if archive is None:
                archive = Path(temp) / Path(url).name
                with urllib.request.urlopen(f"https://registry.npmjs.org/{url}", timeout=60) as source, archive.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
            with archive.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise ValueError(f"Pinned dependency checksum mismatch: {archive}")
            with tarfile.open(archive, "r:gz") as tar:
                for name in files:
                    source = tar.extractfile(f"package/{name}")
                    if source is None:
                        raise ValueError(f"Missing dependency file: {name}")
                    dest = Path(temp) / prefix / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source, dest.open("wb") as output:
                        shutil.copyfileobj(source, output)
        for spec, prefix in ((THREE, Path()), (LUCIDE, Path("lucide"))):
            for name in spec[2]:
                dest = VENDOR / prefix / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                (Path(temp) / prefix / name).replace(dest)


def assert_vendor() -> None:
    if not all((VENDOR / prefix / name).is_file() for spec, prefix in ((THREE, Path()), (LUCIDE, Path("lucide"))) for name in spec[2]):
        raise ValueError("Offline viewer assets missing; run the rendering `setup` command")


def load_scene(path: Path, expected: str | None = None) -> tuple[bytes, str]:
    blob = path.read_bytes()
    payload = json.loads(blob)
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("Expected a version-1 scene JSON object")
    digest = hashlib.sha256(blob).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Scene hash mismatch: expected {expected}, found {digest}")
    return blob, digest


def build_server(blob: bytes, port: int = 0) -> ThreadingHTTPServer:
    assert_vendor()
    routes = {"/": HERE / "index.html", **{f"/assets/{name}": HERE / name for name in ASSETS}}
    routes.update({f"/vendor/{name}": VENDOR / name for name in THREE[2]})
    routes.update({f"/vendor/lucide/{name}": VENDOR / "lucide" / name for name in LUCIDE[2]})

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/scene.json":
                body, mime = blob, "application/json"
            elif path in routes:
                body = routes[path].read_bytes()
                mime = mimetypes.guess_type(path)[0] or ("text/html" if path == "/" else "application/octet-stream")
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


@contextmanager
def local_viewer(blob: bytes):
    with build_server(blob) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


def launch_browser(playwright, executable: str | None, software: bool):
    args = ["--enable-unsafe-swiftshader", "--disable-dev-shm-usage"]
    if software:
        args += ["--use-angle=swiftshader"]
    return playwright.chromium.launch(executable_path=executable, args=args)


def ready_page(page, url: str) -> None:
    origin = urllib.parse.urlsplit(url).netloc
    page.route("**/*", lambda route: route.continue_() if urllib.parse.urlsplit(route.request.url).netloc == origin else route.abort())
    page.goto(url, wait_until="networkidle")
    page.wait_for_function("window.crosswind !== undefined", timeout=20_000)
    error = page.evaluate("window.crosswind.error ?? null")
    if error:
        raise RuntimeError(error)
    page.evaluate("document.fonts.ready")


def _srt_time(seconds: float) -> str:
    seconds, milliseconds = divmod(round(seconds * 1_000), 1_000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def _captions(scene: dict, duration: float, start: float) -> str:
    lines = []
    for cue in scene.get("captions", []):
        lo = max(0, scene["duration"] * cue["start"] - start)
        hi = min(duration, scene["duration"] * cue["end"] - start)
        if hi > lo:
            lines.append(f"{len(lines) + 1}\n{_srt_time(lo)} --> {_srt_time(hi)}\n{cue['text']}\n")
    return "\n".join(lines)


def _tool_version(command: str) -> str:
    return subprocess.check_output([command, "-version"], text=True).splitlines()[0]


def _movie_info(movie: Path) -> dict:
    response = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(movie)])
    return json.loads(response)["streams"]


def export(args: argparse.Namespace) -> None:
    from playwright.sync_api import sync_playwright

    blob, digest = load_scene(args.scene, args.expected_scene_sha256)
    scene = json.loads(blob)
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Export directory already exists: {output}")
    width = args.width
    if width not in (360, 720, 1080) or args.fps < 1 or args.start < 0 or args.start >= scene["duration"]:
        raise ValueError("Invalid export width, FPS or start time")
    duration = scene["duration"] - args.start
    frames = round(duration * args.fps) if args.frames is None else args.frames
    if not 1 <= frames <= round(duration * args.fps):
        raise ValueError("Frame count is outside the scene clock")
    output.parent.mkdir(exist_ok=True, parents=True)
    tool = _tool_version("ffmpeg")
    begin = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as work:
        dest = Path(work) / "render"
        dest.mkdir()
        query = urllib.parse.urlencode(dict(export=1, camera=args.camera, whitelabel=int(args.whitelabel),
                                            captions=int(args.burn_captions), labels=int(not args.no_labels),
                                            samples=int(args.samples), contour=int(not args.no_contour)))
        movie = dest / "film.mp4"
        with local_viewer(blob) as url, sync_playwright() as p:
            browser = launch_browser(p, args.browser, args.software)
            try:
                page = browser.new_page(viewport={"width": 360, "height": 640}, device_scale_factor=width / 360)
                ready_page(page, f"{url}/?{query}")
                gpu = page.evaluate("crosswind.gpu")
                decoder = browser.version
                samples = []
                selected = sorted({round(i * (frames - 1) / 5) for i in range(6)})
                encoder_args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(args.fps),
                                "-vcodec", "png", "-i", "pipe:0", "-map", "0:v:0", "-an", "-c:v", "libx264",
                                "-profile:v", "baseline", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
                with subprocess.Popen(encoder_args, stdin=subprocess.PIPE) as encoder:
                    try:
                        for index in range(frames):
                            seconds = args.start + index / args.fps
                            state = page.evaluate("time => crosswind.seek(time)", seconds)
                            frame = page.screenshot(type="png", animations="disabled", timeout=20_000)
                            encoder.stdin.write(frame)
                            if index == round((frames - 1) * 0.6):
                                (dest / "poster.png").write_bytes(frame)
                            if index in selected:
                                samples.append({"frame": index, **state})
                    finally:
                        encoder.stdin.close()
                    if encoder.wait() != 0:
                        raise RuntimeError("FFmpeg failed to encode the frame stream")
            finally:
                browser.close()
        streams = _movie_info(movie)
        height = width * 16 // 9
        if len(streams) != 1 or any(streams[0].get(k) != v for k, v in {
            "codec_name": "h264", "codec_type": "video", "width": width, "height": height,
            "pix_fmt": "yuv420p", "nb_read_frames": str(frames),
        }.items()):
            raise RuntimeError(f"Decoded output failed stream checks: {streams}")
        cols = min(3, len(selected))
        rows = (len(selected) + cols - 1) // cols
        select = "+".join(f"eq(n\\,{frame})" for frame in selected)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(movie), "-vf",
                        f"select={select},scale=180:320,tile={cols}x{rows}:padding=4:margin=4:color=0x0b171d",
                        "-frames:v", "1", "-update", "1", str(dest / "contact.png")], check=True)
        srt = _captions(scene, frames / args.fps, args.start)
        if srt:
            (dest / "captions.srt").write_text(srt, encoding="utf-8")
        source_digest = hashlib.sha256()
        for name in (*ASSETS, "render.py"):
            source_digest.update(name.encode() + b"\0" + (HERE / name).read_bytes() + b"\0")
        manifest = {"schema": 1, "scene_sha256": digest, "renderer_sha256": source_digest.hexdigest(),
                    "scene_title": scene["title"],
                    "scene_meta": scene.get("meta", {}), "width": width, "height": height,
                    "frame_count": frames, "fps": args.fps, "start": args.start, "duration": frames / args.fps,
                    "camera": args.camera, "whitelabel": args.whitelabel, "burn_captions": args.burn_captions,
                    "labels": not args.no_labels, "contour": not args.no_contour, "sample_steps": args.samples,
                    "three": "0.180.0", "lucide": "0.544.0", "playwright": "1.56.0", "browser": decoder,
                    "ffmpeg": tool, "renderer": gpu, "wall_seconds": round(time.perf_counter() - begin, 3),
                    "sampled_frames": samples}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (dest / "COMPLETED").touch()
        os.rename(dest, output)
    print(f"Exported {frames} frames to {output} in {manifest['wall_seconds']:.1f} s ({gpu})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    setup = subs.add_parser("setup", help="install pinned local Three.js and Lucide assets")
    setup.add_argument("--three-archive", type=Path)
    setup.add_argument("--lucide-archive", type=Path)
    serve = subs.add_parser("serve", help="serve the offline viewer and one scene")
    render = subs.add_parser("export", help="export a silent cut, poster and decoded contact sheet")
    for sub in (serve, render):
        sub.add_argument("scene", type=Path)
        sub.add_argument("--expected-scene-sha256")
    serve.add_argument("--port", type=int, default=8765)
    render.add_argument("output", type=Path)
    render.add_argument("--browser", help="optional system Chromium/Chrome executable; default uses Playwright Chromium")
    render.add_argument("--software", action="store_true", help="use SwiftShader instead of default browser selection")
    render.add_argument("--width", type=int, default=720)
    render.add_argument("--fps", type=int, default=30)
    render.add_argument("--start", type=float, default=0.0)
    render.add_argument("--frames", type=int)
    render.add_argument("--camera", choices=["fixed", "cinematic"], default="cinematic")
    render.add_argument("--whitelabel", action="store_true")
    render.add_argument("--burn-captions", action="store_true")
    render.add_argument("--no-labels", action="store_true")
    render.add_argument("--no-contour", action="store_true")
    render.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    if args.command == "setup":
        install_vendor(args.three_archive, args.lucide_archive)
    elif args.command == "serve":
        blob, digest = load_scene(args.scene, args.expected_scene_sha256)
        with build_server(blob, args.port) as http:
            print(f"http://127.0.0.1:{http.server_port}/  scene {digest}", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        export(args)


if __name__ == "__main__":
    main()
