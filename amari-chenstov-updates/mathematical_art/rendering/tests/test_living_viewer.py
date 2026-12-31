import json
import os
from pathlib import Path
import zipfile

import pytest

from mathematical_art import living_viewer
from mathematical_art.campaign_state import Campaign


def _legacy_fixture(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("index.html", '<html><ol><li><a href="directional-adaptation/">Gain</a></li></ol></html>')
        archive.writestr("directional-adaptation/scene.json", "{}")
        archive.writestr("directional-adaptation/index.html", "<html></html>")
        archive.writestr("vendor/test.txt", "immutable offline library")
    return path


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _routes(path):
    folder = path / "scenes"
    folder.mkdir(parents=True)
    series = {"default": "acquisition-00-projection", "periods": {}}
    for period, end in (("acquisition", 200), ("complete", 1000)):
        clock = [i / end for i in range(end + 1)]
        block = series["periods"][period] = {"stops": []}
        for i, detail in enumerate(["00", "01", "02", "03", "04", "05", "affine"]):
            label = {"00": "Quadratic", "affine": "Affine"}.get(detail, f"Detail {i}")
            stop = {"id": detail, "label": label}
            for method in ("projection", "metric"):
                if method == "metric" and detail == "04":
                    stop[method] = None
                    continue
                name = stop[method] = f"{period}-{detail}-{method}"
                fitted = method == "metric"
                gold = {"role": "learner", "label": "Fitted learner route" if fitted else "Recorded learner",
                        "points": [[-0.8 + 1.6 * t, .30, .15] for t in clock], "times": clock}
                ref_clock = clock[:end // 2 + 1]
                white = {"role": "fluid", "label": "Fitted reference route" if fitted else "Estimated mean-dynamics reference",
                         "points": [[-0.8 + 1.6 * t, -.30, .17] for t in ref_clock], "times": ref_clock,
                         "hideAfterEnd": True, "coverage": {"valid": len(ref_clock), "eligible": len(clock)}}
                if fitted:
                    gold["color"], white["color"] = "#bbc0b6", "#dce3eb"
                    gold["breaks"] = [50]
                    white["extrapolated"] = [j % 2 == 0 for j in range(len(ref_clock))]
                _write(folder / f"{name}.json", {
                    "schema": 1, "title": "Free Flight: The Living Terrain", "subtitle": label,
                    "projection": "Metric reconstruction" if fitted else "Prediction projection",
                    "duration": 18, "clockTimes": clock, "shape": [5, 5],
                    "vertices": [[x*.5, y*.5, .16 * x*y / (i + 2)] for x in range(-2, 3) for y in range(-2, 3)],
                    "tracks": [gold, white], "meta": {
                        "sceneKey": "living-terrain", "period": period, "detail": detail, "rendering": method,
                        "viewBounds": [[-1, -1, -1], [1, 1, 1]],
                    },
                    "descriptionSections": [{"heading": "Two paths", "text": "A synthetic browser fixture."}],
                    "fidelity": {"reconstruction": (.90 + i / 100) if i else -.02,
                                 "median": .06 if fitted else .15, "p95": .22 if fitted else .6,
                                 "valid": 4, "eligible": 6},
                })
            if detail == "affine":
                block["affine"] = stop
            else:
                block["stops"].append(stop)
    _write(path / "series.json", series)
    return path


def test_package_and_resume(tmp_path):
    source = _legacy_fixture(tmp_path / "gain.zip")
    routes = _routes(tmp_path / "routes")
    destination = tmp_path / "9e-viewer"
    destination.mkdir()
    (destination / "unit.json").write_text("{}", encoding="utf-8")
    manifest = living_viewer.package(source, routes, destination)
    assert manifest["legacy_scene_count"] == 1 and manifest["scene_count"] == 26
    assert (destination / "unit.json").read_text() == "{}"
    assert living_viewer.package(source, routes, destination) == manifest
    check = living_viewer.verify(destination / manifest["bundle"], source_gallery_zip=source, browser=False)
    assert check["default"] == "acquisition-00-projection"
    # Recovery after both outputs moved but before the completion manifest.
    (destination / living_viewer.MANIFEST).unlink()
    assert living_viewer.package(source, routes, destination) == manifest
    route = destination / "site/living-terrain/series.json"
    route.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact verification"):
        living_viewer.package(source, routes, destination)


def test_package_rejects_metric_reconstruction_drift(tmp_path):
    source = _legacy_fixture(tmp_path / "gain.zip")
    routes = _routes(tmp_path / "routes")
    path = routes / "scenes/acquisition-00-metric.json"
    packet = json.loads(path.read_text())
    packet["fidelity"]["reconstruction"] = .8
    _write(path, packet)
    with pytest.raises(ValueError, match="reconstruction changed"):
        living_viewer.package(source, routes, tmp_path / "release")


def test_wide_release_changes_only_stylesheet(tmp_path, monkeypatch):
    campaign = Campaign(tmp_path / "cache", "layout-test", {})
    with campaign.unit("renders", living_viewer.BASE_RELEASE, progress=False) as stage:
        living_viewer.package(_legacy_fixture(tmp_path / "gain.zip"), _routes(tmp_path / "routes"), stage)
    original = campaign.verified("renders", living_viewer.BASE_RELEASE)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "style.css").write_text("/* new layout */", encoding="utf-8")
    monkeypatch.setattr(living_viewer.render, "HERE", assets)
    revised = living_viewer.package_wide_viewer(campaign)
    assert living_viewer.package_wide_viewer(campaign) == revised
    before = living_viewer._zip_files(original / living_viewer.BUNDLE)
    after = living_viewer._zip_files(revised / living_viewer.BUNDLE)
    assert before.keys() == after.keys()
    assert [k for k in before if before[k] != after[k]] == ["assets/style.css"]
    assert campaign.verified("renders", living_viewer.BASE_RELEASE) == original


@pytest.mark.skipif("LIVING_LEGACY_GALLERY" not in os.environ, reason="requires an offline Phase 6 gallery and Chromium")
def test_complete_offline_gallery(tmp_path):
    source = Path(os.environ["LIVING_LEGACY_GALLERY"])
    routes = _routes(tmp_path / "routes")
    destination = tmp_path / "release"
    manifest = living_viewer.package(source, routes, destination)
    result = living_viewer.verify(destination / manifest["bundle"], source_gallery_zip=source,
                                  output=tmp_path / "stills")
    assert result["offline_browser"] and result["legacy_scene_count"] == 20
    assert (tmp_path / "stills/poster.png").stat().st_size > 0


@pytest.mark.skipif("LIVING_WIDE_GALLERY" not in os.environ, reason="requires a wide-layout release and Chromium")
def test_living_view_matches_toolbar_at_desktop_and_phone(tmp_path):
    import shutil

    from playwright.sync_api import sync_playwright
    from mathematical_art.rendering.check_bundle import _scrub_update, _terrain_frame, offline_site
    from mathematical_art.rendering.render import launch_browser, ready_page

    bundle = Path(os.environ["LIVING_WIDE_GALLERY"])
    with zipfile.ZipFile(bundle) as archive:
        series = json.loads(archive.read("living-terrain/series.json"))
    view = series["periods"]["complete"]["stops"][-1]["projection"]
    with offline_site(bundle) as origin, sync_playwright() as playwright:
        browser = launch_browser(playwright, shutil.which("google-chrome"), True)
        try:
            for w, h in ((1280, 920), (636, 900), (390, 844)):
                page = browser.new_page(viewport={"width": w, "height": h},
                                        is_mobile=w < 600, has_touch=w < 600)
                ready_page(page, f"{origin}/living-terrain/?scene={view}")
                assert _scrub_update(page, 200)["index"] == 200
                page.locator("#living-gold input").uncheck()
                stage = page.locator("#portrait").bounding_box()
                canvas = page.locator("#world canvas").bounding_box()
                controls = page.locator("#controls").bounding_box()
                for key in ("x", "width"):
                    assert stage[key] == pytest.approx(controls[key], abs=1)
                    assert canvas[key] == pytest.approx(controls[key], abs=1)
                if w >= 600:
                    assert stage["width"] >= w - 165
                    assert stage["width"] >= 1.15 * stage["height"]
                    assert canvas["height"] >= 250
                else:
                    assert stage["height"] > stage["width"]
                _terrain_frame(page, f"living-complete-{w}", tmp_path)
                page.screenshot(path=str(tmp_path / f"living-complete-{w}-page.png"), full_page=True)
                page.close()
            export = browser.new_page(viewport={"width": 405, "height": 720})
            ready_page(export, f"{origin}/living-terrain/?scene={view}&export=1")
            stage = export.locator("#portrait").bounding_box()
            assert stage["width"] / stage["height"] == pytest.approx(9 / 16, abs=.002)
            assert not export.locator("#controls").is_visible()
        finally:
            browser.close()


@pytest.mark.skipif("LIVING_TRAIL_GALLERY" not in os.environ, reason="requires a surface-trail release and Chromium")
def test_surface_trails_are_default_and_reversible(tmp_path):
    import shutil

    from playwright.sync_api import sync_playwright
    from mathematical_art.rendering.check_bundle import _scrub_update, _terrain_frame, offline_site
    from mathematical_art.rendering.render import launch_browser, ready_page

    with offline_site(Path(os.environ["LIVING_TRAIL_GALLERY"])) as origin, sync_playwright() as playwright:
        browser = launch_browser(playwright, shutil.which("google-chrome"), True)
        try:
            for w, h in ((636, 900), (1280, 920), (390, 844)):
                page = browser.new_page(viewport={"width": w, "height": h},
                                        is_mobile=w < 600, has_touch=w < 600)
                ready_page(page, f"{origin}/living-terrain/?scene=complete-15-projection")
                def state():
                    return page.evaluate("crosswind.state()")

                toggle = page.get_by_label("On-surface trails", exact=True)
                assert toggle.is_checked() and state()["onSurface"]
                fitted = _scrub_update(page, 200)
                assert all(fitted["heads"][:2]) and all(n > 0 for n in fitted["segments"][:2])
                _terrain_frame(page, f"on-surface-{w}", tmp_path)
                toggle.uncheck()
                recorded = state()
                assert not recorded["onSurface"] and recorded["heads"][1] != fitted["heads"][1]
                assert "on surface" not in page.locator("#legend").inner_text()
                assert recorded["index"] == fitted["index"]
                assert recorded["camera"] == pytest.approx(fitted["camera"], abs=1e-8)
                assert recorded["fidelity"] == fitted["fidelity"]
                page.locator('[data-strategy="metric"]').click()
                page.wait_for_function("crosswind.state().view === 'complete-15-metric'")
                assert state()["onSurface"] and not toggle.is_visible()
                page.locator('[data-strategy="projection"]').click()
                page.wait_for_function("crosswind.state().view === 'complete-15-projection'")
                assert not toggle.is_checked() and not state()["onSurface"]
                toggle.check()
                assert state()["onSurface"] and state()["index"] == 200
                page.close()
        finally:
            browser.close()
