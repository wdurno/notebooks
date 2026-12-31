import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageChops

from mathematical_art.campaign_state import Campaign
from mathematical_art.gain_exhibit import SCENE_KEY, create_gain_exhibit
from mathematical_art.measure import geometry_from
from mathematical_art.rendering import render
from mathematical_art.rendering.check_bundle import _gain, _scrub_update, check, offline_site
from mathematical_art.rendering.tests.test_rendering import playwright_env
from mathematical_art.scenes import technical_scene


@pytest.fixture
def gain_inputs(tmp_path):
    bank = tmp_path / "foundation"
    bank.mkdir()
    np.savez(bank / "probes.npz", logits=np.random.default_rng(31).normal(size=(12, 3)),
             groups=np.arange(12) % 3, weights=np.full(12, 1 / 12), contrast=[-1, 0, 1], kappa=.9)
    time = np.arange(5)
    paths = np.column_stack((.24 * time - .48, .15 * np.sin(time)))
    np.savez(tmp_path / "exhibit-input.npz", teacher=paths, scalar=paths + [.1, .21],
             matrix=paths + [-.1, -.21], gain_scalar=np.eye(2) * np.array([0, .2, .3, .5])[:, None, None],
             gain_matrix=[[[0, 0], [0, 0]], [[.8, 0], [0, 0]],
                          [[.8, .21], [.01, .19]], [[.48, 0], [0, .30]]])
    return tmp_path, bank


@pytest.fixture
def gallery(tmp_path):
    path = tmp_path / "legacy.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("index.html", '<ol><li><a href="whole/">Original</a></li></ol>')
        archive.writestr("whole/scene.json", json.dumps(technical_scene(), indent=4))
        for prefix, spec in ((Path(), render.THREE), (Path("lucide"), render.LUCIDE)):
            for entry in spec[2]:
                source = render.VENDOR / prefix / entry
                if not source.is_file():
                    pytest.skip("Install pinned viewer assets with the setup command")
                archive.write(source, "vendor/" + (prefix / entry).as_posix())
    return path


def test_gain_packet_geometry_and_immutable_publication(gain_inputs, gallery):
    run_dir, bank = gain_inputs
    destination = run_dir / "published"
    result = create_gain_exhibit(run_dir, destination, bank, gallery)
    assert result == create_gain_exhibit(run_dir, destination, bank, gallery)
    packet = json.loads((destination / result["scene"]).read_text())
    geometry = geometry_from(bank)
    with np.load(run_dir / "exhibit-input.npz") as source:
        for i, role in enumerate(("teacher", "scalar", "matrix")):
            path = source[role]
            shown = packet["tracks"][i]
            assert shown["times"] == packet["clockTimes"]
            np.testing.assert_allclose(shown["points"], geometry.lift_direct(path), rtol=0, atol=1e-14)
            if role == "teacher":
                continue
            for k, frame in enumerate(packet["gainResponse"][role]):
                a = path[k]
                lengths, directions = np.linalg.eigh(geometry.score_fisher(a))
                white = (directions / np.sqrt(lengths)) @ directions.T
                eps = 1e-5
                for name, increments in (("reference", white), ("response", source[f"gain_{role}"][k] @ white)):
                    expected = (geometry.lift_direct(a + eps * increments.T)
                                - geometry.lift_direct(a - eps * increments.T)) / (2 * eps)
                    np.testing.assert_allclose(frame[name], expected, rtol=3e-8, atol=2e-10)
                assert frame["semiaxes"] == pytest.approx(np.linalg.svd(frame["response"], compute_uv=False))
                if role == "scalar":
                    assert frame["semiaxes"] == pytest.approx([source["gain_scalar"][k, 0, 0]] * 2)

    with zipfile.ZipFile(gallery) as old, zipfile.ZipFile(destination / result["bundle"]) as new:
        assert old.read("whole/scene.json") == new.read("whole/scene.json")
        assert f'href="{SCENE_KEY}/"'.encode() in new.read("index.html")
        assert not any(name.endswith((".mp4", ".mp3", ".wav")) for name in new.namelist())
        unpacked = run_dir / "legacy-unpacked" / "site"
        old.extractall(unpacked)
    assert create_gain_exhibit(run_dir, destination, bank, unpacked.parent) == result
    (destination / result["scene"]).write_text("corrupt")
    with pytest.raises(ValueError, match="artifact verification"):
        create_gain_exhibit(run_dir, destination, bank, gallery)
    with pytest.raises(ValueError, match="Missing gain exhibit"):
        check(gallery, None, None, require_gain=True)


def test_invalid_gain_rejected_before_publication(gain_inputs, gallery):
    run_dir, bank = gain_inputs
    input_path = run_dir / "exhibit-input.npz"
    with np.load(input_path) as source:
        bad = dict(source)
    bad["gain_scalar"][0, 0, 1] = .4
    np.savez(input_path, **bad)
    with pytest.raises(ValueError, match="scalar multiple"):
        create_gain_exhibit(run_dir, run_dir / "invalid-output", bank, gallery)
    assert not (run_dir / "invalid-output").exists()


def test_gain_exhibit_inside_campaign_stage(gain_inputs, gallery):
    run_dir, bank = gain_inputs
    campaign = Campaign(run_dir / "cache", "campaign-fixture", {})

    # Emulate interruption after publication but before the unit is sealed.
    with pytest.raises(InterruptedError), campaign.unit("runs", "6g-viewer", progress=False) as stage:
        metadata = {name: (stage / name).read_bytes() for name in ("unit.json", "started.json")}
        result = create_gain_exhibit(run_dir, stage, bank, gallery)
        assert not (stage / "COMPLETED").exists()
        raise InterruptedError
    with campaign.unit("runs", "6g-viewer", progress=False) as stage:
        assert create_gain_exhibit(run_dir, stage, bank, gallery) == result
        assert metadata == {name: (stage / name).read_bytes() for name in metadata}
    release = campaign.verified("runs", "6g-viewer")
    assert campaign.root / result["path"] == release / result["bundle"]
    assert (release / result["scene"]).read_bytes() == (release / "site" / SCENE_KEY / "scene.json").read_bytes()


@pytest.mark.parametrize("size", ((1280, 1000), (320, 740)))
def test_gain_browser_offline_axes_and_motion(gain_inputs, gallery, playwright_env, size):
    run_dir, bank = gain_inputs
    bundle = run_dir / "exhibit"
    result = create_gain_exhibit(run_dir, bundle, bank, gallery)
    browser, _ = playwright_env
    phone = size[0] < 600
    with offline_site(bundle / result["bundle"]) as origin:
        page = browser.new_page(viewport=dict(zip(("width", "height"), size)), is_mobile=phone, has_touch=phone)
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda response: errors.append(response.url) if response.status >= 400 else None)
        page.on("request", lambda request: requests.append(request.url))
        render.ready_page(page, f"{origin}/{SCENE_KEY}/")
        assert _scrub_update(page, 0)["responses"][1]["point"] is True
        rank_one = _scrub_update(page, 1)["responses"][1]["semiaxes"]
        assert rank_one[0] > 0 and rank_one[1] == pytest.approx(0, abs=1e-12)
        ellipse = _scrub_update(page, 2)["responses"][1]["semiaxes"]
        assert ellipse[0] > ellipse[1] > 0
        assert _scrub_update(page, 2)["responses"][0]["semiaxes"] == pytest.approx([.3, .3])
        canvas = page.locator("#world canvas")
        on = Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")
        page.get_by_label("Responses", exact=True).uncheck()
        off = Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")
        assert on.size == off.size and ImageChops.difference(on, off).getbbox()
        page.get_by_label("Responses", exact=True).check()
        _scrub_update(page, 0)
        _gain(page, SCENE_KEY, size, run_dir / "stills", False)
        render.ready_page(page, f"{origin}/whole/")
        assert page.locator("#gain-layers").is_hidden()
        assert not errors and all(url.startswith(origin + "/") for url in requests)
        page.close()
