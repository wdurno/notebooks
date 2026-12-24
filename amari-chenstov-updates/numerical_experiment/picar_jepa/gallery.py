"""Write small synchronized GIFs for the first three cases in an open branch unit."""

from contextlib import ExitStack
import os
from pathlib import Path
import tempfile


def _observations(case, branch, start):
    frames = [(0., case["history_rgb"][-1], case["start_topdown_rgb"], False)]
    for i, valid in enumerate(case["future_valid"][branch]):
        if valid:
            t = round(float(case["future_t_s"][branch][i]) - start, 8)
            frames.append((t, case["future_rgb"][branch][i], case["future_topdown_rgb"][branch][i], False))
    terminal = float(case["terminal_t_s"][branch])
    if terminal >= 0:
        frames.append((round(terminal - start, 8), case["terminal_rgb"][branch],
                       case["terminal_topdown_rgb"][branch], True))
    return sorted(frames, key=lambda frame: frame[0])


def _clip(case, scored, pairs):
    import numpy as np
    from PIL import Image, ImageDraw

    from .evaluation import BRANCH_END_REASONS, BRANCH_NAMES, BRANCH_SCENARIOS, CONTACT_KINDS

    start = float(case["history_t_s"][-1])
    observed = [_observations(case, branch, start) for branch in range(len(BRANCH_NAMES))]
    horizon_index = {round(float(value), 8): i for i, value in enumerate(case["horizon_s"])}
    timeline = sorted({0., *horizon_index, *(t for branch in observed for t, *_ in branch)})
    height, width, _ = np.shape(case["history_rgb"][-1])
    tile = max(width + 12, 184)
    images = []
    for t in timeline:
        canvas = Image.new("RGB", (tile * len(BRANCH_NAMES), 171 + 2 * height), "#eeeeef")
        draw = ImageDraw.Draw(canvas)
        stage = "SHARED START" if t == 0 else (f"{t:g} s HORIZON" if t in horizon_index else f"{t:g} s")
        draw.text((8, 6), f"Layout {int(case['layout_seed'])} | {BRANCH_SCENARIOS[int(case['scenario'])]} | {stage}", fill="#111111")
        start_contact = CONTACT_KINDS[int(case["start_contact"])]
        draw.text((8, 24), f"Measured simulator frames | starting contact: {start_contact} | pair scores use only observed horizons", fill="#111111")
        nominal = np.cumsum(case["planned_dt"][0]).round(8)
        step = min(int(np.searchsorted(nominal, t)), len(nominal) - 1)
        for i, (name, observations) in enumerate(zip(BRANCH_NAMES, observed, strict=True)):
            x = tile * i + 6
            frame_t, rgb, top, terminal = [frame for frame in observations if frame[0] <= t][-1]
            past = frame_t < t
            pan, tilt, steering, speed = case["planned_action"][i][step]
            draw.text((x, 51), name.upper(), fill="#111111")
            draw.text((x, 68), f"steer {steering:+.2f} rad | {speed:+.2f} m/s", fill="#111111")
            draw.text((x, 83), f"pan {pan:+.2f} | tilt {tilt:+.2f} rad", fill="#111111")
            for y, label, array in ((107, "Camera", rgb), (127 + height, "Top-down", top)):
                draw.text((x, y - 11), label, fill="#111111")
                frame = Image.fromarray(np.asarray(array, dtype=np.uint8))
                frame.thumbnail((width, height))
                canvas.paste(frame, (x, y))
            if terminal:
                reason = BRANCH_END_REASONS[int(case["end_reason"][i])]
                status = f"Ended: {reason} at {frame_t:g} s"
            else:
                status = f"Last frame: {frame_t:g} s" if past else "Observed" if t else "Same starting observation"
            draw.text((x, 132 + 2 * height), status, fill="#111111")
            if t in horizon_index and scored is not None:
                values = scored["match"][horizon_index[t]]
                subset = [value for pair, value in zip(pairs, values, strict=True) if i in pair and value >= 0]
                match = f"Pair score: {sum(subset):g}/{len(subset)}" if subset else "No eligible scored pair"
                draw.text((x, 149 + 2 * height), match, fill="#111111")
        images.append(canvas)
    durations = [max(150, round(1000 * (b - a))) for a, b in zip(timeline, timeline[1:])] + [1500]
    return images, durations


def write(unit_dir, cases, score_results):
    """Return unit-relative ``recordings`` rows; call before sealing the unit.

    Reuse saved top-down captures when present. Otherwise render the exact
    saved seeds, and reject a replay that disagrees with the scored case.
    """
    import numpy as np

    from .evaluation import branch_case

    unit = Path(unit_dir).resolve()
    if any((directory / "COMPLETED").exists() for directory in (unit, *unit.parents)):
        raise ValueError(f"Cannot write recordings inside a sealed unit: {unit}")
    if not cases:
        return []
    directory = unit / "recordings"
    if directory.is_symlink():
        raise ValueError(f"Unsafe recording directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    scored_cases = {(int(case["layout_seed"]), int(case["maneuver_seed"])): case
                    for case in score_results.get("cases", [])}
    pairs = score_results.get("pair_indices", [])
    recordings, staged = [], []
    with ExitStack() as cleanup:
        for i, saved in enumerate(cases[:3], start=1):
            seed, maneuver = int(saved["layout_seed"]), int(saved["maneuver_seed"])
            case = saved
            top_keys = ("start_topdown_rgb", "future_topdown_rgb", "terminal_topdown_rgb")
            if not all(key in saved for key in top_keys):
                height, width, _ = np.shape(saved["history_rgb"][-1])
                case = branch_case(seed, float(saved["difficulty"]), maneuver, size=(width, height), topdown=True)
                keys = ("history_rgb", "history_t_s", "planned_action", "planned_dt", "future_rgb", "future_valid",
                        "future_t_s", "terminal_rgb", "terminal_t_s", "end_reason")
                if any(not np.array_equal(case[key], saved[key]) for key in keys):
                    raise ValueError(f"Top-down replay disagrees with scored branch case {seed}/{maneuver}")
            images, durations = _clip(case, scored_cases.get((seed, maneuver)), pairs)
            output = directory / f"case-{i:02d}.gif"
            with tempfile.NamedTemporaryFile(prefix=".plan23-clip-", suffix=".gif", dir=directory, delete=False) as stream:
                temp = Path(stream.name)
                cleanup.callback(temp.unlink, missing_ok=True)
                images[0].save(stream, format="GIF", save_all=True, append_images=images[1:], duration=durations, loop=0)
                stream.flush()
                os.fsync(stream.fileno())
            staged.append((temp, output))
            recordings.append({"path": output.relative_to(unit).as_posix(),
                               "label": f"Case {i}: layout {seed} (four synchronized branches)"})
        for temp, output in staged:
            os.replace(temp, output)
    return recordings
