"""Explicit CPU-only, resumable supplementary Fix 8 gallery production."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from numerical_experiment.picar_timely_coaching import report


VERSION = "plan19-phase3-fix8-media-v1"


def missing_clips(snapshot):
    counts, selected = {}, []
    for clip in report._clips(snapshot):
        if clip["difficulty"] is None:
            continue
        key = clip["provenance"], clip["difficulty"], clip["episode"]["success"]
        counts[key] = counts.get(key, 0) + 1
        if counts[key] <= 3 and not clip["episode"].get("videos"):
            selected.append(clip)
    return selected


def produce(root, *, max_seconds=1200., resume=False):
    if not 0 < max_seconds <= 1800:
        raise ValueError("media-only production must fit the bounded closeout allocation")
    from numerical_experiment.picar.storage import RunStore, FrameStore
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_coaching import video

    root = Path(root).resolve()
    selected = missing_clips(report.load_report(root))
    started, outputs = time.monotonic(), []
    for clip in selected:
        if time.monotonic() - started >= max_seconds:
            break
        source_unit, episode = Path(clip["unit"]["path"]), clip["episode"]
        source = episode.get("media_source")
        if not source:
            raise ValueError("selected episode lacks its original media source")
        config = {"version": VERSION, "source_receipt": receipt(source_unit), "media_source": source,
            "source_unit": str(source_unit), "episode_id": episode["episode_id"],
            "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "renderer_sha256": hashlib.sha256(Path(video.__file__).read_bytes()).hexdigest(),
            "selector_sha256": hashlib.sha256(Path(report.__file__).read_bytes()).hexdigest(),
            "selection": "first-three-per-provenance-difficulty-outcome", "fps": 5.}
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
        target = root / "reporting/media_runs" / key
        with RunStore(target, config, resume=resume, checkpoint_policy="journal-v1",
                      reserve_bytes=20_000_000_000) as store:
            if store.completed:
                outputs.append(str(target))
                continue
            store._write_root("producer.py", Path(__file__).read_bytes())
            store._write_root("renderer.py", Path(video.__file__).read_bytes())
            store._write_root("selector.py", Path(report.__file__).read_bytes())
            original = SimpleNamespace(root=source_unit, frames=FrameStore(source_unit / "frames", readonly=True))
            recovered = video.load_saved_episode(original, source)
            # Reuse original pixels read-only; every derived output stays in
            # the new media unit, never inside the completed scientific unit.
            store.frames = original.frames
            summary = clip["unit"]["summary"]
            phase = (summary.get("phase", summary["settings"].get("phase"))
                     or {"collection": "initialization", "development": "development"}.get(summary["operation"], "assessment"))
            videos = video.render_video(store, recovered, condition="G", phase=phase,
                checkpoint=episode.get("n", 0), selection="outcome_gallery", fps=5.)
            store.checkpoint({"episode_id": episode["episode_id"], "rendered": True})
            store.complete({"version": VERSION, "schema_version": 1, "operation": "supplemental_media",
                "source_unit": str(source_unit), "episode_id": episode["episode_id"],
                "source_sha256": source["sha256"], "provenance": clip["provenance"],
                "difficulty": clip["difficulty"], "success": episode["success"],
                "videos": [{**v, "path": str(target / v["path"])} for v in videos]})
            outputs.append(str(target))
    return {"version": VERSION, "rendered_units": outputs, "selected_missing_at_start": len(selected),
            "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1200.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(produce(args.root, max_seconds=args.max_seconds, resume=args.resume), sort_keys=True))


if __name__ == "__main__":
    main()
