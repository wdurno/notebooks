"""Read-only Fix 9 integrity checks, recorded in a separate immutable receipt."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def preserved_history(original, current):
    def cells(book):
        return [cell for cell in book["cells"] if not cell.get("metadata", {}).get("plan19_phase3_fix9")]
    if cells(original) != cells(current) or original.get("metadata") != current.get("metadata"):
        raise ValueError("historical notebook content changed")
    return len(cells(original))


def inspect(root, project, notebook):
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar.storage import FrameStore

    root, project, notebook = Path(root).resolve(), Path(project).resolve(), Path(notebook).resolve()
    if not (root/"orchestration/COMPLETED").is_file():
        raise ValueError("scientific campaign is not complete")
    parent = json.loads((root/"orchestration/config.json").read_text())
    summary = json.loads((root/"orchestration/summary.json").read_text())
    if summary.get("completed_trajectories") != 2 or summary.get("status") != "completed":
        raise ValueError("two complete learning streams required")
    receipts = [receipt(root/"orchestration")]
    units = []
    for path in sorted((root/"units").iterdir()):
        if not path.is_dir():
            continue
        if path.is_symlink() or not (path/"COMPLETED").is_file():
            raise ValueError("incomplete or symlinked scientific unit")
        receipts.append(receipt(path))
        units.append(json.loads((path/"summary.json").read_text()))
    for name, expected in parent["sources"].items():
        path = project/name
        if not path.resolve().is_relative_to(project) or path.is_symlink() or digest(path) != expected:
            raise ValueError("frozen scientific source differs: "+name)
    software = [u for u in units if u["operation"] == "software"]
    if len(software) != 1:
        raise ValueError("ambiguous source archive")
    with tarfile.open(Path(software[0]["unit_path"])/"sources.tar.gz") as archive:
        for name, expected in parent["sources"].items():
            stream = archive.extractfile(name)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected:
                raise ValueError("archived producer differs: "+name)
    if digest(project/"mathematical_overview.ipynb") != parent["theory_sha256"]:
        raise ValueError("mathematical overview changed")
    history = preserved_history(json.loads((root/"history.ipynb").read_text()), json.loads(notebook.read_text()))
    frames = 0
    media = []
    for unit in units:
        path = Path(unit["unit_path"])
        if unit.get("producer_sha256") and digest(path/"producer.py") != unit["producer_sha256"]:
            raise ValueError("supplementary producer differs")
        store = FrameStore(path/"frames", readonly=True)
        for frame in (path/"frames").glob("*.npy"):
            store.verify("sha256:"+frame.stem)
            frames += 1
        for video in path.rglob("*.mp4"):
            if video.is_symlink():
                raise ValueError("symlinked video")
            media.append({"path": str(video.relative_to(root)), "bytes": video.stat().st_size, "sha256": digest(video)})
    supplements = []
    for path in sorted((root/"reporting/alignment").glob("*")):
        seal = receipt(path)
        value = json.loads((path/"summary.json").read_text())
        if digest(path/"producer.py") != value["producer_sha256"]:
            raise ValueError("alignment producer differs")
        supplements.append(seal)
    return {"passed": True, "scientific_units": len(units), "receipts": receipts,
            "alignment_supplements": supplements,
            "frozen_sources": len(parent["sources"]), "archived_sources_match": True,
            "historical_cells": history, "theory_unchanged": True, "verified_frames": frames,
            "videos": media, "campaign_active_seconds": summary["charged_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    notebook = project/"numerical_experiment/picar/plan19_results.ipynb"
    start = time.monotonic()
    proof = inspect(args.root, project, notebook)
    producer = project/"numerical_experiment/picar_spatial_student/report.py"
    identity = {"schema_version": 1, "kind": "fix9_readonly_closeout",
                "campaign_receipt": proof["receipts"][0], "notebook_sha256": digest(notebook),
                "report_producer_sha256": digest(producer), "auditor_sha256": digest(__file__)}
    suffix = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    from numerical_experiment.picar.storage import RunStore
    path = args.root/"reporting/closeout"/suffix
    with RunStore(path, identity, resume=True, checkpoint_policy="journal-v1") as store:
        if not store.completed:
            store._write_root("report.py", producer.read_bytes())
            store._write_root("verify.py", Path(__file__).read_bytes())
            proof["closeout_seconds"] = time.monotonic()-start
            proof["total_active_seconds"] = proof["campaign_active_seconds"]+proof["closeout_seconds"]
            store.checkpoint({"passed": True})
            store.complete(proof)
    print(json.dumps({"proof": str(path), "verified_frames": proof["verified_frames"],
                      "videos": len(proof["videos"]), "passed": True}))


if __name__ == "__main__":
    main()
