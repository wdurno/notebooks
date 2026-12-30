"""Cold storage of individual top-level MNIST cache entries, never the source tree."""

import argparse
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile

from . import archive_plan14 as store


ROOT = Path("cache/mnist_experiment")
INDEX = Path("cache/cold_storage/mnist")


def source(group):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", group) or group.endswith("."):
        raise ValueError(f"expected one MNIST cache entry, got {group!r}")
    return ROOT / group


def check_paths(repo, base, group):
    data = source(group)
    for path in (repo / data, repo / INDEX, base / group):
        if path.resolve() != path:
            raise RuntimeError(f"refusing symlink in {path}")
    if base == repo or base.is_relative_to(repo):
        raise RuntimeError("archive must be outside the checkout")
    return data


def record(repo, destination, manifest, *, rehearsed=False):
    """Keep a portable, small local catalog, not another copy of the payload."""
    archive_id = manifest["archive_id"]
    seal = store.digest_file(destination / "COMPLETED")
    path = repo / INDEX / f"{archive_id}.json"
    if path.exists():
        previous = store.read_checked_json(path)
        if previous["seal"] != seal:
            raise RuntimeError("archive seal differs from local catalog")
        rehearsed |= previous["rehearsed"]
    value = {
        "archive_id": archive_id, "source": manifest["data_root"],
        "mount_uuid": manifest["mount_uuid"], "seal": seal, "rehearsed": rehearsed,
        "source_bytes": sum(entry["size"] for entry in manifest["entries"]),
        "archive_bytes": sum(store.shard_paths(destination, i)[0].stat().st_size
                             for i in range(len(manifest["shards"]))),
        "present": (repo / manifest["data_root"]).exists(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    store.write_checked_json(path, value)
    return value


def rehearse(repo, destination, manifest, guard, data):
    # Restore through the real reader into an isolated, disposable checkout.
    store.check_tree(repo, manifest, identity=False)
    size = sum(entry["size"] for entry in manifest["entries"])
    if shutil.disk_usage(repo).free < size + 75 * store.GIB:
        raise RuntimeError("restore drill would eat into the local 75 GiB reserve")
    with tempfile.TemporaryDirectory(dir=repo / "cache", prefix=".mnist-drill-") as folder:
        scratch = Path(folder)
        store.restore(scratch, destination, manifest, guard, data=data)
        store.check_tree(scratch, manifest, identity=False)
        for i in range(len(manifest["shards"])):
            receipt = store.read_checked_json(store.shard_paths(destination, i)[1])
            for entry, digest in zip(store.shard_entries(manifest, i), receipt["digests"], strict=True):
                if entry["kind"] == "file":
                    relative = store.safe_name(entry["path"], data)
                    if any(store.digest_file(root / relative) != digest for root in (scratch, repo)):
                        raise RuntimeError(f"restore drill mismatch: {relative}")
    guard.check(force=True)
    store.log(f"Restore drill passed: {data}")


def process(repo, base, group, action, guard, *, resume=False):
    data = check_paths(repo, base, group)
    dest = base / group
    guard.check(force=True)
    if action == "archive":
        dest.mkdir(exist_ok=True)
    if not dest.is_dir() or any(p.is_symlink() for p in dest.iterdir()):
        raise RuntimeError(f"missing or unsafe group directory: {dest}")
    if (dest / "shards").exists() and any(p.is_symlink() for p in (dest / "shards").iterdir()):
        raise RuntimeError("symlink in shard directory")
    with store.exclusive_lock(dest / ".archive.lock", create=action == "archive"):
        if action == "archive":
            with store.source_locks(repo, data):
                manifest = store.archive(repo, dest, guard, data=data, resume=resume)
        else:
            manifest = store.load_manifest(dest, data)
            if manifest["mount_uuid"] != guard.uuid:
                raise RuntimeError("wrong archive drive UUID")
            store.check_seal(dest, manifest)
            if action == "verify":
                store.verify(dest, manifest, guard)
            elif action == "restore":
                store.restore(repo, dest, manifest, guard, data=data, resume=resume)
            elif action == "rehearse":
                with store.source_locks(repo, data):
                    rehearse(repo, dest, manifest, guard, data)
            elif action == "prune":
                catalog = record(repo, dest, manifest)
                if not catalog["rehearsed"]:
                    raise RuntimeError("run a successful restore rehearsal for this group first")
                with store.source_locks(repo, data):
                    store.prune(repo, dest, manifest, guard, data=data)
            else:
                raise ValueError(action)
        guard.check(force=True)
        return record(repo, dest, manifest, rehearsed=action == "rehearse")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("archive", "verify", "rehearse", "restore", "prune", "status"))
    parser.add_argument("--destination", type=Path, help="dedicated collection directory on the external drive")
    parser.add_argument("--group", action="append", help="one top-level MNIST cache name, repeatable")
    parser.add_argument("--all", action="store_true", help="archive all current top-level entries")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expected-uuid", help="pin the external volume even for a new archive")
    parser.add_argument("--yes-delete-source", action="store_true")
    args = parser.parse_args(argv)
    repo = store.REPO
    if args.action == "status":
        for path in sorted((repo / INDEX).glob("*.json")):
            value = store.read_checked_json(path)
            if not args.group or Path(value["source"]).name in args.group:
                print(json.dumps({**value, "present": (repo / value["source"]).exists()}))
        return
    if not args.destination or not (args.group or args.all):
        parser.error("supply --destination and --group or --all")
    if args.all and (args.group or args.action != "archive"):
        parser.error("--all is only for archiving, without --group")
    if args.action == "prune" and (not args.yes_delete_source or len(args.group) != 1):
        parser.error("prune requires one named group and --yes-delete-source")
    if not shutil.which("zstd"):
        parser.error("zstd CLI required")
    base = args.destination.expanduser().absolute()
    groups = sorted(p.name for p in (repo / ROOT).iterdir()) if args.all else args.group
    if not groups or len(set(g.casefold() for g in groups)) != len(groups):
        parser.error("empty or duplicate archive selection")
    for group in groups:
        check_paths(repo, base, group)
    guard = store.MountGuard(base, write=args.action in ("archive", "prune"),
                             expected_uuid=args.expected_uuid, source=repo)
    if args.action == "archive":
        base.mkdir(parents=True, exist_ok=True)
    def stop(*_):
        raise InterruptedError("stop requested; resume from verified shards")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    (repo / INDEX).mkdir(parents=True, exist_ok=True)
    with store.exclusive_lock(repo / INDEX / ".writer.lock"):
        for i, group in enumerate(groups, 1):
            store.log(f"{args.action} {i}/{len(groups)}: {group}")
            value = process(repo, base, group, args.action, guard, resume=args.resume)
            store.log(f"{group}: {value['source_bytes']} source bytes, {value['archive_bytes']} compressed")
    store.log(f"Finished {args.action}: {len(groups)} entries.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError, tarfile.TarError) as error:
        store.log(f"STOPPED: {error}")
        raise SystemExit(1)
