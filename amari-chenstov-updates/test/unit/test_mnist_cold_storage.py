import shutil

import pytest

from mnist_experiment import cold_storage as cold


class Guard:
    uuid = "volume-one"

    def check(self, *, force=False):
        pass


@pytest.fixture
def trees(tmp_path):
    if not shutil.which("zstd"):
        pytest.skip("requires the zstd CLI")
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    drive.mkdir()
    group = repo / cold.ROOT / "plan15"
    group.mkdir(parents=True)
    (group / "sealed").write_bytes(b"known bytes")
    (group / ".run.lock").touch()
    (group.parent / "early.log").write_bytes(b"other")
    return repo, drive


@pytest.mark.parametrize("name", [".", "..", "", "../picar", "plan15/../test", "/home", ".locks", "a/b"])
def test_group_is_a_single_cache_name(name):
    with pytest.raises(ValueError):
        cold.source(name)


@pytest.mark.parametrize("name", ["early.log", "plan15"])
def test_cold_roundtrip_requires_restore_drill(trees, name):
    repo, drive = trees
    def run(action):
        return cold.process(repo, drive, name, action, Guard(), resume=True)

    initial = run("archive")
    assert run("archive") == initial
    assert run("verify") == initial
    with pytest.raises(RuntimeError, match="rehearsal"):
        run("prune")
    assert run("rehearse")["rehearsed"]
    with pytest.raises(RuntimeError, match="overwrite"):
        run("restore")
    assert not run("prune")["present"]
    assert run("restore")["present"]
    assert (repo / cold.ROOT / "plan15/sealed").read_bytes() == b"known bytes"
    assert (repo / cold.ROOT / "early.log").read_bytes() == b"other"
    with pytest.raises(RuntimeError, match="incompatible"):
        cold.store.load_manifest(drive / name)


def test_archive_scope_and_changed_file(trees):
    repo, drive = trees
    guard = Guard()
    cold.process(repo, drive, "plan15", "archive", guard)
    guard.uuid = "different"
    with pytest.raises(RuntimeError, match="wrong archive"):
        cold.process(repo, drive, "plan15", "rehearse", guard)
    guard.uuid = Guard.uuid
    (repo / cold.ROOT / "plan15/sealed").write_bytes(b"new content")
    with pytest.raises(RuntimeError, match="source changed"):
        cold.process(repo, drive, "plan15", "rehearse", guard)
    (drive / "plan15").rename(drive / "early.log")
    with pytest.raises(RuntimeError, match="incompatible"):
        cold.process(repo, drive, "early.log", "verify", guard)


def test_no_symlinks_or_mass_pruning(trees):
    repo, drive = trees
    (repo / cold.ROOT / "other").symlink_to(repo)
    with pytest.raises(RuntimeError, match="symlink"):
        cold.process(repo, drive, "other", "archive", Guard())
    with pytest.raises(SystemExit):
        cold.main(["prune", "--all", "--yes-delete-source", "--destination", str(drive)])
    with pytest.raises(SystemExit):
        cold.main(["prune", "--group", "plan15", "--destination", str(drive)])
