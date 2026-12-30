# MNIST Cold Storage

Run from the checkout with Python 3.11+ on Linux, with `findmnt` and
`zstd` on PATH. No ML imports, training or downloads. The original
[Plan 14 archive](archive_plan14.py) keeps its existing command and scope.
This command works on **one top-level cache entry at a time**, including
standalone logs. It never archives source, notebooks or the PiCar cache.

## Find And Restore

The local catalog in `cache/cold_storage/mnist/` lists sealed groups, volume
UUIDs, sizes and restore checks even when the HDD is disconnected. It is
not proof that the drive is currently readable. A fresh checkout can use
the manifests on the drive directly. The archive directory contains one
subdirectory per original name, e.g. `plan15/`, `plan18/`, `references/`.

```bash
python -m mnist_experiment.cold_storage status --group plan15
python -m mnist_experiment.cold_storage verify --destination "<mounted-backup-directory>/mnist-cold-v1" --group plan15
python -m mnist_experiment.cold_storage restore --destination "<mounted-backup-directory>/mnist-cold-v1" --group plan15 --resume
```

Replace the placeholder with the **collection** path, not the individual
group. `verify` reads all compressed shards and checks every member without
restoring. `restore` does its own verification, stages on the local disk,
and publishes the original `cache/mnist_experiment/plan15` tree only when
complete. It refuses to merge or overwrite. Allow the original size plus
staging headroom. If the group is still present use `rehearse` instead:
that restores into temporary storage, compares original and restored hashes
and removes only the temporary copy. Restore shared groups separately if
an older notebook requires them. Do not edit sealed manifests to relocate data.

## Make A Copy

Stop writers first. Choose a **new** collection on a mounted, separate drive.
Confirm free space and use the expected filesystem UUID from `lsblk -f`.
The drive must remain connected. No source path or mount path is embedded.

```bash
python -u -m mnist_experiment.cold_storage archive --destination "<mounted-backup-directory>/mnist-cold-v1" --expected-uuid "<volume-uuid>" --all --resume
python -m mnist_experiment.cold_storage rehearse --destination "<mounted-backup-directory>/mnist-cold-v1" --group plan15
```

Use `--group plan15` instead of `--all` for just that tree. `--all` enumerates
current source entries. Run in a detached terminal for long copies. After an
interruption repeat the same command with `--resume`. It uses sealed manifests,
reuses verified shards and retries uncommitted shards. A sealed group is a
snapshot, not an incremental mirror. Use a new collection for changed data.
Keep archive metadata, receipts, lock files and shards together. The local
catalog is ignored by Git. For the initial copy the session is `mnist-cold`
and the log is `cache/cold_storage/mnist/archive.log`; check the final
`Finished archive` line, not just session disappearance.

## Reclaim Space Separately

Archiving **never** deletes originals. Only with explicit removal approval,
after checking downstream dependencies and accepting the remaining backup
risk, run the following for **one** group after its own successful rehearsal:

```bash
python -m mnist_experiment.cold_storage prune --destination "<mounted-backup-directory>/mnist-cold-v1" --group plan15 --yes-delete-source
```

The command rechecks the seal, drive, compressed files and original content.
If interrupted, keep writers stopped and repeat the same prune command to
finish before restoring. Do not regenerate data into a partially pruned tree.
A single external copy can still fail; retain an independent backup for
irreplaceable experiments.
