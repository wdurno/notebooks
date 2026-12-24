# Plan 21 execution handoff

Use [Plan 21](plan21.md) for the scientific contract and
[the live results notebook](plan21_results.ipynb) for the current phase,
measured forecast, complete path counts, and warnings. Robotic decision
precision is outside this campaign.

The production root is `cache/mnist_experiment/plan21/elfving_v1`. It keeps
immutable fitted initialization checkpoints and continuation prefixes.
Do not clear the store, edit a sealed unit, or reuse it with changed
scientific source or configuration. The cumulative 20-hour charge survives
interruptions. The rolling notebook and status are derived views.

From the checkout root:

```bash
~/.venv/bin/python -m mnist_experiment.elfving_representations.run --stage status
tmux attach -t plan21
```

Detach with Ctrl-b, then d. To release the node, request a graceful stop:

```bash
~/.venv/bin/python -m mnist_experiment.elfving_representations.run --stage stop
```

Wait for a paused status and for the session's Python process to exit.
The session normally exits when its child exits. After a shutdown or
reboot, verify that no prior writer remains before resuming. If you
requested a stop, clear it explicitly on resume:

```bash
tmux new-session -d -s plan21 -c "$PWD" 'exec ~/.venv/bin/python -u -m mnist_experiment.elfving_representations.run --resume --clear-stop >> cache/mnist_experiment/plan21/elfving_v1.log 2>&1'
```

After an unexpected exit without a stop request, plain `--resume` is
sufficient. Check the status before launching another session. If a
scientific identity or checksum verification fails, do not bypass it.
The campaign will not retrain a completed path.

Report-only rendering from the latest committed snapshot:

```bash
~/.venv/bin/python -m mnist_experiment.elfving_representations.run --stage report
```

While the campaign is live it regenerates the notebook itself. In VS Code,
use **File: Revert File** to reread the on-disk notebook if the editor tab
still shows an older snapshot; don't save the stale tab over the report.
