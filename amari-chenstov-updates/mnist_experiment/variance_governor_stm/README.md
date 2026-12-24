# Plan 20 Fix 1

The STM spectral governor keeps LTM trainable, fits the original objective in
leading STM Fisher directions, and accounts for joint predictive variance.
Five paired conditions compare governance and STM ridge against the incumbent
and the historical Replay/EWC policy. See `../plan20.md`, Fix 1.

From the repository checkout, using the project Python environment:

```bash
python -u -m mnist_experiment.variance_governor_stm.run --resume
python -m mnist_experiment.variance_governor_stm.run --stage status
python -m mnist_experiment.variance_governor_stm.run --stage stop
python -u -m mnist_experiment.variance_governor_stm.run --resume --clear-stop
python -m mnist_experiment.variance_governor_stm.run --stage report
```

Default root: `cache/mnist_experiment/plan20/fix1_stm_spectral_v4`.
All Fix 1 roots and preparation charges share a new ten-hour active allowance.
Use a new root after material scientific source changes; completed artifacts
are immutable. Initialization, data, optimizer settings and named seeds are
resolved in the run manifest. MNIST downloads into the project cache if absent.

`--smoke --device cpu --replicas 1 --root <new-smoke-root> --notebook <smoke-report>`
runs the tiny acceptance configuration, including prefix continuation.
Production requires CUDA. The results notebook only reads committed artifacts;
it never launches training. VS Code `File: Revert File` refreshes a stale view.
