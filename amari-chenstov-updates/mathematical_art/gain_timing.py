"""Separately time each Phase 6 rule on CPU without changing the paired panels."""

import argparse
import time

from threadpoolctl import threadpool_limits

from src.artifacts import _atomic_write_json
from .campaign_state import Campaign, DEFAULT_CACHE, read, file_hash, source_metadata
from .fisher_geometry.gain import Instrument, geometry_from
from .gain_run import Ledger, REGIMES, ARMS
from .gain_trial import Rule, trial


class ClockedInstrument(Instrument):
    scoring_seconds = 0.

    def kl(self, *args):
        start = time.perf_counter()
        try:
            return super().kl(*args)
        finally:
            self.scoring_seconds += time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE))
    parser.add_argument("--run-id", default="gain-v1")
    parser.add_argument("--foundation-run", default="production-v1")
    args = parser.parse_args()
    threadpool_limits(1)
    c = Ledger(args.cache, args.run_id, {})
    c.settings = read(c.root/"config.json")
    if (c.root/"COMPLETED").exists():
        raise ValueError("Time this study before sealing it")
    base = Campaign(args.cache, args.foundation_run, {})
    base.settings = read(base.root/"config.json")
    bank = base.verified("runs", "foundation")
    if file_hash(bank/"manifest.json") != read(c.root/"identity.json")["foundation"]:
        raise ValueError("Timing source does not match the locked campaign")
    selection = read(c.root/"selection.json")
    ticks = c.settings["ticks"]
    allocation = read(c.root/"allocation.json")["budgets"]
    instrument = ClockedInstrument(geometry_from(bank/"probes.npz"))
    inputs = {"selection": file_hash(c.root/"selection.json"), "allocation": file_hash(c.root/"allocation.json"),
              "foundation": file_hash(bank/"manifest.json")}
    with c.open(resume=True):
        timing, scoring = {}, {}
        for regime in REGIMES:
            timing[regime], scoring[regime] = {}, {}
            for m in [32] if regime == "stationary" else allocation:
                timing[regime][str(m)], scoring[regime][str(m)] = {}, {}
                for arm in (ARMS if m == 32 else ARMS[:4]):
                    name = f"6f-clock-{regime}-{m}-{arm.lower()}"
                    if not c.verified("runs", name, inputs):
                        c.check()
                        c.write_status(stage="6F", detail=f"Timing {arm}, {regime}, m={m}")
                        with c.unit("runs", name, inputs=inputs, environment=source_metadata(),
                                    progress=False) as p:
                            before = time.perf_counter()
                            instrument.scoring_seconds = 0.
                            rules = [Rule(arm, selection["fixed_pi"], selection["ema_half_life"],
                                          selection["kalman_eta"])]
                            trial(instrument, None, rules, seed=c.settings["seed"], panel="timing",
                                  regime=regime, replica=range(3), ticks=ticks, m=m, width=c.settings["width"],
                                  radius=c.settings["radius"], warm=c.settings["warm"], detailed=False)
                            span = time.perf_counter()-before
                            _atomic_write_json(p/"timing.json", {"learn": (span-instrument.scoring_seconds)/3,
                                               "score": instrument.scoring_seconds/3})
                    row = read(c.path("runs", name)/"timing.json")
                    timing[regime][str(m)][arm] = row["learn"]
                    scoring[regime][str(m)][arm] = row["score"]
        _atomic_write_json(c.root/"timing.json", {
            "model": "Isolated CPU throughput per replica, 3 paths batched within a rule. "
                     "Includes stream and learner setup, but excludes measured KL scoring.",
            "per_replica_seconds": timing, "scoring_seconds": scoring})
        c.write_status(state="paused", detail="Isolated learning and scoring times complete")


if __name__ == "__main__":
    main()
