"""Process-isolated numerical workers for Phase 9's shared wall clock."""

import argparse
from pathlib import Path
import signal

import torch
from threadpoolctl import threadpool_limits

from .campaign_state import Pause, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    args = p.parse_args()
    config = read(args.spec)
    torch.set_num_threads(config["threads"])
    threadpool_limits(config["threads"])
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)

    def beat(detail):
        print(detail, flush=True)
        if interrupted:
            raise Pause("Phase 9 worker paused at a safe boundary")

    payload = {k: Path(v) if k in config["path_keys"] and v is not None else v
               for k, v in config["payload"].items()}
    try:
        if config["function"] == "flow":
            from .living_flow import run_flow
            run_flow(**payload, beat=beat)
        elif config["function"] == "patch":
            from .living_surface import measure_patch
            measure_patch(**payload, beat=beat)
        else:
            raise ValueError("Unknown numerical worker function")
    except Pause:
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
