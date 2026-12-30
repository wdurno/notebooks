"""A physical docking setting inferred from the final public-camera dwell."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from .phase3_corrections import Settings, _executed_label


DWELL_S = 1.5
DEADLINE_S = 30.
MIN_VOTES = 2
CHANNELS = ("dock_ball_span", "dock_marker_presence")


class DockDwell:
    def __init__(self):
        self.samples = []

    def push(self, row):
        """Only a terminal suffix of actually executed neutral takeovers can vote."""
        if (row.obs.task != "dock" or not _executed_label(row) or not row.coached
                or float(row.action.abs().max()) > .025):
            self.samples.clear()
            return None
        start, end = row.obs.elapsed_s, row.next_obs.elapsed_s
        if not self.samples or abs(self.samples[-1][0] - start) > 1e-8:
            self.samples = [(start, row.obs.dock_ball_span, row.obs.dock_marker)]
        self.samples.append((end, row.next_obs.dock_ball_span, row.next_obs.dock_marker))
        if row.discount != 0:
            return None

        samples, self.samples = self.samples, []
        if len(samples) < 3 or end - samples[0][0] < DWELL_S or end >= DEADLINE_S - .05:
            return None
        ball = [r[1] for r in samples if r[1] is not None and isfinite(r[1]) and r[1] > 0]
        return dict(dock_ball_span=float(np.median(ball)) if len(ball) >= 3 and max(ball) - min(ball) <= .04 else None,
                    dock_marker_presence=sum(x[2] is not None and isfinite(x[2]) for x in samples)/len(samples))


@dataclass(frozen=True)
class BayCalibration:
    channel: str
    midpoint: float
    far_direction: int
    margin: float = .005

    def vote(self, signature):
        value = None if signature is None else signature[self.channel]
        if value is None or not isfinite(value):
            return 0
        z = self.far_direction * (value - self.midpoint)
        return int(z > self.margin) - int(z < -self.margin)


def fit_bay(rows, channel):
    spans = {name: [r["signature"][channel] for r in rows if r["choice"] == name and r["signature"] is not None
                    and r["signature"][channel] is not None] for name in ("near", "far")}
    if min(map(len, spans.values())) < 5:
        return None
    near, far = (float(np.median(spans[k])) for k in ("near", "far"))
    if abs(near - far) < .01 or (channel == "dock_ball_span" and near <= far):
        return None
    return BayCalibration(channel, (near + far) / 2, 1 if far > near else -1)


def choose_bay(rows):
    """Prefer the ball if it works; benchmark the bay marker on the same layouts."""
    diagnostics = {}
    chosen = None
    for channel in CHANNELS:
        scores = {k: [0, 0] for k in ("near", "far")}
        for item in rows:
            # Both demonstrations on the same layout leave together.
            model = fit_bay([r for r in rows if r["seed"] != item["seed"]], channel)
            k = item["choice"]
            correct = 0 if model is None else model.vote(item["signature"]) == (1 if k == "far" else -1)
            scores[k][0] += int(correct)
            scores[k][1] += 1
        pair = [a / max(b, 1) for a, b in scores.values()]
        model = fit_bay(rows, channel)
        diagnostics[channel] = dict(leave_layout_out=scores, fit=None if model is None else asdict(model))
        if chosen is None and model is not None and min(pair) >= .75 and sum(pair)/2 >= .85:
            chosen = model
    return chosen, diagnostics


class DockSettings(Settings):
    """Unchanged ball settings and a separate, two-vote docking setting."""

    dock_sensor = True

    def __init__(self, device, seed, *, config, calibration):
        super().__init__(device, seed, config=config)
        self.calibration = calibration
        self.dwell = DockDwell()
        self.dock_evidence = {"near": 0, "far": 0, "ambiguous": 0}

    def act(self, frame, *, explore):
        if frame.task != "dock":
            return super().act(frame, explore=explore)
        return frame.controls[int(self.votes["dock"] >= MIN_VOTES)].detach().cpu().clone()

    def observe(self, row):
        if row.obs.task != "dock":
            return super().observe(row)
        self.observed += 1
        if not _executed_label(row):
            self.rejected += int(row.coached)
        signature = self.dwell.push(row)
        if signature is None:
            return
        vote = self.calibration.vote(signature)
        name = ("near" if vote < 0 else "far") if vote else "ambiguous"
        self.dock_evidence[name] += 1
        if vote:
            cap = self.config.max_votes
            self.votes["dock"] = max(-cap, min(cap, self.votes["dock"] + vote))
            self.sources["dock_width"] += 1

    def stats(self):
        return {**super().stats(), "dock_evidence": dict(self.dock_evidence)}

    def state_dict(self):
        return {**super().state_dict(), "dock_calibration": asdict(self.calibration),
                "dock_evidence": dict(self.dock_evidence), "dwell": list(self.dwell.samples)}

    def load_state_dict(self, state):
        if state["dock_calibration"] != asdict(self.calibration):
            raise ValueError("Docking sensor calibration changed")
        super().load_state_dict(state)
        self.dock_evidence = dict(state["dock_evidence"])
        self.dwell.samples = [tuple(values) for values in state["dwell"]]
