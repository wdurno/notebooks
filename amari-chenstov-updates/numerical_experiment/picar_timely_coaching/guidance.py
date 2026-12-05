"""Exactly one availability draw per decision; cues own explicit commands.

Legacy `windows` fields are retained for media/statistics compatibility. Each
entry now describes one decision, not a block of simulator seconds. Ending
an instruction withdraws it from future decisions; it does not claim the
vehicle has already finished executing its previously accepted command.
"""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import math
import random

import numpy as np

from demo.picar.speech import InstructionLedger
from numerical_experiment.picar_coaching.coach import guidance_probability


class ActionGuidance:
    def __init__(self, seed, *, condition="G", total=1024, initialization=False, coach=None):
        if type(seed) is not int or seed < 0:
            raise ValueError("a nonnegative named seed is required")
        guidance_probability(0, total, condition=condition, initialization=initialization)
        if coach is None:
            from .coach import TimelyGeometricCoach
            coach = TimelyGeometricCoach()
        self.coach = coach
        self.settings = dict(seed=seed, condition=condition, total=total,
                             initialization=initialization, clock="per_action")
        derived = int.from_bytes(hashlib.sha256(f"fix8/action-gates:{seed}".encode()).digest()[:8], "big")
        self._rng = random.Random(derived)
        self.ledger = InstructionLedger(clock_domain="simulator_seconds")
        self.windows, self._audits, self._actions = [], {}, {}
        self._last_now = None
        self._ended = False

    def _end(self, now, status="superseded"):
        if not self.windows or self.windows[-1]["closed_at_s"] is not None:
            return []
        w = self.windows[-1]
        w.update(closed_at_s=now, scheduled_end_s=now, close_reason=status)
        events = []
        for cue in w["instructions"]:
            cue.update(status=status, ended_at_s=now)
            event_id = cue["instruction_id"] + ":" + status
            self.ledger.typed(event_id, f"Guidance {status}: {cue['text']}", at=now,
                              kind="interrupted", target_id=cue["instruction_id"])
            events.append(asdict(self.ledger.get(event_id)))
        return events

    def advance(self, now, acquired, diagnostics, config, *, terminal=False,
                transition_id=None, publication_clock=None, **kwargs):
        if not math.isfinite(now) or now < 0 or acquired < 0:
            raise ValueError("invalid decision clock")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("decision clock moved backwards")
        if self._ended:
            if terminal:
                return {"events": [], "closed_windows": [], "text": None, "status": "inactive"}
            raise ValueError("cannot add a decision after task termination")
        if terminal:
            events = self._end(now, "expired")
            self._ended, self._last_now = True, now
            return {"events": events, "closed_windows": [], "text": None, "status": "inactive"}
        if self._last_now == now:
            raise ValueError("duplicate decision; restore its saved inference job instead of drawing again")
        events = self._end(now)
        p = guidance_probability(acquired, self.settings["total"],
            condition=self.settings["condition"], initialization=self.settings["initialization"])
        draw = self._rng.random()
        enabled = draw < p
        # Advance route/motion state even during unavailable advice; no geometry
        # leaves the external coach when the gate is off.
        diagnostics = deepcopy(diagnostics)
        latest = max(self._actions.values(), key=lambda a: a["accepted_at_s"], default=None)
        if latest is not None and latest["accepted"] and latest["execution_deadline_s"] > now:
            diagnostics["executed_controls"] = deepcopy(latest["executed_controls"])
            diagnostics["execution_deadline_s"] = latest["execution_deadline_s"]
            diagnostics["capture_to_command_s"] = latest["accepted_at_s"] - latest["decision_time_s"]
        else:
            diagnostics["executed_controls"] = asdict(config.calibration.neutral())
            diagnostics["execution_deadline_s"] = now
        proposal = self.coach.propose(diagnostics, config)
        published = max(now, publication_clock()) if publication_clock is not None else now
        identity = f"action-{len(self.windows)}"
        window = {"window_id": identity, "decision_id": identity, "start_s": published,
            "scheduled_end_s": published + config.control_interval_s * 3,
            "closed_at_s": None, "close_reason": None, "probability": p,
            "gate_draw": draw, "enabled": enabled, "acquired_at_start": acquired,
            "instructions": [], "actions": [], "assessable": False,
            "eligible_instruction_ids": [], "abstentions": int(enabled and not proposal.get("text")),
            "reward_receipt": None}
        if enabled and proposal.get("text"):
            cue_id = identity + ":cue0"
            cue = {"instruction_id": cue_id, "decision_id": identity,
                "text": proposal["text"], "maneuver": proposal.get("maneuver"),
                "issued_at_s": published, "available_at_s": published, "status": "active",
                "ended_at_s": None, "completed_at_s": None}
            window["instructions"].append(cue)
            self._audits[cue_id] = {"reason": proposal["reason"],
                                   "diagnostics": deepcopy(proposal.get("diagnostics", {}))}
            self.ledger.typed(cue_id, cue["text"], at=published)
            events.append(asdict(self.ledger.get(cue_id)))
        self.windows.append(window)
        self._last_now = published
        return {"events": events, "closed_windows": [], "text": proposal.get("text") if enabled else None,
                "status": "active" if window["instructions"] else "abstained" if enabled else "unavailable",
                "instruction_id": window["instructions"][0]["instruction_id"] if window["instructions"] else None,
                "decision_id": identity, "diagnostics": proposal}

    def policy_context(self, as_of, scheduled_expiry=False):
        return {"instructions": self.ledger.context(as_of),
                "statuses": self.ledger.model_status_events(as_of)}

    def record_action(self, receipt, *, generated_at_s, decision_time_s=None,
                      source="policy", exposed_instruction_ids=None):
        receipt = asdict(receipt) if not isinstance(receipt, dict) else deepcopy(receipt)
        received = receipt["received_at_s"]
        decision = generated_at_s if decision_time_s is None else decision_time_s
        if decision > generated_at_s:
            if np.float32(decision) == np.float32(generated_at_s):
                decision = generated_at_s
        exposed = list(exposed_instruction_ids or [])
        owners = [w for w in self.windows if any(c["instruction_id"] in exposed for c in w["instructions"])]
        for window in owners:
            if window["start_s"] > decision:
                # Histories store this same physical tick as float32. Do not
                # tolerate a distinct future tick merely because it is close.
                if np.float32(window["start_s"]) == np.float32(decision):
                    decision = window["start_s"]
                else:
                    raise ValueError("action saw an instruction from its future")
        if not 0 <= decision <= generated_at_s <= received:
            raise ValueError("instruction/action times violate causal ordering")
        key = f"{receipt.get('session_id')}:{receipt['sequence_id']}"
        action = {"action_id": key, "generated_at_s": generated_at_s,
            "decision_time_s": decision, "accepted_at_s": received,
            "execution_deadline_s": receipt["execution_deadline_s"],
            "executed_controls": deepcopy(receipt["executed_controls"]),
            "exposed_instruction_ids": exposed,
            "accepted": receipt["accepted"], "source": source}
        if key in self._actions:
            if self._actions[key] != action:
                raise ValueError("conflicting action receipt")
            return False
        self._actions[key] = action
        for window in owners:
            ids = {cue["instruction_id"] for cue in window["instructions"]}
            if ids.intersection(action["exposed_instruction_ids"]):
                window["actions"].append(action)
                window["eligible_instruction_ids"] = sorted(ids.intersection(action["exposed_instruction_ids"]))
                window["assessable"] = bool(receipt["accepted"])
                window["cue_to_execution_s"] = received - window["start_s"]
                for cue in window["instructions"]:
                    cue["execution_start_s"] = received
                    cue["execution_deadline_s"] = receipt["execution_deadline_s"]
        return True

    def state_dict(self):
        return deepcopy({"schema_version": 1, "settings": self.settings,
            "windows": self.windows, "audits": self._audits, "actions": self._actions,
            "rng": self._rng.getstate(), "ledger": self.ledger.snapshot(),
            "coach": self.coach.state_dict(), "last_now": self._last_now, "ended": self._ended})

    def load_state_dict(self, state):
        if state["schema_version"] != 1 or state["settings"] != self.settings:
            raise ValueError("incompatible per-action guidance state")
        self.windows, self._audits, self._actions = deepcopy((state["windows"], state["audits"], state["actions"]))
        self._rng.setstate(state["rng"])
        self.ledger = InstructionLedger.from_snapshot(state["ledger"])
        self.coach.load_state_dict(state["coach"])
        self._last_now, self._ended = state["last_now"], state["ended"]
