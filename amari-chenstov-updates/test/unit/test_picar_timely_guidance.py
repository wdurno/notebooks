from copy import deepcopy
from dataclasses import replace

import pytest

from numerical_experiment.picar_head_awac.config import simulator
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from numerical_experiment.picar_coaching.coach import guidance_probability
from numerical_experiment.picar_coaching.video import subtitle_lines


class Coach:
    def propose(self, diagnostics, config):
        return {"text": "For the next action, steer left while driving forward.",
                "reason": "target", "maneuver": "steer_left", "diagnostics": {}}

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        assert state == {}


def instance(seed=1, **kwargs):
    return ActionGuidance(seed, coach=Coach(), **kwargs)


def test_action_gates_and_recovery_do_not_redraw():
    config = simulator(fixed="initial_A")
    a = instance()
    for i in range(7):
        a.advance(float(i), i, {}, config)
    b = instance()
    b.load_state_dict(a.state_dict())
    for i in range(7, 20):
        assert a.advance(float(i), i, {}, config) == b.advance(float(i), i, {}, config)
    assert a.state_dict() == b.state_dict()
    assert len(a.windows) == 20
    assert {w["enabled"] for w in a.windows} == {False, True}
    for w in a.windows[:-1]:
        assert all(c["status"] == "superseded" for c in w["instructions"])
    context = a.policy_context(19.)["instructions"]
    assert sum(c["completed_at"] is None for c in context) <= 1
    with pytest.raises(ValueError, match="duplicate decision"):
        a.advance(19., 19, {}, config)


def test_schedule_is_acquisition_based_and_final_quarter_has_no_cues():
    assert guidance_probability(0) == guidance_probability(128) == .5
    assert 0 < guidance_probability(512) < .5
    assert guidance_probability(768) == guidance_probability(1024) == 0
    assert guidance_probability(1024, initialization=True) == .5
    a = instance()
    for t, n in enumerate([0, 128, 512, 768, 1025]):
        a.advance(float(t), n, {}, simulator(fixed="initial_A"))
    assert all(not w["enabled"] and not w["instructions"] for w in a.windows[-2:])
    assert all(c["completed_at"] is not None for c in a.policy_context(4.)["instructions"])


def test_receipt_owns_delayed_cue_and_cannot_pay_twice():
    a = instance(seed=1, initialization=True)
    cfg = simulator(fixed="initial_A")
    # Find the first actually enabled decision without changing its gate.
    for t in range(20):
        result = a.advance(float(t), t, {}, cfg)
        if result["instruction_id"]:
            break
    cue = result["instruction_id"]
    receipt = {"session_id": "session", "sequence_id": 4, "received_at_s": t + .95,
               "execution_deadline_s": t + 1.95, "executed_controls": {}, "accepted": True}
    args = {"generated_at_s": t + .5, "decision_time_s": float(t), "exposed_instruction_ids": [cue]}
    assert a.record_action(receipt, **args)
    assert not a.record_action(receipt, **args)
    a.advance(t + .96, t + 1, {}, cfg)
    owning = a.windows[-2]
    assert owning["actions"][0]["execution_deadline_s"] == t + 1.95
    assert owning["cue_to_execution_s"] == pytest.approx(.95)
    assert owning["instructions"][0]["ended_at_s"] == t + .96


def test_subtitles_use_executed_actions_cue_not_next_decisions():
    ep = {"episode_id": "e", "protocol": {"guidance_clock": "per_action", "adherence_enabled": False},
          "coaching_timeline": [{"kind": "instruction", "event_id": "old", "available_at": 0., "text": "turn left"},
                                {"kind": "instruction", "event_id": "new", "available_at": 1., "text": "turn right"}],
          "coaching_audits": {"old": {"reason": "left"}}}
    row = {"end_time": 1.5, "instruction_ids_seen": ["old"],
           "guidance_decision": {"decision_id": "d0", "enabled": True, "probability": .5},
           "receipt": {"received_at_s": .95}}
    lines = subtitle_lines(ep, row, 1.5, condition="G", phase="initialization", checkpoint=0, selection="preselected")
    assert "Exact delivered guidance: turn left" in lines
    assert not any("turn right" in l for l in lines)


def test_float32_cue_time_matches_the_same_tick_but_not_future_geometry():
    import numpy as np
    a = instance(initialization=True)
    cfg = simulator(fixed="initial_A")
    for t in range(20):
        now = t + .9583333333333334
        result = a.advance(now, t, {}, cfg)
        if result["instruction_id"]:
            break
    receipt = {"session_id": "test", "sequence_id": 0, "received_at_s": now + .95,
               "execution_deadline_s": now + 1.95, "executed_controls": {}, "accepted": True}
    kwargs = {"generated_at_s": now + .5, "exposed_instruction_ids": [result["instruction_id"]]}
    with pytest.raises(ValueError, match="future"):
        a.record_action(receipt, decision_time_s=now - cfg.physics_dt_s, **kwargs)
    assert not a._actions
    assert a.record_action(receipt, decision_time_s=float(np.float32(now)), **kwargs)
    assert a.windows[-1]["actions"][0]["decision_time_s"] >= now
