from copy import deepcopy
from types import SimpleNamespace

from numerical_experiment import picar_current_context_tokens as recovery
from numerical_experiment import picar_current_context_tokens_v2 as previous
from numerical_experiment import picar_current_context_tokens_v3 as repair
from numerical_experiment.picar_current_context import campaign
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance


def test_generated_numerical_runner_is_identical_to_v2_except_recovery_factory():
    old, old_source = previous.build_runner(campaign)
    new, new_source = repair.build_runner(campaign)
    assert old_source == new_source
    assert new.__globals__["verify_allowance"] is old.__globals__["verify_allowance"]
    assert new.__globals__["fresh_budget"] is old.__globals__["fresh_budget"]
    assert new.__globals__["trajectory_type"] is repair.trajectory_type


def test_duplicate_recovery_clock_reuses_real_guidance_state_and_rng(monkeypatch):
    from test_picar_timely_coach import diagnostic, CFG

    class Base:
        def _advance_coach(self, worker, history, **kwargs):
            self.coach.advance(worker.diagnostics()["simulator_time_s"], 306, diagnostic(), CFG)

    monkeypatch.setattr(recovery, "trajectory_type", lambda base: base)
    Trajectory = repair.trajectory_type(Base)
    value = object.__new__(Trajectory)
    value.s = {}
    value.coach = ActionGuidance(81, condition="G", total=1024)
    value.coach.advance(1., 306, diagnostic(), CFG)
    value._recovered_coach_clock = 1.
    before = deepcopy(value.coach.state_dict())
    histories = []
    history = SimpleNamespace(update=lambda *args, **kwargs: histories.append((args, kwargs)))
    now = [1.]
    worker = SimpleNamespace(diagnostics=lambda: {"simulator_time_s": now[0]})
    value._advance_coach(worker, history)
    value._advance_coach(worker, history)
    assert value.coach.state_dict() == before
    assert len(histories) == 2 and histories[0] == histories[1]
    assert value.s["context_token_recovery"]["reused_advice_submissions"] == 2
    now[0] = 2.
    value._advance_coach(worker, history)
    assert len(value.coach.windows) == 2
    assert value.coach._last_now == 2.
