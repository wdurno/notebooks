from copy import deepcopy
from types import SimpleNamespace

from numerical_experiment import picar_current_context_tokens as recovery
from numerical_experiment import picar_current_context_tokens_v4 as repair
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance


def test_first_retry_advances_clock_then_second_submission_reuses_current_decision(monkeypatch):
    from test_picar_timely_coach import diagnostic, CFG

    class Base:
        def _advance_coach(self, worker, history, **kwargs):
            self.coach.advance(worker.diagnostics()["simulator_time_s"], 306, diagnostic(), CFG)

    monkeypatch.setattr(recovery, "trajectory_type", lambda base: base)
    value = object.__new__(repair.trajectory_type(Base))
    value.s = {}
    value.coach = ActionGuidance(81, condition="G", total=1024)
    value.coach.advance(1., 306, diagnostic(), CFG)
    value._token_recovery_session = SimpleNamespace(_token_boundary=True)
    history = SimpleNamespace(update=lambda *args, **kwargs: None)
    now = [2.]
    worker = SimpleNamespace(diagnostics=lambda: {"simulator_time_s": now[0]})
    value._advance_coach(worker, history)
    assert value.coach._last_now == 2.
    state = deepcopy(value.coach.state_dict())
    value._advance_coach(worker, history)
    assert value.coach.state_dict() == state
    assert value.s["context_token_recovery"]["reused_advice_submissions"] == 1
    value._token_recovery_session._token_boundary = False
    now[0] = 3.
    value._advance_coach(worker, history)
    assert len(value.coach.windows) == 3


def test_threaded_recovery_with_actual_coach_preserves_command_sequence(monkeypatch):
    from test_picar_control import ProtocolWorker, until
    from test_picar_timely_coach import diagnostic
    from numerical_experiment.picar.runtime import ModelAccess
    from src.robotics import Control

    Session = recovery.session_type()
    kwargs = {"receipt_callback": lambda session: None}

    def overflow(obs, version):
        raise ValueError("role context exceeds max_tokens; no silent truncation")

    with ProtocolWorker() as worker:
        with Session(worker, ModelAccess(), infer=overflow,
                     before_submit=lambda session, obs: obs, **kwargs) as failed:
            failed.start(seed=82)
            until(lambda: failed._failure is not None)
            worker.pause()
            failed.next_interval(timeout=1.)
            saved = failed.snapshot()
    monkeypatch.setattr(recovery, "trajectory_type", lambda base: base)

    class Base:
        def _advance_coach(self, worker, history, **options):
            self.coach.advance(worker.time_s, 306, diagnostic(now=worker.time_s), worker.config)

    trajectory = object.__new__(repair.trajectory_type(Base))
    trajectory.s = {}
    trajectory.coach = ActionGuidance(81, condition="G", total=1024)
    history = SimpleNamespace(update=lambda *args, **options: None)
    with ProtocolWorker() as worker:
        worker.diagnostics = lambda: {"simulator_time_s": worker.time_s}
        trajectory.coach.advance(0., 306, diagnostic(), worker.config)

        def before_submit(session, observation):
            trajectory._advance_coach(worker, history)
            return worker.observe()

        with Session(worker, ModelAccess(), infer=lambda obs, version: Control(drive_mps=.1),
                     before_submit=before_submit, **kwargs) as restored:
            trajectory._token_recovery_session = restored
            restored.restore(saved)
            restored.resume()
            new = restored.next_interval(timeout=2.)
            assert new.command.sequence_id == saved["next_sequence"]
            assert new.action is not None and new.fallback_reason is None
            assert restored._failure is None
