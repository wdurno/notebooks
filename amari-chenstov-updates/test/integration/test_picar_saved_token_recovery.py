"""Explicit local-artifact recovery probe; never train or modify the source run."""

import io
from pathlib import Path

import pytest
import torch

from numerical_experiment import picar_current_context_tokens as recovery
from numerical_experiment import picar_current_context_tokens_v4 as repair
from numerical_experiment.picar_head_rank.reuse import load_state
from numerical_experiment.picar_coaching.history import History
from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory
from numerical_experiment.picar_action_delivery.coaching import create_coach
from numerical_experiment.picar_head_awac.config import configuration
from numerical_experiment.picar.runtime import ModelAccess
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from src.robotics import Control
from src.robotics.simulator import SimulatorConfig
from src.robotics.worker import SimulatorWorker


ROOT = Path(__file__).resolve().parents[2] / "cache/numerical_experiment/picar/phase3/current-context-fix12-v1"
AUDIT = ROOT / "diagnostics/tokens4096-v2"


@pytest.mark.skipif(not (AUDIT / "COMPLETED").exists(), reason="requires sealed local Fix12 overflow fixture")
def test_actual_saved_boundary_resumes_with_original_coach_without_duplicate_draw(monkeypatch):
    payload = load_state(AUDIT)["preserved_failure_checkpoint"]["state"]
    state = torch.load(io.BytesIO(payload), weights_only=False, map_location="cpu")
    original_count = state["n"]
    config = SimulatorConfig.from_dict(state["current"]["simulator_config"])
    history = History(configuration("width6_signed_square"), config, state["history"])
    settings = {k: v for k, v in state["coach"]["settings"].items() if k != "clock"}
    coach = ActionGuidance(**settings, coach=create_coach())
    coach.load_state_dict(state["coach"])

    class Base:
        _advance_coach = CoachingTrajectory._advance_coach

    monkeypatch.setattr(recovery, "trajectory_type", lambda base: base)
    trajectory = object.__new__(repair.trajectory_type(Base))
    trajectory.s, trajectory.coach = state, coach
    session_class = recovery.session_type()
    with SimulatorWorker(config, run_id=state["session"]["worker"]["backend"]["run_id"]) as worker:
        def before_submit(session, observation):
            trajectory._advance_coach(worker, history,
                acquired=state["current"]["n"]+session._index)
            return worker.observe()

        def infer(observation, version):
            history(observation)
            return Control()

        with session_class(worker, ModelAccess(), infer=infer, before_submit=before_submit,
                           receipt_callback=lambda session: None,
                           pending_capacity=state["session"]["pending_capacity"]) as session:
            trajectory._token_recovery_session = session
            session.restore(state["session"])
            session.resume()
            interval = session.next_interval(timeout=5.)
            assert interval.command.sequence_id == state["session"]["next_sequence"]
            assert interval.index == state["session"]["index"]
            assert interval.action is not None and interval.fallback_reason is None
            assert session._failure is None
    assert state["n"] == original_count
