from dataclasses import replace

import numpy as np
import pytest
import torch

from numerical_experiment.picar_benchmark.phase3_corrections import SettingsConfig
from numerical_experiment.picar_benchmark.phase3_dock_settings import BayCalibration, DockDwell, DockSettings, choose_bay
from numerical_experiment.picar_benchmark.phase3_sim import docking_camera
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition


def neutral(start, end, *, terminal=False, coached=True):
    before = Frame("dock", torch.zeros(2, 96), torch.zeros(2, 2), .218, None, start, .5, .218)
    return Transition(before, torch.zeros(2), replace(before, elapsed_s=end), 0.,
                      0. if terminal else .98, coached)


def test_only_a_contiguous_final_coached_dwell_gets_a_vote():
    dwell = DockDwell()
    assert dwell.push(neutral(7., 8.)) is None
    assert dwell.push(neutral(8., 9., terminal=True)) == {"dock_ball_span": .218, "dock_marker_presence": 1.}
    assert dwell.push(neutral(3., 4.)) is None
    assert dwell.push(neutral(4., 5., terminal=True, coached=False)) is None
    assert dwell.push(neutral(28., 29.)) is None
    assert dwell.push(neutral(29., 30., terminal=True)) is None
    assert dwell.push(neutral(4., 5., terminal=True)) is None


@pytest.mark.parametrize("separated_red", (True, False))
def test_calibration_selects_a_valid_cue_on_whole_held_out_layouts(separated_red):
    paired = [dict(seed=i, choice=choice, signature=dict(
                   dock_ball_span=.13 if far or not separated_red else .23, dock_marker_presence=float(far)))
              for i in range(8) for far, choice in enumerate(("near", "far"))]
    model, diagnostics = choose_bay(paired)
    assert model.channel == ("dock_ball_span" if separated_red else "dock_marker_presence")
    assert diagnostics[model.channel]["leave_layout_out"] == {"near": [8, 8], "far": [8, 8]}


def test_dock_votes_survive_restore_without_affecting_ball_settings():
    model = BayCalibration("dock_ball_span", .28, -1)
    agent = DockSettings("cpu", 0, config=SettingsConfig(), calibration=model)
    agent.votes.update(stop=-2, passage=3)
    agent.observe(neutral(5., 6.))
    clone = DockSettings("cpu", 1, config=SettingsConfig(), calibration=model)
    clone.load_state_dict(agent.state_dict())
    clone.observe(neutral(6., 7., terminal=True))
    assert clone.votes == {"stop": -2, "passage": 3, "dock": 1}
    assert clone.dock_evidence == {"near": 0, "far": 1, "ambiguous": 0}


def test_yellow_markers_cannot_expand_the_ball_width_measurement():
    pixels = np.zeros((12, 20, 3), dtype=np.uint8)
    pixels[3:7, 8:12] = (200, 25, 20)
    pixels[9:11, 1:19] = (200, 164, 20)
    width, marker = docking_camera(pixels)
    assert width == pytest.approx(.2)
    assert marker is not None
