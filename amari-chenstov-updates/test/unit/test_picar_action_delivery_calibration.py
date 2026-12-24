"""Fast, fake-learner tests of selected-shape training-only FD calibration."""

import copy
from dataclasses import asdict, replace
import json

import pytest
import torch

from numerical_experiment.picar_action_delivery import calibration
from numerical_experiment.picar_action_delivery.config import seed as named_seed
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_stm_shape import numerics


class MemoryStore:
    def __init__(self):
        self.state = None
        self.progress = []

    def load_checkpoint(self, trusted):
        assert trusted
        return copy.deepcopy(self.state)

    def checkpoint(self, state, progress):
        self.state = copy.deepcopy(state)
        self.progress.append(copy.deepcopy(progress))


@pytest.fixture
def fake_calibration(monkeypatch):
    recipe = Recipe(capacity=4, batch_size=1, steps=1, fd_strength=0.)
    heads = torch.nn.Linear(1, 1)
    source = {"heads": heads, "parameters": {"frozen": torch.tensor([2.])},
              "learner": {"vector": torch.tensor([1.]), "target": torch.tensor([2.]),
                          "moment": torch.tensor([.1]), "anchor": torch.tensor([3.]),
                          "archive": {"diagonal": torch.tensor([4.])},
                          "rng": {"targets": torch.Generator().manual_seed(11).get_state()},
                          "method": "td_fd", "recipe": asdict(recipe), "schema": 1,
                          "evaluations": 10, "version": 2, "retired": 3},
              "train": [{"id": f"train:{i}", "arrival": 100+i, "validation": False,
                         "feature": torch.tensor([float(i)]), "return": 1000.*i}
                        for i in range(3)],
              "validation": [{"id": "validation:never", "validation": True}]}
    settings = {"unhealthy": set(), "near_zero": set(), "stationary": set(),
                "scales": {}, "factories": [], "fits": [], "movements": []}

    class FakeLearner:
        def __init__(self, shape, cfg, seed):
            self.shape, self.recipe = shape, cfg
            self.vector = source["learner"]["vector"].clone()
            self.generators = {"targets": torch.Generator().manual_seed(seed)}
            self.count = 0

        def design(self, records):
            draw = float(torch.rand((), generator=self.generators["targets"]))
            return {"feature": torch.stack([r["feature"] for r in records])}, draw, {}

        def fit(self, records, clock, check):
            check()
            key = (self.shape, self.recipe.fd_strength)
            if key in settings["unhealthy"] and self.count == 4:
                raise FloatingPointError("fake numerical failure after one measured fit")
            _, self.last_design, _ = self.design(records)
            settings["fits"].append({"key": key, "index": self.count, "clock": clock,
                "ids": [r["id"] for r in records], "arrivals": [r["arrival"] for r in records],
                "design": self.last_design})
            if key not in settings["stationary"]:
                self.vector += .125
            ratio = (self.recipe.fd_strength/numerics.FD_STRENGTH
                     * settings["scales"].get(self.shape, 1.))
            if self.count < 3:
                ratio = 1000.
            near_zero = key in settings["near_zero"]
            self.count += 1
            return {"inner": [{"fd_data_stm_ratio": None if near_zero else ratio,
                               "data_gradient_stm_near_zero": near_zero}],
                    "update_seconds": .01}

        def state_dict(self):
            return {"vector": self.vector.clone(), "count": self.count,
                    "rng": self.generators["targets"].get_state()}

        def load_state_dict(self, state):
            self.vector = state["vector"].clone()
            self.count = state["count"]
            self.generators["targets"].set_state(state["rng"])

        def retire(self, *args):
            pytest.fail("calibration must not retire cached observations")

    def create_learner(actual_source, shape, cfg, seed):
        assert actual_source is source
        assert replace(cfg, fd_strength=recipe.fd_strength) == recipe
        settings["factories"].append((shape, cfg.fd_strength, seed))
        return FakeLearner(shape, cfg, seed)

    def movement(learner, before, data, design, seed):
        assert design == learner.last_design, "diagnostic design consumed the fit RNG"
        settings["movements"].append((learner.shape, learner.count-1, seed))
        displacement = float((learner.vector-before).norm())
        return {"predictive_kl": .001, "steering_change_rms_rad": .002,
                "accepted_displacement": displacement,
                "accepted_ltm_displacement": displacement,
                "accepted_stm_displacement": displacement}

    monkeypatch.setattr(calibration, "create_learner", create_learner)
    monkeypatch.setattr(calibration, "_movement", movement)
    return source, recipe, settings


@pytest.mark.parametrize("shape", calibration.FD_SHAPES)
def test_selected_shape_full_grid_and_fresh_h1_reference(fake_calibration, shape):
    source, recipe, settings = fake_calibration
    before = numerics._digest({**source, "heads": source["heads"].state_dict()})
    result = calibration.calibrate(source, recipe, shape, None)
    strengths = [numerics.FD_STRENGTH*m for m in (.25, 1., 4.)]
    assert set(result["recipes"]) == set(result["selection"]) == {shape}
    assert [(r["shape"], r["fd_strength"]) for r in result["candidates"]] == [
        (shape, strength) for strength in strengths]
    assert result["reference"]["shape"] == "H1"
    assert result["reference"]["fd_strength"] == numerics.FD_STRENGTH
    assert result["reference_ratio"] == 1., "warmup influence must be excluded"
    assert result["selection"][shape]["reason"]
    assert not result["selection"][shape]["provisional"]
    assert result["passed"]
    for row in [*result["candidates"], result["reference"]]:
        assert row["accepted_fits"] == 6
        assert row["measured_fits"] == row["nonzero_measured_fits"] == 3
        assert row["healthy"] and row["ratio_informative"]
        assert row["near_zero_stm_denominators"] == 0
        assert [r["measured"] for r in row["fits"]] == [False]*3+[True]*3
    expected_runs = 3 if shape == "H1" else 4
    assert len(settings["factories"]) == len(result["timings"]) == expected_runs
    assert len(settings["fits"]) == 6*expected_runs
    assert sum(s == "H1" and strength == numerics.FD_STRENGTH
               for s, strength, _ in settings["factories"]) == 1
    if shape == "H1":
        assert result["reference"] == result["candidates"][1]
    selected_recipe = result["recipes"][shape]
    assert selected_recipe == asdict(replace(recipe, fd_strength=numerics.FD_STRENGTH))
    assert result["identity"]["seed"] == named_seed("calibration")
    assert result["identity"]["seed_name"] == "plan19-fix12:calibration"
    assert {seed for _, _, seed in settings["factories"]} == {named_seed("calibration")}
    assert result["new_observations"] == result["retired_observations"] == 0
    assert not result["validation_used"] and not result["task_return_used"]
    assert not result["learning_rate_changed"]
    assert before == numerics._digest({**source, "heads": source["heads"].state_dict()})
    json.dumps(result, allow_nan=False)


def test_inherited_schedule_reused_for_reference_and_every_candidate(fake_calibration, monkeypatch):
    source, recipe, settings = fake_calibration
    schedules = []

    def schedule(records, cfg, fits):
        assert records is source["train"] and cfg is recipe and fits == 6
        value = numerics._schedule(records, cfg, fits)
        schedules.append(value)
        return value

    monkeypatch.setattr(calibration, "_schedule", schedule)
    result = calibration.calibrate(source, recipe, "A2", None)
    assert len(schedules) == 1
    assert result["identity"]["schedule"] == numerics._digest(schedules[0])
    for start in range(0, len(settings["fits"]), 6):
        actual = settings["fits"][start:start+6]
        assert [(r["ids"], r["arrivals"], r["clock"]) for r in actual] == [
            ([r["id"] for r in records], [r["arrival"] for r in records], clock)
            for records, clock in schedules[0]]
        assert [r["design"] for r in actual] == [r["design"] for r in settings["fits"][:6]]
    for index in range(6):
        seeds = {seed for _, i, seed in settings["movements"] if i == index}
        assert seeds == {result["identity"]["movement_seeds"][index]}
    assert len(set(result["identity"]["movement_seeds"])) == 6


@pytest.mark.parametrize("after_candidate", [False, True])
def test_interruption_resumes_exactly_and_completed_checkpoint_does_no_work(
        fake_calibration, after_candidate):
    source, recipe, settings = fake_calibration
    store = MemoryStore()

    def interrupt():
        state = store.state
        if state and (state["candidate"] == 1 if after_candidate
                      else state["candidate"] == 0 and len(state["rows"]) == 4):
            raise InterruptedError("calibration interrupted")

    with pytest.raises(InterruptedError, match="calibration interrupted"):
        calibration.calibrate(source, recipe, "A1", store, interrupt)
    saved_fits = sum(r["accepted_fits"] for r in store.state["results"])+len(store.state["rows"])
    settings["fits"].clear()
    result = calibration.calibrate(source, recipe, "A1", store)
    assert len(settings["fits"]) == 24-saved_fits
    expected = calibration.calibrate(source, recipe, "A1", None)
    assert result == expected
    counts = (len(settings["fits"]), len(settings["factories"]), len(store.progress))
    assert calibration.calibrate(source, recipe, "A1", store) == result
    assert counts == (len(settings["fits"]), len(settings["factories"]), len(store.progress))


@pytest.mark.parametrize("changed", ["vector", "rng", "method", "archive", "heads", "parameters",
                                     "recipe", "shape", "schedule", "fits", "warmup", "seed"])
def test_resume_identity_rejects_all_scientific_inputs(fake_calibration, changed):
    source, recipe, settings = fake_calibration
    store = MemoryStore()
    calibration.calibrate(source, recipe, "A1", store)
    shape, options = "A1", {}
    if changed == "vector":
        source["learner"]["vector"] += 1
    elif changed == "rng":
        source["learner"]["rng"]["targets"] = torch.Generator().manual_seed(12).get_state()
    elif changed == "method":
        source["learner"]["method"] = "td_replay"
    elif changed == "archive":
        source["learner"]["archive"]["diagonal"] += 1
    elif changed == "heads":
        with torch.no_grad():
            source["heads"].weight += 1
    elif changed == "parameters":
        source["parameters"]["frozen"] += 1
    elif changed == "recipe":
        recipe = replace(recipe, learning_rate=.003)
    elif changed == "shape":
        shape = "H2"
    elif changed == "schedule":
        source["train"][0]["feature"] += 1
    else:
        options = {"fits": {"fits": 7}, "warmup": {"warmup_fits": 2},
                   "seed": {"seed": 1234}}[changed]
    factory_count = len(settings["factories"])
    with pytest.raises(ValueError, match="resume identity"):
        calibration.calibrate(source, recipe, shape, store, **options)
    assert len(settings["factories"]) == factory_count


def test_unhealthy_closest_candidate_is_rejected_by_inherited_selection(fake_calibration):
    source, recipe, settings = fake_calibration
    settings["unhealthy"].add(("A1", numerics.FD_STRENGTH))
    result = calibration.calibrate(source, recipe, "A1", None)
    failed = result["candidates"][1]
    assert not failed["healthy"] and failed["ratio_informative"]
    assert "FloatingPointError" in failed["error"]
    assert failed["accepted_fits"] == 4
    assert result["selection"]["A1"]["fd_strength"] == numerics.FD_STRENGTH*.25
    assert result["passed"], "a healthy informative alternative may pass"


@pytest.mark.parametrize("failure", ["all_unhealthy", "reference_unhealthy", "near_zero",
                                     "reference_near_zero", "stationary"])
def test_missing_healthy_informative_evidence_never_passes(fake_calibration, failure):
    source, recipe, settings = fake_calibration
    grid = {("A2", numerics.FD_STRENGTH*m) for m in (.25, 1., 4.)}
    reference = {("H1", numerics.FD_STRENGTH)}
    if failure == "all_unhealthy":
        settings["unhealthy"].update(grid)
    elif failure == "reference_unhealthy":
        settings["unhealthy"].update(reference)
    elif failure == "near_zero":
        settings["near_zero"].update(grid)
    elif failure == "reference_near_zero":
        settings["near_zero"].update(reference)
    else:
        settings["stationary"].update(grid)
    result = calibration.calibrate(source, recipe, "A2", None)
    selection = result["selection"]["A2"]
    assert not result["passed"]
    assert selection["provisional"] and selection["reason"]
    assert selection["fd_strength"] == numerics.FD_STRENGTH
    if failure == "near_zero":
        assert all(r["near_zero_stm_denominators"] == 3 and not r["ratio_informative"]
                   for r in result["candidates"])
    if failure == "reference_near_zero":
        assert result["reference"]["near_zero_stm_denominators"] == 3
    json.dumps(result, allow_nan=False)


def test_influence_not_task_return_selects_a_bounded_strength(fake_calibration):
    source, recipe, settings = fake_calibration
    settings["scales"]["H2"] = 4.
    result = calibration.calibrate(source, recipe, "H2", None)
    assert result["recipes"]["H2"]["fd_strength"] == numerics.FD_STRENGTH*.25
    assert result["passed"]


@pytest.mark.parametrize("options", [{"fits": 3}, {"fits": True}, {"warmup_fits": 1},
                                    {"warmup_fits": 6}])
def test_invalid_fit_counts_rejected_before_work(fake_calibration, options):
    source, recipe, settings = fake_calibration
    with pytest.raises(ValueError, match="warmups"):
        calibration.calibrate(source, recipe, "A1", None, **options)
    assert not settings["factories"]


def test_invalid_shape_and_validation_records_rejected_before_work(fake_calibration):
    source, recipe, settings = fake_calibration
    for shape in ("R", "bad"):
        with pytest.raises(ValueError, match="selected_shape"):
            calibration.calibrate(source, recipe, shape, None)
    source["train"][0]["validation"] = True
    with pytest.raises(ValueError, match="never validation"):
        calibration.calibrate(source, recipe, "A1", None)
    source["train"] = []
    with pytest.raises(ValueError, match="nonempty"):
        calibration.calibrate(source, recipe, "A1", None)
    assert not settings["factories"]
