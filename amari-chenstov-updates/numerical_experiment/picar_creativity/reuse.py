"""Verify and restore only the common sealed Fix 12 initialization."""

from dataclasses import asdict
import json
from pathlib import Path

from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_rank.reuse import load_state, receipt, verify_file

def load_initial(root, *, tensors=True):
    root = Path(root).resolve()
    parent = receipt(root / "orchestration")
    parent_summary = json.loads((root / "orchestration/summary.json").read_text())
    if parent_summary.get("status") != "completed":
        raise ValueError("expected completed Fix 12 parent")
    units, receipts = {}, {"parent": parent}
    for name in ("selection", "features", "initial_fit", "initial_archive", "selection_online",
                 "feature_contract", "readiness"):
        paths = list((root / "units").glob(name + "-*/COMPLETED"))
        if len(paths) != 1:
            raise ValueError(f"expected one sealed Fix 12 {name} asset")
        path = paths[0].parent
        units[name] = path
        r = receipts[name] = receipt(path)
        verify_file(path / "transactions" / r["commit_id"] / "state.pt", r["state"])
    summaries = {k: json.loads((p / "summary.json").read_text()) for k, p in units.items()}
    archive = summaries["initial_archive"]
    if (summaries["selection"]["epoch"] != 13 or not summaries["readiness"]["passed"]
            or summaries["feature_contract"]["feature_max"] != 0.
            or archive["initial_pi_used"] or archive["diagonal_relative_error"] > 1e-5):
        raise ValueError("Fix 12 feature/initialization checks fail")
    selected = summaries["selection_online"]
    recipe = Recipe(**selected["selected_fd_recipe"])
    expected = Recipe(capacity=256, batch_size=64, rounds=4, exploration_std=2.,
                      critic_variance=16., temperature=1., rank=64, fd_strength=12.142951965332031)
    if recipe != expected:
        raise ValueError("Fix 12 F recipe differs from the prespecified common learner")
    source = {"recipe": asdict(recipe), "receipts": receipts}
    if tensors:
        prepared = load_state(units["features"])
        state = load_state(units["initial_archive"])
        if (len(prepared["train"]), len(prepared["validation"]), state["cursor"],
                state["learner"]["retired"]) != (3361, 751, 3361, 0):
            raise ValueError("Fix 12 sample counts or retirement state differ")
        source.update(parameters=load_state(units["selection"])["parameters"],
                      heads=load_state(units["initial_fit"])["selected_heads"],
                      learner=state["learner"], train=prepared["train"])
    config = json.loads((root / "orchestration/config.json").read_text())
    source["old_root"] = str(Path(config["source_root"]))
    return source


def load_runtime(source, root, model_path=None, offline=False):
    from numerical_experiment.picar.models import load_qwen_model
    from numerical_experiment.picar_action_delivery.vision import VisionGraph
    from numerical_experiment.picar_action_delivery.weights import install
    from numerical_experiment.picar_action_delivery.parity import source_histories
    from numerical_experiment.picar_alignment_coverage.model import CoverageStudent, canonical_inputs
    from numerical_experiment.picar_coaching.initialization import restore_representation
    from numerical_experiment.picar_current_context.encoder import CurrentContextEncoder
    from numerical_experiment.picar_current_context_tokens_v2 import scoped_encoder_type
    from numerical_experiment.picar_reward_repair.config import MODEL_SEED, DEFAULT_REFERENCES
    from numerical_experiment.picar_reward_repair.scoring import WidthScorer, load_references
    from numerical_experiment.picar_spatial_student.model import FixedSizeScorer

    raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
        local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
        hidden_size=128, context_length=4, return_bins=161,
        min_pixels=56*56, max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
    encoder = scoped_encoder_type(CurrentContextEncoder)(raw.encoder).eval()
    encoder.provenance["frozen_weight_cache"] = install(encoder.base)
    # Initialize the fixed-shape graph from a saved development history.
    old_root = Path(source["old_root"])
    if not old_root.exists():
        from numerical_experiment.picar_current_context.config import SOURCE as LEGACY
        old_root = LEGACY
    h = source_histories(old_root, maximum=1)[0]
    encoder.vision_graph = VisionGraph(encoder.base, canonical_inputs(encoder.base, h))
    model = CoverageStudent(encoder)
    restore_representation(model, source["parameters"])
    model.eval().requires_grad_(False)
    references = load_references(DEFAULT_REFERENCES, Path(root) / "reference_bundle")
    scorer = FixedSizeScorer(WidthScorer(encoder.base, references, Path(root) / "score_cache"))
    return model, scorer
