"""Cold/warm live encoding equals the specified cached-data transformation."""

import copy

import torch

from numerical_experiment.picar.models import batch_digest
from numerical_experiment.picar_alignment_coverage.model import CoverageEncoder, prefix
from numerical_experiment.picar_action_delivery.parity import source_histories, feature_errors


def run(source_root, model, store, check):
    legacy = CoverageEncoder(model.encoder.base).eval()
    histories = source_histories(source_root)
    full = next(h for h in histories if h["images"].shape[1] == 4)
    now = float(full["decision_time"][0, -1])
    for command, expired in (("steer left", False), ("steer right", False), ("stop driving", True)):
        history = copy.deepcopy(full)
        event = {"text": "For the next action, " + command + ".", "issued_at": max(0., now-.1)}
        if expired:
            event["completed_at"] = now
        history["contexts"][0].append(event)
        histories.append(history)
    corpus = [batch_digest(h) for h in histories]
    state = store.load_checkpoint(trusted=True) or {"corpus": corpus, "rows": []}
    if state["corpus"] != corpus:
        raise ValueError("feature-contract corpus changed on resume")
    for history in histories[len(state["rows"]):]:
        # The source tensors contain these independent prefix rows. The
        # authorized offline adapter keeps their vision but shares the last context.
        rows = [legacy.row(prefix(history, j)) for j in range(history["images"].shape[1])]
        expected = torch.stack([torch.cat((r["visual"], rows[-1]["context"][None]), 0)
                                for r in rows])[None]
        model.encoder.clear_caches()
        errors = []
        for mode in ("cold", "warm"):
            actual = model.encoder(history)
            errors.append({"mode": mode, **feature_errors(expected, actual)})
            if not torch.equal(actual, expected):
                raise ValueError("live encoding differs from cached-data shared-context transformation")
        state["rows"].append({"history_sha256": batch_digest(history), "errors": errors})
        store.checkpoint(state, progress={"stage": "live/offline feature contract", "n": len(state["rows"]),
                                         "total": len(histories)})
        check()
    return {"passed": True, "histories": len(histories), "rows": state["rows"],
            "feature_max": max(e["feature_max"] for r in state["rows"] for e in r["errors"]),
            "old_prediction_parity_claimed": False, "new_training_observations": 0}
