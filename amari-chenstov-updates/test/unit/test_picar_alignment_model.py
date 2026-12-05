import torch
import pytest
from torch import nn

from numerical_experiment.picar_alignment_coverage.model import CoverageStudent, prefix, input_hash
from numerical_experiment.picar_head_awac.model import Heads


class Encoder(nn.Module):
    hidden_size = 12
    context_length = 4


def test_direct_visual_and_language_paths_affect_readout_and_actor_handoff():
    model = CoverageStudent(Encoder())
    history = {"executed_actions": torch.zeros(2, 4, 4), "elapsed": torch.ones(2, 4, 1), "visual_grid": (2, 3)}
    features = torch.randn(2, 4, 7, 12)
    output, (h, _) = model._run(history, features)
    changed = features.clone()
    changed[:, :, -1] *= -1
    assert not torch.allclose(h, model._run(history, changed)[1][0])
    changed = features.clone()
    changed[:, :, :6] *= -1
    assert not torch.allclose(h, model._run(history, changed)[1][0])
    singles = torch.cat([model._run({k: v[i:i+1] if torch.is_tensor(v) else v for k, v in history.items()}, features[i:i+1])[0]["action_mean"] for i in range(2)])
    torch.testing.assert_close(singles, output["action_mean"], atol=1e-6, rtol=1e-5)
    heads = Heads(hidden=128)
    heads.actor.ltm.load_state_dict(model.action_head.state_dict())
    torch.testing.assert_close(heads.actor(h), output["action_mean"])
    assert output["action_mean"].shape == (2, 7)
    with pytest.raises(ValueError, match="one fixed S128"):
        CoverageStudent(Encoder(), 64)
    with pytest.raises(ValueError, match="spatial metadata"):
        model._run({**history, "visual_grid": (1, 4)}, features)


def test_all_offline_paths_receive_gradients_but_encoder_stays_frozen():
    model = CoverageStudent(Encoder())
    for name, p in model.named_parameters():
        p.requires_grad_(not name.startswith("encoder."))
    output = model._run({"executed_actions": torch.zeros(1, 2, 4), "elapsed": torch.ones(1, 2, 1), "visual_grid": (2, 3)}, torch.randn(1, 2, 7, 12))[0]
    output["action_mean"].square().sum().backward()
    for name in ("visual_projection", "guidance_projection", "recurrent", "action_head"):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in getattr(model, name).parameters())


def test_prefix_excludes_future_images_actions_and_times():
    x = {"images": torch.arange(3.)[None, :, None, None, None].expand(1, 3, 3, 2, 2),
         "executed_actions": torch.zeros(1, 3, 4), "elapsed": torch.ones(1, 3, 1),
         "decision_time": torch.arange(3.)[None], "contexts": [[{"text": "task", "issued_at": 0.}]],
         "episode_deadline": torch.tensor([20.])}
    cut = prefix(x, 0)
    assert cut["images"].shape[1] == 1
    assert cut["decision_time"].tolist() == [[0.]]
    assert cut["episode_deadline"].tolist() == [20.]
    assert input_hash({"ids": torch.tensor([[1, 2]])}) != input_hash({"ids": torch.tensor([[1, 3]])})
