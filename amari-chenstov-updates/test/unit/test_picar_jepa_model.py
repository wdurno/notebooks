import math

import torch

from numerical_experiment.picar_jepa.model import WorldModel, health, sigreg, sketches


def test_sketch_matches_explicit_characteristic_integral():
    z = torch.tensor([[[-1., .2]], [[.3, -.5]], [[.8, .6]]])
    directions = torch.eye(2)
    grid = torch.linspace(.2, 4., 17, dtype=torch.float64)
    target = (-grid.square() / 2).exp()
    direct = []
    for k in range(2):
        ecf = sum(torch.exp(1j * grid * row[0, k]) for row in z) / len(z)
        direct.append(torch.trapezoid((ecf - target).abs().square() * target, grid))
    torch.testing.assert_close(sigreg(z, directions).double(), len(z) * torch.stack(direct).mean())


def test_collapse_diagnostic_and_joint_gradients():
    z = torch.randn(512, 2, 4, generator=torch.Generator().manual_seed(3))
    d = sketches(4, 16, torch.Generator().manual_seed(4), "cpu")
    assert sigreg(z, d) < sigreg(torch.zeros_like(z), d)
    assert health(torch.zeros_like(z))["effective_rank"] == 0
    assert 3. <= health(z)["effective_rank"] <= 4.
    net = WorldModel(8)
    rgb = torch.randint(256, (2, 4, 24, 32, 3), dtype=torch.uint8)
    objective, *_ = net.objective(rgb, torch.rand(2, 3, 4), torch.ones(2, 3), d.repeat(2, 1), .1)
    objective.backward()
    assert math.isfinite(objective.item()) and net.encoder[0].weight.grad.norm() > 0
    encoded = net.encode(rgb).detach().requires_grad_(True)
    residual = net.predict(encoded[:, :3], torch.zeros(2, 3, 4), torch.ones(2, 3)) - encoded[:, 3]
    assert torch.autograd.grad(residual.square().sum(), encoded)[0][:, 3].norm() > 0


def test_action_mask():
    z, a, dt = torch.randn(3, 3, 8), torch.randn(3, 3, 4), torch.ones(3, 3)
    blind = WorldModel(8, False)
    torch.testing.assert_close(blind.predict(z, a, dt), blind.predict(z, -a, dt), rtol=0, atol=0)
    conditioned = WorldModel(8, True)
    assert not torch.equal(conditioned.predict(z, a, dt), conditioned.predict(z, -a, dt))
