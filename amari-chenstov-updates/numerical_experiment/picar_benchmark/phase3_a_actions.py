"""Preserve the action chart actually used to issue an incumbent control."""

from dataclasses import dataclass

import torch

from . import foundation as visual, incumbent


@dataclass(frozen=True)
class Proposal:
    control: torch.Tensor
    residual: torch.Tensor
    source: str


def propose(frame, residual, *, source):
    residual = residual.detach().to(device="cpu", dtype=torch.float32).clone()
    if residual.shape != (7,) or not torch.isfinite(residual).all():
        raise ValueError("An issued residual must be a finite seven-dimensional vector")
    if source not in ("policy_sample", "policy_mean", "supervisor"):
        raise ValueError("Unknown residual provenance")
    base = visual.decode(frame.controls[0].tolist())
    command = incumbent.control_from_residual(base, residual)
    return Proposal(torch.from_numpy(visual.encode(command)), residual, source)


def supervisor(frame, command):
    # This is an explicit supervisor action, constructed before issuance;
    # it is never an inverse estimate of an unknown policy sample.
    base = visual.decode(frame.controls[0].tolist())
    residual = incumbent.logits(command, torch.device("cpu")) - incumbent.logits(base, torch.device("cpu"))
    proposal = propose(frame, residual, source="supervisor")
    if not torch.allclose(proposal.control, torch.from_numpy(visual.encode(command)), atol=2e-6, rtol=0.):
        raise ValueError("The supervisor control cannot be represented in the issued chart")
    return proposal


def admitted_residual(frame, proposal, executed):
    """Called only after the rollout verifies a fresh matching receipt."""
    if executed is None:
        return None
    checked = propose(frame, proposal.residual, source=proposal.source)
    if (not torch.equal(checked.control, proposal.control)
            or not torch.allclose(executed, proposal.control, atol=2e-7, rtol=0.)):
        raise ValueError("Executed control differs from its proposed action chart")
    return proposal.residual.clone()
