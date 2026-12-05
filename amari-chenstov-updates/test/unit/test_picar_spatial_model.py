import torch
import pytest
from torch import nn

from numerical_experiment.picar_spatial_student.model import SpatialStudent, SpatialEncoder, spatial_summaries
from numerical_experiment.picar_spatial_student.numerics import predictions, assess
from numerical_experiment.picar_head_awac.model import Heads, Coordinates


class Encoder(nn.Module):
    hidden_size = 7*12
    context_length = 4


def test_teacher_role_receives_original_qwen_encoder():
    from numerical_experiment.picar.models import QwenContextEncoder, ContextEncoder
    from numerical_experiment.picar_timely_coaching.teacher import SchemaTeacher
    class FakeQwen(QwenContextEncoder):
        def __init__(self):
            ContextEncoder.__init__(self, context_length=4, max_context_chars=4096)
            self.hidden_size = 12
    base = FakeQwen()
    wrapped = SpatialEncoder(base)
    assert wrapped.teacher_encoder is base
    teacher = SchemaTeacher(wrapped.teacher_encoder, "test prompt")
    assert teacher.encoder is base


def test_grid_is_row_major_and_does_not_pool_context():
    values = torch.arange(24.).reshape(24, 1)
    result = spatial_summaries(values, [1, 8, 12])
    expected = torch.tensor([[3.5], [5.5], [7.5], [15.5], [17.5], [19.5]])
    torch.testing.assert_close(result, expected)
    with pytest.raises(ValueError):
        spatial_summaries(values, [2, 4, 12])


@pytest.mark.parametrize("width,ltm,stm", [(64, 2209, 263), (128, 4193, 455)])
def test_sizes_and_batched_fitting_agree_with_single_history(width, ltm, stm):
    model = SpatialStudent(Encoder(), width)
    rows = [{"semantic": torch.randn(1, 4, 84), "controls": torch.randn(1, 4, 4),
             "elapsed": torch.rand(1, 4, 1), "teacher_probabilities": torch.ones(8)/8}
            for _ in range(3)]
    batched = predictions(model, rows)
    singles = torch.cat([predictions(model, [r]) for r in rows])
    torch.testing.assert_close(batched, singles, atol=1e-6, rtol=1e-5)
    heads = Coordinates(Heads(hidden=width))
    assert len(heads.indices["ltm"]) == ltm
    assert len(heads.indices["stm"]) == stm
    assert torch.isfinite(torch.tensor(assess(model, rows)["kl"]))
