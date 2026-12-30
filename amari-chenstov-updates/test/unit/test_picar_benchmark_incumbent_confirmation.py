import pytest

from numerical_experiment.picar_benchmark.incumbent_confirmation import close_tail, label_returns


def test_jitter_terminal_tail_is_part_of_the_last_executed_command():
    rows = [dict(reward=1., discount=.8, elapsed=1.), dict(reward=2., discount=.9, elapsed=1.)]
    close_tail(rows[-1], reward=3., duration=.15)
    label_returns(rows)
    assert len(rows) == 2
    assert rows[-1]["elapsed"] == pytest.approx(1.15)
    assert rows[-1]["return"] == pytest.approx(2 + .9 * 3)
    assert rows[0]["return"] == pytest.approx(1 + .8 * (2 + .9 * 3))
    assert rows[-1]["discount"] == 0


def test_unfinished_episode_does_not_get_a_terminal_return_label():
    with pytest.raises(ValueError, match="complete episode"):
        label_returns([dict(reward=1., discount=.98)])
    with pytest.raises(ValueError, match="complete episode"):
        label_returns([dict(reward=1., discount=0.), dict(reward=2., discount=0.)])
    with pytest.raises(ValueError, match="open transition"):
        close_tail(dict(reward=1., discount=0.), reward=1., duration=.1)
