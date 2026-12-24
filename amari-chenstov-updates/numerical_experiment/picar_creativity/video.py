"""Synchronized Fix 12 rendering with Plan 22 physics and acquisition overlays."""

from types import FunctionType

from numerical_experiment.picar_action_delivery import video as delivery

from .environment import CreativityBackend


def _bind(function, **scope):
    bound = FunctionType(function.__code__, {**function.__globals__, **scope}, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def identity(*args, **kwargs):
    return {**delivery._identity(*args, **kwargs), "version": "plan22-creativity-media-v1"}


save_episode = _bind(delivery.save_episode, _identity=identity)


def subtitle_lines(episode, row, at, **kwargs):
    result = delivery._overlay_lines(episode, row, at, **kwargs)
    timing = row.get("timing", {})
    d, c = timing.get("creativity"), timing.get("contact", {})
    if d:
        i, j = d["ordinary"], d["chosen"]
        result.append(f"Proposal {j} vs ordinary {i} | tilt {d['tilt']:.2f} | score {d['scores'][j]:.4g}")
    result.append(f"Difficulty {episode['difficulty']:.2f} | unsafe onsets {c.get('unsafe_contact_onsets',0):g}"
                  f" | {episode.get('end_reason') or 'in progress'}")
    return result


def render_video(*args, **kwargs):
    render = _bind(delivery.legacy.render_video, _identity=identity, _stem=delivery._stem,
                   save_episode=save_episode, subtitle_lines=subtitle_lines, __file__=__file__,
                   _renderer_factory=CreativityBackend.from_snapshot)
    return render(*args, **kwargs)
