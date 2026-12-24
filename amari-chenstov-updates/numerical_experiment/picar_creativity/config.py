"""Frozen allocation and named clocks for the Plan 22 pilot."""

from pathlib import Path

from src.seeding import derive_component_seed

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/current-context-fix12-v1"
ROOT = PROJECT / "cache/numerical_experiment/picar/plan22/creativity-v2"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan22_results.ipynb"
CONDITIONS = ("R", "C", "V", "HR", "HC")
TOTAL = 2048
CHECKPOINTS = (0, 256, 512, 1024, 1536, TOTAL)
CAP_SECONDS = 28 * 3600


def seed(role):
    return derive_component_seed(22002612, "plan22:" + role)


def smooth(x):
    x = min(1., max(0., x))
    return x**3 * (10. + x * (-15. + 6. * x))


def schedule(n, environment=None):
    if environment:
        return {"difficulty": {"initial_A": 0., "mid_A": .5, "final_A": 1.}[environment],
                "coaching_probability": 0., "tilt": 0.}
    n = max(0, n)
    t = n + .5
    advice = .5 - .375 * smooth((t - 256) / 256) - .125 * smooth((t - 512) / 1024)
    return {"difficulty": smooth((n - 512) / 1024), "coaching_probability": advice,
            "tilt": 1. - .75 * smooth((n - 512) / 1024) - .25 * smooth((n - 1536) / 512)}
