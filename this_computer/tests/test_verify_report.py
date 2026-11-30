import numpy as np

from compute_brain.verify_report import verdict


def test_verdict_tells_a_trend_from_noise() -> None:
    rng = np.random.default_rng(1)
    up = np.linspace(10, 30, 12) + rng.normal(0, 0.5, 12)
    assert verdict(up, "up")[0] == "IMPROVING" and verdict(up, "down")[0] == "WORSENING"
    flat = 20 + np.array([3, -3, 2, -2, 3, -3, 2, -2, 3, -3, 2, -2], dtype=float)
    assert verdict(flat, "up")[0].startswith("FLAT")
    assert verdict(np.array([1.0, 2.0]), "up")[0] == "NOT ENOUGH DATA"
