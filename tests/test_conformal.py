import math

import numpy as np

from ringfence import conformal


def test_threshold_is_infinite_when_calibration_too_small():
    assert math.isinf(conformal.threshold(np.random.rand(50), 0.01))     # needs n >= 99
    assert not math.isinf(conformal.threshold(np.random.rand(200), 0.01))


def test_marginal_guarantee_holds_on_average():
    rng = np.random.default_rng(0)
    alpha, rates = 0.05, []
    for _ in range(400):
        cal, test = rng.normal(size=300), rng.normal(size=2000)
        rates.append((test > conformal.threshold(cal, alpha)).mean())
    assert np.mean(rates) <= alpha + 0.003


def test_mondrian_groups_and_assign():
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)]
    g = np.r_[["a"] * 2000, ["b"] * 2000]
    cal = conformal.fit(s, g)
    ta, tb = cal["thresholds"]["a"]["reverify"], cal["thresholds"]["b"]["reverify"]
    assert tb > ta                                       # each group gets its own cut-off
    tiers = conformal.assign(np.array([10.0, -10.0]), np.array(["a", "a"]), cal)
    assert list(tiers) == ["suspend_and_reverify", "none"]


def test_group_key_profiles():
    k = conformal.group_key(["personal"] * 4, [40, 5, 1, 5], [0.9, 0.3, 0.3, 0.3], [400, 30, 400, 400])
    assert list(k) == ["personal|cold_caller", "personal|new_sim", "personal|low_volume", "personal|regular"]
