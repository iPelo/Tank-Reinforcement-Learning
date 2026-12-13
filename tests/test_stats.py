import math

from robocode_ai.stats import mean_ci, wilson


def test_wilson_matches_a_known_value():
    low, high = wilson(8, 10)
    assert math.isclose(low, 0.4902, abs_tol=1e-3)
    assert math.isclose(high, 0.9433, abs_tol=1e-3)


def test_wilson_edges():
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(0, 50)
    assert low == 0.0 and 0 < high < 0.1
    low, high = wilson(50, 50)
    assert high == 1.0 and 0.9 < low < 1


def test_mean_ci():
    m, low, high = mean_ci([1.0, 2.0, 3.0, 4.0])
    assert m == 2.5
    assert low < 2.5 < high
    assert math.isclose(high - m, 1.96 * math.sqrt(5 / 3) / 2)
    assert math.isnan(mean_ci([])[0])
    assert math.isnan(mean_ci([3.0])[1])
