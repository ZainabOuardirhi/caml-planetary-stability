import numpy as np

from caml.constants import STABILITY_THRESHOLD, UNSTABILITY_THRESHOLD
from caml.analysis.cumulative import make_time_grid


def test_probability_thresholds_are_complements():
    assert np.isclose(1.0 - STABILITY_THRESHOLD, UNSTABILITY_THRESHOLD)


def test_time_grid_starts_at_12800_and_ends_at_100000():
    grid = make_time_grid()
    assert grid[0] == 12_800
    assert grid[-1] == 100_000


def test_time_grid_has_1000_year_steps_until_final_endpoint():
    grid = make_time_grid()
    assert np.all(np.diff(grid[:-1]) == 1_000)
