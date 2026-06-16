"""
coverage.py
-----------
Computes coverage statistics for a set of sensors placed on a grid:
total coverage percentage, the combined coverage mask, and the
remaining uncovered (blind spot) cells.
"""

import numpy as np

from environment import FREE


def get_total_coverage_mask(grid: np.ndarray, sensors: list) -> np.ndarray:
    """
    Combine the coverage masks of all sensors into a single boolean mask.

    Args:
        grid: 2D numpy array (environment)
        sensors: list of Sensor objects

    Returns:
        2D boolean array, True where at least one sensor covers the cell
    """
    combined = np.zeros(grid.shape, dtype=bool)
    for s in sensors:
        combined |= s.get_coverage_mask(grid.shape)
    return combined


def get_blind_spots(grid: np.ndarray, sensors: list) -> np.ndarray:
    """
    Return a boolean mask of free cells that are NOT covered by any sensor.
    Obstacle cells are excluded (they are not "blind spots" by definition).

    Returns:
        2D boolean array, True where the cell is free AND uncovered
    """
    coverage_mask = get_total_coverage_mask(grid, sensors)
    is_free = (grid == FREE)
    return is_free & (~coverage_mask)


def total_coverage_percentage(grid: np.ndarray, sensors: list) -> float:
    """
    Compute the percentage of FREE cells that are covered by at least one sensor.
    Obstacle cells are excluded from both numerator and denominator,
    since they represent unusable/blocked space, not monitorable area.

    Returns:
        Coverage percentage as a float in [0, 100]
    """
    is_free = (grid == FREE)
    total_free = np.sum(is_free)
    if total_free == 0:
        return 0.0

    coverage_mask = get_total_coverage_mask(grid, sensors)
    covered_free = np.sum(coverage_mask & is_free)

    return (covered_free / total_free) * 100.0


def coverage_summary(grid: np.ndarray, sensors: list) -> dict:
    """
    Convenience function returning a dictionary with all key coverage stats,
    useful for displaying directly in the Streamlit UI.
    """
    is_free = (grid == FREE)
    total_free = int(np.sum(is_free))

    coverage_mask = get_total_coverage_mask(grid, sensors)
    covered_free = int(np.sum(coverage_mask & is_free))
    blind_mask = is_free & (~coverage_mask)
    blind_count = int(np.sum(blind_mask))

    percentage = (covered_free / total_free * 100.0) if total_free > 0 else 0.0

    return {
        "total_free_cells": total_free,
        "covered_cells": covered_free,
        "blind_spot_cells": blind_count,
        "coverage_percentage": percentage,
        "num_sensors": len(sensors),
    }
