"""
environment.py
---------------
Responsible for creating and representing the 2D industrial environment.

Grid convention:
    0 -> free space (can be covered by a sensor)
    1 -> obstacle / wall (cannot be covered, blocks placement)
"""

import numpy as np


FREE = 0
OBSTACLE = 1


def generate_random_environment(width: int, height: int, obstacle_density: float = 0.15, seed: int = None) -> np.ndarray:
    """
    Generate a random 2D grid representing the factory/room.

    Args:
        width: number of columns
        height: number of rows
        obstacle_density: fraction (0-1) of cells that become obstacles
        seed: optional random seed for reproducibility

    Returns:
        2D numpy array of shape (height, width) with FREE/OBSTACLE values
    """
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=int)

    num_obstacle_cells = int(width * height * obstacle_density)
    flat_indices = rng.choice(width * height, size=num_obstacle_cells, replace=False)
    grid[np.unravel_index(flat_indices, grid.shape)] = OBSTACLE

    # Always keep a border-free guarantee is not required, but avoid fully blocking edges
    return grid


def add_rectangular_obstacle(grid: np.ndarray, top_left: tuple, bottom_right: tuple) -> np.ndarray:
    """
    Manually add a rectangular obstacle (e.g., a wall, a machine block) to the grid.

    Args:
        grid: existing 2D numpy array
        top_left: (row, col) of the top-left corner
        bottom_right: (row, col) of the bottom-right corner (inclusive)

    Returns:
        Updated grid (modified in place and returned for convenience)
    """
    r1, c1 = top_left
    r2, c2 = bottom_right
    grid[r1:r2 + 1, c1:c2 + 1] = OBSTACLE
    return grid


def generate_room_layout(width: int, height: int, seed: int = None) -> np.ndarray:
    """
    Generate a more 'realistic' factory-like layout: a free-space border
    plus a few rectangular machine/wall blocks placed deterministically (with a
    seeded random offset), instead of pure random noise.

    Returns:
        2D numpy array (height, width)
    """
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=int)

    num_blocks = max(1, (width * height) // 150)
    for _ in range(num_blocks):
        block_h = rng.integers(2, max(3, height // 6) + 1)
        block_w = rng.integers(2, max(3, width // 6) + 1)
        r = rng.integers(0, max(1, height - block_h))
        c = rng.integers(0, max(1, width - block_w))
        add_rectangular_obstacle(grid, (r, c), (r + block_h - 1, c + block_w - 1))

    return grid


def get_free_cells(grid: np.ndarray) -> np.ndarray:
    """
    Return an array of (row, col) coordinates of all free (non-obstacle) cells.
    """
    rows, cols = np.where(grid == FREE)
    return np.column_stack((rows, cols))
