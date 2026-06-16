"""
image_loader.py
----------------
Converts an uploaded floor-plan image (simple black/white or grayscale
layout: dark pixels = walls/obstacles, light pixels = free space) into
the same grid format used by environment.py, so the rest of the system
(sensor, coverage, optimizer, visualizer) works unchanged.

Expected input: a simple architectural-style floor plan image
(e.g. black walls on a white background), NOT a realistic photograph.
"""

import numpy as np
from PIL import Image

from environment import FREE, OBSTACLE


def image_to_grid(image: Image.Image, width: int, height: int, threshold: int = 128,
                   line_sensitive: bool = True) -> np.ndarray:
    """
    Convert a PIL image into a 2D obstacle grid.

    Args:
        image: PIL Image object (any mode; will be converted to grayscale)
        width: target grid width (columns) — image is resized to this
        height: target grid height (rows) — image is resized to this
        threshold: grayscale cutoff (0-255). Pixels DARKER than this
                   value become obstacles (walls); lighter pixels become
                   free space. Lower threshold = only very dark pixels
                   count as walls (stricter); higher = more pixels count
                   as walls (looser).
        line_sensitive: if True, uses minimum-pooling when downscaling so
                         thin sketch lines (1-2px walls) are not lost during
                         resize. Recommended for hand-drawn / CAD floor plans
                         where walls are thin lines rather than thick blocks.

    Returns:
        2D numpy array (height, width) with FREE/OBSTACLE values,
        compatible with environment.py's grid format.
    """
    # Convert to grayscale ("L" mode: 0=black, 255=white)
    gray = image.convert("L")
    src = np.array(gray)
    src_h, src_w = src.shape

    if line_sensitive and (src_h > height or src_w > width):
        # Min-pooling downscale: for each target cell, take the DARKEST
        # pixel in the corresponding source region. This guarantees thin
        # wall lines are preserved as obstacles instead of being averaged
        # or skipped during a naive resize.
        row_edges = np.linspace(0, src_h, height + 1).astype(int)
        col_edges = np.linspace(0, src_w, width + 1).astype(int)

        pixels = np.zeros((height, width), dtype=np.uint8)
        for i in range(height):
            r0, r1 = row_edges[i], max(row_edges[i] + 1, row_edges[i + 1])
            for j in range(width):
                c0, c1 = col_edges[j], max(col_edges[j] + 1, col_edges[j + 1])
                pixels[i, j] = src[r0:r1, c0:c1].min()
    else:
        resized = gray.resize((width, height), resample=Image.NEAREST)
        pixels = np.array(resized)

    grid = np.full((height, width), FREE, dtype=int)
    grid[pixels < threshold] = OBSTACLE

    return grid


def load_image_from_path(path: str) -> Image.Image:
    """
    Convenience loader: open an image file from disk as a PIL Image.
    """
    return Image.open(path)


def estimate_obstacle_ratio(grid: np.ndarray) -> float:
    """
    Quick sanity-check helper: returns the fraction of cells marked as
    obstacles. Useful to warn the user if the threshold produced an
    unreasonable result (e.g. 90% obstacles means threshold is probably wrong).
    """
    return float(np.mean(grid == OBSTACLE))


def crop_to_content(grid: np.ndarray, margin: int = 1):
    """
    Crop the grid to the bounding box of all obstacle cells, with a small
    margin. This removes large empty exterior regions (e.g. blank page
    margins around a floor plan sketch) that would otherwise tempt the
    greedy optimizer into wasting sensors outside the actual building.

    Note: use margin=0 for sketches where the building's outer wall is
    already drawn as a closed obstacle outline (the common case) — any
    margin > 0 reintroduces empty free-space around that outline, which
    the greedy optimizer may then "cover" with a sensor placed outside
    the building. Use a small positive margin only if the outer wall
    itself is open/incomplete and you want a buffer of breathing room.

    Args:
        grid: 2D numpy array (environment)
        margin: number of extra free-space cells to keep around the
                 bounding box on each side

    Returns:
        Tuple of (cropped_grid, crop_box) where crop_box is
        (row_offset, col_offset, original_height, original_width).
        crop_box can be passed to visualizer.plot_on_original_image()
        to correctly map sensor positions back onto the full original image.
        If no obstacles are found, returns the original grid unchanged
        with crop_box = (0, 0, height, width).
    """
    full_h, full_w = grid.shape
    rows, cols = np.where(grid == OBSTACLE)
    if rows.size == 0:
        return grid, (0, 0, full_h, full_w)

    r0 = max(0, rows.min() - margin)
    r1 = min(grid.shape[0], rows.max() + margin + 1)
    c0 = max(0, cols.min() - margin)
    c1 = min(grid.shape[1], cols.max() + margin + 1)

    cropped = grid[r0:r1, c0:c1]
    crop_box = (r0, c0, full_h, full_w)
    return cropped, crop_box
