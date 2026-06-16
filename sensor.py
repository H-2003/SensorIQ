"""
sensor.py
---------
Defines the Sensor model: a fixed-radius circular coverage device
(e.g. camera, motion sensor, temperature sensor) placed at a grid cell.
"""

import numpy as np


class Sensor:
    """
    Represents a single sensor placed on the grid.

    Attributes:
        row, col: position on the grid
        radius: coverage radius in grid cells
        sensor_type: human-readable sensor type/name (e.g. "Motion Camera").
                      Defaults to "General Sensor" when not classified.
        color: hex color string used consistently on the map marker and
                the dashboard list, so sensor type can be identified by color.
        room_label: optional short description of the room/area this
                     sensor was placed in (e.g. "Room near (12, 8)"),
                     shown in the dashboard list.
    """

    def __init__(self, row: int, col: int, radius: float,
                 sensor_type: str = "General Sensor", color: str = "#6B5A56",
                 room_label: str = ""):
        self.row = row
        self.col = col
        self.radius = radius
        self.sensor_type = sensor_type
        self.color = color
        self.room_label = room_label

    def get_coverage_mask(self, grid_shape: tuple) -> np.ndarray:
        """
        Compute a boolean mask of the same shape as the grid, where True
        means "this cell is within the sensor's circular coverage radius".

        Uses simple Euclidean distance (no line-of-sight / obstacle blocking
        in the MVP version).

        Args:
            grid_shape: (height, width) of the environment grid

        Returns:
            2D boolean numpy array, same shape as grid_shape
        """
        height, width = grid_shape
        rows = np.arange(height).reshape(-1, 1)   # column vector
        cols = np.arange(width).reshape(1, -1)    # row vector

        distance = np.sqrt((rows - self.row) ** 2 + (cols - self.col) ** 2)
        return distance <= self.radius

    def __repr__(self):
        return (f"Sensor(row={self.row}, col={self.col}, radius={self.radius}, "
                f"type={self.sensor_type!r})")
