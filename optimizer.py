"""
optimizer.py
------------
Optimization algorithm for sensor placement.

MVP approach: Greedy Algorithm
    At each step, place the next sensor at the free cell that covers the
    largest number of currently-uncovered free cells. Repeat until the
    desired number of sensors is placed (or a target coverage % is reached).

This is simple, fast, fully explainable, and a standard baseline for
facility-location / coverage problems before moving to metaheuristics
(e.g. Genetic Algorithms).
"""

import numpy as np

from environment import FREE
from sensor import Sensor


def greedy_sensor_placement(grid: np.ndarray, num_sensors: int, radius: float,
                             candidate_step: int = 1) -> list:
    """
    Greedily select sensor positions to maximize coverage.

    Args:
        grid: 2D numpy array (environment)
        num_sensors: how many sensors to place
        radius: coverage radius for every sensor (uniform in MVP)
        candidate_step: subsample candidate positions every N cells to speed
                         up computation on large grids (1 = check every free cell)

    Returns:
        List of placed Sensor objects
    """
    height, width = grid.shape
    is_free = (grid == FREE)

    # Track which free cells are still uncovered
    uncovered = is_free.copy()

    # Candidate placement positions: any free cell (optionally subsampled)
    candidate_rows, candidate_cols = np.where(is_free)
    if candidate_step > 1:
        candidate_rows = candidate_rows[::candidate_step]
        candidate_cols = candidate_cols[::candidate_step]

    sensors = []

    for _ in range(num_sensors):
        if not np.any(uncovered):
            break  # full coverage already achieved, no need for more sensors

        best_gain = -1
        best_pos = None

        for r, c in zip(candidate_rows, candidate_cols):
            mask = Sensor(r, c, radius).get_coverage_mask(grid.shape)
            gain = np.sum(mask & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_pos = (r, c)

        if best_pos is None or best_gain <= 0:
            break  # no remaining position improves coverage

        r, c = best_pos
        new_sensor = Sensor(r, c, radius)
        sensors.append(new_sensor)

        # Update uncovered mask
        uncovered &= ~new_sensor.get_coverage_mask(grid.shape)

    return sensors


def greedy_until_target_coverage(grid: np.ndarray, radius: float, target_percentage: float = 95.0,
                                  max_sensors: int = 50, candidate_step: int = 1) -> list:
    """
    Variant of the greedy algorithm: keep adding sensors one by one until
    either the target coverage percentage is reached or max_sensors is hit.

    Useful for answering "what is the minimum number of sensors needed to
    cover X% of the environment?"

    Returns:
        List of placed Sensor objects
    """
    from coverage import total_coverage_percentage  # local import avoids circular import at module load

    is_free = (grid == FREE)
    uncovered = is_free.copy()

    candidate_rows, candidate_cols = np.where(is_free)
    if candidate_step > 1:
        candidate_rows = candidate_rows[::candidate_step]
        candidate_cols = candidate_cols[::candidate_step]

    sensors = []

    for _ in range(max_sensors):
        if total_coverage_percentage(grid, sensors) >= target_percentage:
            break
        if not np.any(uncovered):
            break

        best_gain, best_pos = -1, None
        for r, c in zip(candidate_rows, candidate_cols):
            mask = Sensor(r, c, radius).get_coverage_mask(grid.shape)
            gain = np.sum(mask & uncovered)
            if gain > best_gain:
                best_gain, best_pos = gain, (r, c)

        if best_pos is None or best_gain <= 0:
            break

        r, c = best_pos
        new_sensor = Sensor(r, c, radius)
        sensors.append(new_sensor)
        uncovered &= ~new_sensor.get_coverage_mask(grid.shape)

    return sensors


def assign_room_aware_sensor_types(grid: np.ndarray, sensors: list, image=None, crop_box: tuple = None,
                                    use_ocr: bool = True) -> None:
    """
    Post-process a list of already-placed sensors: assign each one a
    sensor_type/color/room_label based on its local surroundings.

    Modifies the sensors in place (sets .sensor_type, .color, .room_label).

    Classification priority for each sensor:
        1. OCR-read text label (if use_ocr=True and an original image is
           provided): a small bounding box is built directly around the
           sensor's own position (NOT from room_detector.detect_rooms(),
           which is unreliable for this — see note below) and OCR is
           attempted on that crop of the original image. If a known room
           keyword is confidently fuzzy-matched, it overrides the
           geometric guess.
        2. LOCAL-WINDOW geometric heuristic (classify_local_area) - looks
           only at the immediate neighborhood around the sensor itself.
           This is the primary fallback because hand-drawn floor plans
           often have open doorways that merge many rooms into one giant
           connected blob; classifying by that blob's total size would
           mislabel almost everything as "Motion Camera".

    Why OCR uses a sensor-centered box instead of detect_rooms(): on
    floor plans with open doorways (true of both hand-drawn sketches and
    clean CAD-style plans), detect_rooms() frequently reports the entire
    floor as ONE connected region, which would make every sensor's "room"
    crop the same oversized image full of unrelated text. A small box
    centered on the sensor's own position reliably captures just the
    nearby label instead.

    Args:
        grid: 2D numpy array (the grid actually used for placement)
        sensors: list of Sensor objects (already placed, e.g. via
                  greedy_sensor_placement) — modified in place
        image: optional original PIL image, enables the OCR bonus pass
        crop_box: optional crop_box tuple from image_loader.crop_to_content(),
                   required if `image` is provided, to map grid <-> image coordinates
        use_ocr: whether to attempt the OCR bonus pass at all
    """
    import room_detector as rd

    height, width = grid.shape
    # Same window sizing philosophy as classify_local_area, so the OCR
    # crop covers roughly the same local area being geometrically classified.
    ocr_window = max(6, round(min(height, width) * 0.18))

    for sensor in sensors:
        sensor_type = None

        if use_ocr and image is not None and crop_box is not None:
            local_bbox = (
                max(0, sensor.row - ocr_window), max(0, sensor.col - ocr_window),
                min(height - 1, sensor.row + ocr_window), min(width - 1, sensor.col + ocr_window),
            )
            ocr_text = rd.try_ocr_label(image, local_bbox, crop_box, grid.shape)
            sensor_type = rd.keyword_to_sensor_type(ocr_text)

        if sensor_type is None:
            # Primary fallback: classify based on the sensor's immediate
            # local surroundings, not a (possibly huge, door-merged) room blob.
            sensor_type = rd.classify_local_area(grid, sensor.row, sensor.col)

        sensor.sensor_type = sensor_type
        sensor.color = rd.SENSOR_TYPES.get(sensor_type, "#7f7f7f")
        sensor.room_label = f"Near ({sensor.row},{sensor.col})"



