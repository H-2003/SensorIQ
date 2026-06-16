"""
room_detector.py
-----------------
Analyzes the obstacle grid (derived from an uploaded floor plan) to detect
individual enclosed rooms, then classifies each room by its size/shape/
position so a sensible sensor TYPE can be suggested for it (e.g. a small
enclosed room near the building edge is likely a bathroom -> humidity
sensor; a large open area is likely a living room -> motion camera).

This is a heuristic, rule-based classifier (no deep learning). It works
purely from grid geometry: free-space connected components, their area,
aspect ratio (width/height), and perimeter-to-area ratio. It does NOT
require room labels/text to be present on the floor plan, since hand-drawn
sketches rarely have clean, OCR-readable text.

Optionally, OCR (pytesseract) is attempted as a *bonus* signal: if a room's
text label can be confidently read, it overrides the heuristic guess. If
OCR fails or is unavailable, the heuristic result is used as-is.
"""

import numpy as np
from scipy import ndimage

from environment import FREE


# ---------------------------------------------------------------------
# Sensor type catalog
# ---------------------------------------------------------------------
# Each entry: (sensor_type_name, color_hex) used consistently across the
# dashboard list and the map markers, so the person can map color -> type
# at a glance. Colors are drawn from the SensorIQ brand palette (warm
# terracotta/sand tones) plus two cool accents reserved exclusively for
# sensor markers, so they read clearly against the warm map background
# without clashing with the brand.
SENSOR_TYPES = {
    "Motion Camera":      "#3F6F76",  # deep teal   - open / high-traffic areas
    "Smoke/Heat Sensor":  "#B5402E",  # brick red   - kitchens (fire risk)
    "Humidity Sensor":    "#5B8A8E",  # soft teal   - bathrooms (small + enclosed)
    "Door/Entry Sensor":  "#7A8450",  # olive green - near building entrances/porches
    "Temperature Sensor": "#D08B5C",  # terracotta  - bedrooms / general enclosed rooms
    "General Sensor":     "#6B5A56",  # taupe       - fallback / unclassified
}


def detect_rooms(grid: np.ndarray, seal_gaps: int = 1) -> list:
    """
    Identify enclosed free-space regions ("rooms") in the grid using
    connected-component labeling.

    Hand-drawn floor plan sketches often have small gaps in wall lines
    (a pixel or two where a line breaks) which would otherwise merge
    separate rooms into one giant connected region. To counter this,
    a morphological "closing" is applied to the obstacle mask first:
    this thickens walls slightly to seal 1-2 pixel gaps, without
    meaningfully changing the overall floor plan shape.

    Args:
        grid: 2D numpy array (FREE/OBSTACLE)
        seal_gaps: structuring element radius (in grid cells) used to
                    seal small wall gaps. 0 disables sealing. 1-2 is
                    usually enough for sketch-derived grids.

    Returns:
        List of dicts, one per detected room region:
            {
                "label": int region id,
                "cells": np.ndarray of (row, col) coordinates belonging to this room,
                "area": int number of free cells,
                "bbox": (r0, c0, r1, c1) bounding box (inclusive),
                "width": int, "height": int,
                "aspect_ratio": float (width / height),
                "centroid": (row, col) float
            }
    """
    is_obstacle = (grid != FREE)

    if seal_gaps > 0:
        # Closing = dilation followed by erosion. Thickens walls just
        # enough to bridge tiny gaps, then shrinks back so wall thickness
        # stays roughly the same overall.
        is_obstacle = ndimage.binary_closing(is_obstacle, iterations=seal_gaps)

    is_free = ~is_obstacle

    # Connected-component labeling: 4-connectivity (no diagonal merging),
    # which respects thin wall lines as real separators between rooms.
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    labeled, num_features = ndimage.label(is_free, structure=structure)

    rooms = []
    for label_id in range(1, num_features + 1):
        coords = np.argwhere(labeled == label_id)
        if coords.shape[0] < 4:
            continue  # skip tiny noise fragments (e.g. 1-3 stray free cells)

        r0, c0 = coords.min(axis=0)
        r1, c1 = coords.max(axis=0)
        width = int(c1 - c0 + 1)
        height = int(r1 - r0 + 1)
        area = int(coords.shape[0])
        centroid = coords.mean(axis=0)

        rooms.append({
            "label": label_id,
            "cells": coords,
            "area": area,
            "bbox": (int(r0), int(c0), int(r1), int(c1)),
            "width": width,
            "height": height,
            "aspect_ratio": width / height if height > 0 else 1.0,
            "centroid": (float(centroid[0]), float(centroid[1])),
        })

    return rooms


def classify_room(room: dict, grid_shape: tuple) -> str:
    """
    Heuristic rule-based classifier: guess a sensor type for a room based
    purely on its geometric properties (no text/labels required).

    NOTE: this uses the room's *global* bounding box / area, which works
    well for small, fully-enclosed rooms. However, hand-drawn floor plans
    often have open doorways that merge many rooms into one giant
    connected region (e.g. an entire house connected via doorways). For
    sensors landing inside such a giant region, prefer
    classify_local_area() instead, which looks at a small window around
    the sensor's actual position rather than the whole connected blob.

    Heuristics (deliberately simple & explainable for a Workshop report):
        - Very large area -> likely an open hallway/living area -> Motion Camera
        - Small, roughly square, fully enclosed room -> likely
          bathroom/closet -> Humidity Sensor
        - Room touching the outer building boundary AND elongated
          (high aspect ratio, shallow) -> likely porch/entry -> Door/Entry Sensor
        - Medium room, rectangular, away from edges -> bedroom/kitchen-like
              -> Temperature Sensor
        - Fallback -> General Sensor

    Args:
        room: a room dict as produced by detect_rooms()
        grid_shape: (height, width) of the full grid, used to test edge proximity

    Returns:
        sensor_type name (key into SENSOR_TYPES)
    """
    height, width = grid_shape
    area = room["area"]
    r0, c0, r1, c1 = room["bbox"]
    aspect = room["aspect_ratio"]

    touches_edge = (r0 <= 1 or c0 <= 1 or r1 >= height - 2 or c1 >= width - 2)
    is_small = area <= 40
    is_large = area >= 150
    is_elongated = aspect >= 2.5 or aspect <= 0.4
    is_squareish = 0.6 <= aspect <= 1.6

    if is_large:
        return "Motion Camera"
    if touches_edge and is_elongated:
        return "Door/Entry Sensor"
    if is_small and is_squareish:
        return "Humidity Sensor"
    if is_small and not is_squareish:
        return "Smoke/Heat Sensor"
    if not is_small and not is_large:
        return "Temperature Sensor"

    return "General Sensor"


def classify_local_area(grid: np.ndarray, row: int, col: int, window: int = None) -> str:
    """
    Classify a sensor's surrounding LOCAL area, instead of relying on the
    full connected-component room it happens to fall inside.

    Why this exists: hand-drawn floor plans often have open doorways that
    merge many physically distinct rooms into one giant connected
    free-space blob (e.g. "the whole house is technically one connected
    region because every door is open"). Using that blob's total area to
    classify every sensor inside it (as classify_room() does) makes almost
    everything look like a huge open area -> Motion Camera, which is wrong.

    Instead, this function looks only at a small square window centered on
    the sensor's actual (row, col) and measures how enclosed/open that
    LOCAL neighborhood is:
        - free-cell density in the window (how much open space immediately
          surrounds the sensor)
        - how close the nearest walls are in each of the 4 directions
          (tight rooms have walls close by on multiple sides)

    Args:
        grid: 2D numpy array (FREE/OBSTACLE)
        row, col: sensor position
        window: half-width of the local window in grid cells (the window
                 actually inspected is (2*window+1) x (2*window+1)). If
                 None (default), the window scales with the grid's
                 smaller dimension (about 13% of it, minimum 3). This
                 matters because a fixed window size (e.g. 4 cells) is
                 appropriately small on a fine-resolution grid (60 rows)
                 but becomes oversized relative to room dimensions on a
                 coarse grid (20 rows) — on a coarse grid a fixed window
                 of 4 can span almost an entire small room, making nearly
                 every sensor look "tightly enclosed" regardless of the
                 room's actual shape. Scaling the window with grid size
                 keeps the classification behavior consistent across
                 different Grid Width/Height slider settings.

    Returns:
        sensor_type name (key into SENSOR_TYPES)
    """
    height, width = grid.shape
    if window is None:
        window = max(3, round(min(height, width) * 0.13))

    r0 = max(0, row - window)
    r1 = min(height, row + window + 1)
    c0 = max(0, col - window)
    c1 = min(width, col + window + 1)

    local = grid[r0:r1, c0:c1]
    free_ratio = float(np.mean(local == FREE))

    # Distance to nearest wall in each of the 4 cardinal directions,
    # capped at `window` (i.e. "no wall found within range" = fully open
    # in that direction, at least as far as we can see).
    def distance_to_wall(dr, dc):
        for step in range(1, window + 1):
            rr, cc = row + dr * step, col + dc * step
            if not (0 <= rr < height and 0 <= cc < width):
                return step  # treat grid edge as a wall
            if grid[rr, cc] != FREE:
                return step
        return window

    up = distance_to_wall(-1, 0)
    down = distance_to_wall(1, 0)
    left = distance_to_wall(0, -1)
    right = distance_to_wall(0, 1)
    distances = [up, down, left, right]

    min_wall_distance = min(distances)
    num_close_walls = sum(1 for d in distances if d <= 2)  # walls within 2 cells
    touches_edge = (row <= 2 or col <= 2 or row >= height - 3 or col >= width - 3)

    # Tightly enclosed: walls close on at least 3 of the 4 sides -> a
    # genuinely small/narrow room (bathroom, closet, hallway nook).
    # Requiring 3 (not 2) close walls matters on coarser grids: with a
    # small window, having a wall within 2 cells on 2 sides is common
    # almost everywhere in a house with many small rooms, so 2 alone
    # isn't a distinctive "tight space" signal — 3+ sides constrained is.
    if min_wall_distance <= 2 and num_close_walls >= 3:
        spread = max(distances) - min(distances)
        if spread <= 1:
            return "Humidity Sensor"   # boxed in evenly -> small squarish room
        return "Smoke/Heat Sensor"     # boxed in unevenly -> narrow utility space

    # Near the building boundary with at least moderate openness -> entry/porch
    if touches_edge and free_ratio > 0.75:
        return "Door/Entry Sensor"

    # Wide open on every side (no wall found within the whole window) ->
    # genuinely large hall / living area
    if min_wall_distance >= window and free_ratio >= 0.9:
        return "Motion Camera"

    # Everything in between -> general living/bedroom-style room
    return "Temperature Sensor"


def try_ocr_label(image, room: dict, crop_box: tuple, grid_shape: tuple, confidence_threshold: int = 60):
    """
    Best-effort OCR attempt: crop the region of the ORIGINAL image
    corresponding to this room and try to read a text label from it.

    This is intentionally a "bonus" signal, not a dependency: hand-drawn
    floor plans rarely have clean, OCR-readable text, so failures are
    expected and silently ignored (returns None).

    Args:
        image: PIL Image (original uploaded floor plan)
        room: room dict from detect_rooms()
        crop_box: (row_offset, col_offset, full_grid_h, full_grid_w) as
                   returned by image_loader.crop_to_content()
        grid_shape: (height, width) of the (cropped) grid actually used
        confidence_threshold: minimum average OCR confidence (0-100) to
                                accept the reading

    Returns:
        A cleaned, lowercase keyword string if a confident reading was
        made (e.g. "kitchen", "bath"), otherwise None.
    """
    try:
        import pytesseract
    except ImportError:
        return None

    try:
        img_w, img_h = image.size
        grid_h, grid_w = grid_shape
        row_offset, col_offset, full_h, full_w = crop_box
        scale_x = img_w / full_w
        scale_y = img_h / full_h

        r0, c0, r1, c1 = room["bbox"]
        px0 = int((c0 + col_offset) * scale_x)
        py0 = int((r0 + row_offset) * scale_y)
        px1 = int((c1 + col_offset + 1) * scale_x)
        py1 = int((r1 + row_offset + 1) * scale_y)

        # Pad slightly so text right at room edges isn't clipped
        pad = 5
        px0, py0 = max(0, px0 - pad), max(0, py0 - pad)
        px1, py1 = min(img_w, px1 + pad), min(img_h, py1 + pad)

        if px1 <= px0 or py1 <= py0:
            return None

        crop = image.crop((px0, py0, px1, py1))
        data = pytesseract.image_to_data(crop, output_type=pytesseract.Output.DICT)

        words = []
        confs = []
        for text, conf in zip(data["text"], data["conf"]):
            text = text.strip()
            if text and conf != "-1":
                words.append(text.lower())
                confs.append(int(conf))

        if not words or not confs:
            return None
        if (sum(confs) / len(confs)) < confidence_threshold:
            return None

        return " ".join(words)
    except Exception:
        return None


ROOM_KEYWORD_MAP = {
    "kitchen": "Smoke/Heat Sensor",
    "bath": "Humidity Sensor",
    "toilet": "Humidity Sensor",
    "wc": "Humidity Sensor",
    "closet": "General Sensor",
    "porch": "Door/Entry Sensor",
    "entry": "Door/Entry Sensor",
    "garage": "Door/Entry Sensor",
    "bedroom": "Temperature Sensor",
    "den": "Temperature Sensor",
    "living": "Motion Camera",
    "family": "Motion Camera",
    "dining": "Motion Camera",
    "pantry": "General Sensor",
}


def keyword_to_sensor_type(ocr_text: str) -> str:
    """
    Map a (best-effort) OCR-read label to a sensor type using a small
    keyword lookup table. Returns None if no keyword matches.
    """
    if not ocr_text:
        return None
    for keyword, sensor_type in ROOM_KEYWORD_MAP.items():
        if keyword in ocr_text:
            return sensor_type
    return None
