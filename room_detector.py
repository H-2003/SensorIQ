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
from PIL import Image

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


def estimate_local_room_size(grid: np.ndarray, row: int, col: int, max_radius: int = 12) -> dict:
    """
    Estimate the size of the room/space immediately around a sensor by
    flood-filling outward from its position, capped at a maximum radius.

    Why this approach: detect_rooms()'s full connected-component area is
    unreliable for classification, because a single open doorway connects
    an entire floor plan into one giant free-space blob — true on BOTH
    hand-drawn sketches AND clean CAD-style plans (open floor plans
    connect every room to the hallway). A fixed small "look at 4
    directions" window (the previous approach) is also unreliable: it
    measures wall PROXIMITY, not actual enclosed AREA, so it can't tell
    a small bathroom from a sensor placed near a corner of a huge living
    room — both have "a wall nearby in 2-3 directions" within a tiny window.

    Flood-fill bounded by max_radius solves both problems: it directly
    measures how much open floor area is reachable from the sensor's
    position within a fixed travel distance, which correlates with
    actual room size regardless of whether walls are hand-drawn jagged
    lines or perfectly straight CAD lines, and regardless of where
    exactly within the room the sensor sits.

    Args:
        grid: 2D numpy array (FREE/OBSTACLE)
        row, col: sensor position
        max_radius: maximum flood-fill distance (Manhattan steps) to
                     explore. Caps the cost and naturally limits a small
                     room's flood-fill from "leaking" too far down a
                     connected hallway into the next room.

    Returns:
        {
            "reachable_area": int, number of free cells reached,
            "bbox_width": int, width of the reached area's bounding box,
            "bbox_height": int, height of the reached area's bounding box,
        }
    """
    height, width = grid.shape
    if grid[row, col] != FREE:
        return {"reachable_area": 0, "bbox_width": 0, "bbox_height": 0}

    visited = {(row, col)}
    frontier = [(row, col)]
    depth = 0

    while frontier and depth < max_radius:
        next_frontier = []
        for r, c in frontier:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if (0 <= rr < height and 0 <= cc < width
                        and grid[rr, cc] == FREE and (rr, cc) not in visited):
                    visited.add((rr, cc))
                    next_frontier.append((rr, cc))
        frontier = next_frontier
        depth += 1

    rows = [p[0] for p in visited]
    cols = [p[1] for p in visited]
    return {
        "reachable_area": len(visited),
        "bbox_width": max(cols) - min(cols) + 1,
        "bbox_height": max(rows) - min(rows) + 1,
    }


def classify_local_area(grid: np.ndarray, row: int, col: int, max_radius: int = None) -> str:
    """
    Classify a sensor's surrounding space using a flood-fill bounded area
    estimate, instead of relying on the full connected-component room it
    happens to fall inside (classify_room) or fixed-direction wall
    proximity (the previous approach this replaces).

    A bounded flood-fill from the sensor's position gives a robust local
    "how big is the space right here" measurement that works consistently
    whether the floor plan is a hand-drawn sketch with jagged walls and
    small gaps, or a clean CAD-style plan with perfectly straight walls
    and wide open doorways — both styles can connect every room into one
    giant region globally, but the bounded flood-fill still distinguishes
    a small bathroom from a large living room based on how much area is
    reachable within a fixed travel distance.

    Args:
        grid: 2D numpy array (FREE/OBSTACLE)
        row, col: sensor position
        max_radius: flood-fill travel cap in grid cells. If None
                     (default), scales with the grid's smaller dimension
                     (about 18% of it, minimum 6), so the same relative
                     "local area" is measured regardless of the chosen
                     Grid Width/Height resolution.

    Returns:
        sensor_type name (key into SENSOR_TYPES)
    """
    height, width = grid.shape
    if max_radius is None:
        max_radius = max(6, round(min(height, width) * 0.18))

    info = estimate_local_room_size(grid, row, col, max_radius=max_radius)
    area = info["reachable_area"]
    bbox_w = info["bbox_width"]
    bbox_h = info["bbox_height"]
    aspect = bbox_w / bbox_h if bbox_h > 0 else 1.0

    # Full coverage of the flood-fill budget in BOTH directions means the
    # open space extends past what we measured — genuinely large/open area.
    max_cells_possible = (2 * max_radius + 1) ** 2
    is_wide_open = area >= max_cells_possible * 0.55

    is_squareish = 0.65 <= aspect <= 1.5
    is_small = area <= (max_radius ** 2) * 0.9
    touches_edge = (row <= 2 or col <= 2 or row >= height - 3 or col >= width - 3)

    if is_wide_open:
        return "Motion Camera"
    if touches_edge and not is_small:
        return "Door/Entry Sensor"
    if is_small and is_squareish:
        return "Humidity Sensor"
    if is_small and not is_squareish:
        return "Smoke/Heat Sensor"
    return "Temperature Sensor"


def try_ocr_label(image, bbox: tuple, crop_box: tuple, grid_shape: tuple, confidence_threshold: int = 40):
    """
    Best-effort OCR attempt: crop the region of the ORIGINAL image
    corresponding to the given grid bounding box and try to read a text
    label from it.

    This is intentionally a "bonus" signal, not a dependency: hand-drawn
    floor plans rarely have clean, OCR-readable text, so failures are
    expected and silently ignored (returns None). Even on cleaner,
    printed floor plans, small labels are often only a few pixels tall
    in the original image — far below what OCR engines are tuned for.
    Upscaling the crop (3x) before running OCR consistently improved
    recognition in testing. A color-isolation preprocessing step (masking
    pixels by red/dark channels before OCR) was also tried, but testing
    showed it actively hurt accuracy here: thin colored text crossing a
    light background grid gets fragmented at every grid-line intersection
    once isolated, breaking character shapes that Tesseract reads fine
    directly from the grayscale image. Simple grayscale + upscale won
    clearly in side-by-side testing, so that's what's used.

    Args:
        image: PIL Image (original uploaded floor plan)
        bbox: (r0, c0, r1, c1) bounding box IN GRID COORDINATES to read
               text from. Deliberately a plain bounding box rather than a
               room_detector room dict: detect_rooms() frequently merges
               an entire floor plan into one connected region whenever
               doorways are open (true for both hand-drawn sketches and
               clean CAD-style plans), so it can't reliably provide a
               small, room-sized box. Callers should instead pass a
               bounding box built around the sensor's own local
               neighborhood (see classify_local_area's window sizing).
        crop_box: (row_offset, col_offset, full_grid_h, full_grid_w) as
                   returned by image_loader.crop_to_content()
        grid_shape: (height, width) of the (cropped) grid actually used
        confidence_threshold: minimum per-word OCR confidence (0-100) for
                                a word to be kept. Words below this are
                                dropped individually rather than included
                                in an average — see implementation note
                                above about why per-word filtering is
                                more robust than averaging here.

    Returns:
        A cleaned, lowercase text string if a reading was made with
        sufficient confidence, otherwise None. The caller
        (keyword_to_sensor_type) is responsible for fuzzy-matching this
        against known room keywords, since OCR text from floor plans is
        frequently imperfect even when broadly readable.
    """
    try:
        import pytesseract
    except ImportError:
        return None

    try:
        img_w, img_h = image.size
        row_offset, col_offset, full_h, full_w = crop_box
        scale_x = img_w / full_w
        scale_y = img_h / full_h

        r0, c0, r1, c1 = bbox
        px0 = int((c0 + col_offset) * scale_x)
        py0 = int((r0 + row_offset) * scale_y)
        px1 = int((c1 + col_offset + 1) * scale_x)
        py1 = int((r1 + row_offset + 1) * scale_y)

        pad = 5
        px0, py0 = max(0, px0 - pad), max(0, py0 - pad)
        px1, py1 = min(img_w, px1 + pad), min(img_h, py1 + pad)

        if px1 <= px0 or py1 <= py0:
            return None

        crop = image.crop((px0, py0, px1, py1))

        # Upscale: small floor-plan labels are often only a handful of
        # pixels tall in the original image, far below what OCR engines
        # are tuned for. 3x scaling consistently improved recognition.
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        crop = crop.convert("L")  # grayscale — tested as more reliable
        # than color-channel isolation for thin text over a light grid background

        data = pytesseract.image_to_data(crop, output_type=pytesseract.Output.DICT)

        # Per-word confidence filtering instead of averaging all words:
        # OCR on a floor plan crop frequently picks up a few low-confidence
        # noise "words" from nearby wall lines or grid intersections
        # alongside a genuinely confident room-label reading. Averaging
        # confidences across all detected words lets that noise drag the
        # average below threshold even when the actual label was read
        # correctly with high confidence — keeping only words that
        # individually clear the threshold avoids that failure mode.
        confident_words = [
            text.strip().lower()
            for text, conf in zip(data["text"], data["conf"])
            if text.strip() and conf != "-1" and int(conf) >= confidence_threshold
        ]

        if not confident_words:
            return None

        return " ".join(confident_words)
    except Exception:
        return None


ROOM_KEYWORD_MAP = {
    "kitchen": "Smoke/Heat Sensor",
    "bath": "Humidity Sensor",
    "toilet": "Humidity Sensor",
    "wc": "Humidity Sensor",
    "shower": "Humidity Sensor",
    "closet": "General Sensor",
    "porch": "Door/Entry Sensor",
    "entry": "Door/Entry Sensor",
    "entrance": "Door/Entry Sensor",
    "garage": "Door/Entry Sensor",
    "staircase": "Door/Entry Sensor",
    "stairs": "Door/Entry Sensor",
    "bedroom": "Temperature Sensor",
    "den": "Temperature Sensor",
    "office": "Temperature Sensor",
    "living": "Motion Camera",
    "majlis": "Motion Camera",
    "lounge": "Motion Camera",
    "family": "Motion Camera",
    "dining": "Motion Camera",
    "pantry": "General Sensor",
}


def keyword_to_sensor_type(ocr_text: str, fuzzy_threshold: float = 0.68) -> str:
    """
    Map a (best-effort) OCR-read label to a sensor type using fuzzy
    matching against a room-keyword lookup table.

    Why fuzzy matching instead of exact substring matching: even on
    cleanly printed floor plans, OCR on small architectural labels is
    rarely perfect — e.g. "Kitchen" may be read as "Ketehen", "Toilet"
    as "Toret", or "Entrance" as "Scrance". An exact substring check
    (`"kitchen" in ocr_text`) would reject all of these. Comparing each
    word in the OCR text against each known keyword using a
    similarity-ratio match (difflib.SequenceMatcher) tolerates this kind
    of partial misreading while still avoiding false positives between
    unrelated words.

    Args:
        ocr_text: text returned by try_ocr_label() (already lowercased)
        fuzzy_threshold: minimum similarity ratio (0-1) to accept a match.
                          Calibrated against real OCR misreadings observed
                          on architectural floor plan labels (e.g.
                          "ketehen"/"kitchen" ≈ 0.71, "toret"/"toilet" ≈
                          0.73) — 0.68 catches these while the minimum
                          word-length guard below still filters out
                          coincidental short-word matches.

    Returns:
        Matched sensor_type name, or None if no keyword matches closely enough.
    """
    if not ocr_text:
        return None

    import difflib

    words = ocr_text.split()
    best_match = None
    best_ratio = 0.0

    for word in words:
        if len(word) < 4:
            continue  # too short to fuzzy-match reliably at this threshold
        for keyword, sensor_type in ROOM_KEYWORD_MAP.items():
            ratio = difflib.SequenceMatcher(None, word, keyword).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = sensor_type

    if best_ratio >= fuzzy_threshold:
        return best_match
    return None
