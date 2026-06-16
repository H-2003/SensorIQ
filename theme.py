"""
theme.py
--------
Centralized brand identity for SensorIQ: color palette, fonts, and
shared style tokens used across the dashboard (app.py) and the
Matplotlib visualizations (visualizer.py), so both stay visually consistent.
"""

# ---------------------------------------------------------------------
# Brand palette (warm terracotta / sand tones)
# ---------------------------------------------------------------------
TAUPE = "#6B5A56"      # deep warm brown-gray — primary text, sidebar
TERRACOTTA = "#D08B5C"  # primary accent — buttons, highlights, title underline
PEACH = "#E0A07E"       # secondary accent — covered-area tint, hover states
APRICOT = "#F2C49B"     # tertiary accent — soft highlights
SAND = "#EAD7B0"        # card/section backgrounds
CREAM = "#F7F3EC"       # page background

# Functional colors derived from the palette (kept in-family, not generic red/green)
COVERED_COLOR = "#CFE0C2"     # soft sage green-tan, reads as "covered" without clashing
BLIND_SPOT_COLOR = "#E3958A"  # warm muted rose, reads as "attention needed"
OBSTACLE_COLOR = "#4A4039"    # near-black warm charcoal

# ---------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------
# Playfair Display: elegant high-contrast serif, the closest free Google
# Font to the brief's reference typeface (wide caps, refined display feel).
# Jost: geometric grotesque sans, quiet and modern, used for body/UI text
# so the serif display face stays special rather than overused.
FONT_DISPLAY = "Playfair Display"
FONT_BODY = "Jost"

GOOGLE_FONTS_IMPORT_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=Playfair+Display:wght@500;600;700&"
    "family=Jost:wght@300;400;500;600&display=swap"
)

import base64
import os

APP_TITLE = "SensorIQ"
APP_TAGLINE = "Intelligent sensor placement for any floor plan"

_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def get_hero_background_data_uri() -> str:
    """
    Load the hero background photo (assets/hero_bg.jpg) and return it as a
    base64 data URI, so it can be embedded directly in CSS without relying
    on a separate static file server (Streamlit doesn't serve arbitrary
    local files by URL by default).

    Returns an empty string if the asset is missing, so the hero section
    gracefully falls back to a plain color background instead of breaking.
    """
    path = os.path.join(_ASSETS_DIR, "hero_bg.jpg")
    try:
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"
    except FileNotFoundError:
        return ""

