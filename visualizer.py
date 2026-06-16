"""
visualizer.py
-------------
Renders the environment, obstacles, sensor positions, covered areas,
and blind spots using Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager

from environment import OBSTACLE
import coverage as cov
import theme


def _hex_to_rgb01(hex_color: str):
    """Convert a '#RRGGBB' hex string to an (r, g, b) tuple in 0-1 range."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def plot_environment(grid: np.ndarray, sensors: list, title: str = "Sensor Placement Map"):
    """
    Build a Matplotlib figure showing:
        - obstacles (dark gray)
        - covered free cells (green)
        - blind-spot free cells (red)
        - sensor positions (blue dots) with their coverage radius outline (blue circle)

    Args:
        grid: 2D numpy array (environment)
        sensors: list of Sensor objects
        title: figure title

    Returns:
        matplotlib.figure.Figure object (so it can be passed to st.pyplot in Streamlit)
    """
    height, width = grid.shape

    coverage_mask = cov.get_total_coverage_mask(grid, sensors)
    blind_mask = cov.get_blind_spots(grid, sensors)

    covered_rgb = _hex_to_rgb01(theme.COVERED_COLOR)
    blind_rgb = _hex_to_rgb01(theme.BLIND_SPOT_COLOR)
    obstacle_rgb = _hex_to_rgb01(theme.OBSTACLE_COLOR)
    bg_rgb = _hex_to_rgb01(theme.CREAM)

    # Build an RGB image: brand cream background, then color by category
    img = np.ones((height, width, 3))
    img[:, :] = bg_rgb

    # Covered free cells -> sage tan
    img[coverage_mask & (grid != OBSTACLE)] = covered_rgb

    # Blind spots -> muted rose
    img[blind_mask] = blind_rgb

    # Obstacles -> warm charcoal (drawn last so it overrides any coverage color)
    img[grid == OBSTACLE] = obstacle_rgb

    fig, ax = plt.subplots(figsize=(8, 8 * height / max(width, 1)))
    fig.patch.set_facecolor(theme.CREAM)
    ax.imshow(img, origin="upper", extent=[0, width, height, 0])

    # Draw sensors: position + coverage radius circle, colored by sensor_type
    seen_types = {}
    for s in sensors:
        color = getattr(s, "color", "blue")
        ax.plot(s.col + 0.5, s.row + 0.5, marker="o", color=color, markersize=7, zorder=5,
                markeredgecolor="white", markeredgewidth=0.8)
        circle = patches.Circle(
            (s.col + 0.5, s.row + 0.5), s.radius,
            fill=False, edgecolor=color, linewidth=1.0, linestyle="--", alpha=0.7
        )
        ax.add_patch(circle)
        seen_types[getattr(s, "sensor_type", "Sensor")] = color

    ax.set_title(title, fontfamily="serif", color=theme.TAUPE, fontsize=13)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    # Legend: base categories + one entry per distinct sensor type actually used
    legend_patches = [
        patches.Patch(color=covered_rgb, label="Covered area"),
        patches.Patch(color=blind_rgb, label="Blind spot"),
        patches.Patch(color=obstacle_rgb, label="Obstacle"),
    ]
    for sensor_type, color in seen_types.items():
        legend_patches.append(patches.Patch(facecolor=color, edgecolor="white", label=sensor_type))

    ax.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=min(len(legend_patches), 4), frameon=False, fontsize=8, labelcolor=theme.TAUPE)

    fig.tight_layout()
    return fig


def plot_on_original_image(original_image, grid: np.ndarray, sensors: list,
                            crop_box: tuple = None, title: str = "Sensor Placement on Floor Plan"):
    """
    Overlay sensor positions and blind-spot shading directly on the
    ORIGINAL uploaded floor-plan image, instead of the abstract grid
    representation. This keeps all the original sketch detail (room
    labels, fine lines) fully visible.

    Args:
        original_image: PIL Image (the exact image the user uploaded)
        grid: 2D numpy array — the (possibly cropped) grid that was
              actually used for optimization, used here only to compute
              coverage / blind-spot masks at grid resolution
        sensors: list of Sensor objects, with row/col in GRID coordinates
        crop_box: optional (row_offset, col_offset, grid_height, grid_width)
                   describing where the grid's cropped region sits within
                   the full original image's pixel space. If the grid was
                   produced via image_loader.image_to_grid() + crop_to_content(),
                   pass the crop offsets returned by crop_to_content so sensor
                   dots land in the correct spot on the full original image.
                   If None, assumes the grid maps 1:1 onto the full image
                   (no cropping was applied).
        title: figure title

    Returns:
        matplotlib.figure.Figure object
    """
    img_w, img_h = original_image.size
    grid_h, grid_w = grid.shape

    if crop_box is None:
        row_offset, col_offset = 0, 0
        full_grid_h, full_grid_w = grid_h, grid_w
    else:
        row_offset, col_offset, full_grid_h, full_grid_w = crop_box

    # Scale factors: grid cell -> original image pixel
    scale_x = img_w / full_grid_w
    scale_y = img_h / full_grid_h

    blind_mask = cov.get_blind_spots(grid, sensors)
    blind_rgb_255 = tuple(int(c * 255) for c in _hex_to_rgb01(theme.BLIND_SPOT_COLOR))

    fig, ax = plt.subplots(figsize=(8, 8 * img_h / max(img_w, 1)))
    fig.patch.set_facecolor(theme.CREAM)
    ax.imshow(np.array(original_image), extent=[0, img_w, img_h, 0])

    # Lightly shade blind-spot cells in the brand's rose tone, semi-transparent,
    # so the original sketch underneath stays fully readable
    blind_rows, blind_cols = np.where(blind_mask)
    for r, c in zip(blind_rows, blind_cols):
        px = (c + col_offset) * scale_x
        py = (r + row_offset) * scale_y
        rect = patches.Rectangle((px, py), scale_x, scale_y,
                                  facecolor=_hex_to_rgb01(theme.BLIND_SPOT_COLOR), alpha=0.18,
                                  edgecolor=None, zorder=2)
        ax.add_patch(rect)

    # Draw each sensor: position + coverage radius, mapped to image pixel space, colored by type
    seen_types = {}
    for s in sensors:
        cx = (s.col + col_offset + 0.5) * scale_x
        cy = (s.row + row_offset + 0.5) * scale_y
        radius_px = s.radius * scale_x  # assumes scale_x ~= scale_y (square cells)
        color = getattr(s, "color", "blue")

        ax.plot(cx, cy, marker="o", color=color, markersize=9, zorder=5,
                markeredgecolor="white", markeredgewidth=1.2)
        circle = patches.Circle((cx, cy), radius_px, fill=False, edgecolor=color,
                                 linewidth=1.3, linestyle="--", alpha=0.8, zorder=4)
        ax.add_patch(circle)
        seen_types[getattr(s, "sensor_type", "Sensor")] = color

    ax.set_title(title, fontfamily="serif", color=theme.TAUPE, fontsize=13)
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    legend_patches = [patches.Patch(color=_hex_to_rgb01(theme.BLIND_SPOT_COLOR), alpha=0.5, label="Blind spot")]
    for sensor_type, color in seen_types.items():
        legend_patches.append(patches.Patch(facecolor=color, edgecolor="white", label=sensor_type))

    ax.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=min(len(legend_patches), 4), frameon=False, fontsize=8, labelcolor=theme.TAUPE)

    fig.tight_layout()
    return fig
