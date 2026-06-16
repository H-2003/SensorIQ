"""
evaluator.py
------------
Provides a simple, explainable qualitative evaluation of the final
sensor placement result based on coverage percentage.
"""

GOOD_THRESHOLD = 90.0
MEDIUM_THRESHOLD = 70.0


def evaluate_coverage(coverage_percentage: float) -> str:
    """
    Map a numeric coverage percentage to a qualitative rating.

    Returns:
        One of "Good", "Medium", "Poor"
    """
    if coverage_percentage >= GOOD_THRESHOLD:
        return "Good"
    elif coverage_percentage >= MEDIUM_THRESHOLD:
        return "Medium"
    else:
        return "Poor"


def evaluation_color(rating: str) -> str:
    """
    Return a color name associated with a rating, for use in the UI
    (e.g. Streamlit metric styling or Matplotlib text color).
    """
    return {
        "Good": "green",
        "Medium": "orange",
        "Poor": "red",
    }.get(rating, "gray")
