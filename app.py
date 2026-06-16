"""
app.py
------
Streamlit dashboard for the Smart Sensor Placement Optimizer.

Run with:
    streamlit run app.py
"""

import streamlit as st

import environment as env
import optimizer as opt
import coverage as cov
import evaluator as ev
import visualizer as viz
import image_loader as iml
import room_detector as rd
import genetic_optimizer as ga
import theme
from PIL import Image


st.set_page_config(page_title=theme.APP_TITLE, layout="wide")

hero_bg_uri = theme.get_hero_background_data_uri()

st.markdown(f"""
<style>
@import url('{theme.GOOGLE_FONTS_IMPORT_URL}');

html, body, [class*="css"] {{
    font-family: '{theme.FONT_BODY}', sans-serif;
    color: {theme.TAUPE};
}}

.stApp {{
    background-color: {theme.CREAM};
}}

/* ---- Force readable text color everywhere Streamlit's dark theme
       would otherwise render white-on-light text ---- */
p, span, label, div, li, a {{
    color: {theme.TAUPE};
}}

/* ---- Hero section with photo background + readability overlay ---- */
.hero {{
    position: relative;
    min-height: 420px;
    padding: 3.2rem 2.2rem 3rem 2.2rem;
    margin-bottom: 1.2rem;
    border-radius: 16px;
    overflow: hidden;
    background-color: {theme.SAND};
    display: flex;
    align-items: flex-end;
}}
.hero-bg {{
    position: absolute;
    inset: 0;
    background-image: url("{hero_bg_uri}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    z-index: 0;
}}
.hero-overlay {{
    position: absolute;
    inset: 0;
    background:
        linear-gradient(100deg, {theme.CREAM} 0%, {theme.CREAM}E6 28%, {theme.CREAM}66 52%, {theme.CREAM}1A 75%),
        linear-gradient(to top, {theme.CREAM}D9 0%, {theme.CREAM}00 45%);
    z-index: 1;
}}
.hero-content {{
    position: relative;
    z-index: 2;
}}
.brand-title {{
    font-family: '{theme.FONT_DISPLAY}', serif;
    font-size: 3.2rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: {theme.TAUPE};
    margin: 0;
    line-height: 1;
}}
.brand-underline {{
    width: 72px;
    height: 4px;
    background: linear-gradient(90deg, {theme.TERRACOTTA}, {theme.APRICOT});
    border-radius: 2px;
    margin: 0.8rem 0 0.8rem 0;
}}
.brand-tagline {{
    font-family: '{theme.FONT_BODY}', sans-serif;
    font-size: 1.08rem;
    font-weight: 400;
    color: {theme.TAUPE};
    opacity: 0.9;
    letter-spacing: 0.01em;
    margin: 0;
    max-width: 420px;
}}

/* ---- Sidebar: force all text/labels to taupe, and give every widget
       a light, consistent background so taupe text stays readable
       regardless of Streamlit's own dark-mode widget styling ---- */
section[data-testid="stSidebar"] {{
    background-color: {theme.SAND};
}}
section[data-testid="stSidebar"] * {{
    color: {theme.TAUPE} !important;
}}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    font-family: '{theme.FONT_DISPLAY}', serif;
    color: {theme.TAUPE} !important;
}}
/* Selectbox, number input, and file uploader controls: give them a
   light background so the taupe text rule above stays readable,
   instead of fighting Streamlit's own dark widget theme color-by-color. */
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="select"] div[role="combobox"],
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background-color: {theme.CREAM} !important;
    color: {theme.TAUPE} !important;
    border: 1px solid {theme.APRICOT} !important;
    border-radius: 6px !important;
}}
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {{
    color: {theme.TAUPE} !important;
}}
/* Dropdown menu options panel (renders in a portal, still wrap defensively) */
ul[data-testid="stSelectboxVirtualDropdown"] {{
    background-color: {theme.CREAM} !important;
}}
ul[data-testid="stSelectboxVirtualDropdown"] li,
ul[data-testid="stSelectboxVirtualDropdown"] li * {{
    color: {theme.TAUPE} !important;
}}
/* Checkbox label */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {{
    color: {theme.TAUPE} !important;
}}

/* ---- Buttons ---- */
.stButton > button {{
    background-color: {theme.TERRACOTTA};
    color: white !important;
    border: none;
    border-radius: 8px;
    font-family: '{theme.FONT_BODY}', sans-serif;
    font-weight: 500;
    letter-spacing: 0.02em;
    transition: background-color 0.15s ease;
}}
.stButton > button p {{
    color: white !important;
}}
.stButton > button:hover {{
    background-color: {theme.TAUPE};
    color: white !important;
}}

/* ---- Radio buttons (view mode toggle) ---- */
div[data-testid="stRadio"] * {{
    color: {theme.TAUPE} !important;
}}

/* ---- Metric cards ---- */
div[data-testid="stMetric"] {{
    background-color: {theme.SAND};
    border-radius: 10px;
    padding: 0.8rem 1rem;
    border: 1px solid {theme.APRICOT};
}}
div[data-testid="stMetric"] * {{
    color: {theme.TAUPE} !important;
}}
div[data-testid="stMetricValue"] {{
    font-family: '{theme.FONT_DISPLAY}', serif;
}}

/* ---- Headings in main area ---- */
h2, h3, h4 {{
    font-family: '{theme.FONT_DISPLAY}', serif;
    color: {theme.TAUPE};
}}

/* ---- Info / warning boxes: keep readable on their own light backgrounds ---- */
div[data-testid="stAlert"] p {{
    color: inherit;
}}
</style>

<div class="hero">
    <div class="hero-bg"></div>
    <div class="hero-overlay"></div>
    <div class="hero-content">
        <p class="brand-title">{theme.APP_TITLE}</p>
        <div class="brand-underline"></div>
        <p class="brand-tagline">{theme.APP_TAGLINE}</p>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- Sidebar Controls ----------------
st.sidebar.markdown("### Environment Settings")

width = st.sidebar.slider("Grid Width", min_value=10, max_value=60, value=30)
height = st.sidebar.slider("Grid Height", min_value=10, max_value=60, value=20)
layout_type = st.sidebar.selectbox(
    "Layout Type",
    ["Room (block obstacles)", "Random (scattered obstacles)", "Upload Floor Plan Image"]
)
seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)

uploaded_image = None
threshold = 128
if layout_type == "Upload Floor Plan Image":
    st.sidebar.markdown("**Upload a simple floor plan** (dark walls on a light background).")
    uploaded_image = st.sidebar.file_uploader("Floor Plan Image", type=["png", "jpg", "jpeg"])
    threshold = st.sidebar.slider(
        "Wall Detection Threshold", min_value=10, max_value=240, value=140,
        help="Pixels darker than this value are treated as walls/obstacles. "
             "After Generate Environment, check the map below: if walls are "
             "missing, raise this value; if too much area is marked as wall "
             "(colored text/labels included), lower it."
    )

st.sidebar.markdown("### Sensor Settings")
num_sensors = st.sidebar.slider(
    "Number of Sensors", min_value=1, max_value=30, value=8,
    help="The optimizer maximizes total coverage, so with very few "
         "sensors it may skip small rooms (bathrooms, closets) in favor "
         "of larger open areas. Increase this if small rooms are left "
         "uncovered in the results."
)
sensor_radius = st.sidebar.slider("Sensor Coverage Radius", min_value=1, max_value=10, value=3)

smart_typing = False
if layout_type == "Upload Floor Plan Image":
    smart_typing = st.sidebar.checkbox(
        "Smart Sensor Typing (room-aware)", value=True,
        help="Detects rooms from the floor plan shape and assigns a suitable "
             "sensor type (camera, smoke, humidity, etc.) to each placement, "
             "color-coded on the map and listed in the dashboard."
    )

algorithm_choice = st.sidebar.radio(
    "Optimization Algorithm",
    ["Greedy (fast, recommended)", "Genetic Algorithm (advanced)"],
    help="Greedy builds the solution step-by-step, always taking the "
         "best next position — fast and a strong baseline. The Genetic "
         "Algorithm evolves a population of candidate solutions over "
         "many generations; it starts from the greedy solution and "
         "tries to refine it further, so it's never worse, but for this "
         "type of coverage problem it usually matches greedy rather "
         "than clearly beating it. Included as an advanced comparison."
)

generate_clicked = st.sidebar.button("Generate Environment", use_container_width=True)
optimize_clicked = st.sidebar.button("Optimize Sensor Placement", use_container_width=True)


# ---------------- Session State ----------------
if "grid" not in st.session_state:
    st.session_state.grid = None
if "sensors" not in st.session_state:
    st.session_state.sensors = []
if "original_image" not in st.session_state:
    st.session_state.original_image = None
if "crop_box" not in st.session_state:
    st.session_state.crop_box = None


# ---------------- Actions ----------------
if generate_clicked:
    if layout_type == "Upload Floor Plan Image":
        if uploaded_image is None:
            st.warning("Please upload a floor plan image first.")
        else:
            pil_image = Image.open(uploaded_image)
            grid = iml.image_to_grid(pil_image, width=width, height=height, threshold=threshold,
                                      line_sensitive=True)
            grid, crop_box = iml.crop_to_content(grid, margin=0)
            st.session_state.grid = grid
            st.session_state.original_image = pil_image
            st.session_state.crop_box = crop_box
            obstacle_ratio = iml.estimate_obstacle_ratio(grid)
            if obstacle_ratio > 0.6:
                st.warning(
                    f"{obstacle_ratio*100:.0f}% of the grid was detected as walls. "
                    "Try lowering the threshold or check that walls are dark and background is light."
                )
            elif obstacle_ratio < 0.01:
                st.warning(
                    "Almost no walls were detected. Try raising the threshold."
                )
            st.session_state.sensors = []
    elif layout_type.startswith("Room"):
        st.session_state.grid = env.generate_room_layout(width, height, seed=seed)
        st.session_state.original_image = None
        st.session_state.crop_box = None
        st.session_state.sensors = []
    else:
        st.session_state.grid = env.generate_random_environment(width, height, obstacle_density=0.15, seed=seed)
        st.session_state.original_image = None
        st.session_state.crop_box = None
        st.session_state.sensors = []

if optimize_clicked:
    if st.session_state.grid is None:
        st.warning("Please generate an environment first.")
    else:
        use_ga = algorithm_choice.startswith("Genetic")
        spinner_text = "Running Genetic Algorithm Optimization..." if use_ga else "Running Greedy Optimization..."
        with st.spinner(spinner_text):
            if use_ga:
                sensors = ga.genetic_sensor_placement(
                    st.session_state.grid, num_sensors=num_sensors, radius=sensor_radius,
                    seed_with_greedy=True
                )
            else:
                sensors = opt.greedy_sensor_placement(
                    st.session_state.grid, num_sensors=num_sensors, radius=sensor_radius
                )
            if smart_typing and st.session_state.original_image is not None:
                opt.assign_room_aware_sensor_types(
                    st.session_state.grid, sensors,
                    image=st.session_state.original_image,
                    crop_box=st.session_state.crop_box,
                    use_ocr=True
                )
            st.session_state.sensors = sensors


# ---------------- Main Display ----------------
if st.session_state.grid is None:
    st.info("Configure settings in the sidebar and click **Generate Environment** to begin.")
else:
    grid = st.session_state.grid
    sensors = st.session_state.sensors

    summary = cov.coverage_summary(grid, sensors)
    rating = ev.evaluate_coverage(summary["coverage_percentage"])

    col_map, col_stats = st.columns([3, 1])

    with col_map:
        if st.session_state.original_image is not None:
            view_mode = st.radio(
                "View Mode", ["On Original Floor Plan", "Abstract Grid Map"],
                horizontal=True, label_visibility="collapsed"
            )
        else:
            view_mode = "Abstract Grid Map"

        if view_mode == "On Original Floor Plan":
            fig = viz.plot_on_original_image(
                st.session_state.original_image, grid, sensors,
                crop_box=st.session_state.crop_box,
                title="Sensor Placement on Floor Plan"
            )
        else:
            fig = viz.plot_environment(grid, sensors, title="Coverage Map")
        st.pyplot(fig)

    with col_stats:
        st.markdown("#### Results")
        st.metric("Coverage", f"{summary['coverage_percentage']:.1f}%")
        st.metric("Sensors Used", summary["num_sensors"])
        st.metric("Blind Spot Cells", summary["blind_spot_cells"])

        rating_badge_color = {"Good": theme.PEACH, "Medium": theme.APRICOT, "Poor": theme.BLIND_SPOT_COLOR}.get(
            rating, theme.SAND
        )
        st.markdown(
            f"<div style='background-color:{rating_badge_color};border-radius:8px;"
            f"padding:0.6rem 1rem;margin-top:0.4rem;text-align:center;"
            f"font-family:\"{theme.FONT_DISPLAY}\",serif;font-size:1.2rem;color:{theme.TAUPE};'>"
            f"{rating}</div>",
            unsafe_allow_html=True
        )

        if sensors and any(getattr(s, "sensor_type", "General Sensor") != "General Sensor" for s in sensors):
            st.divider()
            st.markdown("**Sensor Dashboard**")
            for i, s in enumerate(sensors, start=1):
                color = getattr(s, "color", theme.TAUPE)
                sensor_type = getattr(s, "sensor_type", "General Sensor")
                st.markdown(
                    f"<span style='display:inline-block;width:10px;height:10px;"
                    f"border-radius:50%;background-color:{color};margin-right:6px;'></span>"
                    f"**Sensor {i}** — {sensor_type}",
                    unsafe_allow_html=True
                )
        else:
            st.divider()
            st.markdown("**Legend**")
            st.markdown(f"<span style='color:{theme.COVERED_COLOR}'>■</span> Covered area", unsafe_allow_html=True)
            st.markdown(f"<span style='color:{theme.BLIND_SPOT_COLOR}'>■</span> Blind spot", unsafe_allow_html=True)
            st.markdown(f"<span style='color:{theme.OBSTACLE_COLOR}'>■</span> Obstacle", unsafe_allow_html=True)
            st.markdown(f"<span style='color:{theme.TERRACOTTA}'>●</span> Sensor + range", unsafe_allow_html=True)

    if not sensors:
        st.warning("No sensors placed yet. Click **Optimize Sensor Placement** in the sidebar.")
