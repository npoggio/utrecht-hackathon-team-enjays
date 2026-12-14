from pathlib import Path
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "detect" / "runs"
    / "door_exp1" / "weights" / "best.pt"
)

# Page configuration

st.set_page_config(
    page_title="Doors",
    layout="wide"
)

# CSS styling

st.html("""
<style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    h1 {
        font-size: 3.8rem !important;
        font-weight: 800 !important;
        letter-spacing: -2px;
    }

    h2 {
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #263449;
    }

    [data-testid="stMetric"] {
        background: #111D2E;
        border: 1px solid #263449;
        border-radius: 14px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-size: 26px !important;
    }

    [data-testid="stFileUploader"] {
        background: #111D2E;
        border: 1px solid #345B65;
        border-radius: 16px;
        padding: 20px;
    }

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] label p {
        color: #F1F5F9 !important;
        font-weight: 500;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #1E293B !important;
        border: 1px dashed #475569 !important;
        border-radius: 10px;
    }

    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small {
        color: #CBD5E1 !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background-color: #2DD4BF !important;
        color: #090F1C !important;
        border: none !important;
        font-weight: 600;
    }

    .stButton > button {
        background: #2DD4BF;
        color: #090F1C;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 12px 24px;
    }

    .stButton > button:hover {
        background: #5EEAD4;
        color: #090F1C;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }

    .hero {
        background: linear-gradient(
            120deg, #111D2E, #103B3B
        );
        padding: 40px;
        border: 1px solid #345B65;
        border-radius: 20px;
        margin-bottom: 25px;
    }

    .eyebrow {
        color: #2DD4BF;
        font-size: 12px;
        letter-spacing: 3px;
        font-weight: 700;
    }

    .pipeline-card {
        background: #111D2E;
        border: 1px solid #263449;
        border-radius: 14px;
        padding: 20px;
        min-height: 210px;
        transition: all 0.2s ease;
    }

    .pipeline-card:hover {
        border-color: #2DD4BF;
        transform: translateY(-4px);
    }

    .pipeline-card h4 {
        margin: 8px 0 !important;
        padding: 0 !important;
    }

    .step-number {
        color: #2DD4BF;
        font-size: 13px;
        letter-spacing: 2px;
    }

</style>
""")


# Title and description

st.html("""
<div class="hero">

    <p class="eyebrow">
        TEAM ENJAYS
    </p>

    <h1 style="color: #F1F5F9; margin-bottom: 5px;">
        Is this a <span style="color: #2DD4BF;">door?</span>
    </h1>

    <h3 style="color: #CBD5E1; font-weight: 400;">
        Mapping entrances. Unlocking cities.
    </h3>

    <p style="color: #94A3B8; font-size: 17px;">
        Building entrance detection using Computer Vision.
        Supporting Dutch emergency services, postal platforms
        and urban infrastructure.
    </p>

    <p style="color: #94A3B8; font-size: 13px;">
        Jesse Ceuleman · Junhao Li ·
        Ignacio Jacob Uroz Rodríguez · Nico Poggio
    </p>

</div>
""")


# Sidebar

st.sidebar.header("Image configuration")

grid_size = st.sidebar.selectbox(
    "Grid size (pixels)",
    [256, 512, 1024],
    index=1
)

overlap = st.sidebar.slider(
    "Overlap (pixels)",
    min_value=0,
    max_value=200,
    value=50
)

stride = grid_size - overlap

st.sidebar.write("Stride:", stride, "pixels")


# How it works

st.subheader("How it works")

icons = [
    # Oblique imagery
    '<rect x="3" y="3" width="18" height="18" rx="3"/>'
    '<circle cx="8.5" cy="8.5" r="1.5"/>'
    '<path d="M3 16l5-5 4 4 4-6 5 7"/>',

    # Image tiling
    '<rect x="3" y="3" width="18" height="18" rx="2"/>'
    '<path d="M9 3v18M15 3v18M3 9h18M3 15h18"/>',

    # Computer vision
    '<path d="M8 3H3v5M16 3h5v5'
    'M21 16v5h-5M8 21H3v-5"/>'
    '<rect x="8" y="7" width="8" height="10" rx="1"/>'
    '<circle cx="13" cy="12" r="0.5"/>',

    # Reconstruction
    '<path d="M20 10c0 6-8 12-8 12S4 16 4 10'
    'a8 8 0 1 1 16 0z"/>'
    '<circle cx="12" cy="10" r="3"/>',

    # 3D BAG mapping
    '<path d="M12 2l9 5v10l-9 5-9-5V7z"/>'
    '<path d="M12 22V12M21 7l-9 5-9-5"/>'
]

steps = [
    (
        "01", "Oblique imagery",
        "High-resolution aerial photographs."
    ),
    (
        "02", "Image tiling",
        "Overlapping tiles preserving visual details."
    ),
    (
        "03", "Computer vision",
        "Object detection using labelled entrances."
    ),
    (
        "04", "Reconstruction",
        "Mapping predictions back to the original image."
    ),
    (
        "05", "3D BAG mapping",
        "Raycasting entrances onto 3DBAG buildings and addresses."
    )
]

columns = st.columns(5)

for col, (number, title, description), icon in zip(
    columns, steps, icons
):

    with col:

        st.html(f"""
        <div class="pipeline-card">

            <p class="step-number">STEP {number}</p>

            <svg width="40" height="40"
                 viewBox="0 0 24 24"
                 fill="none"
                 stroke="#2DD4BF"
                 stroke-width="1.5"
                 stroke-linecap="round"
                 stroke-linejoin="round"
                 style="margin: 15px 0;">
                {icon}
            </svg>

            <h4 style="color: #F1F5F9;">
                {title}
            </h4>

            <p style="color: #94A3B8; font-size: 14px;">
                {description}
            </p>

        </div>
        """)

st.write("")
st.subheader("Start your analysis")


# Upload the original image

uploaded_image = st.file_uploader(
    "Upload an oblique aerial image",
    type=["tif", "tiff", "png", "jpg", "jpeg"]
)


# Function to calculate grid positions

def get_positions(length, grid_size, stride):

    if length <= grid_size:
        return [0]

    positions = list(
        range(0, length - grid_size + 1, stride)
    )

    # Cover the remaining part of the image
    if positions[-1] != length - grid_size:
        positions.append(length - grid_size)

    return positions


# Function to create the grid

def create_grid(image, grid_size, stride):

    width, height = image.size

    x_positions = get_positions(
        width, grid_size, stride
    )

    y_positions = get_positions(
        height, grid_size, stride
    )

    boxes = []

    for y in y_positions:
        for x in x_positions:

            box = (
                x,
                y,
                min(x + grid_size, width),
                min(y + grid_size, height)
            )

            boxes.append(box)

    return boxes


# Resize images for visualization only

def resize_for_display(image):

    width, height = image.size

    scale = min(2000 / width, 2000 / height, 1)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )


# Draw the grid directly onto a smaller preview

def visualize_grid(image, boxes, preview):

    preview = preview.copy()

    scale_x = preview.width / image.width
    scale_y = preview.height / image.height

    draw = ImageDraw.Draw(preview)

    for box in boxes:

        x1, y1, x2, y2 = box

        scaled_box = (
            int(x1 * scale_x),
            int(y1 * scale_y),
            min(preview.width - 1, int(x2 * scale_x)),
            min(preview.height - 1, int(y2 * scale_y))
        )

        draw.rectangle(
            scaled_box,
            outline="yellow",
            width=1
        )

    return preview


# Detection helpers

RED = "#EF4444"

# Detection and 3DBAG mapping run in a background thread from the moment a photo is
# uploaded, at this lowest threshold; the confidence slider only filters the results.
from demo_preload import MIN_CONFIDENCE, PreloadJob, show_progress


def crop_with_box(image, detection, padding=50):

    box = (
        max(0, int(detection.x1) - padding),
        max(0, int(detection.y1) - padding),
        min(image.width, int(detection.x2) + padding),
        min(image.height, int(detection.y2) + padding)
    )

    crop = image.crop(box)

    ImageDraw.Draw(crop).rectangle(
        (
            detection.x1 - box[0],
            detection.y1 - box[1],
            detection.x2 - box[0],
            detection.y2 - box[1]
        ),
        outline=RED,
        width=2
    )

    return crop


# A fragment reruns on its own: flipping through entrances
# does not rerun (and redraw) the rest of the page.

@st.fragment
def entrance_inspector(detections, image):

    count = len(detections)
    index = min(st.session_state.get("entrance_index", 0), count - 1)

    previous_col, label_col, next_col = st.columns([1, 3, 1])

    if previous_col.button(
        "◀ Previous", key="previous_entrance",
        use_container_width=True, disabled=index == 0
    ):
        index -= 1

    if next_col.button(
        "Next ▶", key="next_entrance",
        use_container_width=True, disabled=index == count - 1
    ):
        index += 1

    st.session_state["entrance_index"] = index

    label_col.markdown(
        f"<p style='text-align: center; font-size: 18px; margin-top: 8px;'>"
        f"Entrance <b>{index + 1}</b> of {count} "
        f"<span style='color: #94A3B8;'>(highest confidence first)</span></p>",
        unsafe_allow_html=True
    )

    detection = detections.iloc[index]

    left, right = st.columns(2)

    with left:

        st.image(
            crop_with_box(image, detection),
            use_container_width=True
        )

    with right:

        st.metric(
            "Detection confidence",
            f"{detection.conf:.1%}"
        )

        st.write("X coordinate:", round(detection.u, 2))
        st.write("Y coordinate:", round(detection.v, 2))


# Display the image

if uploaded_image is not None:

    # Decoding a ~150 MP TIFF and resizing it takes seconds, and Streamlit reruns the
    # whole script on every click. Keep the decoded image and its previews in the
    # session so they are made once per upload, not once per click.
    image_cache = st.session_state.get("image_cache")
    if not image_cache or image_cache["id"] != uploaded_image.file_id:
        with st.spinner("Loading image..."):
            loaded = Image.open(uploaded_image).convert("RGB")
            image_cache = dict(
                id=uploaded_image.file_id,
                original=loaded,
                preview=resize_for_display(loaded),
                grids={}
            )
        st.session_state["image_cache"] = image_cache

        # Start detection + 3DBAG mapping in the background right away,
        # so the results are (partly) ready by the time those tabs are opened
        from demo_bag import bag_session, building_cache

        old_job = st.session_state.get("preload")
        if old_job is not None:
            old_job.cancel()

        if MODEL_PATH.exists():
            st.session_state["preload"] = PreloadJob(
                uploaded_image.file_id, uploaded_image.name, image_cache["original"],
                bag_session(), building_cache()
            ).start()
        else:
            st.session_state["preload"] = None

        st.session_state["entrance_index"] = 0
        st.session_state.pop("bag_key", None)

    job = st.session_state.get("preload")

    original = image_cache["original"]
    original_preview = image_cache["preview"]

    width, height = original.size

    boxes = create_grid(original, grid_size, stride)

    # Display image statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Image width (px)", f"{width:,}")
    col2.metric("Image height (px)", f"{height:,}")
    col3.metric("Number of tiles", len(boxes))
    col4.metric("Overlap", f"{overlap} px")

    # Create the tabs

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Original image",
        "Image gridding",
        "Tile inspection",
        "Entrance detection",
        "3D BAG mapping"
    ])


    # TAB 1: ORIGINAL IMAGE

    with tab1:

        st.header("Original image")

        st.write(
            "Oblique aerial imagery allows us to observe "
            "building facades and identify potential entrances."
        )

        st.image(
            original_preview,
            use_container_width=True
        )

        st.caption(
            f"Original resolution: {width:,} × {height:,} pixels. "
            "The image is resized for visualization only."
        )


    # TAB 2: IMAGE GRIDDING

    with tab2:

        st.header("Image gridding")

        st.write(
            "The original image is divided into smaller "
            "overlapping squares to preserve the resolution "
            "of small objects such as building entrances."
        )

        if st.checkbox("Show grid", value=True):

            grids = image_cache["grids"]
            if (grid_size, stride) not in grids:
                grids[(grid_size, stride)] = visualize_grid(
                    original, boxes, original_preview
                )
            grid_image = grids[(grid_size, stride)]

            st.image(
                grid_image,
                use_container_width=True
            )

        else:

            st.image(
                original_preview,
                use_container_width=True
            )

        st.caption(
            f"Grid size: {grid_size} × {grid_size} pixels | "
            f"Nominal overlap: {overlap} pixels | "
            f"Total tiles: {len(boxes)}"
        )


    # TAB 3: TILE INSPECTION

    with tab3:

        st.header("Individual tile inspection")

        tile_index = st.number_input(
            "Select a tile",
            min_value=0,
            max_value=len(boxes) - 1,
            value=0
        )

        box = boxes[tile_index]

        # Crop from the original full-resolution image
        tile = original.crop(box)

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Selected tile")

            st.image(
                tile,
                use_container_width=True
            )

        with col2:

            st.subheader("Tile information")

            st.write("Tile number:", tile_index)
            st.write("Dimensions:", tile.size)
            st.write("X coordinate:", box[0])
            st.write("Y coordinate:", box[1])
            st.write("Nominal overlap:", overlap, "px")

            st.write(
                "These coordinates allow us to place "
                "the detected entrances back into "
                "the original image."
            )

        # Highlight the selected tile in the original image

        st.subheader("Location in the original photograph")

        highlighted_image = original_preview.copy()

        scale_x = highlighted_image.width / width
        scale_y = highlighted_image.height / height

        x1, y1, x2, y2 = box

        draw = ImageDraw.Draw(highlighted_image)

        draw.rectangle(
            (
                int(x1 * scale_x),
                int(y1 * scale_y),
                min(highlighted_image.width - 1, int(x2 * scale_x)),
                min(highlighted_image.height - 1, int(y2 * scale_y))
            ),
            outline="#2DD4BF",
            width=4
        )

        st.image(
            highlighted_image,
            use_container_width=True
        )


    
    # TAB 4: ENTRANCE DETECTION

    with tab4:

        st.header("Entrance detection")

        st.write(
            "Our trained object detection model identifies "
            "potential building entrances within overlapping tiles."
        )

        confidence = st.slider(
            "Confidence threshold",
            MIN_CONFIDENCE, 1.0, 0.25  # best F1 on the held-out test set
        )

        st.caption(
            "Detection starts in the background as soon as a photo is "
            "uploaded. It runs once at the lowest threshold; moving "
            "this slider only filters the results."
        )

        if job is None:

            st.error(f"Model weights not found: {MODEL_PATH}")

        elif job.detections is None:

            if job.error:
                st.error(f"Detection failed: {job.error}")
            else:
                show_progress(
                    job, lambda: job.detections is not None or job.error
                )

        # Display the results

        else:

            raw = job.detections
            detections = raw[raw.conf >= confidence].reset_index(drop=True)

            predicted = original_preview.copy()
            draw = ImageDraw.Draw(predicted)

            scale_x = predicted.width / original.width
            scale_y = predicted.height / original.height

            for detection in detections.itertuples():

                # Doors are only a few pixels wide in the preview:
                # draw at least a 12 px box so each one stays visible
                cx = detection.u * scale_x
                cy = detection.v * scale_y
                half_w = max(6, (detection.x2 - detection.x1) * scale_x / 2)
                half_h = max(6, (detection.y2 - detection.y1) * scale_y / 2)

                draw.rectangle(
                    (cx - half_w, cy - half_h, cx + half_w, cy + half_h),
                    outline=RED,
                    width=3
                )

            st.success("Entrance detection completed")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Detected entrances",
                len(detections)
            )

            col2.metric(
                "Confidence threshold",
                f"{confidence:.0%}"
            )

            col3.metric(
                "Average confidence",
                f"{detections.conf.mean():.1%}"
                if not detections.empty else "N/A"
            )

            st.subheader("Entrance detection results")

            st.image(
                predicted,
                use_container_width=True
            )

            # Inspect individual detected entrances

            if not detections.empty:

                st.subheader("Inspect detected entrances")

                entrance_inspector(detections, original)

                with st.expander("View all detections"):

                    st.dataframe(
                        detections,
                        use_container_width=True
                    )

                st.download_button(
                    "Download detection results (CSV)",
                    detections.to_csv(index=False),
                    file_name="entrance_detections.csv",
                    mime="text/csv"
                )

        st.caption(
            "Detection uses overlapping 512 × 512 tiles "
            "with 50 pixels of overlap, matching the training pipeline."
        )


    # TAB 5: 3D BAG MAPPING

    with tab5:

        from demo_bag import render_bag_tab

        render_bag_tab(original, uploaded_image, job, confidence)


else:

    st.info(
        "Upload an aerial image to start the demonstration."
    )

st.divider()


# Footer

st.caption(
    "AI in Vision Hackathon 2026 | Team Enjays"
)

