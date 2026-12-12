import streamlit as st
from PIL import Image, ImageDraw

# Page configuration

st.set_page_config(
    page_title="Doors",
    layout="wide"
)


st.markdown("""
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
        padding: 20px;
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
        min-height: 160px;
    }

    .step-number {
        color: #2DD4BF;
        font-size: 13px;
        letter-spacing: 2px;
    }

</style>
""", unsafe_allow_html=True)


# Title and description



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
    '<circle cx="12" cy="10" r="3"/>'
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
    )
]

columns = st.columns(4)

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

    x_positions = get_positions(width, grid_size, stride)
    y_positions = get_positions(height, grid_size, stride)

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


# Display the image

if uploaded_image is not None:

    original = Image.open(uploaded_image).convert("RGB")

    width, height = original.size

    boxes = create_grid(original, grid_size, stride)

    # Display image statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Image width", f"{width:,} px")
    col2.metric("Image height", f"{height:,} px")
    col3.metric("Number of tiles", len(boxes))
    col4.metric("Overlap", f"{overlap} px")

    # Create the tabs

    tab1, tab2, tab3, tab4 = st.tabs([
        "Original image",
        "Image gridding",
        "Tile inspection",
        "Entrance detection"
    ])

    # TAB 1: ORIGINAL IMAGE

    with tab1:

        st.header("Original image")

        st.write(
            "Oblique aerial imagery allows us to observe "
            "building facades and identify potential entrances."
        )

        st.image(original, use_container_width=True)

    # TAB 2: IMAGE GRIDDING

    with tab2:

        st.header("Image gridding")

        st.write(
            "The original image is divided into smaller "
            "overlapping squares to preserve the resolution "
            "of small objects such as building entrances."
        )

        if st.checkbox("Show grid", value=True):

            grid_image = original.copy()

            draw = ImageDraw.Draw(grid_image)

            for box in boxes:

                draw.rectangle(
                    box,
                    outline="yellow",
                    width=5
                )

            st.image(
                grid_image,
                use_container_width=True
            )

        else:

            st.image(
                original,
                use_container_width=True
            )

        st.caption(
            f"Grid size: {grid_size} x {grid_size} pixels | "
            f"Overlap: {overlap} pixels | "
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
            st.write("Overlap:", overlap)

            st.write(
                "These coordinates allow us to place "
                "the detected entrances back into "
                "the original image."
            )

    # TAB 4: ENTRANCE DETECTION

    with tab4:

        st.header("Entrance detection")

        st.write(
            "Our object detection model identifies "
            "potential building entrances within each tile."
        )

        confidence = st.slider(
            "Confidence threshold",
            0.0, 1.0, 0.5
        )

        if st.button("Detect entrances"):

            st.info(
                "Model training is in progress. "
                "Automatic inference is not yet available."
            )

        # Temporary option for precomputed predictions

        predicted_image = st.file_uploader(
            "Upload a precomputed prediction image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="predictions"
        )

        if predicted_image is not None:

            predicted = Image.open(predicted_image)

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Original image")
                st.image(original, use_container_width=True)

            with col2:

                st.subheader("Predicted entrances")
                st.image(predicted, use_container_width=True)

            st.caption("Precomputed model predictions")

        st.caption(
            "Confidence filtering will be connected "
            "once the trained model is integrated."
        )

else:

    st.info("Upload an aerial image to start the demonstration.")

st.divider()

# Footer

st.caption("AI in Vision Hackathon 2026 | Team Enjays")
