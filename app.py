import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(
    page_title="AI Plant Health Scanner",
    page_icon="🌿",
    layout="wide"
)

# CUSTOM THEME
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #080A08;
    color: #F2F5EE;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #F2F5EE !important;
}

p {
    color: #AAB5A8;
}

[data-testid="stSidebar"] {
    background: #111811;
    border-right: 1px solid #28352A;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #B7FF00 !important;
}

.stButton > button {
    background: #B7FF00;
    color: #080A08;
    border: none;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #D0FF63;
    color: #080A08;
    box-shadow: 0 0 18px #B7FF0040;
}

[data-testid="stFileUploader"] {
    background: #111811;
    border: 1px dashed #526B42;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stImage"] {
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stMetric"] {
    background: #151D16;
    border: 1px solid #28352A;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #B7FF00;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #B7FF00 !important;
}

.stAlert {
    border-radius: 12px;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #B7FF00 !important;
}

hr {
    border-color: #28352A;
}

</style>
""", unsafe_allow_html=True)


# LOAD AI MODEL
MODEL_ID = "neghani/plantvillage-mobilenetv2"

@st.cache_resource
def load_ai():
    return pipeline(
        "image-classification",
        model=MODEL_ID,
        revision="v1.0"
    )


# SIDEBAR
with st.sidebar:

    st.title("🌿 Plant Scanner")

    st.caption("AI-POWERED PLANT HEALTH SYSTEM")

    st.divider()

    st.subheader("About")

    st.write(
        "An intelligent plant disease detection "
        "system powered by MobileNetV2."
    )

    st.subheader("Features")

    st.write("""
    - Live camera capture
    - Image upload
    - Disease detection
    - Healthy plant identification
    - Confidence scores
    - Top 3 predictions
    """)

    st.divider()

    st.caption("Python • Streamlit • PyTorch")


# MAIN HEADER
st.title("🌿 AI Plant Health Scanner")

st.markdown(
    "Identify possible plant diseases using "
    "deep learning and image classification."
)

st.divider()


# IMAGE INPUT
st.subheader("01 — Select Plant Image")

tab1, tab2 = st.tabs([
    "📷 Camera Capture",
    "📁 Upload Image"
])

with tab1:

    camera_image = st.camera_input(
        "Take a picture of your plant leaf",
        key="plant_camera",
        resolution="720p"
    )

with tab2:

    uploaded_image = st.file_uploader(
        "Choose a plant image",
        type=["jpg", "jpeg", "png"],
        key="plant_upload"
    )


# SELECT IMAGE
image_source = (
    camera_image
    if camera_image is not None
    else uploaded_image
)


# IMAGE PREVIEW
if image_source is not None:

    image = Image.open(image_source).convert("RGB")

    st.divider()

    st.subheader("02 — Image Preview")

    col1, col2 = st.columns([1.2, 0.8])

    with col1:

        st.image(
            image,
            caption="Selected Plant Image",
            use_container_width=True
        )

    with col2:

        st.subheader("Image Information")

        st.metric("Width", f"{image.width} px")
        st.metric("Height", f"{image.height} px")

        st.write(
            "Source:",
            "Camera" if camera_image is not None
            else "Uploaded Image"
        )

        st.write("Format: RGB")

        analyze = st.button(
            "🔍 Analyze Plant",
            use_container_width=True
        )

    # AI ANALYSIS
    if analyze:

        try:

            with st.spinner("AI is analyzing your plant..."):

                model = load_ai()

                results = model(
                    image,
                    top_k=3
                )

            best = results[0]

            label = best["label"]
            confidence = float(best["score"])

            formatted_label = (
                label.replace("___", " - ")
                .replace("_", " ")
            )

            st.divider()

            st.subheader("03 — Detection Results")

            st.markdown(f"### {formatted_label}")

            st.write(
                f"Confidence: {confidence * 100:.2f}%"
            )

            st.progress(confidence)

            # HEALTH STATUS
            if confidence < 0.50:

                st.warning(
                    "The AI is uncertain about this prediction. "
                    "Try uploading a clearer image."
                )

            elif "healthy" in label.lower():

                st.success("Your plant appears healthy!")

            else:

                st.error("Possible plant disease detected!")

            # TOP 3 RESULTS
            st.divider()

            st.subheader("04 — Top 3 Predictions")

            for index, result in enumerate(results, 1):

                name = (
                    result["label"]
                    .replace("___", " - ")
                    .replace("_", " ")
                )

                score = float(result["score"])

                st.write(
                    f"**{index}. {name} — {score * 100:.2f}%**"
                )

                st.progress(score)

            # DISCLAIMER
            st.info(
                "AI predictions are estimates based on "
                "training data, not confirmed diagnoses. "
                "Consult an agricultural expert before "
                "making treatment decisions."
            )

        except Exception as e:

            st.error(f"Analysis failed: {str(e)}")

else:

    st.info(
        "Upload or capture a plant leaf image "
        "to start your analysis."
    )


# FOOTER
st.divider()

st.caption(
    "AI Plant Health Scanner | Powered by MobileNetV2"
)
