
import os
import io
import sys
import html
import textwrap
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
from PIL import Image

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

LOG_FILE = ROOT_DIR / "logs" / "predictions.log"
CSS_FILE = ROOT_DIR / "app" / "assets" / "style.css"

# =========================================================
# EXISTING BACKEND IMPORTS
# =========================================================

from src.predict import (
    get_device,
    load_class_mapping,
    load_model,
    get_inference_transform,
    predict_topk
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PlantCare AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# HTML RENDERING
# Uses Streamlit's native HTML renderer
# =========================================================

def render_html(content):

    content = textwrap.dedent(content).strip()

    st.html(content)


def safe_html(value):

    return html.escape(str(value))


# =========================================================
# LOAD CSS
# =========================================================

def load_css():

    if CSS_FILE.exists():

        with open(CSS_FILE, "r", encoding="utf-8") as file:
            css = file.read()

        render_html(
            f"<style>{css}</style>"
        )

    else:

        st.warning(
            f"CSS file not found: {CSS_FILE}"
        )


load_css()

# =========================================================
# MODEL LOADING
# =========================================================

def get_model_version(weights_path):

    return weights_path.stem


@st.cache_resource
def load_artifacts():

    weights_path = (
        ROOT_DIR
        / "artifacts"
        / "models"
        / "model_v1.pt"
    )

    class_map_path = (
        ROOT_DIR
        / "artifacts"
        / "reports"
        / "class_to_idx.json"
    )

    if not weights_path.exists():

        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    if not class_map_path.exists():

        raise FileNotFoundError(
            f"Class mapping not found: {class_map_path}"
        )

    device = get_device()

    class_to_idx, idx_to_class = load_class_mapping(
        str(class_map_path)
    )

    model = load_model(
        weights_path=str(weights_path),
        num_classes=len(class_to_idx),
        device=device
    )

    transform = get_inference_transform(
        img_size=224
    )

    model_version = get_model_version(
        weights_path
    )

    return (
        model,
        idx_to_class,
        transform,
        device,
        model_version
    )


# =========================================================
# PREDICTION HISTORY
# =========================================================

def read_prediction_history():

    columns = [
        "timestamp",
        "model_version",
        "image_name",
        "predicted_class",
        "confidence",
        "status"
    ]

    if not LOG_FILE.exists():

        return pd.DataFrame(columns=columns)

    try:

        df = pd.read_csv(
            LOG_FILE,
            sep=r"\s*\|\s*",
            engine="python",
            skipinitialspace=True
        )

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        for column in columns:

            if column not in df.columns:
                df[column] = None

        df = df[columns]

        df["confidence"] = pd.to_numeric(
            df["confidence"],
            errors="coerce"
        )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["timestamp", "confidence"]
        )

        return df

    except Exception as error:

        st.warning(
            f"Unable to read prediction history: {error}"
        )

        return pd.DataFrame(columns=columns)


def save_prediction(
    image_name,
    predicted_class,
    confidence
):

    os.makedirs(
        LOG_FILE.parent,
        exist_ok=True
    )

    status = (
        "LOW_CONFIDENCE"
        if confidence < 0.60
        else "OK"
    )

    if not LOG_FILE.exists():

        with open(
            LOG_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "timestamp | model_version | image_name | "
                "predicted_class | confidence | status\n"
            )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            f"{timestamp} | model_v1 | {image_name} | "
            f"{predicted_class} | {confidence:.4f} | "
            f"{status}\n"
        )


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def format_disease_name(name):

    return (
        str(name)
        .replace("___", " - ")
        .replace("_", " ")
    )


def page_heading(title, subtitle):

    render_html(
        f"""
        <div class="page-heading">
            <h1>{safe_html(title)}</h1>
            <p>{safe_html(subtitle)}</p>
        </div>
        """
    )


def glass_card(label, value, description):

    render_html(
        f"""
        <div class="glass-card">

            <div class="metric-label">
                {safe_html(label)}
            </div>

            <div class="metric-value">
                {safe_html(value)}
            </div>

            <div class="metric-description">
                {safe_html(description)}
            </div>

        </div>
        """
    )


def confidence_bar(probability):

    percentage = max(
        0,
        min(100, float(probability) * 100)
    )

    render_html(
        f"""
        <div class="confidence-track">
            <div class="confidence-fill"
                 style="width:{percentage:.2f}%">
            </div>
        </div>
        """
    )


# =========================================================
# SIDEBAR
# =========================================================

def render_sidebar():

    with st.sidebar:

        render_html(
            """
            <div class="brand-container">

                <div class="brand-icon">
                    PC
                </div>

                <div>
                    <div class="brand-name">
                        PlantCare AI
                    </div>

                    <div class="brand-caption">
                        INTELLIGENT PLANT HEALTH
                    </div>
                </div>

            </div>

            <div class="sidebar-divider"></div>

            <div class="sidebar-section">
                WORKSPACE
            </div>
            """
        )

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Disease Detection",
                "Prediction History"
            ],
            label_visibility="collapsed"
        )

        render_html(
            """
            <div class="sidebar-footer">
                <div class="sidebar-status"></div>
                <span>PlantCare AI is ready</span>
            </div>
            """
        )

    return page


# =========================================================
# OVERVIEW PAGE
# =========================================================

def overview_page():

    page_heading(
        "Dashboard Overview",
        "Monitor plant health predictions and detection activity."
    )

    df = read_prediction_history()

    total_predictions = len(df)
    healthy_predictions = 0
    disease_predictions = 0
    low_confidence = 0
    average_confidence = 0.0

    if not df.empty:

        healthy_predictions = (
            df["predicted_class"]
            .astype(str)
            .str.contains(
                "healthy",
                case=False,
                na=False
            )
            .sum()
        )

        disease_predictions = (
            total_predictions - healthy_predictions
        )

        low_confidence = (
            df["status"]
            .astype(str)
            .eq("LOW_CONFIDENCE")
            .sum()
        )

        average_confidence = (
            df["confidence"].mean() * 100
        )

    # METRIC CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        glass_card(
            "Total Predictions",
            total_predictions,
            "Images analysed"
        )

    with c2:

        glass_card(
            "Healthy Plants",
            healthy_predictions,
            "Healthy classifications"
        )

    with c3:

        glass_card(
            "Disease Predictions",
            disease_predictions,
            "Disease classifications"
        )

    with c4:

        glass_card(
            "Average Confidence",
            f"{average_confidence:.1f}%",
            f"{low_confidence} low-confidence results"
        )

    st.markdown(" ")

    # CUSTOM CHARTS

    left, right = st.columns(
        [1.35, 1],
        gap="medium"
    )

    # PREDICTION ACTIVITY

    with left:

        render_html(
            '<div class="section-title">Prediction Activity</div>'
        )

        if not df.empty:

            activity = df.copy()

            activity["date"] = (
                activity["timestamp"].dt.date
            )

            daily = (
                activity.groupby("date")
                .size()
                .tail(7)
            )

            max_count = max(
                int(daily.max()),
                1
            )

            bars = ""

            for date, count in daily.items():

                height = max(
                    8,
                    int((count / max_count) * 125)
                )

                bars += f"""
                <div class="activity-column">

                    <div class="activity-count">
                        {int(count)}
                    </div>

                    <div class="activity-bar-wrap">

                        <div class="activity-bar"
                             style="height:{height}px">
                        </div>

                    </div>

                    <div class="activity-date">
                        {date.strftime('%d %b')}
                    </div>

                </div>
                """

            render_html(
                f"""
                <div class="glass-panel chart-panel">
                    <div class="activity-chart">
                        {bars}
                    </div>
                </div>
                """
            )

        else:

            render_html(
                """
                <div class="glass-panel chart-empty">
                    No prediction activity yet.
                </div>
                """
            )

    # DISEASE DISTRIBUTION

    with right:

        render_html(
            '<div class="section-title">Disease Distribution</div>'
        )

        if not df.empty:

            disease_counts = (
                df["predicted_class"]
                .value_counts()
                .head(6)
            )

            max_count = max(
                int(disease_counts.max()),
                1
            )

            rows = ""

            for disease, count in disease_counts.items():

                percentage = (
                    count / max_count
                ) * 100

                rows += f"""
                <div class="distribution-row">

                    <div class="distribution-heading">

                        <span>
                            {safe_html(format_disease_name(disease))}
                        </span>

                        <strong>{int(count)}</strong>

                    </div>

                    <div class="distribution-track">

                        <div class="distribution-fill"
                             style="width:{percentage:.1f}%">
                        </div>

                    </div>

                </div>
                """

            render_html(
                f"""
                <div class="glass-panel distribution-panel">
                    {rows}
                </div>
                """
            )

        else:

            render_html(
                """
                <div class="glass-panel chart-empty">
                    No disease data yet.
                </div>
                """
            )

    # RECENT PREDICTIONS

    st.markdown(" ")

    render_html(
        '<div class="section-title">Recent Predictions</div>'
    )

    if not df.empty:

        recent = (
            df.sort_values(
                "timestamp",
                ascending=False
            )
            .head(5)
            .copy()
        )

        recent["predicted_class"] = (
            recent["predicted_class"]
            .apply(format_disease_name)
        )

        recent["confidence"] = (
            recent["confidence"] * 100
        ).round(2).astype(str) + "%"

        recent["timestamp"] = (
            recent["timestamp"]
            .dt.strftime("%d %b %Y, %I:%M %p")
        )

        recent = recent.rename(
            columns={
                "timestamp": "Date",
                "image_name": "Image",
                "predicted_class": "Prediction",
                "confidence": "Confidence"
            }
        )

        st.dataframe(
            recent[
                [
                    "Date",
                    "Image",
                    "Prediction",
                    "Confidence"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Your recent predictions will appear here."
        )


# =========================================================
# DISEASE DETECTION PAGE
# =========================================================

def detection_page(
    model,
    idx_to_class,
    transform,
    device
):

    page_heading(
        "Disease Detection",
        "Upload a plant leaf image to analyse its health condition."
    )

    left, right = st.columns(
        [1, 1],
        gap="large"
    )

    # IMAGE UPLOAD

    with left:

        render_html(
            '<div class="section-title">Upload Leaf Image</div>'
        )

        uploaded_file = st.file_uploader(
            "Choose a plant leaf image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of a plant leaf.",
            key="plant_image_uploader"
        )

        if uploaded_file is not None:

            image = Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        else:

            render_html(
                """
                <div class="glass-panel upload-placeholder">

                    <div class="upload-line"></div>

                    <h3>Upload a leaf image</h3>

                    <p>
                        Select a JPG, JPEG or PNG image
                        to begin plant disease analysis.
                    </p>

                </div>
                """
            )

    # ANALYSIS RESULTS

    with right:

        render_html(
            '<div class="section-title">Analysis Results</div>'
        )

        if uploaded_file is None:

            render_html(
                """
                <div class="glass-panel empty-result">

                    <div class="empty-line"></div>

                    <h3>Waiting for image</h3>

                    <p>
                        Upload a leaf image to view
                        its analysis results.
                    </p>

                </div>
                """
            )

        else:

            image_bytes = uploaded_file.getvalue()

            if st.button(
                "Analyse Plant Image",
                use_container_width=True,
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Analysing plant image..."
                    ):

                        image = Image.open(
                            io.BytesIO(image_bytes)
                        ).convert("RGB")

                        image_tensor = transform(
                            image
                        ).unsqueeze(0)

                        image_tensor = image_tensor.to(
                            device
                        )

                        predictions = predict_topk(
                            model=model,
                            image_tensor=image_tensor,
                            idx_to_class=idx_to_class,
                            device=device,
                            top_k=5
                        )

                        top_label, top_prob = predictions[0]

                        top_prob = float(top_prob)

                        save_prediction(
                            uploaded_file.name,
                            top_label,
                            top_prob
                        )

                        st.session_state["last_prediction"] = {
                            "label": top_label,
                            "confidence": top_prob,
                            "predictions": [
                                (label, float(probability))
                                for label, probability in predictions
                            ],
                            "image_name": uploaded_file.name,
                            "image_hash": hash(image_bytes)
                        }

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

            result = st.session_state.get(
                "last_prediction"
            )

            current_hash = hash(image_bytes)

            if (
                result is not None
                and result["image_hash"] == current_hash
            ):

                label = result["label"]

                confidence = result["confidence"]

                render_html(
                    """
                    <div class="result-success">
                        ANALYSIS COMPLETE
                    </div>
                    """
                )

                render_html(
                    f"""
                    <div class="prediction-result">

                        <div class="prediction-caption">
                            PREDICTED CONDITION
                        </div>

                        <h2>
                            {safe_html(format_disease_name(label))}
                        </h2>

                        <div class="confidence-value">
                            {confidence * 100:.2f}%
                        </div>

                        <div class="confidence-caption">
                            Prediction confidence
                        </div>

                    </div>
                    """
                )

                confidence_bar(confidence)

                if confidence < 0.60:

                    st.warning(
                        "Low-confidence prediction. "
                        "The model may be uncertain about this image."
                    )

                else:

                    st.success(
                        "Prediction completed successfully."
                    )

                render_html(
                    '<div class="section-title top-five-title">Top 5 Predictions</div>'
                )

                for prediction_label, probability in result["predictions"]:

                    render_html(
                        f"""
                        <div class="top-prediction">

                            <div class="top-prediction-heading">

                                <span>
                                    {safe_html(format_disease_name(prediction_label))}
                                </span>

                                <strong>
                                    {probability * 100:.2f}%
                                </strong>

                            </div>

                            <div class="confidence-track">

                                <div class="confidence-fill"
                                     style="width:{probability * 100:.2f}%">
                                </div>

                            </div>

                        </div>
                        """
                    )

            else:

                st.info(
                    "Click Analyse Plant Image to start the prediction."
                )


# =========================================================
# PREDICTION HISTORY PAGE
# =========================================================

def history_page():

    page_heading(
        "Prediction History",
        "Review previously analysed plant images and their results."
    )

    df = read_prediction_history()

    if df.empty:

        render_html(
            """
            <div class="glass-panel empty-history">

                <div class="empty-line"></div>

                <h3>No prediction history</h3>

                <p>
                    Your analysed images will appear here.
                </p>

            </div>
            """
        )

        return

    total_records = len(df)

    low_confidence_count = (
        df["status"]
        .astype(str)
        .eq("LOW_CONFIDENCE")
        .sum()
    )

    c1, c2 = st.columns(2)

    with c1:

        glass_card(
            "Total Records",
            total_records,
            "Saved predictions"
        )

    with c2:

        glass_card(
            "Low Confidence",
            low_confidence_count,
            "Predictions below 60%"
        )

    st.markdown(" ")

    search = st.text_input(
        "Search predictions",
        placeholder="Search by image name or disease..."
    )

    filtered = df.copy()

    if search:

        mask = (
            filtered["image_name"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
            |
            filtered["predicted_class"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        )

        filtered = filtered[mask]

    filtered = filtered.sort_values(
        "timestamp",
        ascending=False
    ).copy()

    display_df = filtered.copy()

    display_df["timestamp"] = (
        display_df["timestamp"]
        .dt.strftime("%d %b %Y, %I:%M %p")
    )

    display_df["predicted_class"] = (
        display_df["predicted_class"]
        .apply(format_disease_name)
    )

    display_df["confidence"] = (
        display_df["confidence"] * 100
    ).round(2).astype(str) + "%"

    display_df = display_df.rename(
        columns={
            "timestamp": "Date",
            "image_name": "Image",
            "predicted_class": "Prediction",
            "confidence": "Confidence",
            "status": "Status"
        }
    )

    st.dataframe(
        display_df[
            [
                "Date",
                "Image",
                "Prediction",
                "Confidence",
                "Status"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing {len(filtered)} of {total_records} records."
    )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    page = render_sidebar()

    try:

        (
            model,
            idx_to_class,
            transform,
            device,
            model_version
        ) = load_artifacts()

    except Exception as error:

        st.error(
            f"Unable to load prediction system: {error}"
        )

        st.stop()

    if page == "Overview":

        overview_page()

    elif page == "Disease Detection":

        detection_page(
            model,
            idx_to_class,
            transform,
            device
        )

    elif page == "Prediction History":

        history_page()


if __name__ == "__main__":
    main()
