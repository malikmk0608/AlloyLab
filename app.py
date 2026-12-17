import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="AlloyLab",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

# -----------------------------------------
# LOAD TRAINED MODELS
# -----------------------------------------

@st.cache_resource
def load_models():

    composition_model = joblib.load(
        ROOT / "models/composition_model.pkl"
    )

    processing_model = joblib.load(
        ROOT / "models/processing_model.pkl"
    )

    features = joblib.load(
        ROOT / "models/features.pkl"
    )

    return composition_model, processing_model, features


composition_model, processing_model, features = load_models()

# -----------------------------------------
# DASHBOARD HEADER
# -----------------------------------------

st.title("AlloyLab")

st.caption(
    "Machine Learning-Based Prediction of "
    "Mechanical Properties of Steel Alloys"
)

st.divider()

predict_tab, insights_tab = st.tabs([
    "Predict Properties",
    "Model Insights"
])

# =========================================
# TAB 1: PREDICT PROPERTIES
# =========================================

with predict_tab:

    st.subheader("Chemical Composition")

    st.caption(
        "Enter element concentrations in wt.%. "
        "An example steel composition is pre-filled."
    )

    defaults = {
        "C": 0.205,
        "Mn": 0.55,
        "Si": 0.25,
        "Mo": 0.525,
        "S": 0.04,
        "P": 0.035
    }

    composition = {}

    main_elements = [
        "C", "Mn", "Si", "Cr",
        "Ni", "Mo", "S", "P"
    ]

    element_names = {
        "C": "Carbon",
        "Mn": "Manganese",
        "Si": "Silicon",
        "Cr": "Chromium",
        "Ni": "Nickel",
        "Mo": "Molybdenum",
        "S": "Sulphur",
        "P": "Phosphorus",
        "Al": "Aluminium",
        "Cu": "Copper",
        "N": "Nitrogen",
        "Ti": "Titanium",
        "Zr": "Zirconium",
        "V": "Vanadium",
        "Co": "Cobalt",
        "Nb": "Niobium",
        "B": "Boron"
    }

    # Main chemical composition inputs

    cols = st.columns(4)

    for i, element in enumerate(main_elements):

        composition[element] = cols[i % 4].number_input(
            f"{element_names[element]} ({element})",
            min_value=0.0,
            max_value=100.0,
            value=defaults.get(element, 0.0),
            step=0.01,
            format="%.4f"
        )

    # Additional chemical elements

    with st.expander("Additional alloying elements"):

        other_elements = [
            e for e in features
            if e not in main_elements and e != "Fe"
        ]

        cols = st.columns(4)

        for i, element in enumerate(other_elements):

            composition[element] = cols[i % 4].number_input(
                f"{element_names[element]} ({element})",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.001,
                format="%.4f"
            )

    # Automatic iron calculation

    composition["Fe"] = round(
        100 - sum(composition.values()), 6
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Calculated Iron Content (Fe)",
        f"{composition['Fe']:.4f} %"
    )

    col2.metric(
        "Total Alloying Elements",
        f"{100 - composition['Fe']:.4f} %"
    )

    invalid_composition = composition["Fe"] <= 0

    if invalid_composition:

        st.error(
            "Enter a valid steel composition "
            "with positive iron content."
        )

    st.divider()

    # -------------------------------------
    # PROCESSING CONDITION
    # -------------------------------------

    st.subheader("Processing Condition")

    encoder = processing_model.named_steps[
        "preprocessor"
    ].named_transformers_["processing"]

    processing_options = encoder.categories_[0].tolist()

    selected_processing = st.selectbox(
        "Select processing condition (optional)",
        ["Not specified"] + processing_options
    )

    st.caption(
        "Including processing information can improve "
        "the reliability of strength predictions."
    )

    # -------------------------------------
    # PREDICTION
    # -------------------------------------

    if st.button(
        "Predict Mechanical Properties",
        type="primary",
        disabled=invalid_composition
    ):

        input_data = pd.DataFrame(
            [composition],
            columns=features
        )

        # Check whether values exceed dataset ranges

        reference = pd.read_csv(
            ROOT / "cleaned_steel.csv"
        )

        outside_range = []

        for element in features:

            minimum = reference[element].min()
            maximum = reference[element].max()

            if not minimum - 0.000001 <= composition[element] <= maximum + 0.000001:

                outside_range.append(element)

        if outside_range:

            st.warning(
                "Some elements are outside the dataset's "
                "observed ranges: "
                + ", ".join(outside_range)
                + ". Predictions may be unreliable."
            )

        # Automatically select the appropriate model

        if selected_processing == "Not specified":

            prediction = composition_model.predict(
                input_data
            )[0]

            model_used = "Composition-only Extra Trees"

        else:

            input_data["Cluster label"] = selected_processing

            prediction = processing_model.predict(
                input_data
            )[0]

            model_used = "Processing-aware Extra Trees"

        ys, uts = prediction

        # ---------------------------------
        # DISPLAY RESULTS
        # ---------------------------------

        st.divider()

        st.subheader("Prediction Results")

        st.caption(f"Model used: {model_used}")

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.metric(
                    "Yield Strength (YS)",
                    f"{ys:.2f} MPa"
                )

        with col2:

            with st.container(border=True):

                st.metric(
                    "Ultimate Tensile Strength (UTS)",
                    f"{uts:.2f} MPa"
                )

        # ---------------------------------
        # DYNAMIC PREDICTION GRAPH
        # ---------------------------------

        fig, ax = plt.subplots(
            figsize=(8, 2.8)
        )

        fig.patch.set_facecolor("#F5F1E8")

        ax.set_facecolor("#F5F1E8")

        bars = ax.barh(
            ["Yield Strength", "Tensile Strength"],
            [ys, uts],
            color=["#294C43", "#B66A43"],
            height=0.45
        )

        ax.bar_label(
            bars,
            fmt="%.2f MPa",
            padding=8
        )

        ax.set_xlim(
            0, max(ys, uts) * 1.25
        )

        ax.invert_yaxis()

        ax.set_xlabel("Strength (MPa)")

        ax.set_title(
            "Predicted Mechanical Properties"
        )

        ax.spines[
            ["top", "right", "left"]
        ].set_visible(False)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Predictions are educational estimates for "
            "steel alloys and do not replace experimental "
            "mechanical testing."
        )


# =========================================
# TAB 2: MODEL INSIGHTS
# =========================================

with insights_tab:

    st.subheader("Model Performance")

    st.caption(
        "Evaluation results on unseen alloy compositions."
    )

    # Dataset statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Cleaned Records", "1,942")

    col2.metric("Chemical Features", "18")

    col3.metric("Training Records", "1,589")

    col4.metric("Testing Records", "353")

    st.divider()

    # Final model performance

    st.subheader("Processing-Aware Model")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("YS R²", "0.7404")

    col2.metric("UTS R²", "0.8070")

    col3.metric("YS MAE", "87.11 MPa")

    col4.metric("UTS MAE", "84.37 MPa")

    # Model comparison table

    st.subheader("Evaluation Summary")

    results = pd.DataFrame({
        "Metric": [
            "YS — R²",
            "UTS — R²",
            "YS — MAE (MPa)",
            "UTS — MAE (MPa)",
            "YS — RMSE (MPa)",
            "UTS — RMSE (MPa)"
        ],

        "Composition Only": [
            0.5968,
            0.6503,
            118.60,
            128.03,
            163.95,
            180.31
        ],

        "With Processing": [
            0.7404,
            0.8070,
            87.11,
            84.37,
            131.54,
            133.96
        ]
    })

    st.dataframe(
        results,
        hide_index=True
    )

    st.caption(
        "Higher R² and lower MAE/RMSE indicate "
        "better predictive performance."
    )

    st.divider()

    # Model comparison graph

    st.subheader("Machine Learning Model Comparison")

    st.image(
        str(ROOT / "model_comparison.png")
    )

    st.caption(
        "Extra Trees with processing information "
        "achieved the lowest cross-validation error."
    )

    st.divider()

    # Prediction evaluation

    st.subheader("Actual vs Predicted Strength")

    st.image(
        str(ROOT / "actual_vs_predicted.png")
    )

    st.caption(
        "Predictions closer to the diagonal line "
        "represent smaller prediction errors. "
        "Extremely high-strength samples are harder to predict."
    )

    st.divider()

    # Feature importance

    st.subheader("Feature Importance Analysis")

    st.image(
        str(ROOT / "feature_importance.png")
    )

    st.caption(
        "Processing condition and carbon content "
        "were the most important predictive features "
        "in our trained model."
    )

    st.divider()

    # Exploratory data analysis

    with st.expander("Exploratory Data Analysis"):

        st.subheader("Strength Distributions")

        st.image(
            str(ROOT / "strength_distribution.png")
        )

        st.subheader("Correlation Heatmap")

        st.image(
            str(ROOT / "correlation_heatmap.png")
        )

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "AlloyLab | RV College of Engineering | "
    "Materials Science Experiential Learning Project"
)