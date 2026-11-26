import numpy as np
import streamlit as st
import joblib
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from predictor import predict_failure
# PAGE CONFIGURATION
st.set_page_config(
    page_title="Chain Reaction",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# LOAD MODEL AND METADATA
@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "chain_reaction_model.joblib"
    )


@st.cache_data
def load_metadata():
    with open(
        BASE_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


model = load_model()
metadata = load_metadata()
threshold = float(metadata["threshold"])


# CUSTOM STYLING
st.markdown("""
<style>

.block-container {
    max-width: 1400px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

.hero {
    background: radial-gradient(
        ellipse at top right,
        #392610 0%,
        #191C21 45%,
        #101215 100%
    );
    border: 1px solid #393126;
    border-radius: 18px;
    padding: clamp(24px, 5vw, 60px);
    margin-bottom: 30px;
}

.hero-label {
    color: #F59E0B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 4px;
}

.hero-title {
    color: #F5F5F5;
    font-size: clamp(32px, 5vw, 58px);
    font-weight: 800;
    line-height: 1.15;
    margin-top: 20px;
    margin-bottom: 20px;
}

.hero-description {
    color: #B0B5BE;
    font-size: 17px;
    line-height: 1.8;
    max-width: 750px;
}

.brand {
    color: #F59E0B;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: 2px;
}

.tagline {
    color: #9299A3;
    font-size: 12px;
    letter-spacing: 2px;
    margin-top: 8px;
}

.section-label {
    color: #F59E0B;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 600;
}

.stButton > button {
    border-radius: 8px;
    min-height: 45px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# NAVIGATION
if "page" not in st.session_state:
    st.session_state.page = "Home"


def navigate(destination):
    st.session_state.page = destination


with st.sidebar:

    st.markdown("""
        <div class="brand">CHAIN REACTION</div>
        <div class="tagline">
            PREDICT. PRIORITIZE. PREVENT.
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.radio(
        "Navigation",
        [
            "Home",
            "Failure Prediction",
            "Maintenance Prioritization",
            "Model Analytics",
            "Explainability",
            "About"
        ],
        key="page",
        label_visibility="collapsed"
    )

    st.divider()

    st.success("Model Online")
    st.caption("Engineered Random Forest")
    st.caption("Industrial Intelligence System")
    st.caption("Research Prototype | v1.0")


page = st.session_state.page


# HOME PAGE
if page == "Home":

  
    st.html("""
<div class="hero">
    <div class="hero-label">
        INDUSTRIAL INTELLIGENCE SYSTEM
    </div>
    <div class="hero-title">
        Failure is not always<br>
        <span style="color:#F59E0B;">inevitable.</span>
    </div>
    <div class="hero-description">
        Chain Reaction transforms machine operating
        conditions into actionable risk insights.
        Identify potential failures, prioritize critical
        inspections and understand the intelligence
        behind every prediction.
    </div>
</div>
""")

    col1, col2 = st.columns(2)

    with col1:
        st.button(
            "Analyze Equipment",
            type="primary",
            use_container_width=True,
            on_click=navigate,
            args=("Failure Prediction",)
        )

    with col2:
        st.button(
            "Prioritize Inspections",
            use_container_width=True,
            on_click=navigate,
            args=("Maintenance Prioritization",)
        )

    st.write("")

    st.markdown(
        '<div class="section-label">OPERATIONS CENTER</div>',
        unsafe_allow_html=True
    )

    st.subheader("Intelligence at your fingertips")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 01 / Failure Prediction")

            st.write(
                "Analyze individual machine operating "
                "conditions and identify potential failure risk."
            )

            st.button(
                "Start Analysis",
                key="prediction_card",
                use_container_width=True,
                on_click=navigate,
                args=("Failure Prediction",)
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 02 / Maintenance Prioritization")

            st.write(
                "Rank operating observations by risk "
                "and allocate limited inspection resources."
            )

            st.button(
                "Open Prioritization",
                key="priority_card",
                use_container_width=True,
                on_click=navigate,
                args=("Maintenance Prioritization",)
            )

    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            st.markdown("### 03 / Model Analytics")

            st.write(
                "Explore experimental results, model "
                "performance and robustness analysis."
            )

            st.button(
                "Explore Analytics",
                key="analytics_card",
                use_container_width=True,
                on_click=navigate,
                args=("Model Analytics",)
            )

    with col4:
        with st.container(border=True):
            st.markdown("### 04 / Explainability")

            st.write(
                "Understand the operating features "
                "that influence failure risk predictions."
            )

            st.button(
                "Explore Intelligence",
                key="explainability_card",
                use_container_width=True,
                on_click=navigate,
                args=("Explainability",)
            )

    st.divider()

    st.caption(
        "CHAIN REACTION | AI4I 2020 | "
        "Explainable Machine Learning"
    )

    st.caption(
        "Research prototype trained on synthetic data. "
        "Not validated for real-world industrial safety decisions."
    )


# FAILURE PREDICTION

# FAILURE PREDICTION
elif page == "Failure Prediction":

    st.markdown(
        '<div class="section-label">'
        '01 / EQUIPMENT INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Failure Prediction")

    st.write(
        "Analyze machine operating conditions "
        "and identify potential failure risk."
    )

    threshold = float(metadata["threshold"])

    with st.container(border=True):

        st.subheader("Operating Parameters")

        with st.form("prediction_form"):

            product_type = st.selectbox(
                "Product Type",
                ["L", "M", "H"],
                index=1,
                format_func=lambda x: {
                    "L": "Low (L)",
                    "M": "Medium (M)",
                    "H": "High (H)"
                }[x]
            )

            col1, col2 = st.columns(2)

            with col1:

                air_temperature = st.number_input(
                    "Air Temperature (K)",
                    min_value=0.1,
                    value=300.0,
                    step=0.1
                )

                rotational_speed = st.number_input(
                    "Rotational Speed (rpm)",
                    min_value=0,
                    value=1500,
                    step=1
                )

                tool_wear = st.number_input(
                    "Tool Wear (min)",
                    min_value=0,
                    value=100,
                    step=1
                )

            with col2:

                process_temperature = st.number_input(
                    "Process Temperature (K)",
                    min_value=0.1,
                    value=310.0,
                    step=0.1
                )

                torque = st.number_input(
                    "Torque (Nm)",
                    min_value=0.0,
                    value=40.0,
                    step=0.1
                )

            submitted = st.form_submit_button(
                "Analyze Failure Risk",
                type="primary",
                use_container_width=True
            )

    if submitted:

        sample = pd.DataFrame({
            "Type": [product_type],
            "Air temperature [K]": [air_temperature],
            "Process temperature [K]": [process_temperature],
            "Rotational speed [rpm]": [rotational_speed],
            "Torque [Nm]": [torque],
            "Tool wear [min]": [tool_wear]
        })

        with st.spinner("Analyzing operating conditions..."):

            risk_scores, engineered_data = predict_failure(
                model,
                sample
            )

            risk_score = float(risk_scores[0])

        st.divider()

        st.subheader("Risk Assessment")

        result_col, gauge_col = st.columns([1, 1])

        with result_col:

            st.metric(
                "Failure Risk Score",
                f"{risk_score * 100:.2f}%"
            )

            st.metric(
                "Classification Threshold",
                f"{threshold * 100:.0f}%"
            )

            if risk_score >= threshold:

                st.error("FAILURE ALERT")

                st.write(
                    "The model has identified an elevated "
                    "failure risk. Prioritize this observation "
                    "for inspection."
                )

            else:

                st.success("BELOW ALERT THRESHOLD")

                st.write(
                    "The current risk score is below "
                    "the selected alert threshold. "
                    "Continue routine monitoring."
                )

        with gauge_col:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score * 100,

                number={
                    "suffix": "%",
                    "font": {"size": 42}
                },

                gauge={
                    "axis": {"range": [0, 100]},

                    "bar": {
                        "color": "#F59E0B",
                        "thickness": 0.25
                    },

                    "bgcolor": "#191C21",

                    "steps": [
                        {
                            "range": [0, threshold * 100],
                            "color": "#164E3B"
                        },
                        {
                            "range": [threshold * 100, 100],
                            "color": "#632626"
                        }
                    ],

                    "threshold": {
                        "line": {
                            "color": "#FFFFFF",
                            "width": 4
                        },
                        "thickness": 0.8,
                        "value": threshold * 100
                    }
                }
            ))

            fig.update_layout(
                height=280,
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E8E8E8"},
                margin=dict(
                    l=30, r=30, t=30, b=20
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        st.divider()

        st.subheader("Derived Engineering Parameters")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Temperature Difference",
            f"{engineered_data['Temperature Difference [K]'].iloc[0]:.2f} K"
        )

        col2.metric(
            "Mechanical Power",
            f"{engineered_data['Mechanical Power [W]'].iloc[0] / 1000:.2f} kW"
        )

        col3.metric(
            "Wear-Torque Interaction",
            f"{engineered_data['Wear Torque Interaction'].iloc[0]:,.1f}"
        )

        with st.expander("View Complete Model Input"):

            st.dataframe(
                engineered_data,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Risk scores are model outputs, not calibrated "
            "failure probabilities. This research prototype "
            "was trained on synthetic data and is not "
            "validated for industrial safety decisions."
        )



# MAINTENANCE PRIORITIZATION
elif page == "Maintenance Prioritization":

    import math
    import plotly.express as px

    st.title("Maintenance Prioritization")

    st.write(
        "Identify high-risk operating observations "
        "and allocate limited inspection resources."
    )

    st.caption(
        "BATCH RISK ANALYSIS / INSPECTION PLANNING"
    )

    st.divider()

    required_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    st.subheader("Upload Operating Data")

    st.write(
        "Upload a CSV file containing machine "
        "operating conditions."
    )

    template = pd.DataFrame({
        "Type": ["M", "L", "H"],
        "Air temperature [K]": [302, 304, 298],
        "Process temperature [K]": [310.9, 312, 309],
        "Rotational speed [rpm]": [1456, 1300, 1600],
        "Torque [Nm]": [47.2, 65, 35],
        "Tool wear [min]": [54, 220, 40]
    })

    st.download_button(
        "Download Sample CSV",
        data=template.to_csv(index=False),
        file_name="sample_machine_data.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload machine observations",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in required_columns
                if col not in data.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )
                st.stop()

            if data.empty:
                st.error("The uploaded CSV is empty.")
                st.stop()

            batch = data[required_columns].copy()

            batch["Type"] = (
                batch["Type"].astype(str)
                .str.strip().str.upper()
            )

            if not batch["Type"].isin(
                ["L", "M", "H"]
            ).all():
                st.error("Type must be L, M or H.")
                st.stop()

            for col in required_columns[1:]:
                batch[col] = pd.to_numeric(
                    batch[col], errors="coerce"
                )

            if not np.isfinite(
                batch[required_columns[1:]].to_numpy()
            ).all():
                st.error(
                    "Invalid or missing numerical values."
                )
                st.stop()

            if (
                (batch[required_columns[1:]] < 0)
                .any().any()
                or (batch["Rotational speed [rpm]"] == 0).any()
                or (batch["Air temperature [K]"] == 0).any()
                or (batch["Process temperature [K]"] == 0).any()
            ):
                st.error("Invalid operating conditions.")
                st.stop()

            st.success(
                f"{len(batch):,} observations loaded."
            )

            with st.expander("Preview uploaded data"):
                st.dataframe(
                    batch.head(10),
                    use_container_width=True
                )

            # Feature engineering

            batch["Temperature Difference [K]"] = (
                batch["Process temperature [K]"]
                - batch["Air temperature [K]"]
            )

            batch["Mechanical Power [W]"] = (
                batch["Torque [Nm]"]
                * batch["Rotational speed [rpm]"]
                * 2 * np.pi / 60
            )

            batch["Wear Torque Interaction"] = (
                batch["Tool wear [min]"]
                * batch["Torque [Nm]"]
            )

            # Generate risk scores

            risk_scores = model.predict_proba(batch)[:, 1]

            results = data[required_columns].copy()

            results.insert(
                0,
                "Observation ID",
                data["UDI"].values
                if "UDI" in data.columns
                else np.arange(1, len(data) + 1)
            )

            results["Risk Score"] = risk_scores

            results["Risk Score (%)"] = (
                risk_scores * 100
            ).round(2)

            results["Prediction"] = np.where(
                risk_scores >= threshold,
                "Failure Alert",
                "Below Alert Threshold"
            )

            results = results.sort_values(
                "Risk Score",
                ascending=False,
                kind="stable"
            ).reset_index(drop=True)

            results.insert(
                0,
                "Priority Rank",
                np.arange(1, len(results) + 1)
            )

            st.divider()

            st.subheader("Inspection Budget")

            budget = st.slider(
                "Percentage of observations to inspect",
                min_value=1,
                max_value=100,
                value=5,
                step=1
            )

            inspection_count = max(
                1,
                math.ceil(len(results) * budget / 100)
            )

            results["Inspection Decision"] = np.where(
                results["Priority Rank"] <= inspection_count,
                "Prioritize Inspection",
                "Not Selected"
            )

            alerts = int(
                (results["Risk Score"] >= threshold).sum()
            )

            st.divider()

            st.subheader("Risk Analysis Summary")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Observations",
                f"{len(results):,}"
            )

            c2.metric(
                "Failure Alerts",
                f"{alerts:,}"
            )

            c3.metric(
                "Selected Inspections",
                f"{inspection_count:,}"
            )

            c4.metric(
                "Highest Risk Score",
                f"{results['Risk Score (%)'].max():.1f}%"
            )

            # Risk distribution

            st.subheader("Risk Score Distribution")

            fig = px.histogram(
                results,
                x="Risk Score (%)",
                nbins=20,
                color_discrete_sequence=["#F59E0B"],
                template="plotly_dark"
            )

            fig.add_vline(
                x=threshold * 100,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text="Alert Threshold"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Failure Risk Score (%)",
                yaxis_title="Number of Observations"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Ranked inspection list

            st.subheader("Prioritized Inspection List")

            selected = results.head(inspection_count)

            st.dataframe(
                selected[[
                    "Priority Rank",
                    "Observation ID",
                    "Risk Score (%)",
                    "Prediction",
                    "Inspection Decision"
                ]],
                use_container_width=True,
                hide_index=True
            )

            with st.expander("View Complete Risk Ranking"):
                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

            st.download_button(
                "Download Prioritized Inspection List",
                data=selected.to_csv(index=False),
                file_name="prioritized_inspections.csv",
                mime="text/csv",
                type="primary"
            )

            st.download_button(
                "Download Complete Risk Ranking",
                data=results.to_csv(index=False),
                file_name="complete_risk_ranking.csv",
                mime="text/csv"
            )

            st.caption(
                "Inspection priorities are based on model "
                "risk scores, not confirmed failures. "
                "This system is a research prototype "
                "trained on synthetic industrial data."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

# MODEL ANALYTICS
elif page == "Model Analytics":

    st.title("Model Analytics")

    st.write(
        "Explore model performance, experimental results "
        "and robustness evaluation."
    )

    st.caption("RESEARCH / EXPERIMENTAL EVALUATION")

    st.divider()

    results = metadata["test_results"]

    st.subheader("Classification Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{results['Accuracy']:.2%}")
    c2.metric("Precision", f"{results['Precision']:.2%}")
    c3.metric("Recall", f"{results['Recall']:.2%}")

    c4, c5, c6 = st.columns(3)

    c4.metric("F1-score", f"{results['F1-score']:.2%}")
    c5.metric(
        "Average Precision",
        f"{results['Average Precision']:.2%}"
    )
    c6.metric("ROC-AUC", f"{results['ROC-AUC']:.4f}")

    st.caption(
        "Evaluation on 2,000 held-out stratified test observations."
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Evaluation",
        "Experimental Analysis",
        "Maintenance Intelligence",
        "Robustness"
    ])

    with tab1:

        st.subheader("Model Comparison")

        st.image(
            "assets/model_comparison.png",
            use_container_width=True
        )

        st.write(
            "Multiple classification models were evaluated "
            "to identify a suitable approach for failure "
            "risk prediction."
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Confusion Matrix")

            st.image(
                "assets/final_confusion_matrix.png",
                use_container_width=True
            )

        with col2:

            st.subheader("Precision-Recall Curve")

            st.image(
                "assets/precision_recall_curve.png",
                use_container_width=True
            )

        tn, fp = metadata["confusion_matrix"][0]
        fn, tp = metadata["confusion_matrix"][1]

        a, b, c, d = st.columns(4)

        a.metric("True Negatives", tn)
        b.metric("True Positives", tp)
        c.metric("False Positives", fp)
        d.metric("False Negatives", fn)

    with tab2:

        st.subheader("Feature Engineering Ablation")

        st.image(
            "assets/ablation_study.png",
            use_container_width=True
        )

        st.write(
            "The ablation study examines the contribution "
            "of engineered features to model performance."
        )

        st.divider()

        st.subheader("Classification Threshold Analysis")

        st.image(
            "assets/engineered_threshold_analysis.png",
            use_container_width=True
        )

        st.metric(
            "Selected Classification Threshold",
            f"{metadata['threshold']:.0%}"
        )

        st.write(
            "Threshold analysis evaluates the trade-off "
            "between precision and recall."
        )

    with tab3:

        st.subheader("Risk-Based Inspection Effectiveness")

        maintenance_df = pd.DataFrame(
            metadata["maintenance_prioritization"]
        )

        first_budget = maintenance_df.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Inspection Budget",
            f"{first_budget['Inspection Budget (%)']:.0f}%"
        )

        b.metric(
            "Failure Capture Rate",
            f"{first_budget['Capture Rate (%)']:.2f}%"
        )

        c.metric(
            "Inspection Lift",
            f"{first_budget['Lift']:.2f}x"
        )

        st.image(
            "assets/maintenance_prioritization.png",
            use_container_width=True
        )

        st.dataframe(
            maintenance_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.write(
            "Risk-based prioritization captured 58 of the "
            "68 failure observations by selecting only "
            "100 of the 2,000 test observations."
        )

        st.caption(
            "Random inspection results represent expected "
            "failure counts, not observed random trials."
        )

    with tab4:

        st.subheader("Ordered Split Robustness Analysis")

        st.image(
            "assets/robustness_analysis.png",
            use_container_width=True
        )

        robustness_df = pd.DataFrame({
            "Random Stratified Split":
                metadata["test_results"],
            "Ordered Split":
                metadata["robustness_results"]
        })

        robustness_df["Difference"] = (
            robustness_df["Ordered Split"]
            - robustness_df["Random Stratified Split"]
        )

        st.dataframe(
            robustness_df.round(4),
            use_container_width=True
        )

        st.warning(
            "Performance decreases in several metrics under "
            "the ordered split. This highlights sensitivity "
            "to the evaluation strategy and the need for "
            "further real-world validation."
        )

# EXPLAINABILITY
elif page == "Explainability":

    st.title("Model Explainability")

    st.write(
        "Understand which operating conditions contribute "
        "most to the model's failure risk predictions."
    )

    st.caption("INTERPRETABLE MACHINE LEARNING")

    st.divider()

    permutation_df = pd.DataFrame(
        metadata["permutation_importance"]
    )

    importance_df = pd.DataFrame(
        metadata["feature_importance"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Features", 6)
    c2.metric("Engineered Features", 3)
    c3.metric("Decision Trees", metadata["n_estimators"])

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "Permutation Importance",
        "Random Forest Importance",
        "Engineering Features"
    ])

    with tab1:

        st.subheader("Permutation Feature Importance")

        st.write(
            "Measures how much model performance decreases "
            "when an input feature is randomly shuffled."
        )

        st.image(
            "assets/permutation_importance.png",
            use_container_width=True
        )

        st.dataframe(
            permutation_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Key Observations")

        st.markdown("""
- Torque has the highest permutation importance.
- Rotational speed is the second most influential input.
- Air temperature and tool wear also contribute substantially.
- Product type has the lowest measured importance.
        """)

    with tab2:

        st.subheader("Random Forest Feature Importance")

        st.write(
            "Measures the contribution of features to "
            "impurity reduction across the decision trees."
        )

        st.image(
            "assets/feature_importance.png",
            use_container_width=True
        )

        st.dataframe(
            importance_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Key Observations")

        st.markdown("""
- Rotational speed has the highest impurity-based importance.
- Torque and mechanical power are major contributors.
- Engineered features provide additional representations of operating conditions.
        """)

    with tab3:

        st.subheader("Domain-Informed Feature Engineering")

        with st.container(border=True):

            st.markdown("### 01 / Temperature Difference")

            st.latex(
                r"\Delta T = T_{process} - T_{air}"
            )

            st.write(
                "Represents the difference between process "
                "temperature and surrounding air temperature."
            )

        with st.container(border=True):

            st.markdown("### 02 / Mechanical Power")

            st.latex(
                r"P = \tau \times \frac{2\pi N}{60}"
            )

            st.write(
                "Combines rotational speed and torque to "
                "estimate mechanical power in watts."
            )

        with st.container(border=True):

            st.markdown("### 03 / Wear-Torque Interaction")

            st.latex(
                r"I_{WT} = W \times \tau"
            )

            st.write(
                "Represents the interaction between tool "
                "wear and applied torque."
            )

    st.divider()

    st.info(
        "Feature importance describes global model behavior. "
        "It does not establish causation or explain the exact "
        "reason behind an individual prediction. Correlated "
        "features can also influence importance estimates."
    )
elif page == "About":

    st.title("About Chain Reaction")

    st.caption("PREDICT. PRIORITIZE. PREVENT.")

    st.divider()

    st.subheader("Project Overview")

    st.write(
        "Chain Reaction is an explainable machine failure "
        "prediction and risk-based maintenance prioritization "
        "system designed to explore how machine learning "
        "can support industrial inspection decisions."
    )

    st.subheader("Research Objective")

    st.write(
        "To investigate whether machine learning-based risk "
        "ranking can identify failure observations more "
        "effectively than random inspection under limited "
        "maintenance resources."
    )

    st.divider()

    st.subheader("Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Observations",
        f"{metadata['training_samples'] + metadata['testing_samples']:,}"
    )

    c2.metric(
        "Training Observations",
        f"{metadata['training_samples']:,}"
    )

    c3.metric(
        "Testing Observations",
        f"{metadata['testing_samples']:,}"
    )

    st.write(
        "AI4I 2020 Predictive Maintenance Dataset, "
        "UCI Machine Learning Repository."
    )

    st.markdown(
        "[View Original Dataset]"
        "(https://archive.ics.uci.edu/dataset/601/ai4i)"
    )

    st.caption("Dataset license: CC BY 4.0")

    st.divider()

    st.subheader("System Architecture")

    st.code(
        "Machine Operating Data\n"
        "        |\n"
        "        v\n"
        "Data Validation\n"
        "        |\n"
        "        v\n"
        "Feature Engineering\n"
        "        |\n"
        "        v\n"
        "Random Forest Classifier\n"
        "        |\n"
        "        v\n"
        "Failure Risk Score\n"
        "        |\n"
        "        v\n"
        "Risk-Based Inspection Ranking",
        language="text"
    )

    st.divider()

    st.subheader("Technology Stack")

    a, b = st.columns(2)

    with a:

        st.markdown("""
**Data Science and Machine Learning**

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
        """)

    with b:

        st.markdown("""
**Application Development**

- Streamlit
- Plotly
- Joblib
- JSON
- Google Colab
- Visual Studio Code
        """)

    st.divider()

    st.subheader("Research Limitations")

    st.markdown("""
- The dataset is synthetic and does not represent validated industrial deployment.
- Risk scores are not necessarily calibrated failure probabilities.
- The system classifies risk under observed operating conditions rather than predicting the exact time of future failure.
- Inspection effectiveness is evaluated through simulation.
- Further validation using real industrial data is required.
- The application is a research prototype, not a replacement for engineering safety procedures.
    """)

    st.divider()

    st.subheader("Academic Information")

    st.markdown("""
**Course:** Essentials of Data Science (CS5113)

**Programme:** M.Tech in Artificial Intelligence and Data Science

**Institution:** Mahindra University

**Project:** Chain Reaction

**Version:** 1.0 — Research Prototype
    """)

    st.caption(
        "CHAIN REACTION | Industrial Intelligence System"
    )