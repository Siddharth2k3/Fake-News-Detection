
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from pathlib import Path
from lime.lime_text import LimeTextExplainer


# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

# Import our existing preprocessing function
sys.path.insert(0, str(BASE_DIR / "src"))

from preprocessing import clean_text


# Page configuration
st.set_page_config(
    page_title="Cross-Domain Fake News Detection",
    page_icon="🛡️",
    layout="wide"
)


CLASS_NAMES = ["Fake", "Genuine"]


# Load saved models
@st.cache_resource
def load_model(domain, approach):

    if domain == "liar" or approach == "Source Only":

        model = joblib.load(
            MODEL_DIR / "logistic_model.pkl"
        )

        vectorizer = joblib.load(
            MODEL_DIR / "tfidf_vectorizer.pkl"
        )

    elif approach == "Target Only":

        model = joblib.load(
            MODEL_DIR / f"{domain}_target_model.pkl"
        )

        vectorizer = joblib.load(
            MODEL_DIR / f"{domain}_target_vectorizer.pkl"
        )

    else:

        model = joblib.load(
            MODEL_DIR / f"{domain}_adapted_model.pkl"
        )

        vectorizer = joblib.load(
            MODEL_DIR / f"{domain}_adapted_vectorizer.pkl"
        )

    return model, vectorizer


# Predict class probabilities
def predict_probabilities(texts, model, vectorizer):

    cleaned = [
        clean_text(text)
        for text in texts
    ]

    features = vectorizer.transform(cleaned)

    return model.predict_proba(features)


# Load SHAP reference data
@st.cache_resource
def load_shap_explainer(domain, approach):

    model, vectorizer = load_model(
        domain, approach
    )

    source_train = pd.read_csv(
        DATA_DIR / "train_clean.csv"
    )

    if domain == "liar" or approach == "Source Only":

        train = source_train

    elif approach == "Target Only":

        train = pd.read_csv(
            DATA_DIR / f"{domain}_train.csv"
        )

    else:

        target_train = pd.read_csv(
            DATA_DIR / f"{domain}_train.csv"
        )

        train = pd.concat(
            [source_train, target_train],
            ignore_index=True
        )

    background = train.sample(
        n=min(100, len(train)),
        random_state=42
    )

    features = vectorizer.transform(
        background["clean_text"]
    )

    masker = shap.maskers.Independent(
        features
    )

    return shap.LinearExplainer(
        model,
        masker
    )


# Display explanation graph
def show_graph(data, title, xlabel):

    data = data.sort_values("Contribution")

    colors = [
        "seagreen" if value > 0 else "indianred"
        for value in data["Contribution"]
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        data["Feature"],
        data["Contribution"],
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# Generate LIME explanation
def generate_lime(text, model, vectorizer):

    explainer = LimeTextExplainer(
        class_names=CLASS_NAMES,
        random_state=42
    )

    explanation = explainer.explain_instance(
        text,
        lambda texts: predict_probabilities(
            texts, model, vectorizer
        ),
        labels=(1,),
        num_features=10,
        num_samples=2000
    )

    return pd.DataFrame(
        explanation.as_list(label=1),
        columns=["Feature", "Contribution"]
    )


# Generate SHAP explanation
def generate_shap(text, domain, approach):

    model, vectorizer = load_model(
        domain,
        approach
    )

    explainer = load_shap_explainer(
        domain,
        approach
    )

    features = vectorizer.transform(
        [clean_text(text)]
    )

    explanation = explainer(features)

    values = explanation.values[0]

    feature_names = (
        vectorizer.get_feature_names_out()
    )

    top_indices = np.argsort(
        np.abs(values)
    )[-10:]

    return pd.DataFrame({
        "Feature": feature_names[top_indices],
        "Contribution": values[top_indices],
        "Present_in_text": (
            features.toarray()[0][top_indices] != 0
        )
    })


# Display saved research tables
def show_results(filename):

    path = RESULT_DIR / filename

    if path.exists():

        data = pd.read_csv(path)

        st.dataframe(
            data.round(4),
            hide_index=True
        )

    else:

        st.warning(
            f"Results file not found: {filename}"
        )


# Display saved research images
def show_image(filename):

    path = RESULT_DIR / filename

    if path.exists():

        st.image(str(path))

    else:

        st.warning(
            f"Image not found: {filename}"
        )


# Sidebar navigation
st.sidebar.title("Fake News Detection")

st.sidebar.caption(
    "M.Tech AI/ML Project"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "News Detection",
        "Research Dashboard",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("Technologies Used")

st.sidebar.write("""
- Python
- TF-IDF
- Logistic Regression
- SVM
- Domain Adaptation
- LIME
- SHAP
- Streamlit
""")


# Main heading
st.title(
    "Cross-Domain Fake News Detection"
)

st.caption(
    "Using Explainable NLP and Domain Adaptation"
)

st.divider()


# ===================================
# PAGE 1: NEWS DETECTION
# ===================================

if page == "News Detection":

    st.subheader("Analyze News")

    col1, col2 = st.columns(2)

    with col1:

        selected_domain = st.selectbox(
            "Select news domain",
            [
                "LIAR - Political Statements",
                "PolitiFact - Political News",
                "GossipCop - Entertainment News"
            ]
        )

    domain_mapping = {
        "LIAR - Political Statements": "liar",
        "PolitiFact - Political News": "politifact",
        "GossipCop - Entertainment News": "gossipcop"
    }

    domain = domain_mapping[selected_domain]

    with col2:

        if domain == "liar":

            approach = st.selectbox(
                "Select model approach",
                ["Source Only"]
            )

        else:

            approach = st.selectbox(
                "Select model approach",
                [
                    "Domain Adapted",
                    "Target Only",
                    "Source Only"
                ]
            )

    text = st.text_area(
        "Enter news headline or statement",
        height=150,
        placeholder="Enter news text here..."
    )

    generate_explanations = st.checkbox(
        "Generate LIME and SHAP explanations",
        value=True
    )

    if st.button(
        "Analyze News",
        type="primary"
    ):

        if not clean_text(text):

            st.warning(
                "Please enter a valid news statement."
            )

        else:

            model, vectorizer = load_model(
                domain,
                approach
            )

            features = vectorizer.transform(
                [clean_text(text)]
            )

            if features.nnz == 0:

                st.warning(
                    "The entered text contains no recognized "
                    "features. A reliable prediction cannot "
                    "be generated."
                )

            else:

                prediction = int(
                    model.predict(features)[0]
                )

                probabilities = (
                    model.predict_proba(features)[0]
                )

                score = probabilities[prediction]

                st.divider()

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    if prediction == 0:

                        st.error(
                            "Prediction: Likely Fake"
                        )

                    else:

                        st.success(
                            "Prediction: Likely Genuine"
                        )

                with col2:

                    st.metric(
                        "Predicted Class Score",
                        f"{score * 100:.2f}%"
                    )

                st.write("Fake class probability")

                st.progress(
                    float(probabilities[0])
                )

                st.write(
                    f"{probabilities[0] * 100:.2f}%"
                )

                st.write("Genuine class probability")

                st.progress(
                    float(probabilities[1])
                )

                st.write(
                    f"{probabilities[1] * 100:.2f}%"
                )

                if score < 0.60:

                    st.warning(
                        "The model has a low classification "
                        "score. Interpret this result carefully."
                    )

                st.info(
                    "This is a machine-learning prediction, "
                    "not independent fact verification. "
                    "Model probabilities may not be calibrated."
                )

                # Explainable AI
                if generate_explanations:

                    st.divider()

                    st.subheader(
                        "Explainable AI Results"
                    )

                    st.caption(
                        "Red: toward Fake. "
                        "Green: toward Genuine."
                    )

                    with st.spinner(
                        "Generating explanations..."
                    ):

                        lime_data = generate_lime(
                            text,
                            model,
                            vectorizer
                        )

                        shap_data = generate_shap(
                            text,
                            domain,
                            approach
                        )

                    tab1, tab2 = st.tabs([
                        "LIME Explanation",
                        "SHAP Explanation"
                    ])

                    with tab1:

                        st.write(
                            "LIME identifies influential "
                            "words using text perturbations."
                        )

                        show_graph(
                            lime_data,
                            "LIME Feature Contributions",
                            "Contribution toward Genuine"
                        )

                        st.dataframe(
                            lime_data,
                            hide_index=True
                        )

                    with tab2:

                        st.write(
                            "SHAP measures feature contributions "
                            "relative to training reference data."
                        )

                        show_graph(
                            shap_data,
                            "SHAP Feature Contributions",
                            "Contribution to Genuine log-odds"
                        )

                        st.dataframe(
                            shap_data,
                            hide_index=True
                        )


# ===================================
# PAGE 2: RESEARCH DASHBOARD
# ===================================

elif page == "Research Dashboard":

    st.subheader("Experimental Results")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Baseline Models",
        "Cross-Domain Evaluation",
        "Domain Adaptation",
        "Explainability Results"
    ])

    with tab1:

        st.subheader(
            "Logistic Regression vs SVM"
        )

        show_results(
            "model_comparison.csv"
        )

        show_image(
            "model_comparison.png"
        )

        st.subheader(
            "Final LIAR Test Results"
        )

        show_results(
            "final_test_results.csv"
        )

        show_image(
            "final_confusion_matrix.png"
        )

    with tab2:

        st.subheader(
            "Cross-Domain Performance"
        )

        show_results(
            "cross_domain_results.csv"
        )

        show_image(
            "cross_domain_comparison.png"
        )

        st.subheader(
            "Majority-Class Baselines"
        )

        show_results(
            "majority_baselines.csv"
        )

        col1, col2 = st.columns(2)

        with col1:

            show_image(
                "politifact_cross_domain_cm.png"
            )

        with col2:

            show_image(
                "gossipcop_cross_domain_cm.png"
            )

    with tab3:

        st.subheader(
            "Before and After Domain Adaptation"
        )

        show_results(
            "domain_adaptation_results.csv"
        )

        show_image(
            "domain_adaptation_comparison.png"
        )

        show_image(
            "domain_adaptation_accuracy.png"
        )

        st.subheader(
            "Target Weight Selection"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write("PolitiFact")

            show_results(
                "politifact_weight_tuning.csv"
            )

        with col2:

            st.write("GossipCop")

            show_results(
                "gossipcop_weight_tuning.csv"
            )

        st.info(
            "Domain adaptation improved performance "
            "over the source-only models. However, "
            "target-only models achieved slightly "
            "higher Macro F1 on both target domains."
        )

    with tab4:

        st.subheader(
            "Saved LIME and SHAP Examples"
        )

        show_results(
            "explanations/explanation_summary.csv"
        )

        explain_domain = st.selectbox(
            "Select explanation domain",
            ["liar", "politifact", "gossipcop"]
        )

        explain_label = st.selectbox(
            "Select example label",
            ["fake", "genuine"]
        )

        prefix = (
            f"{explain_domain}_{explain_label}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write("LIME")

            show_image(
                f"explanations/{prefix}_lime.png"
            )

        with col2:

            st.write("SHAP")

            show_image(
                f"explanations/{prefix}_shap.png"
            )


# ===================================
# PAGE 3: ABOUT PROJECT
# ===================================

else:

    st.header("About This Project")

    st.markdown("""
    ### Project Title

    Cross-Domain Fake News Detection Using
    Explainable NLP and Domain Adaptation

    ### Project Objectives

    1. Develop machine-learning models for
       fake news classification.

    2. Perform NLP preprocessing and
       TF-IDF feature extraction.

    3. Compare Logistic Regression and SVM.

    4. Evaluate model generalization across
       different news domains.

    5. Implement supervised domain adaptation.

    6. Explain predictions using LIME and SHAP.

    7. Develop an interactive web application.

    ### Datasets

    - LIAR: Political statements
    - PolitiFact: Political news headlines
    - GossipCop: Entertainment news headlines

    ### Proposed Methodology

    Text Preprocessing → TF-IDF →
    Classification → Cross-Domain Evaluation →
    Domain Adaptation → Explainable AI

    ### Limitations

    - The system learns statistical text patterns.
    - It does not independently verify facts.
    - Domain adaptation requires labelled target data.
    - Models may learn dataset-specific biases.
    - Target-only models may outperform adapted models.
    - LIME and SHAP explain predictions, not truth.

    ### Future Scope

    - Transformer-based language models
    - External evidence retrieval
    - Multilingual fake news detection
    - Unsupervised domain adaptation
    - Explanation stability evaluation
    """)


# Footer
st.divider()

st.caption(
    "M.Tech AI/ML Research Project | "
    "Cross-Domain Fake News Detection"
)
