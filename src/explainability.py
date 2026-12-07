
import pandas as pd
import numpy as np
import joblib
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from lime.lime_text import LimeTextExplainer
from preprocessing import clean_text


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

EXPLAIN_DIR = RESULT_DIR / "explanations"

EXPLAIN_DIR.mkdir(
    parents=True,
    exist_ok=True
)


CLASS_NAMES = ["Fake", "Genuine"]


# Load model, vectorizer and datasets
def load_resources(domain):

    source_train = pd.read_csv(
        DATA_DIR / "train_clean.csv"
    )

    if domain == "liar":

        model = joblib.load(
            MODEL_DIR / "logistic_model.pkl"
        )

        vectorizer = joblib.load(
            MODEL_DIR / "tfidf_vectorizer.pkl"
        )

        train = source_train

        test = pd.read_csv(
            DATA_DIR / "test_clean.csv"
        )

    else:

        model = joblib.load(
            MODEL_DIR / f"{domain}_adapted_model.pkl"
        )

        vectorizer = joblib.load(
            MODEL_DIR / f"{domain}_adapted_vectorizer.pkl"
        )

        target_train = pd.read_csv(
            DATA_DIR / f"{domain}_train.csv"
        )

        train = pd.concat(
            [source_train, target_train],
            ignore_index=True
        )

        test = pd.read_csv(
            DATA_DIR / f"{domain}_test.csv"
        )

    return model, vectorizer, train, test


# Generate class probabilities
def predict_probabilities(texts, model, vectorizer):

    cleaned = [
        clean_text(text)
        for text in texts
    ]

    features = vectorizer.transform(cleaned)

    return model.predict_proba(features)


# Generate contribution graph
def save_graph(data, title, filename, xlabel):

    data = data.sort_values("Contribution")

    colors = [
        "seagreen" if value > 0 else "indianred"
        for value in data["Contribution"]
    ]

    plt.figure(figsize=(9, 5))

    plt.barh(
        data["Feature"],
        data["Contribution"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()

    plt.savefig(
        EXPLAIN_DIR / filename,
        dpi=300
    )

    plt.close()


# Generate LIME explanation
def explain_lime(text, model, vectorizer, prefix):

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

    # Save interactive HTML explanation
    explanation.save_to_file(
        str(EXPLAIN_DIR / f"{prefix}_lime.html"),
        labels=[1]
    )

    # Extract feature contributions
    lime_data = pd.DataFrame(
        explanation.as_list(label=1),
        columns=["Feature", "Contribution"]
    )

    # Save explanation as CSV
    lime_data.to_csv(
        EXPLAIN_DIR / f"{prefix}_lime.csv",
        index=False
    )

    # Save explanation graph
    save_graph(
        lime_data,
        f"LIME Explanation - {prefix}",
        f"{prefix}_lime.png",
        "Local contribution toward Genuine"
    )

    print("LIME explanation saved!")

    return lime_data


# Generate SHAP explanation
def explain_shap(
    text, model, vectorizer, explainer, prefix
):

    # Convert text into TF-IDF features
    features = vectorizer.transform(
        [clean_text(text)]
    )

    # Calculate SHAP values
    explanation = explainer(features)

    values = explanation.values[0]

    feature_names = (
        vectorizer.get_feature_names_out()
    )

    # Identify top 10 influential features
    top_indices = np.argsort(
        np.abs(values)
    )[-10:]

    shap_data = pd.DataFrame({
        "Feature": feature_names[top_indices],
        "Contribution": values[top_indices],
        "Present_in_text": (
            features.toarray()[0][top_indices] != 0
        )
    })

    # Save SHAP contributions
    shap_data.to_csv(
        EXPLAIN_DIR / f"{prefix}_shap.csv",
        index=False
    )

    # Save SHAP graph
    save_graph(
        shap_data,
        f"SHAP Explanation - {prefix}",
        f"{prefix}_shap.png",
        "Contribution to Genuine log-odds"
    )

    print("SHAP explanation saved!")

    return shap_data


# Explain predictions for a domain
def explain_domain(domain):

    print("\n================================")
    print("Explaining domain:", domain)
    print("================================")

    model, vectorizer, train, test = (
        load_resources(domain)
    )

    # Prepare SHAP reference data
    background = train.sample(
        n=min(100, len(train)),
        random_state=42
    )

    background_features = vectorizer.transform(
        background["clean_text"]
    )

    # Create SHAP linear explainer
    masker = shap.maskers.Independent(
        background_features
    )

    shap_explainer = shap.LinearExplainer(
        model,
        masker
    )

    # Predict test dataset
    test = test.copy()

    test_features = vectorizer.transform(
        test["clean_text"]
    )

    test["predicted_label"] = model.predict(
        test_features
    )

    # Keep correctly classified examples
    correct = test[
        test["label"] == test["predicted_label"]
    ]

    summary = []

    # Explain one fake and one genuine example
    for label in [0, 1]:

        examples = correct[
            correct["label"] == label
        ]

        if examples.empty:
            continue

        example = examples.sample(
            n=1,
            random_state=42
        ).iloc[0]

        text = example["statement"]

        probabilities = predict_probabilities(
            [text],
            model,
            vectorizer
        )[0]

        prediction = int(
            model.predict(
                vectorizer.transform(
                    [clean_text(text)]
                )
            )[0]
        )

        prefix = (
            f"{domain}_"
            f"{CLASS_NAMES[label].lower()}"
        )

        print("\nText:", text)

        print(
            "Actual Label:",
            CLASS_NAMES[label]
        )

        print(
            "Predicted Label:",
            CLASS_NAMES[prediction]
        )

        print(
            f"Fake Probability: "
            f"{probabilities[0]:.4f}"
        )

        print(
            f"Genuine Probability: "
            f"{probabilities[1]:.4f}"
        )

        # Generate LIME explanation
        lime_data = explain_lime(
            text,
            model,
            vectorizer,
            prefix
        )

        print("\nLIME important features:")
        print(lime_data.to_string(index=False))

        # Generate SHAP explanation
        shap_data = explain_shap(
            text,
            model,
            vectorizer,
            shap_explainer,
            prefix
        )

        print("\nSHAP important features:")
        print(shap_data.to_string(index=False))

        summary.append({
            "Domain": domain,
            "Text": text,
            "Actual_Label": CLASS_NAMES[label],
            "Predicted_Label": CLASS_NAMES[prediction],
            "Fake_Probability": probabilities[0],
            "Genuine_Probability": probabilities[1]
        })

    return summary


# Main program
if __name__ == "__main__":

    all_results = []

    for domain in [
        "liar",
        "politifact",
        "gossipcop"
    ]:

        results = explain_domain(domain)

        all_results.extend(results)

    # Save explanation summary
    pd.DataFrame(all_results).to_csv(
        EXPLAIN_DIR / "explanation_summary.csv",
        index=False
    )

    print("\n================================")
    print("Explainable AI completed successfully!")
    print("All LIME explanations saved!")
    print("All SHAP explanations saved!")
    print("Explanation summary saved!")
    print("================================")
