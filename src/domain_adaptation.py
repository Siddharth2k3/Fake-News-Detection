
import pandas as pd
import numpy as np
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"


# Load LIAR training dataset
source_train = pd.read_csv(
    DATA_DIR / "train_clean.csv"
)


# Load original baseline model
source_model = joblib.load(
    MODEL_DIR / "best_model.pkl"
)

source_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)


# Create TF-IDF vectorizer
def create_vectorizer():

    return TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )


# Create Logistic Regression model
def create_model():

    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )


# Evaluate a model
def evaluate(model, vectorizer, test, domain, approach):

    X_test = vectorizer.transform(
        test["clean_text"]
    )

    y_test = test["label"]

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    print(f"\n{domain} - {approach}")
    print("----------------------------")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"Macro F1  : {f1:.4f}")

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fake", "Genuine"],
        zero_division=0
    ))

    return {
        "Domain": domain,
        "Approach": approach,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": f1
    }


# Train domain adaptation models
def adapt_domain(domain):

    print("\n================================")
    print("Domain Adaptation:", domain)
    print("================================")

    # Load existing target splits
    target_train = pd.read_csv(
        DATA_DIR / f"{domain}_train.csv"
    )

    target_valid = pd.read_csv(
        DATA_DIR / f"{domain}_valid.csv"
    )

    target_test = pd.read_csv(
        DATA_DIR / f"{domain}_test.csv"
    )

    print("Source training records:", len(source_train))
    print("Target training records:", len(target_train))
    print("Target validation records:", len(target_valid))
    print("Target testing records:", len(target_test))


    # --------------------------------
    # APPROACH 1: Target-only model
    # --------------------------------

    target_vectorizer = create_vectorizer()

    X_target = target_vectorizer.fit_transform(
        target_train["clean_text"]
    )

    y_target = target_train["label"]

    target_model = create_model()

    target_model.fit(
        X_target,
        y_target
    )

    print("\nTarget-only model trained!")


    # --------------------------------
    # APPROACH 2: Domain adaptation
    # --------------------------------

    # Combine source and target training data
    combined_train = pd.concat(
        [source_train, target_train],
        ignore_index=True
    )

    # Learn shared vocabulary
    adapted_vectorizer = create_vectorizer()

    X_combined = adapted_vectorizer.fit_transform(
        combined_train["clean_text"]
    )

    y_combined = combined_train["label"]

    # Transform target validation data
    X_valid = adapted_vectorizer.transform(
        target_valid["clean_text"]
    )

    y_valid = target_valid["label"]

    # Candidate target weights
    weight_options = [1, 2, 3, 5]

    best_f1 = -1
    best_weight = None
    best_model = None

    validation_results = []

    print("\nTesting different target-domain weights...")

    for weight in weight_options:

        # Source sample weights
        source_weights = np.ones(
            len(source_train)
        )

        # Normalize for different domain sizes
        target_weights = np.full(
            len(target_train),
            weight * len(source_train)
            / len(target_train)
        )

        sample_weights = np.concatenate(
            [source_weights, target_weights]
        )

        # Normalize average sample weight
        sample_weights = (
            sample_weights / sample_weights.mean()
        )

        # Train adapted model
        model = create_model()

        model.fit(
            X_combined,
            y_combined,
            sample_weight=sample_weights
        )

        # Evaluate using validation data
        predictions = model.predict(X_valid)

        score = f1_score(
            y_valid,
            predictions,
            average="macro",
            zero_division=0
        )

        print(
            f"Target Weight {weight}: "
            f"Validation Macro F1 = {score:.4f}"
        )

        validation_results.append({
            "Target_Weight": weight,
            "Validation_Macro_F1": score
        })

        # Select the best validation model
        if score > best_f1:

            best_f1 = score
            best_weight = weight
            best_model = model


    print("\nBest Target Weight:", best_weight)
    print(f"Best Validation Macro F1: {best_f1:.4f}")


    # Save weighting experiment results
    pd.DataFrame(validation_results).to_csv(
        RESULT_DIR / f"{domain}_weight_tuning.csv",
        index=False
    )


    # Save target-only model and vectorizer
    joblib.dump(
        target_model,
        MODEL_DIR / f"{domain}_target_model.pkl"
    )

    joblib.dump(
        target_vectorizer,
        MODEL_DIR / f"{domain}_target_vectorizer.pkl"
    )


    # Save adapted model and vectorizer
    joblib.dump(
        best_model,
        MODEL_DIR / f"{domain}_adapted_model.pkl"
    )

    joblib.dump(
        adapted_vectorizer,
        MODEL_DIR / f"{domain}_adapted_vectorizer.pkl"
    )


    # --------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------

    source_result = evaluate(
        source_model,
        source_vectorizer,
        target_test,
        domain,
        "Source Only"
    )

    target_result = evaluate(
        target_model,
        target_vectorizer,
        target_test,
        domain,
        "Target Only"
    )

    adapted_result = evaluate(
        best_model,
        adapted_vectorizer,
        target_test,
        domain,
        "Domain Adapted"
    )


    # Generate adapted confusion matrix
    X_test = adapted_vectorizer.transform(
        target_test["clean_text"]
    )

    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(
        target_test["label"],
        y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Fake", "Genuine"],
        yticklabels=["Fake", "Genuine"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.title(
        f"Domain Adapted Model - {domain}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{domain}_adapted_cm.png",
        dpi=300
    )

    plt.close()


    # Save adapted predictions
    predictions = target_test.copy()

    predictions["predicted_label"] = y_pred

    predictions.to_csv(
        RESULT_DIR / f"{domain}_adapted_predictions.csv",
        index=False
    )


    # Calculate improvement
    improvement = (
        adapted_result["Macro_F1"]
        - source_result["Macro_F1"]
    ) * 100

    transfer_gain = (
        adapted_result["Macro_F1"]
        - target_result["Macro_F1"]
    ) * 100

    print("\nPerformance Change")
    print("----------------------------")

    print(
        f"Adapted vs Source Only: "
        f"{improvement:+.2f} percentage points"
    )

    print(
        f"Adapted vs Target Only: "
        f"{transfer_gain:+.2f} percentage points"
    )

    return [
        source_result,
        target_result,
        adapted_result
    ]


# Main program
if __name__ == "__main__":

    # Adapt political domain
    political_results = adapt_domain(
        "politifact"
    )

    # Adapt entertainment domain
    entertainment_results = adapt_domain(
        "gossipcop"
    )

    # Combine all results
    results = pd.DataFrame(
        political_results + entertainment_results
    )

    print("\nFinal Domain Adaptation Results")
    print("================================")

    print(results.to_string(index=False))


    # Save final results
    results.to_csv(
        RESULT_DIR / "domain_adaptation_results.csv",
        index=False
    )


    # Generate Macro F1 comparison graph
    comparison = results.pivot(
        index="Domain",
        columns="Approach",
        values="Macro_F1"
    )

    comparison = comparison[
        ["Source Only", "Target Only", "Domain Adapted"]
    ]

    comparison.plot(
        kind="bar",
        figsize=(10, 6),
        color=["steelblue", "orange", "seagreen"]
    )

    plt.title("Domain Adaptation - Macro F1 Comparison")
    plt.xlabel("Target Domain")
    plt.ylabel("Macro F1-score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "domain_adaptation_comparison.png",
        dpi=300
    )

    plt.close()


    # Generate accuracy comparison graph
    accuracy_comparison = results.pivot(
        index="Domain",
        columns="Approach",
        values="Accuracy"
    )

    accuracy_comparison = accuracy_comparison[
        ["Source Only", "Target Only", "Domain Adapted"]
    ]

    accuracy_comparison.plot(
        kind="bar",
        figsize=(10, 6),
        color=["steelblue", "orange", "seagreen"]
    )

    plt.title("Domain Adaptation - Accuracy Comparison")
    plt.xlabel("Target Domain")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "domain_adaptation_accuracy.png",
        dpi=300
    )

    plt.close()

    print("\nDomain adaptation completed successfully!")
    print("All adapted models saved successfully!")
    print("All evaluation results saved successfully!")
