
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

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

RESULT_DIR.mkdir(exist_ok=True)


# Load saved baseline model and vectorizer
model = joblib.load(
    MODEL_DIR / "best_model.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)


# Load all LIAR statements to check overlap
liar = pd.concat([
    pd.read_csv(DATA_DIR / "train_clean.csv"),
    pd.read_csv(DATA_DIR / "valid_clean.csv"),
    pd.read_csv(DATA_DIR / "test_clean.csv")
], ignore_index=True)

liar_texts = set(liar["clean_text"])


# Prepare target domain datasets
def prepare_target(domain):

    df = pd.read_csv(
        DATA_DIR / f"{domain}_clean.csv"
    )

    # Remove missing text
    df = df.dropna(subset=["clean_text"])

    original_size = len(df)

    # Remove exact text overlaps with LIAR
    df = df[
        ~df["clean_text"].isin(liar_texts)
    ].copy()

    print(f"\nPreparing {domain}")

    print(
        "Overlapping records removed:",
        original_size - len(df)
    )

    # Split 80% development and 20% test
    development, test = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"]
    )

    # Divide development into 70% train and 10% valid
    train, valid = train_test_split(
        development,
        test_size=0.125,
        random_state=42,
        stratify=development["label"]
    )

    # Save target datasets
    train.to_csv(
        DATA_DIR / f"{domain}_train.csv",
        index=False
    )

    valid.to_csv(
        DATA_DIR / f"{domain}_valid.csv",
        index=False
    )

    test.to_csv(
        DATA_DIR / f"{domain}_test.csv",
        index=False
    )

    print("Training records:", len(train))
    print("Validation records:", len(valid))
    print("Testing records:", len(test))

    return train, test


# Evaluate a model on a target domain
def evaluate_domain(domain, test):

    print("\nEvaluating:", domain)
    print("----------------------------")

    # Use existing LIAR TF-IDF vocabulary
    X_test = vectorizer.transform(
        test["clean_text"]
    )

    y_test = test["label"]

    # Make predictions without retraining
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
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

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"Macro F1  : {f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fake", "Genuine"],
        zero_division=0
    ))

    # Count documents without known TF-IDF features
    empty_count = (
        X_test.getnnz(axis=1) == 0
    ).sum()

    print(
        "Documents with no known features:",
        empty_count
    )

    # Generate confusion matrix
    cm = confusion_matrix(
        y_test, y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Genuine"],
        yticklabels=["Fake", "Genuine"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.title(
        f"Cross-Domain: LIAR to {domain}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{domain}_cross_domain_cm.png",
        dpi=300
    )

    plt.close()

    # Save individual predictions
    predictions = test.copy()

    predictions["predicted_label"] = y_pred

    predictions.to_csv(
        RESULT_DIR / f"{domain}_cross_predictions.csv",
        index=False
    )

    # Return results
    return {
        "Domain": domain,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": f1
    }


# Majority-class reference model
def evaluate_dummy(domain, train, test):

    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    dummy.fit(
        train[["label"]] * 0,
        train["label"]
    )

    predictions = dummy.predict(
        test[["label"]] * 0
    )

    return {
        "Domain": domain,
        "Accuracy": accuracy_score(
            test["label"], predictions
        ),
        "Macro_F1": f1_score(
            test["label"], predictions,
            average="macro",
            zero_division=0
        )
    }


if __name__ == "__main__":

    print("\nStarting cross-domain evaluation...")

    # Prepare target domain splits
    political_train, political_test = prepare_target(
        "politifact"
    )

    entertainment_train, entertainment_test = prepare_target(
        "gossipcop"
    )

    # Load previous LIAR test results
    liar_results = pd.read_csv(
        RESULT_DIR / "final_test_results.csv"
    )

    liar_result = {
        "Domain": "LIAR",
        "Accuracy": liar_results.loc[0, "Accuracy"],
        "Precision": liar_results.loc[0, "Precision"],
        "Recall": liar_results.loc[0, "Recall"],
        "Macro_F1": liar_results.loc[0, "Macro_F1"]
    }

    # Evaluate cross-domain performance
    political_result = evaluate_domain(
        "politifact",
        political_test
    )

    entertainment_result = evaluate_domain(
        "gossipcop",
        entertainment_test
    )

    # Combine results
    results = pd.DataFrame([
        liar_result,
        political_result,
        entertainment_result
    ])

    print("\nCross-Domain Comparison")
    print("----------------------------")

    print(results.to_string(index=False))

    # Save results
    results.to_csv(
        RESULT_DIR / "cross_domain_results.csv",
        index=False
    )

    # Compare with majority-class baselines
    dummy_results = pd.DataFrame([
        evaluate_dummy(
            "politifact",
            political_train,
            political_test
        ),
        evaluate_dummy(
            "gossipcop",
            entertainment_train,
            entertainment_test
        )
    ])

    print("\nMajority-Class Baselines:")
    print(dummy_results.to_string(index=False))

    dummy_results.to_csv(
        RESULT_DIR / "majority_baselines.csv",
        index=False
    )

    # Generate comparison graph
    results.set_index("Domain")[
        ["Accuracy", "Precision", "Recall", "Macro_F1"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            "steelblue",
            "orange",
            "green",
            "purple"
        ]
    )

    plt.title("Cross-Domain Fake News Detection")
    plt.xlabel("Evaluation Domain")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "cross_domain_comparison.png",
        dpi=300
    )

    plt.close()

    # Calculate Macro F1 performance change
    print("\nMacro F1 Performance Change:")

    for result in [
        political_result,
        entertainment_result
    ]:

        change = (
            result["Macro_F1"]
            - liar_result["Macro_F1"]
        ) * 100

        print(
            f"{result['Domain']}: "
            f"{change:+.2f} percentage points"
        )

    print("\nCross-domain evaluation completed!")
    print("All results saved successfully!")
