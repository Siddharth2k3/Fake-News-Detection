
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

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


# STEP 1: Load both models' evaluation results
logistic_results = pd.read_csv(
    RESULT_DIR / "logistic_results.csv"
)

svm_results = pd.read_csv(
    RESULT_DIR / "svm_results.csv"
)


# Combine results
comparison = pd.concat(
    [logistic_results, svm_results],
    ignore_index=True
)

print("\nModel Comparison Results")
print("----------------------------")

print(comparison.to_string(index=False))


# Save comparison table
comparison.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)


# STEP 2: Generate comparison graph
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "Macro_F1"
]

comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "orange", "green", "purple"]
)

plt.title("Logistic Regression vs SVM")
plt.xlabel("Machine Learning Models")
plt.ylabel("Performance Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="upper right")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "model_comparison.png",
    dpi=300
)

plt.close()

print("\nComparison graph saved successfully!")


# STEP 3: Select best model using Macro F1
best_row = comparison.loc[
    comparison["Macro_F1"].idxmax()
]

best_model_name = best_row["Model"]

print("\nBest Baseline Model:", best_model_name)

print(
    f"Validation Macro F1: "
    f"{best_row['Macro_F1']:.4f}"
)


# Load best model
if best_model_name == "Logistic Regression":

    model = joblib.load(
        MODEL_DIR / "logistic_model.pkl"
    )

else:

    model = joblib.load(
        MODEL_DIR / "svm_model.pkl"
    )


# Save selected baseline model
joblib.dump(
    model,
    MODEL_DIR / "best_model.pkl"
)


# STEP 4: Load unseen test dataset
test = pd.read_csv(
    DATA_DIR / "test_clean.csv"
)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

X_test = vectorizer.transform(
    test["clean_text"]
)

y_test = test["label"]


# STEP 5: Predict unseen test data
y_pred = model.predict(X_test)


# Calculate final test metrics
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


# Display test results
print("\nFinal LIAR Test Results")
print("----------------------------")

print("Model     :", best_model_name)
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


# STEP 6: Save test evaluation results
test_results = pd.DataFrame([{
    "Model": best_model_name,
    "Split": "Test",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "Macro_F1": f1
}])

test_results.to_csv(
    RESULT_DIR / "final_test_results.csv",
    index=False
)


# STEP 7: Generate test confusion matrix
cm = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=["Fake", "Genuine"],
    yticklabels=["Fake", "Genuine"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Best Baseline Model - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()


# STEP 8: Save individual predictions
test["predicted_label"] = y_pred

test["prediction"] = test["predicted_label"].map({
    0: "Fake",
    1: "Genuine"
})

test["correct_prediction"] = (
    test["label"] == test["predicted_label"]
)

test.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)


print("\nBest model saved successfully!")
print("Final test results saved successfully!")
print("Test confusion matrix saved successfully!")
print("Individual predictions saved successfully!")
print("\nModel evaluation completed!")
