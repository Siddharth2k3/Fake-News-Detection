

import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


from pathlib import Path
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

RESULT_DIR.mkdir(exist_ok=True)


# Load cleaned datasets
train = pd.read_csv(DATA_DIR / "train_clean.csv")
valid = pd.read_csv(DATA_DIR / "valid_clean.csv")


# Load saved TF-IDF vectorizer
vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)


# Transform text into numerical features
X_train = vectorizer.transform(train["clean_text"])
X_valid = vectorizer.transform(valid["clean_text"])

y_train = train["label"]
y_valid = valid["label"]


# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# Train the model
print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")


# Make predictions
y_pred = model.predict(X_valid)


# Calculate evaluation metrics
accuracy = accuracy_score(y_valid, y_pred)

precision = precision_score(
    y_valid, y_pred, average="macro",
    zero_division=0
)

recall = recall_score(
    y_valid, y_pred, average="macro",
    zero_division=0
)

f1 = f1_score(
    y_valid, y_pred, average="macro",
    zero_division=0
)


# Display results
print("\nLogistic Regression Results")
print("----------------------------")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"Macro F1  : {f1:.4f}")


# Classification report
print("\nClassification Report:")

print(classification_report(
    y_valid,
    y_pred,
    labels=[0, 1],
    target_names=["Fake", "Genuine"],
    zero_division=0
))


# Generate confusion matrix
cm = confusion_matrix(
    y_valid, y_pred, labels=[0, 1]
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
plt.title("Logistic Regression - Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "logistic_confusion_matrix.png",
    dpi=300
)

plt.close()


# Save the trained model
joblib.dump(
    model,
    MODEL_DIR / "logistic_model.pkl"
)


# Save evaluation results
results = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Split": "Validation",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "Macro_F1": f1
}])

results.to_csv(
    RESULT_DIR / "logistic_results.csv",
    index=False
)

print("\nModel saved successfully!")
print("Confusion matrix saved successfully!")
print("Evaluation results saved successfully!")
