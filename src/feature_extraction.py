
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Create models folder if it does not exist
MODEL_DIR.mkdir(exist_ok=True)


def extract_features():

    # Load cleaned datasets
    train = pd.read_csv(DATA_DIR / "train_clean.csv")
    test = pd.read_csv(DATA_DIR / "test_clean.csv")
    valid = pd.read_csv(DATA_DIR / "valid_clean.csv")

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )

    # Convert text into numerical features
    X_train = vectorizer.fit_transform(train["clean_text"])
    X_test = vectorizer.transform(test["clean_text"])
    X_valid = vectorizer.transform(valid["clean_text"])

    # Extract target labels
    y_train = train["label"]
    y_test = test["label"]
    y_valid = valid["label"]

    # Save TF-IDF vectorizer
    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    print("\nTF-IDF feature extraction completed!")

    print("\nTraining features:", X_train.shape)
    print("Testing features:", X_test.shape)
    print("Validation features:", X_valid.shape)

    print("\nVocabulary size:", len(vectorizer.vocabulary_))

    print("\nSample features:")
    print(vectorizer.get_feature_names_out()[:20])

    print("\nTF-IDF vectorizer saved successfully!")

    return X_train, X_test, X_valid, y_train, y_test, y_valid


if __name__ == "__main__":

    extract_features()
