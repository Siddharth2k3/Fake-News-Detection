
import re
from data_loader import load_dataset, DATA_DIR


# Convert text into a clean format
def clean_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove website links
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Convert six labels into two labels
label_mapping = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 0,
    "mostly-true": 1,
    "true": 1
}


def preprocess_data(df):

    # Select required columns
    df = df[["statement", "label"]].copy()

    # Remove missing values
    df = df.dropna()

    # Preserve original labels
    df["original_label"] = df["label"]

    # Convert labels into binary values
    df["label"] = df["label"].map(label_mapping)

    # Remove ambiguous half-true labels
    df = df.dropna(subset=["label"])

    # Convert labels into integers
    df["label"] = df["label"].astype(int)

    # Clean the statements
    df["clean_text"] = df["statement"].apply(clean_text)

    # Remove empty statements
    df = df[df["clean_text"] != ""]

    return df.reset_index(drop=True)


if __name__ == "__main__":

    # Load original datasets
    train = load_dataset("train.tsv")
    test = load_dataset("test.tsv")
    valid = load_dataset("valid.tsv")

    # Preprocess datasets
    train = preprocess_data(train)
    test = preprocess_data(test)
    valid = preprocess_data(valid)

    # Save processed datasets
    train.to_csv(DATA_DIR / "train_clean.csv", index=False)
    test.to_csv(DATA_DIR / "test_clean.csv", index=False)
    valid.to_csv(DATA_DIR / "valid_clean.csv", index=False)

    print("\nPreprocessing completed successfully!")

    print("\nCleaned training dataset:")
    print(train[["clean_text", "label"]].head())

    print("\nTraining dataset shape:", train.shape)
    print("Testing dataset shape:", test.shape)
    print("Validation dataset shape:", valid.shape)

    print("\nBinary label distribution:")
    print(train["label"].value_counts())

    print("\nCleaned datasets saved successfully!")
