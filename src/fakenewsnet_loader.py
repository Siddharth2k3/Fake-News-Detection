
import pandas as pd
from pathlib import Path

from preprocessing import clean_text


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

FAKE_NEWS_DIR = DATA_DIR / "fakenewsnet"


# Load one FakeNewsNet CSV file
def load_news(filename, label, domain):

    file_path = FAKE_NEWS_DIR / filename

    df = pd.read_csv(file_path)

    # Keep only the news title
    df = df[["title"]].copy()

    # Remove missing titles
    df = df.dropna()

    # Rename title column
    df = df.rename(
        columns={"title": "statement"}
    )

    # Apply the same preprocessing as LIAR
    df["clean_text"] = df["statement"].apply(clean_text)

    # Assign binary label
    df["label"] = label

    # Assign domain
    df["domain"] = domain

    # Remove empty text
    df = df[df["clean_text"] != ""]

    return df


# Prepare one domain
def prepare_domain(domain):

    fake = load_news(
        f"{domain}_fake.csv",
        0,
        domain
    )

    real = load_news(
        f"{domain}_real.csv",
        1,
        domain
    )

    # Combine fake and genuine records
    combined = pd.concat(
        [fake, real],
        ignore_index=True
    )

    # Remove titles with conflicting labels
    label_counts = combined.groupby(
        "clean_text"
    )["label"].transform("nunique")

    combined = combined[label_counts == 1]

    # Remove duplicate titles
    combined = combined.drop_duplicates(
        subset=["clean_text"]
    )

    # Shuffle the dataset
    combined = combined.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return combined


if __name__ == "__main__":

    print("\nLoading FakeNewsNet datasets...")

    # Prepare both domains
    politifact = prepare_domain("politifact")

    gossipcop = prepare_domain("gossipcop")

    # Save cleaned datasets
    politifact.to_csv(
        DATA_DIR / "politifact_clean.csv",
        index=False
    )

    gossipcop.to_csv(
        DATA_DIR / "gossipcop_clean.csv",
        index=False
    )

    # Combine both domains
    combined = pd.concat(
        [politifact, gossipcop],
        ignore_index=True
    )

    combined.to_csv(
        DATA_DIR / "fakenewsnet_clean.csv",
        index=False
    )

    # Display PolitiFact information
    print("\nPolitiFact Dataset")
    print("----------------------------")

    print("Shape:", politifact.shape)

    print("\nLabel distribution:")
    print(politifact["label"].value_counts())

    # Display GossipCop information
    print("\nGossipCop Dataset")
    print("----------------------------")

    print("Shape:", gossipcop.shape)

    print("\nLabel distribution:")
    print(gossipcop["label"].value_counts())

    # Display combined dataset information
    print("\nCombined FakeNewsNet Dataset")
    print("----------------------------")

    print("Shape:", combined.shape)

    print("\nDomain distribution:")
    print(combined["domain"].value_counts())

    print("\nSample records:")
    print(
        combined[
            ["clean_text", "label", "domain"]
        ].head()
    )

    print("\nFakeNewsNet preprocessing completed!")
    print("Cleaned datasets saved successfully!")
