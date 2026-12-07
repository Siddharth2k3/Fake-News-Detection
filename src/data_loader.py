
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = BASE_DIR / "data"

# LIAR dataset column names
columns = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_fire_counts",
    "context"
]

def load_dataset(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=columns
    )

    return df


if __name__ == "__main__":

    train_data = load_dataset("train.tsv")

    print("\nDataset loaded successfully!")

    print("\nFirst five records:")
    print(train_data.head())

    print("\nDataset shape:")
    print(train_data.shape)

    print("\nLabel distribution:")
    print(train_data["label"].value_counts())
