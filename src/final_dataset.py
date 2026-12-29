"""Export descriptive data and prepare the supplementary Kaggle dataset."""
import pandas as pd
from .data_processing import DATA, NUM, load

KAGGLE_COLUMNS = ["GPA", "Major", "Interested Domain", "Projects", "Future Career",
                  "Python", "SQL", "Java"]


def final_table():
    """Complete descriptive table. Train models with load() to avoid leakage."""
    df = load()
    for column in NUM:
        df[column] = df[column].fillna(df[column].median())
    df["Interest"] = df["Interest"].fillna(df["Interest"].mode().iloc[0])
    return df


def kaggle_table():
    raw = pd.read_csv(DATA / "kaggle_cs_students.csv")
    # Exclude fictional names, identifiers, gender and age.
    df = raw.drop_duplicates(subset="Student ID")[KAGGLE_COLUMNS].copy()
    df["GPA"] = pd.to_numeric(df["GPA"], errors="coerce")
    df["GPA"] = df["GPA"].where(df["GPA"].between(0, 4))
    df = df.dropna(subset=["GPA", "Future Career"])
    for column in KAGGLE_COLUMNS[1:]:
        df[column] = df[column].astype("string").str.strip().fillna("Unknown")
    return df.reset_index(drop=True)


def export():
    final_table().to_csv(DATA / "final_dataset.csv", index=False)
    kaggle_table().to_csv(DATA / "kaggle_cleaned.csv", index=False)


if __name__ == "__main__":
    export()
