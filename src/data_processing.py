"""Shared schema. Keep incomplete rows for fold-specific imputation."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 42
SKILLS = "Python Programming SQL Databases Analysis Statistics ML Web Networking Cloud".split() + ["Problem solving"]
NUM = ["CGPA"] + SKILLS
FEATURES = NUM + ["Interest"]
ROLES = pd.read_csv(DATA / "career_skills.csv").set_index("Career")
INTERESTS = list(ROLES.Interest.unique())


def clean(raw):
    df = raw[FEATURES + ["Career"]].copy()
    for column in NUM:
        values = pd.to_numeric(df[column], errors="coerce")
        df[column] = values.where(values.between(0, 10 if column == "CGPA" else 5))
    df["Interest"] = df.Interest.str.strip()
    # Object columns in pandas 2.x use NaN, while newer string columns may use
    # their own missing sentinel. where() keeps the native compatible sentinel.
    df["Interest"] = df.Interest.where(df.Interest.isin(INTERESTS))
    return df[df.Career.isin(ROLES.index)].drop_duplicates().reset_index(drop=True)


def load():
    df = clean(pd.read_csv(DATA / "students.csv"))
    if df.empty or df[NUM].isna().all().any():
        raise ValueError("Regenerate students.csv with generate_dataset.py")
    return df


def validate(profile):
    if profile.get("Interest") not in INTERESTS:
        raise ValueError("Choose a listed primary interest.")
    for key in NUM:
        x = profile.get(key)
        if isinstance(x, bool) or not isinstance(x, (float, int)) or not 0 <= x <= (10 if key == "CGPA" else 5):
            raise ValueError(f"Check the value for {key}.")
        if key != "CGPA" and int(x) != x:
            raise ValueError("Use whole skill levels.")


DEMOS = {
    "Beginner": [7.0, 1, 1, 1, 0, 2, 1, 0, 0, 0, 0, 2, "Data"],
    "AI & data": [8.2, 4, 3, 2, 2, 3, 3, 4, 1, 1, 2, 4, "AI"],
    "Web developer": [8.0, 2, 5, 3, 4, 1, 1, 0, 5, 2, 2, 4, "Software"],
}
DEMOS = {name: dict(zip(FEATURES, values)) for name, values in DEMOS.items()}
