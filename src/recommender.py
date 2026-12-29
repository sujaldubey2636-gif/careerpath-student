import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from .data_processing import SKILLS, INTERESTS, ROLES, validate


def vector(profile):
    # One active interest has the weight of one level-4 skill.
    return np.array([profile[s] for s in SKILLS] +
                    [4 * (profile["Interest"] == i) for i in INTERESTS], dtype=float)


def rank(profile):
    validate(profile)
    matrix = np.stack([vector(row) for _, row in ROLES.iterrows()])
    scores = cosine_similarity([vector(profile)], matrix)[0]
    return pd.Series(100 * scores, index=ROLES.index, name="Compatibility").sort_values(
        ascending=False, kind="stable")
