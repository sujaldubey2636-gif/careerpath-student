from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from .feature_engineering import preprocess
from .data_processing import FEATURES, SEED


def split(df):
    return train_test_split(df[FEATURES], df.Career, stratify=df.Career,
                            test_size=.2, random_state=SEED)


def models():
    return {
        "Decision Tree": make_pipeline(preprocess(), DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=4, random_state=SEED)),
        "Random Forest": make_pipeline(preprocess(), RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, random_state=SEED))
    }
