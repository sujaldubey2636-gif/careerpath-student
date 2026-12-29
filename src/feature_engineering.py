from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data_processing import NUM


def preprocess():
    category = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("numeric", SimpleImputer(strategy="median"), NUM),
                              ("topic", category, ["Interest"])], verbose_feature_names_out=False)


def projection(df):
    # Descriptive plot only. Never used for classification.
    scaled = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(df[NUM])
    pca = PCA(n_components=2)
    points = pca.fit_transform(scaled)
    return points, pca.explained_variance_ratio_
