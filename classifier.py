from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def make_text_pipeline(params, seed=42):
    features = ColumnTransformer([
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "Title"),
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "Text"),
    ], sparse_threshold=1.0)
    return Pipeline([
        ("features", features),
        ("classifier", LinearSVC(**params, max_iter=5000, random_state=seed)),
    ])
