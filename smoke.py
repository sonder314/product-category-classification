"""Fit the recorded linear architecture on a tiny synthetic corpus."""

import pandas as pd
from classifier import make_text_pipeline

features = pd.DataFrame({
    "Title": ["garden shovel", "garden rake", "desk lamp", "desk light"] * 2,
    "Text": ["garden soil", "garden plants", "desk office", "desk office"] * 2,
})
labels = ["garden", "garden", "office", "office"] * 2
model = make_text_pipeline({"C": 3.0, "class_weight": "balanced"})
model.fit(features, labels)
examples = pd.DataFrame({"Title": ["garden tool", "desk lamp"], "Text": ["soil", "office"]})
assert model.predict(examples).tolist() == ["garden", "office"]
print("Synthetic two-class fit and prediction passed.")
