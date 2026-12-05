import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import normalize

folder = Path(__file__).resolve().parent

with (folder / "credit_labels.csv").open(encoding="utf-8-sig", newline="") as file:
    labeled_rows = list(csv.DictReader(file))

saved = torch.load(folder / "credit_embeddings.pt", weights_only=True)
context_ids = saved["context_ids"]
vectors = normalize(saved["embeddings"].numpy())
index_by_id = {context_id: index for index, context_id in enumerate(context_ids)}

labeled_ids = [row["context_id"] for row in labeled_rows]
labeled_indices = [index_by_id[context_id] for context_id in labeled_ids]
X = vectors[labeled_indices]
y = np.array([row["label"] for row in labeled_rows])
groups = np.array([context_id.rsplit(":", 1)[0] for context_id in labeled_ids])
classes = ["financial", "reputation"]

# Keep sentences from the same document together during evaluation.
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=570)
folds = list(splitter.split(X, y, groups))
model = LogisticRegression(max_iter=1000)

predicted = cross_val_predict(model, X, y, cv=folds)
baseline = cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, cv=folds)

print("Grouped cross-validation")
print(f"Majority-class baseline accuracy: {np.mean(baseline == y):.3f}")
print(classification_report(y, predicted, labels=classes, zero_division=0))
print("Confusion matrix (rows = actual, columns = predicted)")
print("Class order:", classes)
print(confusion_matrix(y, predicted, labels=classes))

print("\nFirst five classification errors")
errors = np.flatnonzero(predicted != y)
for index in errors[:5]:
    print(
        f"\n{labeled_ids[index]} | actual: {y[index]} | predicted: {predicted[index]}"
    )
    print(labeled_rows[index]["sentence"])

# Fit on all labeled contexts before predicting the remaining contexts.
model.fit(X, y)
labeled_id_set = set(labeled_ids)
remaining_indices = [
    index
    for index, context_id in enumerate(context_ids)
    if context_id not in labeled_id_set
]
remaining_predictions = model.predict(vectors[remaining_indices])

output = folder / "credit_predictions.csv"
with output.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["context_id", "predicted_label"])
    for index, label in zip(remaining_indices, remaining_predictions):
        writer.writerow([context_ids[index], label])

print(f"\nSaved predictions for {len(remaining_indices)} contexts to {output.name}")
