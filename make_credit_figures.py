import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

folder = Path(__file__).resolve().parent
figures = folder / "figures"
figures.mkdir(exist_ok=True)

with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    documents = json.load(file)["documents"]

ranked = sorted(
    (row for row in documents if row["credit_count"] > 0),
    key=lambda row: row["credit_count"],
)

# Plot the documents that contain credit.
fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
bars = ax.barh(
    [row["document"].removesuffix(".txt") for row in ranked],
    [row["credit_count"] for row in ranked],
    color="#32678B",
)
ax.bar_label(bars, padding=4)
ax.set_xlim(0, max(row["credit_count"] for row in ranked) * 1.16)
ax.set_xlabel("Occurrences of credit")
ax.set_title("Distribution of credit across documents")
fig.savefig(figures / "credit_by_document.png", dpi=300)
plt.close(fig)

# Plot the recorded grouped cross-validation results.
matrix = [[22, 3], [4, 21]]
fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
ConfusionMatrixDisplay(
    confusion_matrix=__import__("numpy").array(matrix),
    display_labels=["Financial", "Reputation"],
).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Predictions on 50 labeled contexts")
fig.savefig(figures / "credit_confusion_matrix.png", dpi=300)
plt.close(fig)

print("Saved both figures in the figures folder.")
