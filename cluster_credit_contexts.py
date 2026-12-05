from difflib import SequenceMatcher
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

folder = Path(__file__).resolve().parent
saved = torch.load(folder / "credit_embeddings.pt", weights_only=True)

with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = {row["id"]: row for row in json.load(file)["contexts"]}

context_ids = saved["context_ids"]
vectors = normalize(saved["embeddings"].numpy())

model = KMeans(n_clusters=3, n_init=20, random_state=570)
labels = model.fit_predict(vectors)
distances = model.transform(vectors)

for cluster in range(model.n_clusters):
    members = np.flatnonzero(labels == cluster)
    ranked = members[np.argsort(distances[members, cluster])]
    sources = Counter(contexts[context_ids[i]]["document"] for i in members)

    print(f"\n=== Cluster {cluster + 1}: {len(members)} contexts ===")
    print("Top source documents:", sources.most_common(3))

    # Show up to four representative excerpts, skipping near-duplicates.
    shown = []
    for index in ranked:
        row = contexts[context_ids[index]]
        start = row["credit_offsets"][0]
        sentence = row["sentence"]
        excerpt = sentence[max(0, start - 180) : start + 186]
        normalized = " ".join(excerpt.lower().split())

        if any(
            SequenceMatcher(None, normalized, previous).ratio() >= 0.85
            for previous in shown
        ):
            continue

        shown.append(normalized)
        print(f"\n{row['id']}")
        print(excerpt)

        if len(shown) == 4:
            break
