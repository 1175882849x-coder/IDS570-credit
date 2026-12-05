import csv
import json
import re
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

folder = Path(__file__).resolve().parent
saved = torch.load(folder / "credit_embeddings.pt", weights_only=True)
vectors = normalize(saved["embeddings"].numpy())
index_by_id = {
    context_id: index for index, context_id in enumerate(saved["context_ids"])
}

with (folder / "credit_labels.csv").open(encoding="utf-8-sig", newline="") as file:
    training = [
        row
        for row in csv.DictReader(file)
        if not row["context_id"].startswith("wealth.txt:")
    ]

indices = [index_by_id[row["context_id"]] for row in training]
labels = [row["label"] for row in training]
classifier = LogisticRegression(max_iter=1000).fit(vectors[indices], labels)
financial_index = list(classifier.classes_).index("financial")

with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = {row["id"]: row["sentence"] for row in json.load(file)["contexts"]}

model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
encoder = AutoModel.from_pretrained(model_name)
encoder.eval()


def financial_score(sentence):
    target = re.search(r"\bcredit\b", sentence, re.IGNORECASE)
    inputs = tokenizer(sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets = inputs.pop("offset_mapping")[0].tolist()
    positions = [
        index
        for index, (start, end) in enumerate(offsets)
        if start < target.end() and end > target.start()
    ]
    with torch.inference_mode():
        hidden = encoder(**inputs).last_hidden_state[0]
    vector = hidden[positions].mean(dim=0).numpy().reshape(1, -1)
    return classifier.predict_proba(normalize(vector))[0, financial_index]


examples = {
    "wealth.txt:1351": ", depends, not upon",
    "wealth.txt:4100": ", that they find it necessary",
}

for context_id, cutoff in examples.items():
    original = contexts[context_id]
    shortened, separator, _ = original.partition(cutoff)
    if not separator:
        raise ValueError(f"Could not find the cutoff in {context_id}")
    shortened += "."

    before = financial_score(original)
    after = financial_score(shortened)

    print(f"\n{context_id}")
    print(f"Original financial score:  {before:.3f}")
    print(f"Shortened financial score: {after:.3f}")
    print(f"Change: {after - before:+.3f}")
