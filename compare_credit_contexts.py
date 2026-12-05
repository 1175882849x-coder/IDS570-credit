import json
from itertools import combinations
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

folder = Path(__file__).resolve().parent
with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = {row["id"]: row for row in json.load(file)["contexts"]}

examples = {
    "Trade credit": "wealth.txt:4100",
    "Borrowing capacity": "A32827.txt:84",
    "Reputation": "A07594__Circle_of_Commerce.txt:561",
    "Bookkeeping": "wealth.txt:5631",
}

model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

vectors = {}
for label, context_id in examples.items():
    row = contexts[context_id]
    start = row["credit_offsets"][0]
    end = start + len("credit")

    inputs = tokenizer(
        row["sentence"], return_tensors="pt", return_offsets_mapping=True
    )
    offsets = inputs.pop("offset_mapping")[0].tolist()

    # Find the token pieces that overlap the target word.
    positions = [
        index
        for index, (left, right) in enumerate(offsets)
        if left < end and right > start
    ]
    if not positions:
        raise ValueError(f"Could not locate credit in {context_id}")

    with torch.inference_mode():
        hidden = model(**inputs).last_hidden_state[0]

    vectors[label] = hidden[positions].mean(dim=0)

print("Context pair | Cosine similarity")
for first, second in combinations(vectors, 2):
    score = torch.nn.functional.cosine_similarity(
        vectors[first], vectors[second], dim=0
    ).item()
    print(f"{first} / {second} | {score:.3f}")
