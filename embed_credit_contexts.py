import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

folder = Path(__file__).resolve().parent
with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = json.load(file)["contexts"]

model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

context_ids = []
vectors = []

for number, row in enumerate(contexts, start=1):
    start = row["credit_offsets"][0]
    end = start + len("credit")
    encoded = tokenizer(
        row["sentence"], add_special_tokens=False, return_offsets_mapping=True
    )
    positions = [
        index
        for index, (left, right) in enumerate(encoded["offset_mapping"])
        if left < end and right > start
    ]
    if not positions:
        raise ValueError(f"Could not locate credit in {row['id']}")

    # Keep up to 128 tokens on either side of the target.
    left = max(0, positions[0] - 128)
    right = positions[-1] + 129
    token_ids = encoded["input_ids"][left:right]
    input_ids = torch.tensor(
        [[tokenizer.cls_token_id, *token_ids, tokenizer.sep_token_id]]
    )
    target_positions = [position - left + 1 for position in positions]

    with torch.inference_mode():
        hidden = model(input_ids=input_ids).last_hidden_state[0]

    context_ids.append(row["id"])
    vectors.append(hidden[target_positions].mean(dim=0))

    if number % 25 == 0:
        print(f"Processed {number}/{len(contexts)} contexts", flush=True)

embeddings = torch.stack(vectors)
torch.save(
    {"context_ids": context_ids, "embeddings": embeddings},
    folder / "credit_embeddings.pt",
)

print(f"Embedding shape: {tuple(embeddings.shape)}")
print("Saved credit_embeddings.pt")
