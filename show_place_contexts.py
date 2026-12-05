import json
from pathlib import Path

import spacy

folder = Path(__file__).resolve().parent
with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = json.load(file)["contexts"]

places = ("London", "England", "Amsterdam")
examples = {place: [] for place in places}
seen_documents = {place: set() for place in places}
nlp = spacy.load("en_core_web_sm")

# Keep up to two examples per place from different documents.
parsed_contexts = nlp.pipe(row["sentence"] for row in contexts)
for row, doc in zip(contexts, parsed_contexts):
    detected_places = {ent.text for ent in doc.ents if ent.label_ == "GPE"}
    for place in places:
        if place not in detected_places or len(examples[place]) >= 2:
            continue
        if row["document"] in seen_documents[place]:
            continue
        examples[place].append(row)
        seen_documents[place].add(row["document"])

for place, rows in examples.items():
    print(f"\n=== {place} ===")
    for row in rows:
        print(f"\n{row['id']}")
        print(row["sentence"])
