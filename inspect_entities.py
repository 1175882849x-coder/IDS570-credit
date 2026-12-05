import json
from pathlib import Path

import spacy

data_path = Path(__file__).with_name("credit_contexts.json")
with data_path.open(encoding="utf-8") as file:
    data = json.load(file)

nlp = spacy.load("en_core_web_sm")
example_ids = {
    "wealth.txt:4100",
    "A07594__Circle_of_Commerce.txt:561",
}

for row in data["contexts"]:
    if row["id"] in example_ids:
        parsed = nlp(row["sentence"])
        print(f"\n{row['id']}")
        print(row["sentence"])
        if parsed.ents:
            for entity in parsed.ents:
                print(f"  {entity.text} | {entity.label_}")
        else:
            print("  No named entities detected")
