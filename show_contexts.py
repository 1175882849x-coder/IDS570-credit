import json
from pathlib import Path

data_path = Path(__file__).with_name("credit_contexts.json")
with data_path.open(encoding="utf-8") as file:
    data = json.load(file)

examples = [
    ("wealth.txt", "advanced to them upon credit"),
    ("A07594__Circle_of_Commerce.txt", "approoved credit"),
]

for document, phrase in examples:
    for row in data["contexts"]:
        if row["document"] == document and phrase in row["sentence"].lower():
            print(f"\n{row['id']}")
            print(row["sentence"])
            break
