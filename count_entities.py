import csv
import json
import textwrap
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import spacy

folder = Path(__file__).resolve().parent
nlp = spacy.load("en_core_web_sm")


# 分块读取课堂文本，避免把整本长文一次送给 spaCy。
def corpus_chunks():
    with ZipFile(folder / "Te_t_Files_export.zip") as archive:
        for name in sorted(archive.namelist()):
            if name.lower().endswith(".txt"):
                text = archive.read(name).decode("utf-8-sig")
                yield from textwrap.wrap(
                    text,
                    width=30_000,
                    break_long_words=False,
                    break_on_hyphens=False,
                )


# 用 (实体类型, 实体文本) 作为计数键。
counts = Counter()
for doc in nlp.pipe(corpus_chunks()):
    counts.update((ent.label_, " ".join(ent.text.split())) for ent in doc.ents)

with (folder / "entity_frequency.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["entity_type", "entity_text", "mentions"])
    for (label, name), mentions in counts.most_common():
        writer.writerow([label, name, mentions])

with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = json.load(file)["contexts"]

cooccurrences = Counter()
parsed_contexts = nlp.pipe(row["sentence"] for row in contexts)
for doc in parsed_contexts:
    entities_in_sentence = {
        (ent.label_, " ".join(ent.text.split())) for ent in doc.ents
    }
    cooccurrences.update(entities_in_sentence)

print("Top 15 entities in credit sentences")
for (label, name), sentences in cooccurrences.most_common(15):
    print(f"{label:6} | {name:35} | {sentences}")

print("\nSaved entity_frequency.csv")
