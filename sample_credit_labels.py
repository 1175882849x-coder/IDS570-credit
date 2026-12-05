import csv
import json
import random
import re
from pathlib import Path

folder = Path(__file__).resolve().parent
with (folder / "credit_contexts.json").open(encoding="utf-8") as file:
    contexts = json.load(file)["contexts"]

financial_cue = re.compile(
    r"\bupon credit\b|\bon credit\b|\bletters? of credit\b|\bborrow\w*\b",
    re.IGNORECASE,
)
reputation_cue = re.compile(
    r"\breputation\b|\bestimation\b|\bprobity\b|\bdoubtful credit\b"
    r"|\bapprooved credit\b|\btrust\b|\btruſt\b",
    re.IGNORECASE,
)

candidates = {"financial cue": [], "reputation cue": [], "mixed or no cue": []}
for row in contexts:
    sentence = row["sentence"]
    financial = bool(financial_cue.search(sentence))
    reputation = bool(reputation_cue.search(sentence))

    if financial and not reputation:
        group = "financial cue"
    elif reputation and not financial:
        group = "reputation cue"
    else:
        group = "mixed or no cue"

    candidates[group].append(row)

rng = random.Random(570)
sample = []
for rows in candidates.values():
    sample.extend(rng.sample(rows, min(8, len(rows))))
rng.shuffle(sample)

output = folder / "credit_label_pilot.csv"
with output.open("x", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["context_id", "sentence", "label", "reason"])
    for row in sample:
        writer.writerow([row["id"], row["sentence"], "", ""])

print(f"Saved {len(sample)} sentences to {output.name}")
