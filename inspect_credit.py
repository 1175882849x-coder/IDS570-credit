import json
from pathlib import Path

data_path = Path(__file__).with_name("credit_contexts.json")
with data_path.open(encoding="utf-8") as file:
    data = json.load(file)

documents = data["documents"]
ranked_documents = sorted(
    documents,
    key=lambda document: document["credit_count"],
    reverse=True,
)

print("Document | credit occurrences | sentences")
for document in ranked_documents[:5]:
    print(
        f"{document['document']} | "
        f"{document['credit_count']} | "
        f"{document['credit_sentence_count']}"
    )
total_occurrences = sum(doc["credit_count"] for doc in documents)
documents_with_credit = sum(doc["credit_count"] > 0 for doc in documents)
top_two_occurrences = sum(doc["credit_count"] for doc in ranked_documents[:2])

print(f"Total occurrences: {total_occurrences}")
print(f"Documents with credit: {documents_with_credit} of {len(documents)}")
print(
    f"Share from the top two documents: {top_two_occurrences / total_occurrences:.1%}"
)
