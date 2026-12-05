"""Extract credit contexts from the IDS 570 course corpus ZIP."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

CREDIT = re.compile(r"\bcredit\b", re.IGNORECASE)
CREDITS = re.compile(r"\bcredits\b", re.IGNORECASE)
SENTENCE_BREAK = re.compile(
    r"(?<!\bMr\.)(?<!\bDr\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[\"“(]*[A-Z])"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    documents = []
    contexts = []
    with ZipFile(args.corpus) as corpus:
        for document in sorted(corpus.namelist()):
            if not document.lower().endswith(".txt"):
                continue
            text = " ".join(corpus.read(document).decode("utf-8-sig").split())
            sentences = SENTENCE_BREAK.split(text)
            document_contexts = []
            for index, sentence in enumerate(sentences):
                matches = list(CREDIT.finditer(sentence))
                if matches:
                    document_contexts.append({
                        "id": f"{document}:{index + 1}",
                        "document": document,
                        "sentence": sentence,
                        "credit_offsets": [match.start() for match in matches],
                        "previous_sentence": sentences[index - 1] if index > 0 else "",
                        "next_sentence": sentences[index + 1] if index + 1 < len(sentences) else "",
                    })
            count = len(CREDIT.findall(text))
            if count != sum(len(row["credit_offsets"]) for row in document_contexts):
                raise ValueError(f"Occurrence count changed after splitting {document}")
            documents.append({
                "document": document,
                "credit_count": count,
                "credit_sentence_count": len(document_contexts),
                "credits_count": len(CREDITS.findall(text)),
            })
            contexts.extend(document_contexts)

    args.output.write_text(
        json.dumps({"documents": documents, "contexts": contexts}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
