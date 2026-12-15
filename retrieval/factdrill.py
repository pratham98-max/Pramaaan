"""FactDrill .xlsx to evidence documents and claim queries (``python -m retrieval.factdrill``)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import openpyxl

from apps.api.core.config import get_settings
from retrieval.build_corpus import CorpusDoc, _make_doc_id, write_corpus_jsonl
from retrieval.build_index import build_index_from_corpus
from retrieval.embed import SentenceTransformerEmbedder
from retrieval.eval_retrieval import RetrievalQuery

# The language is a word in the file name; "website" is shared across languages (newsChecker).
LANGS = {
    "assamese": "as",
    "bangla": "bn",
    "burmese": "my",
    "english": "en",
    "gujrati": "gu",
    "hindi": "hi",
    "malayalam": "ml",
    "marathi": "mr",
    "odia": "or",
    "punjabi": "pa",
    "sinhala": "si",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}
# Matches "29-01-2019 13:55:00" and WebQoof's "First Published: 13/05/2020 at 10:26 AM".
DATE = re.compile(r"(\d{2})[-/](\d{2})[-/](\d{4})")


def read_factdrill(
    directory: Path,
) -> tuple[list[CorpusDoc], list[RetrievalQuery], dict[str, Counter[str]]]:
    """Read every .xlsx in `directory`; also count, per file, the rows skipped and why."""
    docs: list[CorpusDoc] = []
    queries: list[RetrievalQuery] = []
    skipped: dict[str, Counter[str]] = {}
    seen: set[str] = set()
    for path in sorted(directory.glob("*.xlsx")):
        lang = next((LANGS[w] for w in path.stem.split("_") if w in LANGS), "en")
        reasons = skipped[path.name] = Counter()
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        rows = book.active.iter_rows(values_only=True)
        header = next(rows, ())
        for values in rows:
            row = {
                str(k): str(v).strip()
                for k, v in zip(header, values, strict=False)
                if v is not None
            }
            if not any(row.values()):
                reasons["blank row"] += 1
                continue
            # factchecker_modified keeps the fact-check in article_link; its `link` is the post.
            url = row.get("article_link" if "article_link" in header else "link", "")
            title, body = row.get("title", ""), row.get("investigation", "")[:1000]
            if not url.startswith("http"):
                reasons["no link"] += 1
            elif not (title or body):
                reasons["no title or investigation"] += 1
            elif url in seen:
                reasons["duplicate link"] += 1
            else:
                seen.add(url)
                text = f"{title} {body}".strip()
                date = DATE.search(row.get("publish_date", ""))
                source = row.get("website") or path.stem
                doc = CorpusDoc(
                    doc_id=_make_doc_id(url, text),
                    source=source,
                    url=url,
                    lang=lang,
                    # Investigation text is searched but not shown (FactDrill has no licence).
                    title=(title or f"Fact-check by {source}")[:300],  # EvidenceItem.title
                    text=text,
                    published_at="-".join(date.groups()[::-1]) if date else "unknown",
                )
                docs.append(doc)
                if claim := row.get("claim"):
                    queries.append(RetrievalQuery(doc.doc_id, claim, {doc.doc_id}, lang))
        book.close()
    return docs, queries, skipped


def load_factdrill(directory: Path) -> tuple[list[CorpusDoc], list[RetrievalQuery]]:
    """Return one document per unique fact-check URL and one query per row that has a claim."""
    docs, queries, _ = read_factdrill(directory)
    return docs, queries


def main() -> None:
    """Build retrieval/index from data/raw/factdrill with the configured embedder."""
    out = Path("retrieval/index")
    docs, queries, skipped = read_factdrill(Path("data/raw/factdrill"))
    for name, reasons in skipped.items():
        print(f"{name}: skipped {dict(reasons)}")
    print(f"docs {len(docs)}, queries {len(queries)}")
    print(f"docs per language: {dict(Counter(d.lang for d in docs).most_common())}")
    if not docs:
        raise SystemExit("no FactDrill documents in data/raw/factdrill; index left unchanged")

    model = str(get_settings().models_config["retrieval"]["embedder"])
    if not Path(model).is_dir():  # otherwise sentence-transformers would try to download it
        raise SystemExit(f"embedder not found: {model}")
    write_corpus_jsonl(out / "corpus.jsonl", docs)
    index = build_index_from_corpus(out / "corpus.jsonl", out, SentenceTransformerEmbedder(model))
    print(f"Built {index.backend} index with {len(index.docs)} docs in {out}")


if __name__ == "__main__":
    main()
