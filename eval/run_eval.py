#!/usr/bin/env python3
"""
Retrieval evaluation for The Vault's RAG pipeline.

Measures how often the *correct passage* is found, using a fixed set of questions with
known answers (eval/dataset.json) over a small document corpus (eval/corpus/).

    python eval/run_eval.py            # full comparison table (run from the repo root)
    python eval/run_eval.py --rerank   # also evaluate the optional cross-encoder reranker
    python eval/run_eval.py --quick    # only the production configuration

What it reports
---------------
For every answerable question a retrieved chunk counts as a HIT only if it contains the exact
evidence phrase that answers the question (eval/dataset.json -> "evidence"). So the numbers are
independent of how the text happens to be chunked.

  Hit@k            share of questions whose answer passage is in the top k results
  MRR              mean reciprocal rank of the answer passage (1.0 = always first)
  Answer sentence intact
                   share of answer sentences that stay whole inside one chunk (not cut in half)
  Gate             how well the "I don't know" gate separates answerable from unanswerable
                   questions, and how the MIN_SIMILARITY threshold trades the two off

Rows compare: fixed-size chunking (the original implementation) vs sentence-aware chunking,
and dense-only vs keyword(BM25)-only vs hybrid retrieval.

Add your own documents to eval/corpus/ (.txt with "=== PAGE n ===" markers, or .pdf) and your
own questions to eval/dataset.json to evaluate on your data.
"""
import argparse
import datetime
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

from utils.pdf_utils import chunk_text as sentence_chunker, extract_pages  # noqa: E402
from utils.retrieval import retrieve  # noqa: E402

PAGE_RE = re.compile(r"^=== PAGE (\d+) ===\s*$", re.M)
KS = (1, 3, 5)
TOP_K = 10
CANDIDATES = 20
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


# ---------------------------------------------------------------------------
# Corpus + chunkers
# ---------------------------------------------------------------------------

def load_corpus(path):
    """{filename: [{"page": n, "text": ...}]} from .txt (with page markers) and .pdf files."""
    docs = {}
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if name.lower().endswith(".txt"):
            parts = PAGE_RE.split(open(full, encoding="utf-8").read())
            if len(parts) == 1:
                pages = [{"page": 1, "text": parts[0].strip()}]
            else:
                pages = [{"page": int(parts[i]), "text": parts[i + 1].strip()} for i in range(1, len(parts), 2)]
        elif name.lower().endswith(".pdf"):
            pages, _ = extract_pages(full)
        else:
            continue
        docs[name] = pages
    return docs


def fixed_chunker(pages, chunk_size=800, overlap=150):
    """BASELINE: the original fixed-size character chunker (cuts text wherever the limit falls)."""
    chunks, idx = [], 0
    for p in pages:
        text = p["text"]
        start = 0
        while text and start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": p["page"], "chunk_index": idx, "text": piece})
                idx += 1
            if end == len(text):
                break
            start = end - overlap
    return chunks


CHUNKERS = {"fixed-size (original)": fixed_chunker, "sentence-aware": sentence_chunker}
PRODUCTION = ("sentence-aware", "hybrid")


def build_index(docs, chunker, embed_texts, chunk_size, overlap, tag):
    chunks = []
    for name, pages in docs.items():
        for c in chunker(pages, chunk_size=chunk_size, overlap=overlap):
            chunks.append(SimpleNamespace(
                id=f"{tag}|{name}|{c['chunk_index']}", document_id=name, page=c["page"],
                chunk_index=c["chunk_index"], text=c["text"], embedding_json=None))
    for c, vec in zip(chunks, embed_texts([c.text for c in chunks])):
        c.embedding_json = json.dumps(list(map(float, vec)))
    return chunks


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def has_evidence(chunk_text, evidence):
    return norm(evidence) in norm(chunk_text)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(questions, chunks, query_vectors, method, rerank=False, rerank_model=None,
             min_similarity=0.25, min_keyword_coverage=0.6):
    rows, rerank_ok = [], True
    for q in questions:
        res = retrieve(q["question"], query_vectors[q["id"]], chunks, top_k=TOP_K, candidates=CANDIDATES,
                       min_similarity=min_similarity, min_keyword_coverage=min_keyword_coverage,
                       rerank=rerank, rerank_model=rerank_model, method=method)
        rerank_ok = rerank_ok and (res.reranked or not rerank)
        row = {"id": q["id"], "answerable": q["answerable"], "grounded": res.grounded,
               "best_similarity": res.best_similarity, "keyword_coverage": res.keyword_coverage,
               "top": [f"{h.chunk.document_id}:p{h.chunk.page}" for h in res.hits[:3]]}
        if q["answerable"]:
            rank = next((i for i, h in enumerate(res.hits, 1) if has_evidence(h.chunk.text, q["evidence"])), None)
            row.update(rank=rank, style=q.get("style", ""), doc_at_1=bool(res.hits and res.hits[0].chunk.document_id == q["doc"]))
        rows.append(row)
    return rows, rerank_ok


def summarize(rows):
    ans = [r for r in rows if r["answerable"]]
    n = len(ans)
    out = {"n": n}
    for k in KS:
        out[f"hit@{k}"] = sum(1 for r in ans if r["rank"] and r["rank"] <= k) / n
    out["mrr"] = sum(1 / r["rank"] for r in ans if r["rank"]) / n
    out["doc@1"] = sum(1 for r in ans if r["doc_at_1"]) / n
    by_style = {}
    for style in sorted({r["style"] for r in ans}):
        sub = [r for r in ans if r["style"] == style]
        by_style[style] = {"n": len(sub), "hit@1": sum(1 for r in sub if r["rank"] == 1) / len(sub),
                           "hit@3": sum(1 for r in sub if r["rank"] and r["rank"] <= 3) / len(sub)}
    out["by_style"] = by_style
    return out


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")   # deliberately independent of the app's splitter


def answer_sentence(docs, doc, page, evidence):
    """The full sentence (from the source page) that contains the evidence phrase."""
    page_text = next(p["text"] for p in docs[doc] if p["page"] == page)
    for sentence in _SENTENCE_SPLIT.split(re.sub(r"\s+", " ", page_text)):
        if has_evidence(sentence, evidence):
            return sentence
    return evidence


def sentence_intact(questions, chunks, docs):
    """
    Share of answers whose WHOLE sentence sits inside a single chunk. A chunker that cuts text at a
    fixed character count splits some answer sentences across two chunks, so retrieval can only ever
    return half of the answer; sentence-aware chunking should keep this at 100%.
    """
    ans = [q for q in questions if q["answerable"]]
    ok = 0
    for q in ans:
        sentence = norm(answer_sentence(docs, q["doc"], q["page"], q["evidence"]))
        ok += any(c.document_id == q["doc"] and c.page == q["page"] and sentence in norm(c.text) for c in chunks)
    return ok / len(ans)


def gate_sweep(rows, min_keyword_coverage=0.6):
    out = []
    for thr in THRESHOLDS:
        def passes(r):
            return r["best_similarity"] >= thr or r["keyword_coverage"] >= min_keyword_coverage
        ans = [r for r in rows if r["answerable"]]
        una = [r for r in rows if not r["answerable"]]
        out.append({"threshold": thr,
                    "answerable_passed": sum(1 for r in ans if passes(r)) / len(ans),
                    "unanswerable_refused": sum(1 for r in una if not passes(r)) / len(una)})
    return out


def run_eval(embed_texts, embed_query, docs, questions, chunk_size=800, overlap=150, rerank=False,
             rerank_model=None, quick=False, min_similarity=0.25, min_keyword_coverage=0.6, embedder="unknown"):
    qvecs = {q["id"]: embed_query(q["question"]) for q in questions}
    report = {"meta": {"embedder": embedder, "date": datetime.datetime.now().isoformat(timespec="seconds"),
                       "documents": len(docs), "answerable": sum(q["answerable"] for q in questions),
                       "unanswerable": sum(not q["answerable"] for q in questions),
                       "chunk_size": chunk_size, "overlap": overlap, "top_k": TOP_K},
              "rows": [], "notes": []}
    methods = ["dense", "keyword", "hybrid"] + (["hybrid+rerank"] if rerank else [])
    chunkers = {k: v for k, v in CHUNKERS.items() if not quick or k == PRODUCTION[0]}
    production_rows = None

    for cname, chunker in chunkers.items():
        chunks = build_index(docs, chunker, embed_texts, chunk_size, overlap, tag=cname)
        intact = sentence_intact(questions, chunks, docs)
        for method in methods:
            if quick and method not in ("hybrid",):
                continue
            use_rerank = method == "hybrid+rerank"
            rows, ok = evaluate(questions, chunks, qvecs, "hybrid" if use_rerank else method, use_rerank, rerank_model,
                                min_similarity, min_keyword_coverage)
            if use_rerank and not ok:
                report["notes"].append("Reranker could not be loaded (is the cross-encoder model downloadable?) - "
                                       "the hybrid+rerank row fell back to plain hybrid and is NOT a rerank result.")
            report["rows"].append({"chunking": cname, "method": method, "chunks": len(chunks),
                                   "intact": intact, **summarize(rows)})
            if (cname, method) == PRODUCTION:
                production_rows = rows
    report["production"] = {"rows": production_rows, "gate": gate_sweep(production_rows, min_keyword_coverage),
                            "summary": summarize(production_rows)}
    return report


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x):
    return f"{x * 100:.0f}%"


def render_markdown(report):
    m = report["meta"]
    out = [f"# Retrieval evaluation", "",
           f"- Date: {m['date']}",
           f"- Embedding model: `{m['embedder']}`",
           f"- Corpus: {m['documents']} documents | Questions: {m['answerable']} answerable + {m['unanswerable']} unanswerable",
           f"- Chunking: up to {m['chunk_size']} chars, {m['overlap']} overlap | Retrieved per question: top {m['top_k']}",
           f"- With {m['answerable']} questions, one question = {100 / m['answerable']:.1f} percentage points; "
           f"treat differences smaller than ~8 points as noise.", ""]
    for note in report["notes"]:
        out += [f"> **Warning:** {note}", ""]

    out += ["## Retrieval accuracy (answerable questions)", "",
            "| Chunking | Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR | Right doc @1 | Answer sentence intact | Chunks |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in report["rows"]:
        star = " **(app default)**" if (r["chunking"], r["method"]) == PRODUCTION else ""
        out.append(f"| {r['chunking']} | {r['method']}{star} | {pct(r['hit@1'])} | {pct(r['hit@3'])} | {pct(r['hit@5'])} | "
                   f"{r['mrr']:.2f} | {pct(r['doc@1'])} | {pct(r['intact'])} | {r['chunks']} |")

    prod = report["production"]
    s = prod["summary"]
    out += ["", f"## App default (sentence-aware + hybrid): paraphrased vs word-for-word questions", "",
            "| Question style | n | Hit@1 | Hit@3 |", "|---|---|---|---|"]
    for style, v in s["by_style"].items():
        out.append(f"| {style} | {v['n']} | {pct(v['hit@1'])} | {pct(v['hit@3'])} |")

    out += ["", "## \"I don't know\" gate: MIN_SIMILARITY trade-off", "",
            "Answerable questions that pass the gate should be high; unanswerable questions that are refused should be high.", "",
            "| MIN_SIMILARITY | Answerable passed | Unanswerable refused |", "|---|---|---|"]
    for g in prod["gate"]:
        out.append(f"| {g['threshold']:.2f} | {pct(g['answerable_passed'])} | {pct(g['unanswerable_refused'])} |")

    misses = [r for r in prod["rows"] if r["answerable"] and not (r["rank"] and r["rank"] <= 3)]
    out += ["", "## Questions missed in the top 3 (app default)", ""]
    if not misses:
        out.append("None.")
    for r in misses:
        out.append(f"- `{r['id']}`: answer rank = {r['rank'] or 'not in top 10'}; retrieved {', '.join(r['top'])}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Evaluate retrieval accuracy of the Vault RAG pipeline.")
    ap.add_argument("--corpus", default=os.path.join(HERE, "corpus"))
    ap.add_argument("--dataset", default=os.path.join(HERE, "dataset.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="sentence-transformers model name")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=150)
    ap.add_argument("--rerank", action="store_true", help="also evaluate the cross-encoder reranker")
    ap.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--quick", action="store_true", help="only the app's default configuration")
    args = ap.parse_args()

    from flask import Flask
    app = Flask(__name__)
    app.config["EMBEDDING_MODEL"] = args.model     # utils.embeddings reads the model name from the app config

    docs = load_corpus(args.corpus)
    questions = json.load(open(args.dataset, encoding="utf-8"))["questions"]
    print(f"Loaded {len(docs)} documents and {len(questions)} questions. Loading embedding model {args.model} ...")

    with app.app_context():
        from utils.embeddings import embed_texts, embed_query
        report = run_eval(embed_texts, embed_query, docs, questions, args.chunk_size, args.overlap,
                          args.rerank, args.rerank_model, args.quick, embedder=args.model)

    md = render_markdown(report)
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    for name in (f"{stamp}.md", "latest.md"):
        open(os.path.join(args.out, name), "w", encoding="utf-8").write(md)
    json.dump(report, open(os.path.join(args.out, "latest.json"), "w"), indent=2)
    print("\n" + md)
    print(f"Saved to {os.path.join(args.out, 'latest.md')}")


if __name__ == "__main__":
    main()
