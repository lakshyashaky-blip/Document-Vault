# Retrieval evaluation

Measures how often the RAG pipeline finds the **right passage** for a question, so changes
(chunk size, retrieval method, thresholds) can be judged with numbers instead of guesses.

## Run it

From the repo root, with the backend virtualenv active:

```bash
python eval/run_eval.py              # full comparison (about a minute; loads the embedding model once)
python eval/run_eval.py --quick      # only the app's default configuration
python eval/run_eval.py --rerank     # also evaluate the cross-encoder reranker (~80 MB model download)
python eval/run_eval.py --chunk-size 400 --overlap 80    # try other chunking settings
```

Results are printed and saved to `eval/results/latest.md` (plus a timestamped copy and
`latest.json`).

## What is in here

| File | Purpose |
|---|---|
| `corpus/*.txt` | 6 sample documents (hostel handbook, library policy, leave policy, lease, ML lecture notes, Flask ops guide). Pages are marked with `=== PAGE n ===`. They deliberately share vocabulary (fees, fines, deposits, notice periods) so the retriever has to tell similar content apart. |
| `dataset.json` | 24 **answerable** questions - each with the document, page and the exact `evidence` phrase that answers it - plus 6 **unanswerable** ones (3 near-topic, 2 adjacent-topic, 1 off-topic). Half of the answerable questions are word-for-word style (`lexical`), half are rephrased (`paraphrase`). |
| `run_eval.py` | The harness. It uses the same chunker, BM25 and fusion code as the app. |

## How to read the results

- A retrieved chunk is a **hit** only if it contains the exact evidence phrase, so the score does
  not depend on how the text happened to be chunked.
- **Hit@k** - share of questions whose answer passage is among the top k results.
  **MRR** - average of 1/rank of the answer passage (1.0 = always ranked first).
- **Right doc @1** - how often the top result comes from the correct document.
- **Answer sentence intact** - share of answers whose whole sentence sits inside one chunk. It does
  not depend on the embedding model.
- **Gate table** - for each `MIN_SIMILARITY` value, how many answerable questions would still be
  answered and how many unanswerable ones would be refused. Pick the value where both are
  acceptable and put it in `.env`.
- **Paraphrased vs word-for-word** - hybrid search should help most on the questions where
  keyword and embedding search disagree.

With 24 answerable questions, **one question is 4.2 percentage points**. Treat differences smaller
than about 8 points as noise, and add more questions before drawing conclusions.

## Measured while building this (embedding-independent)

These numbers do not need the embedding model, so they were measured during development;
everything involving embeddings (dense and hybrid rows, the gate table) must be produced by
running the script on your machine.

| Check | Result |
|---|---|
| Keyword (BM25) only, sentence-aware chunks | Hit@1 71%, Hit@3 83%, Hit@5 96%, MRR 0.80 |
| Keyword (BM25) only, fixed-size chunks | Hit@1 71%, Hit@3 83%, Hit@5 96%, MRR 0.79 |
| Answer sentence intact, chunk size 800 (app default) | fixed-size 100% / sentence-aware 100% |
| Answer sentence intact, chunk size 400 | fixed-size 96% / sentence-aware 100% |
| Answer sentence intact, chunk size 300 | fixed-size 71% / sentence-aware 100% |

**Honest reading:** on this corpus, at the default chunk size, sentence-aware chunking does not
change retrieval accuracy. The sample pages are short (about 1,000 characters), so chunk
boundaries rarely fall inside an answer. Its benefit is that chunks, and therefore the citations
shown to users, are always whole sentences, and that answers survive small chunk sizes. Real PDF
pages are longer: drop a few of your own PDFs into `corpus/` and add questions about them to see
the effect on realistic documents.

## Add your own documents and questions

1. Put `.txt` files (with `=== PAGE n ===` markers) or `.pdf` files in `eval/corpus/`.
2. Add entries to `dataset.json`:
   ```json
   {"id": "x01", "question": "How long is the notice period?", "doc": "contract.pdf", "page": 4,
    "evidence": "sixty (60) days written notice", "style": "lexical", "answerable": true}
   ```
   The `evidence` must be a short phrase copied from that page (it must appear exactly once there).
   Unanswerable questions only need `id`, `question` and `"answerable": false`.
3. Run `python -m pytest tests/test_eval_harness.py` - it checks that every evidence phrase really
   appears on its page - then run the evaluation again.

Do not put private documents in a public repository.

## Quoting the numbers on a resume

Only quote numbers from **your own run** of `eval/run_eval.py`, and say how they were measured.
For example (fill in the blanks from `eval/results/latest.md`):

> Built a retrieval-evaluation harness (30 questions over 6 documents, Hit@k / MRR). Hybrid
> BM25 + embedding search reached Hit@3 of __% (MRR 0.__) versus __% for embeddings alone.

Keep the claim modest if the improvement is within the noise band described above.
