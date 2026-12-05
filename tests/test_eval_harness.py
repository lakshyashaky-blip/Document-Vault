"""
Tests for the retrieval-evaluation harness (eval/run_eval.py) and its dataset.

They use a fake embedder, so they check that the dataset is correct and the harness computes
sensible metrics - NOT how accurate the real embedding model is (run `python eval/run_eval.py`
for that).
"""
import json
import os
import re
import sys

import pytest

from conftest import fake_embed

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))

import run_eval as E  # noqa: E402

DATASET = os.path.join(ROOT, "eval", "dataset.json")
CORPUS = os.path.join(ROOT, "eval", "corpus")


@pytest.fixture(scope="module")
def questions():
    return json.load(open(DATASET, encoding="utf-8"))["questions"]


@pytest.fixture(scope="module")
def docs():
    return E.load_corpus(CORPUS)


def _fake_embed_texts(texts):
    return [fake_embed(t).tolist() for t in texts]


class TestDataset:
    def test_size_is_between_20_and_30_answerable_questions(self, questions):
        answerable = [q for q in questions if q["answerable"]]
        assert 20 <= len(answerable) <= 30
        assert len([q for q in questions if not q["answerable"]]) >= 5

    def test_ids_are_unique(self, questions):
        ids = [q["id"] for q in questions]
        assert len(ids) == len(set(ids))

    def test_every_evidence_phrase_appears_exactly_once_on_its_page(self, questions, docs):
        """Keeps the ground truth honest: the evidence must really be on the stated page."""
        def norm(t):
            return re.sub(r"\s+", " ", t).lower()

        for q in (x for x in questions if x["answerable"]):
            page_text = next(p["text"] for p in docs[q["doc"]] if p["page"] == q["page"])
            assert norm(page_text).count(norm(q["evidence"])) == 1, q["id"]

    def test_corpus_loads_with_page_numbers(self, docs):
        assert len(docs) >= 5
        for pages in docs.values():
            assert [p["page"] for p in pages] == list(range(1, len(pages) + 1))
            assert all(p["text"] for p in pages)

    def test_both_question_styles_are_present(self, questions):
        styles = {q["style"] for q in questions if q["answerable"]}
        assert styles == {"lexical", "paraphrase"}


@pytest.fixture(scope="module")
def report(questions, docs):
    return E.run_eval(_fake_embed_texts, fake_embed, docs, questions, embedder="fake")


class TestHarness:
    def test_compares_both_chunkers_and_all_three_retrievers(self, report):
        combos = {(r["chunking"], r["method"]) for r in report["rows"]}
        assert combos == {(c, m) for c in E.CHUNKERS for m in ("dense", "keyword", "hybrid")}

    def test_metrics_are_consistent(self, report):
        for r in report["rows"]:
            assert 0 <= r["hit@1"] <= r["hit@3"] <= r["hit@5"] <= 1
            assert r["hit@1"] <= r["mrr"] <= 1
            assert 0 <= r["intact"] <= 1 and r["n"] == 24

    def test_sentence_aware_chunking_keeps_answer_sentences_whole(self, report):
        rows = {(r["chunking"], r["method"]): r for r in report["rows"]}
        assert rows[("sentence-aware", "hybrid")]["intact"] == 1.0

    def test_keyword_retrieval_regression_guard(self, report):
        """BM25 does not depend on the embedder, so this guards the tokenizer / BM25 code."""
        rows = {(r["chunking"], r["method"]): r for r in report["rows"]}
        assert rows[("sentence-aware", "keyword")]["hit@5"] >= 0.85

    def test_gate_sweep_is_monotonic(self, report):
        gate = report["production"]["gate"]
        passed = [g["answerable_passed"] for g in gate]
        refused = [g["unanswerable_refused"] for g in gate]
        assert passed == sorted(passed, reverse=True)       # stricter threshold -> fewer answers allowed
        assert refused == sorted(refused)                   # ...and more refusals

    def test_markdown_report_has_every_section(self, report):
        md = E.render_markdown(report)
        for heading in ("# Retrieval evaluation", "## Retrieval accuracy", "## \"I don't know\" gate",
                        "## Questions missed in the top 3"):
            assert heading in md
        assert "app default" in md

    def test_quick_mode_runs_only_the_app_configuration(self, questions, docs):
        rep = E.run_eval(_fake_embed_texts, fake_embed, docs, questions, quick=True, embedder="fake")
        assert [(r["chunking"], r["method"]) for r in rep["rows"]] == [E.PRODUCTION]

    def test_fixed_chunker_still_matches_the_original_implementation(self):
        pages = [{"page": 1, "text": "x" * 1700}]
        chunks = E.fixed_chunker(pages, 800, 150)
        assert [len(c["text"]) for c in chunks] == [800, 800, 400]
