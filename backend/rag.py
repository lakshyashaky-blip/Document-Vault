import json
import re

import numpy as np
from flask import Blueprint, request, jsonify, g, current_app, Response, stream_with_context

from models import Chunk, Document
from utils.security import login_required
from utils.embeddings import embed_query
from utils.retrieval import retrieve
from utils.llm import (
    llm_settings, configured_providers, stream_answer, complete_answer, NoProviderConfigured,
)

rag_bp = Blueprint("rag", __name__, url_prefix="/api/rag")


SYSTEM_PROMPT = """You are an expert assistant who helps the user truly understand their own \
documents. Each message gives you the document text (the complete document, or numbered \
passages taken from it), tagged like [1], [2], ... with the filename and page number, followed \
by the user's question.

How to answer:
- READ and UNDERSTAND the text, then answer in your own words. Do not just copy sentences or \
match keywords: explain, summarise, compare, connect information across passages and pages, \
do simple calculations, and draw sensible conclusions the text supports.
- Match the question. For "what is this about / summarise / main points" give a clear overview \
of the whole document. For a specific question, give the specific answer first, then brief \
supporting detail. For "why / how", explain the reasoning.
- Facts must come from the provided text only - never invent details or use outside knowledge \
for facts about the document. If something is only partly covered, say what the document does \
say and what it doesn't.
- If the text truly does not contain the answer, say so plainly and mention what the document \
does cover instead.
- Cite the passages you used with their numbers in square brackets right after the claim, \
e.g. [2] or [1][3]. Use only the numbers, not filenames or page numbers.
- Earlier chat turns are only there to resolve follow-up questions ("what about the second \
point?"). Re-check facts against the current text.
- Write clearly and naturally. Use short paragraphs or bullet points for longer answers, and \
keep simple questions short.
"""

NOT_FOUND_ANSWER = (
    "I couldn't find anything in {scope} that answers that question, so I'd rather not guess. "
    "Try rephrasing it, using words that appear in the document, or asking about something else."
)

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
MAX_QUESTION_CHARS = 2000
MAX_HISTORY_CHARS = 1500
MAX_EXCERPT_CHARS = 1500       # excerpt text shown in the UI per source (the LLM gets the full text)
SHORT_QUESTION_WORDS = 12

# Questions about the document as a whole: top-k keyword/semantic matching can't answer these,
# so they get passages from across the whole document instead.
BROAD_QUESTION_RE = re.compile(
    r"\b(summar\w*|overview|outline|gist|tl;?\s?dr|recap|in short|brief(ly)?"
    r"|main (points?|ideas?|topics?|takeaways?|themes?|sections?)"
    r"|key (points?|ideas?|takeaways?|topics?|details?|dates?|facts?|terms?|figures?|names?)"
    r"|important (points?|details?|dates?|things?)"
    r"|(what|which)\s+(is|are|was|were|does)\b.{0,25}\b(document|pdf|file|paper|doc|text|report|resume|assignment)\b"
    r"|about (this|the|my) (document|pdf|file|paper|doc|report|resume|assignment)"
    r"|(explain|describe|tell me about|walk me through) (this|the|my) (document|pdf|file|paper|doc|report|resume|assignment)"
    r"|what is it about|what does it say|list (all|every|the))\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_broad_question(question):
    return bool(BROAD_QUESTION_RE.search(question))


def _clean_history(raw_history, max_turns):
    """
    Validate the chat history sent by the client: only user/assistant text, trimmed,
    alternating roles, starting with a user turn, at most `max_turns` Q&A pairs.
    """
    if not isinstance(raw_history, list):
        return []
    cleaned = []
    for item in raw_history[-max_turns * 2:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()[:MAX_HISTORY_CHARS]
        if not content:
            continue
        expected = "user" if not cleaned or cleaned[-1]["role"] == "assistant" else "assistant"
        if role != expected:
            continue
        cleaned.append({"role": role, "content": content})
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()  # an unanswered question: drop it so roles keep alternating
    return cleaned


def _retrieval_query(question, history):
    """
    Short follow-ups ("what about the second point?") carry almost no searchable
    meaning on their own, so borrow the previous question's words for retrieval.
    The LLM still receives the original question plus the real chat history.
    """
    if history and len(question.split()) <= SHORT_QUESTION_WORDS:
        previous_questions = [m["content"] for m in history if m["role"] == "user"]
        if previous_questions:
            return f"{previous_questions[-1]} {question}"
    return question


def _spread_sample(chunks, k):
    """Pick `k` chunks evenly spaced through the document (chunks sorted in reading order)."""
    if k <= 0 or not chunks:
        return []
    if len(chunks) <= k:
        return list(chunks)
    idx = sorted({int(round(i)) for i in np.linspace(0, len(chunks) - 1, k)})
    return [chunks[i] for i in idx]


def _overview_chunks(chunks, hits, limit):
    """
    Passages for a question about the whole document: a few best matches (so the question's
    topic is still covered) plus the rest of the slots spread evenly across the document,
    returned in reading order.
    """
    keep_hits = min(len(hits), max(2, limit // 3))
    chosen = {h.chunk.id: h.chunk for h in hits[:keep_hits]}
    ordered = sorted(chunks, key=lambda c: (c.document_id, c.chunk_index))
    remaining = [c for c in ordered if c.id not in chosen]
    for c in _spread_sample(remaining, limit - len(chosen)):
        chosen[c.id] = c
    return sorted(chosen.values(), key=lambda c: (c.document_id, c.chunk_index))


def _passage(doc_id, filename, page, text, similarity=None):
    return {"document_id": doc_id, "filename": filename, "page": page, "text": text, "similarity": similarity}


def _build_context(passages, intro):
    blocks = [f"[{n}] (source: {p['filename']}, page {p['page']})\n{p['text']}"
              for n, p in enumerate(passages, start=1)]
    return intro + "\n\n" + "\n\n---\n\n".join(blocks)


def _source_dicts(passages):
    out = []
    for n, p in enumerate(passages, start=1):
        text = p["text"]
        out.append({
            "n": n,
            "document_id": p["document_id"],
            "filename": p["filename"],
            "page": p["page"],
            "similarity": None if p["similarity"] is None else round(p["similarity"], 4),
            "excerpt": text if len(text) <= MAX_EXCERPT_CHARS else text[:MAX_EXCERPT_CHARS].rstrip() + " …",
        })
    return out


def _cited_numbers(answer, max_n):
    return sorted({int(n) for n in CITATION_RE.findall(answer) if 1 <= int(n) <= max_n})


def _plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def _prepare(data):
    """
    Everything that must happen before generating an answer: validate input, decide how to
    show the document to the model, retrieve, and decide whether the question is answerable.
    Returns (plan, error_response). `plan` is a plain dict so it stays usable inside a
    streaming response.

    Modes:
      full       - the whole document fits in the LLM context: send all of it
      overview   - broad question on a big document: passages spread across the document
      retrieval  - specific question on a big document: hybrid-search best passages
      weak       - nothing matched clearly: passages from across the document, and the model is
                   told to say so honestly (unless STRICT_GATE=true, which refuses without an LLM call)
    """
    question = (data.get("question") or "").strip()
    document_id = data.get("document_id")

    if not question:
        return None, (jsonify({"error": "Question is required"}), 400)
    if len(question) > MAX_QUESTION_CHARS:
        return None, (jsonify({"error": f"Question is too long (max {MAX_QUESTION_CHARS} characters)"}), 400)

    cfg = llm_settings(current_app.config)
    if not configured_providers(cfg):
        return None, (jsonify({
            "error": "RAG answering is not configured on this server. "
                     "Set ANTHROPIC_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY in the backend .env file."
        }), 503)

    scope = "this document" if document_id else "your documents"
    base = {"cfg": cfg, "question": question, "scope": scope}
    history = _clean_history(data.get("history"), current_app.config["HISTORY_TURNS"])

    # ---- mode "full": the whole document fits, so let the model read all of it ----
    if document_id:
        doc = Document.query.filter_by(id=document_id, user_id=g.current_user.id).first()
        if doc:
            pages = [p for p in json.loads(doc.pages_json) if (p.get("text") or "").strip()]
            total_chars = sum(len(p["text"].strip()) for p in pages)
            if pages and total_chars <= current_app.config["FULL_CONTEXT_CHARS"]:
                passages = [_passage(doc.id, doc.filename, p["page"], p["text"].strip()) for p in pages]
                context = _build_context(
                    passages, f"This is the COMPLETE text of the document \"{doc.filename}\", one numbered block per page.")
                return {**base, "grounded": True, "mode": "full", "passages": passages,
                        "retrieval": None,
                        "note": f"Read the whole document ({_plural(len(pages), 'page')}).",
                        "messages": history + [{"role": "user", "content": f"{context}\n\nQuestion: {question}"}]}, None

    # ---- retrieval modes (the document is too big to send whole, or no document selected) ----
    query = Chunk.query.filter_by(user_id=g.current_user.id)   # always scoped to the current user
    if document_id:
        query = query.filter_by(document_id=document_id)
    candidate_chunks = query.all()

    if not candidate_chunks:
        if document_id:
            msg = ("This document has no searchable text, so there is nothing to answer from. "
                   "It may be a scanned image (OCR isn't supported yet) - try a text-based PDF, "
                   "or use Re-index if it was uploaded before indexing was set up.")
        else:
            msg = "You don't have any processed documents to search yet. Upload a PDF first."
        return {**base, "grounded": False, "passages": [], "retrieval": None, "message": msg, "mode": "none"}, None

    search_text = _retrieval_query(question, history)
    result = retrieve(
        search_text,
        embed_query(search_text),
        candidate_chunks,
        top_k=current_app.config["TOP_K"],
        candidates=current_app.config["RETRIEVAL_CANDIDATES"],
        rrf_k=current_app.config["RRF_K"],
        min_similarity=current_app.config["MIN_SIMILARITY"],
        min_keyword_coverage=current_app.config["MIN_KEYWORD_COVERAGE"],
        rerank=current_app.config["RERANK_ENABLED"],
        rerank_model=current_app.config["RERANK_MODEL"],
    )
    retrieval_info = {
        "best_similarity": round(result.best_similarity, 4),
        "keyword_coverage": round(result.keyword_coverage, 2),
        "reranked": result.reranked,
    }

    broad = is_broad_question(question) or (history and len(question.split()) <= 3)
    if broad:
        mode = "overview"
    elif result.grounded:
        mode = "retrieval"
    elif current_app.config.get("STRICT_GATE", False):
        return {**base, "grounded": False, "passages": [], "retrieval": retrieval_info, "mode": "none",
                "message": NOT_FOUND_ANSWER.format(scope=scope)}, None
    else:
        mode = "weak"   # nothing matched clearly: let the model look at the document and say so itself

    if mode == "retrieval":
        chunks = [h.chunk for h in result.hits]
    else:
        chunks = _overview_chunks(candidate_chunks, result.hits, current_app.config["OVERVIEW_CHUNKS"])
    similarity = {h.chunk.id: h.dense for h in result.hits}

    doc_lookup = {d.id: d.filename for d in Document.query.filter(
        Document.id.in_({c.document_id for c in chunks}), Document.user_id == g.current_user.id).all()}
    passages = [_passage(c.document_id, doc_lookup.get(c.document_id, "unknown"), c.page, c.text,
                         similarity.get(c.id)) for c in chunks]

    if mode == "overview":
        intro = ("These are passages taken from across the document (not necessarily all of it). "
                 "Answer the question based on them.")
        note = f"Read {_plural(len(passages), 'passage')} spread across the document."
    elif mode == "weak":
        intro = ("The search did not find passages that clearly match the question. These are passages "
                 "from across the document. If they do not contain the answer, say so plainly, then briefly "
                 "explain what the document does cover so the user can ask a better question.")
        note = (f"No passage matched the question strongly (best match {round(result.best_similarity * 100)}%), "
                f"so I read {_plural(len(passages), 'passage')} spread across the document.")
    else:
        intro = "These are the passages of the document that best match the question."
        note = f"Searched the document and used the {_plural(len(passages), 'best-matching passage')}."

    context = _build_context(passages, intro)
    return {**base, "grounded": True, "mode": mode, "passages": passages, "retrieval": retrieval_info,
            "note": note,
            "messages": history + [{"role": "user", "content": f"{context}\n\nQuestion: {question}"}]}, None


def _finish(plan, answer):
    """Sources + citation info for the final response."""
    all_sources = _source_dicts(plan["passages"])
    cited = _cited_numbers(answer, len(all_sources))
    if plan["mode"] == "full":
        # Every page was read; only list the ones the answer actually relied on.
        return [s for s in all_sources if s["n"] in cited], cited
    return all_sources, cited


def _sse(event, payload):
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@rag_bp.post("/ask")
@login_required
def ask():
    """Non-streaming variant (kept for simple clients and scripts)."""
    plan, error = _prepare(request.get_json(silent=True) or {})
    if error:
        return error

    if not plan["grounded"]:
        return jsonify({"answer": plan["message"], "sources": [], "cited": [],
                        "grounded": False, "mode": plan["mode"], "retrieval": plan["retrieval"]}), 200

    try:
        provider, answer = complete_answer(plan["cfg"], SYSTEM_PROMPT, plan["messages"],
                                           max_tokens=plan["cfg"]["LLM_MAX_TOKENS"])
    except Exception as exc:
        return jsonify({"error": f"Failed to generate an answer: {exc}"}), 502

    sources, cited = _finish(plan, answer)
    return jsonify({
        "answer": answer, "sources": sources, "cited": cited, "grounded": True,
        "mode": plan["mode"], "note": plan["note"], "provider": provider, "retrieval": plan["retrieval"],
    }), 200


@rag_bp.post("/ask/stream")
@login_required
def ask_stream():
    """
    Server-Sent Events. Event order:
        sources  - (retrieval/overview modes) the passages used, sent first so the UI can show them
        token    - {"text": "..."} repeated while the answer is generated
        done     - final summary: full answer, sources (in whole-document mode only the cited
                   pages), which were cited, mode, provider, retrieval stats
        error    - something failed after the stream started
    When the question can't be answered from the documents, a single `done` event
    with grounded=false is sent and no LLM call is made.
    """
    plan, error = _prepare(request.get_json(silent=True) or {})
    if error:
        return error  # normal JSON error response (validation / not configured)

    def generate():
        if not plan["grounded"]:
            yield _sse("done", {"answer": plan["message"], "grounded": False, "cited": [],
                                "mode": plan["mode"], "retrieval": plan["retrieval"]})
            return

        if plan["mode"] != "full":
            yield _sse("sources", {"sources": _source_dicts(plan["passages"])})

        answer_parts, provider = [], None
        try:
            for kind, value in stream_answer(plan["cfg"], SYSTEM_PROMPT, plan["messages"],
                                             max_tokens=plan["cfg"]["LLM_MAX_TOKENS"]):
                if kind == "provider":
                    provider = value
                else:
                    answer_parts.append(value)
                    yield _sse("token", {"text": value})
        except NoProviderConfigured as exc:
            yield _sse("error", {"error": str(exc)})
            return
        except Exception as exc:
            yield _sse("error", {"error": f"Failed to generate an answer: {exc}"})
            return

        answer = "".join(answer_parts)
        sources, cited = _finish(plan, answer)
        yield _sse("done", {
            "answer": answer, "grounded": True, "cited": cited, "sources": sources,
            "mode": plan["mode"], "note": plan["note"], "provider": provider,
            "retrieval": plan["retrieval"],
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
