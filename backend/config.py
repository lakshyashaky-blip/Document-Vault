import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-do-not-use-in-prod")
    JWT_ALGORITHM = "HS256"
    JWT_EXPIRY_HOURS = 24

    # --- Database ---
    # In production set DATABASE_URL to a postgres:// or postgresql:// URL.
    # Render exports "postgres://..." — SQLAlchemy 2.x requires "postgresql://",
    # so we rewrite the scheme automatically.
    _raw_db_url = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'vault.db')}")
    if _raw_db_url.startswith("postgres://"):
        _raw_db_url = _raw_db_url.replace("postgres://", "postgresql://", 1)
    SQLALCHEMY_DATABASE_URI = _raw_db_url
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_FOLDER = os.path.join(BASE_DIR, os.getenv("UPLOAD_FOLDER", "uploads"))
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 20 * 1024 * 1024))  # 20 MB
    ALLOWED_EXTENSIONS = {"pdf"}

    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

    # Genuinely free option, no card at all: Groq (console.groq.com/keys).
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    # Free alternative: Google Gemini via Google AI Studio (aistudio.google.com/apikey).
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"

    # ---- RAG settings ----
    # Chunking (sentence-aware): chunks are packed from whole sentences up to
    # CHUNK_SIZE characters; the last ~CHUNK_OVERLAP characters worth of
    # sentences are repeated at the start of the next chunk.
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

    TOP_K = int(os.getenv("TOP_K", 8))                  # best-matching passages sent to the LLM
    RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", 20))  # per-retriever pool before fusion
    RRF_K = 60                                          # reciprocal-rank-fusion constant

    # How the document is shown to the LLM:
    #  - "whole document" mode: if a document has at most FULL_CONTEXT_CHARS characters of
    #    text, the ENTIRE text is sent, so the model really reads and understands it
    #    (summaries, "what are the main points", questions spanning several pages...).
    #  - otherwise the best-matching passages are sent; for broad questions (summarise,
    #    main points...) up to OVERVIEW_CHUNKS passages spread across the document are sent.
    # Lower FULL_CONTEXT_CHARS if your LLM plan has a small tokens-per-minute limit.
    FULL_CONTEXT_CHARS = int(os.getenv("FULL_CONTEXT_CHARS", 20000))
    OVERVIEW_CHUNKS = int(os.getenv("OVERVIEW_CHUNKS", 14))
    # Reasoning models (e.g. gpt-oss) spend part of this budget "thinking"; too small a
    # value gives cut-off or empty answers.
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 2500))

    # "I don't know" gate: answer only if the best embedding similarity is at
    # least MIN_SIMILARITY, OR the best keyword (BM25) chunk contains at least
    # MIN_KEYWORD_COVERAGE of the question's meaningful words.
    MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", 0.25))
    MIN_KEYWORD_COVERAGE = float(os.getenv("MIN_KEYWORD_COVERAGE", 0.6))

    # What happens when retrieval finds nothing that clearly matches the question:
    #  False (default) - still ask the LLM, giving it passages from across the document, so it
    #                    answers the question as best it can or explains what the document covers.
    #  True            - skip the LLM and reply with a fixed "I couldn't find that" message.
    STRICT_GATE = os.getenv("STRICT_GATE", "false").lower() == "true"

    # Optional cross-encoder reranking of the fused candidates (more accurate,
    # but downloads a ~80 MB model the first time and adds latency).
    RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() == "true"
    RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Follow-up questions: how many previous Q&A turns the client may send back.
    HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", 6))

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class TestingConfig(Config):
    """In-memory SQLite DB and disabled embeddings for fast unit tests."""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    JWT_SECRET = "test-secret"
    UPLOAD_FOLDER = "/tmp/vault_test_uploads"
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024
    COOKIE_SECURE = False
    # Disable LLM calls in tests
    ANTHROPIC_API_KEY = ""
    GROQ_API_KEY = ""
    GEMINI_API_KEY = ""
