"""Chunk + embed a document's pages and store the result as Chunk rows."""
import json

from extensions import db
from models import Chunk
from utils.pdf_utils import chunk_text
from utils.embeddings import embed_texts


def index_document(doc, config, chunk_fn=None, embed_fn=None):
    """
    (Re)build the RAG chunks for `doc` from its stored pages. Any existing chunks
    are replaced. Does not commit — the caller owns the transaction.
    `chunk_fn` / `embed_fn` default to the real implementations; callers (and tests)
    can pass their own. Returns the number of chunks created.
    """
    chunk_fn = chunk_fn or chunk_text
    embed_fn = embed_fn or embed_texts
    Chunk.query.filter_by(document_id=doc.id).delete()

    pages = json.loads(doc.pages_json)
    raw_chunks = chunk_fn(
        pages,
        chunk_size=config["CHUNK_SIZE"],
        overlap=config["CHUNK_OVERLAP"],
    )
    if not raw_chunks:
        return 0

    vectors = embed_fn([c["text"] for c in raw_chunks])
    for c, vec in zip(raw_chunks, vectors):
        db.session.add(
            Chunk(
                document_id=doc.id,
                user_id=doc.user_id,
                page=c["page"],
                chunk_index=c["chunk_index"],
                text=c["text"],
                embedding_json=json.dumps(vec),
            )
        )
    return len(raw_chunks)
