"""
Rebuild the RAG chunks (and embeddings) for documents that are already in the vault,
using the current sentence-aware chunker. No re-upload needed.

    cd backend
    python reindex.py            # every document of every user
    python reindex.py <doc_id>   # just one document
"""
import sys

from app import create_app
from extensions import db
from models import Document
from utils.indexing import index_document


def main(doc_id=None):
    app = create_app()
    with app.app_context():
        query = Document.query
        if doc_id:
            query = query.filter_by(id=doc_id)
        docs = query.all()
        if not docs:
            print("No matching documents found.")
            return

        for doc in docs:
            count = index_document(doc, app.config)
            db.session.commit()
            print(f"{doc.filename}: {count} chunks")
        print(f"Done — re-indexed {len(docs)} document(s).")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
