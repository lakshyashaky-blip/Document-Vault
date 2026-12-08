import os

from flask import Flask, request, send_from_directory
from flask_cors import CORS

from config import Config
from extensions import db
from auth import auth_bp
from documents import documents_bp
from rag import rag_bp

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")


def create_app(config_object=None):
    app = Flask(__name__, static_folder=None)

    if config_object is None:
        app.config.from_object(Config)
    else:
        app.config.from_object(config_object)

    os.makedirs(os.path.join(os.path.dirname(__file__), "instance"), exist_ok=True)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # Cookies carry the session, so we need credentials + a concrete origin (not "*")
    allowed_origins = os.getenv(
        "CORS_ORIGINS", "http://localhost:5000,http://127.0.0.1:5000"
    ).split(",")
    CORS(app, supports_credentials=True, origins=allowed_origins)

    db.init_app(app)
    with app.app_context():
        db.create_all()

    app.register_blueprint(auth_bp)
    app.register_blueprint(documents_bp)
    app.register_blueprint(rag_bp)

    # Serve the plain HTML/JS frontend from the same origin (simplifies cookie handling)
    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/<path:path>")
    def frontend_files(path):
        full_path = os.path.join(FRONTEND_DIR, path)
        if os.path.isfile(full_path):
            return send_from_directory(FRONTEND_DIR, path)
        return send_from_directory(FRONTEND_DIR, "index.html")

    # Logged-in pages and API data must never be cached by the browser. Otherwise the
    # Back button after logout can show a stale copy of a private page.
    @app.after_request
    def no_cache_private_content(resp):
        is_api = request.path.startswith("/api/")
        is_html = resp.mimetype == "text/html"
        if is_api or is_html:
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
        return resp

    @app.errorhandler(413)
    def too_large(e):
        return {"error": "File exceeds the 20 MB limit"}, 413

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000, use_reloader=False)
