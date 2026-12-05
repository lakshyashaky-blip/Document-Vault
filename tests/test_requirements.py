"""Guards against requirements.txt typos and the known httpx/groq/anthropic clash."""
import os
import re

REQ = os.path.join(os.path.dirname(__file__), "..", "backend", "requirements.txt")


def _lines():
    with open(REQ) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]


def test_every_line_is_a_valid_requirement():
    for ln in _lines():
        assert re.match(r"^[A-Za-z0-9_.\-]+(\[[A-Za-z0-9_,\-]+\])?\s*(==|>=|<=|<|>|~=)\s*[0-9A-Za-z.*]+(\s*,\s*(<|>|<=|>=|!=)\s*[0-9A-Za-z.*]+)?$", ln), f"suspicious line: {ln!r}"


def test_core_packages_are_present():
    names = {re.split(r"[=<>~! ]", ln)[0].lower() for ln in _lines()}
    for required in ("flask", "flask-cors", "flask-sqlalchemy", "pyjwt", "bcrypt", "pypdf",
                     "numpy", "sentence-transformers", "groq", "anthropic", "google-genai", "httpx"):
        assert required in names, f"{required} missing from requirements.txt"


def test_httpx_is_pinned_below_0_28():
    """groq 0.11 / anthropic 0.34 break on httpx>=0.28 ("unexpected keyword argument 'proxies'")."""
    assert any(re.match(r"^httpx\s*<\s*0\.28", ln) for ln in _lines())
