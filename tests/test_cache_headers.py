"""Private pages and API responses must not be cached, so the Back button after logout
can never show a stale copy of a logged-in page."""


def test_api_responses_are_not_cacheable(client):
    r = client.get("/api/auth/me")  # 401 without a session, still must carry the header
    assert "no-store" in r.headers.get("Cache-Control", "")


def test_html_pages_are_not_cacheable(client):
    for path in ["/", "/library.html", "/document.html"]:
        r = client.get(path)
        assert "no-store" in r.headers.get("Cache-Control", ""), path
