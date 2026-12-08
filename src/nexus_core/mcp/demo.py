"""A fake in-memory page for ``browser_driver: "fake"`` (demos and tests)."""
DEMO_PAGE = {
    "h1": {"tag": "h1", "text": "Example Domain"},
    "p": {"tag": "p", "text": "This domain is for use in illustrative examples in documents."},
    "#share": {"tag": "button", "text": "Share", "attrs": {"id": "share"}},
    "#buy": {"tag": "button", "text": "Buy now", "attrs": {"id": "buy"}},
    "#more": {"tag": "a", "text": "More information", "attrs": {"href": "/more"}},
    "#q": {"tag": "input", "attrs": {"type": "text", "name": "q"}},
    "#pw": {"tag": "input", "attrs": {"type": "password", "name": "password"}},
}
