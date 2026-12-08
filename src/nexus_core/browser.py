"""Browser driver interface, taken from nexus-ai, with risky actions gated.

The action set and tool schema come from nexus-ai's ``grok_client.py`` and the
bridge protocol (``POST /command {action, args, timeout_ms}`` with an
``X-Auth-Token`` header) from nexus-ai's ``bridge.py``. nexus-ai's license /
paid-tier check (``license.py``) is NOT part of core; a free-tier 402 from the
bridge is passed back as a normal error.

``GatedBrowser`` wraps any driver. Read-only actions (navigate, read page,
screenshot, ...) run directly. Actions that could submit a form, buy, post,
log in or delete are turned into approval-queue proposals and only run after
the owner approves that exact item.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .approvals import ApprovalQueue, Item

# ---------------------------------------------------------------- interface

ACTIONS = (
    "navigate", "get_url", "get_text", "get_html", "click", "type", "press",
    "scroll_to", "wait_for", "query", "screenshot", "list_tabs", "switch_tab",
)
READ_ONLY = frozenset({"navigate", "get_url", "get_text", "get_html", "scroll_to",
                       "wait_for", "query", "screenshot", "list_tabs", "switch_tab"})
# Actions that change page state and are classified per call.
INTERACTIVE = frozenset({"click", "type", "press"})


class BrowserDriver(Protocol):
    """Anything that can perform one nexus-ai bridge action and return a result dict."""

    def run(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        ...


class BrowserError(RuntimeError):
    pass


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False},
        },
    }


# OpenAI-compatible tool schema (from nexus-ai grok_client.py).
TOOLS = [
    _tool("navigate", "Navigate the active browser tab to a URL.",
          {"url": {"type": "string", "description": "Absolute http(s) URL"}}, ["url"]),
    _tool("get_url", "Get the URL and title of the active tab.", {}, []),
    _tool("get_text", "Get visible text content of the page or a specific selector.",
          {"selector": {"type": "string", "description": "CSS selector, optional (defaults to <body>)"}}, []),
    _tool("get_html", "Get outerHTML of the page or a specific selector.",
          {"selector": {"type": "string", "description": "CSS selector, optional"}}, []),
    _tool("click", "Click an element matching a CSS selector. Clicks that submit, buy, post, log in "
                   "or delete are queued for the owner's approval instead of running.",
          {"selector": {"type": "string"}}, ["selector"]),
    _tool("type", "Type text into an input/textarea matching a CSS selector. Typing into password "
                  "fields or typing with submit=true is queued for approval.",
          {"selector": {"type": "string"}, "text": {"type": "string"},
           "submit": {"type": "boolean", "description": "Press Enter after typing"}},
          ["selector", "text"]),
    _tool("press", "Press a keyboard key (e.g. 'Escape', 'Tab'). Enter is queued for approval.",
          {"key": {"type": "string"}}, ["key"]),
    _tool("scroll_to", "Scroll an element into view.", {"selector": {"type": "string"}}, ["selector"]),
    _tool("wait_for", "Wait for a selector to appear (up to a few seconds).",
          {"selector": {"type": "string"}, "timeout_ms": {"type": "integer"}}, ["selector"]),
    _tool("query", "Run document.querySelectorAll and return matches' tag/text/attrs.",
          {"selector": {"type": "string"}, "limit": {"type": "integer"}}, ["selector"]),
    _tool("screenshot", "Capture a screenshot of the visible tab. The image is not sent back into context.", {}, []),
    _tool("list_tabs", "List all open browser tabs.", {}, []),
    _tool("switch_tab", "Activate a tab by id (from list_tabs).", {"tab_id": {"type": "integer"}}, ["tab_id"]),
]


# ---------------------------------------------------------------- bridge driver

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

Transport = Callable[[str, str, dict, "dict | None", float], "tuple[int, dict]"]


def _urllib_transport(method: str, url: str, headers: dict, body: dict | None, timeout: float) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked by caller
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"error": raw[:500]}


class BridgeDriver:
    """Talks to a running nexus-ai bridge (default http://127.0.0.1:17777).

    Plain http is accepted only for loopback hosts, because the bridge runs on
    the user's own machine; any remote bridge must use https. The auth token is
    read from the environment (``NEXUS_BRIDGE_TOKEN``) and never logged.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token_env: str = "NEXUS_BRIDGE_TOKEN",
        timeout_ms: int = 30000,
        transport: Transport | None = None,
    ) -> None:
        base = (base_url or os.environ.get("NEXUS_BRIDGE_URL") or "http://127.0.0.1:17777").rstrip("/")
        parts = urllib.parse.urlsplit(base)
        if parts.scheme == "http" and parts.hostname not in LOOPBACK_HOSTS:
            raise BrowserError("a remote bridge must use https; plain http is allowed only on 127.0.0.1/localhost")
        if parts.scheme not in ("http", "https"):
            raise BrowserError(f"unsupported bridge URL scheme {parts.scheme!r}")
        self.base_url = base
        self._token_env = token_env
        self.timeout_ms = timeout_ms
        self._transport = transport or _urllib_transport

    def run(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action not in ACTIONS:
            return {"ok": False, "error": f"unknown action: {action}"}
        token = os.environ.get(self._token_env, "").strip()
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Auth-Token"] = token
        body = {"action": action, "args": dict(args or {}), "timeout_ms": self.timeout_ms}
        try:
            status, payload = self._transport("POST", f"{self.base_url}/command", headers, body,
                                              self.timeout_ms / 1000.0 + 5)
        except (urllib.error.URLError, OSError) as exc:
            return {"ok": False, "error": f"bridge unreachable at {self.base_url}: {exc}"}
        if status == 401:
            return {"ok": False, "error": f"bridge rejected the auth token (set {self._token_env})"}
        if status != 200:
            return {"ok": False, "error": str(payload.get("error", f"bridge returned HTTP {status}"))}
        return payload


class FakeDriver:
    """In-memory driver for tests and demos. Records every action it performs."""

    def __init__(self, elements: dict[str, dict[str, Any]] | None = None, url: str = "about:blank") -> None:
        # elements: selector -> {"tag": ..., "text": ..., "attrs": {...}}
        self.elements = dict(elements or {})
        self.url = url
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((action, dict(args)))
        if action == "navigate":
            self.url = args["url"]
            return {"ok": True, "result": {"url": self.url}}
        if action == "get_url":
            return {"ok": True, "result": {"url": self.url, "title": "fake"}}
        if action == "get_text":
            sel = args.get("selector")
            if sel:
                el = self.elements.get(sel)
                return {"ok": True, "result": {"text": el.get("text", "") if el else ""}}
            return {"ok": True, "result": {"text": " ".join(e.get("text", "") for e in self.elements.values())}}
        if action == "query":
            el = self.elements.get(args.get("selector", ""))
            return {"ok": True, "result": {"matches": [el] if el else []}}
        if action == "screenshot":
            return {"ok": True, "result": {"data_url": "data:image/png;base64," + "A" * 500}}
        return {"ok": True, "result": {"done": action}}

    def actions(self) -> list[str]:
        return [a for a, _ in self.calls]


# ---------------------------------------------------------------- risk policy

_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    ("buy", re.compile(r"\b(buy|purchase|checkout|check out|place order|order now|pay|payment|add to cart|subscribe|donate)\b", re.I)),
    ("post", re.compile(r"\b(post|tweet|publish|reply|share|retweet|repost|comment|send|message)\b", re.I)),
    ("login", re.compile(r"\b(log ?in|sign ?in|sign ?up|register|password|authori[sz]e)\b", re.I)),
    ("delete", re.compile(r"\b(delete|remove|destroy|erase|unsubscribe|deactivate|cancel)\b", re.I)),
    ("submit", re.compile(r"\b(submit|confirm|continue|next|apply|save|accept|agree)\b", re.I)),
]
_URL_KEYWORDS = re.compile(r"(checkout|/cart|/pay|/login|/signin|/compose|/delete)", re.I)


@dataclass(frozen=True)
class Risk:
    kind: str | None   # approval kind, or None when the action is safe to run directly
    reason: str


def _describe(el: dict[str, Any]) -> str:
    attrs = el.get("attrs") or {}
    bits = [str(el.get("tag", "")), str(el.get("text", ""))]
    bits += [f"{k}={v}" for k, v in attrs.items() if k in ("type", "name", "id", "value", "aria-label",
                                                            "title", "href", "class", "action", "role",
                                                            "autocomplete", "data-testid")]
    return " ".join(b for b in bits if b)


def _keyword_kind(text: str) -> str | None:
    for kind, rx in _KEYWORDS:
        if rx.search(text):
            return kind
    return None


class RiskPolicy:
    """Decides whether one browser action may run directly or must be approved.

    Conservative by default: if a click target cannot be read, the click is
    treated as a form submission and queued (``gate_unknown=True``).
    """

    def __init__(self, *, gate_unknown: bool = True) -> None:
        self.gate_unknown = gate_unknown

    def classify(self, action: str, args: dict[str, Any], element: dict[str, Any] | None) -> Risk:
        if action in READ_ONLY:
            return Risk(None, "read-only")
        if action == "press":
            key = str(args.get("key", "")).lower()
            if key in ("enter", "return", "numpadenter"):
                return Risk("submit", "pressing Enter can submit a form")
            return Risk(None, "plain key press")
        desc = (_describe(element) if element else "") + " " + str(args.get("selector", ""))
        if action == "type":
            attrs = (element or {}).get("attrs") or {}
            if str(attrs.get("type", "")).lower() == "password" or re.search(r"password|passwd|otp|2fa|card|cvc|cvv", desc, re.I):
                return Risk("login", "typing into a password, one-time-code or card field")
            if args.get("submit"):
                return Risk(_keyword_kind(desc) or "submit", "typing with submit=true sends the form")
            return Risk(None, "typing without submitting")
        if action == "click":
            if element is None:
                if self.gate_unknown:
                    return Risk("submit", "click target could not be read; treated as a submission")
                return Risk(None, "unknown target allowed by policy")
            attrs = element.get("attrs") or {}
            kind = _keyword_kind(desc)
            if kind:
                return Risk(kind, f"click target looks like '{kind}': {desc.strip()[:120]}")
            href = str(attrs.get("href", ""))
            if href and _URL_KEYWORDS.search(href):
                return Risk("submit", f"link goes to a sensitive page: {href[:120]}")
            if str(attrs.get("type", "")).lower() == "submit":
                return Risk("submit", "click on a submit button")
            return Risk(None, "plain click")
        return Risk("submit", f"unrecognised action {action!r}")


# ---------------------------------------------------------------- gated browser

SCREENSHOT_PREVIEW_CHARS = 200


def shorten_for_model(action: str, result: Any) -> Any:
    """Strip huge screenshot data URLs before a result goes back into an LLM context (from nexus-ai)."""
    if action == "screenshot" and isinstance(result, dict) and isinstance(result.get("data_url"), str):
        du = result["data_url"]
        return {"ok": True, "note": "screenshot captured (data_url omitted from context)",
                "data_url_prefix": du[:SCREENSHOT_PREVIEW_CHARS] + "...", "data_url_length": len(du)}
    return result


class GatedBrowser:
    """A browser whose risky actions go through the approval queue."""

    def __init__(self, driver: BrowserDriver, queue: ApprovalQueue, policy: RiskPolicy | None = None,
                 *, source: str = "browser") -> None:
        self.driver = driver
        self.queue = queue
        self.policy = policy or RiskPolicy()
        self.source = source
        for kind in ("submit", "buy", "post", "login", "delete"):
            if kind in queue.kinds:
                queue.register_executor(kind, self._execute_approved, name="browser")

    # Executor used by the queue after approval. Only browser-proposed items carry "browser_action".
    def _execute_approved(self, payload: dict[str, Any]) -> Any:
        action = payload.get("browser_action")
        if action not in INTERACTIVE:
            raise BrowserError("approved item is not a browser action")
        res = self.driver.run(action, payload.get("args", {}))
        if not res.get("ok"):
            raise BrowserError(str(res.get("error", "browser action failed")))
        return res.get("result")

    def _inspect(self, selector: str | None) -> dict[str, Any] | None:
        if not selector:
            return None
        res = self.driver.run("query", {"selector": selector, "limit": 1})
        if not res.get("ok"):
            return None
        result = res.get("result")
        matches = result.get("matches") if isinstance(result, dict) else result
        if isinstance(matches, list) and matches and isinstance(matches[0], dict):
            return matches[0]
        return None

    def run(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one action. Risky actions return ``{"ok": True, "pending_approval": id, ...}`` instead."""
        args = dict(args or {})
        if action not in ACTIONS:
            return {"ok": False, "error": f"unknown action: {action}"}
        element = self._inspect(args.get("selector")) if action in ("click", "type") else None
        risk = self.policy.classify(action, args, element)
        if risk.kind is None:
            res = self.driver.run(action, args)
            if res.get("ok") and "result" in res:
                res = {**res, "result": shorten_for_model(action, res["result"])}
            return res
        summary = f"browser {action} ({risk.kind}): {risk.reason}"
        item: Item = self.queue.propose(
            risk.kind, summary, {"browser_action": action, "args": args}, source=self.source,
            executor="browser")
        return {"ok": True, "pending_approval": item.id, "kind": risk.kind,
                "note": f"Not done yet. Queued as #{item.id} for the owner's approval: {risk.reason}."}

    # Convenience wrappers matching the nexus-ai action names.
    def navigate(self, url: str) -> dict[str, Any]:
        return self.run("navigate", {"url": url})

    def read_page(self, selector: str | None = None) -> dict[str, Any]:
        return self.run("get_text", {"selector": selector} if selector else {})

    def click(self, selector: str) -> dict[str, Any]:
        return self.run("click", {"selector": selector})

    def type(self, selector: str, text: str, submit: bool = False) -> dict[str, Any]:
        return self.run("type", {"selector": selector, "text": text, "submit": submit})

    def screenshot(self) -> dict[str, Any]:
        return self.run("screenshot", {})

    @staticmethod
    def tools() -> list[dict]:
        return list(TOOLS)
