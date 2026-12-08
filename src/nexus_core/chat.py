"""Minimal chat loop with an OpenAI-compatible client.

Based on nexus-chat (``js/api.js`` / ``js/chat.js``: OpenAI-compatible
``/chat/completions`` URL building, key redaction in errors, a short rolling
history, and a clearly labelled offline demo mode when no key is set) and on
nexus-ai's ``grok_client.py`` tool-calling loop.

Rules:
- The API key is read from an environment variable only. It is never accepted
  as an argument, stored on disk, logged, or put into an error message.
- The provider URL must be https.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from .approvals import ApprovalError, ApprovalQueue

HttpTransport = Callable[[str, str, dict, dict, float], "tuple[int, dict]"]

DEFAULT_SYSTEM = (
    "You are an assistant built on nexus-core. Use the provided tools when they help. "
    "Outward actions (posting, sending, buying, submitting, logging in, deleting) are never done "
    "directly: they are queued for the owner's approval, so tell the user what is waiting. "
    "Be concise."
)
MAX_TOOL_ROUNDS = 20
HISTORY_TURNS = 6  # nexus-chat keeps about the last 12 messages


class ChatError(RuntimeError):
    pass


def chat_completions_url(base: str) -> str:
    """nexus-chat's openAiUrl(): accept a base URL or a full /chat/completions URL, https only."""
    b = str(base or "").strip().rstrip("/")
    if not b:
        raise ChatError("set a base URL (e.g. https://api.x.ai/v1)")
    if urllib.parse.urlsplit(b).scheme != "https":
        raise ChatError("the LLM base URL must use https")
    return b if b.lower().endswith("/chat/completions") else b + "/chat/completions"


def _urllib_transport(method: str, url: str, headers: dict, body: dict, timeout: float) -> tuple[int, dict]:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ChatError("refusing a non-https request")
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https enforced above
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"error": raw[:240]}


def _redact(text: str, secret: str) -> str:
    out = str(text or "")
    return out.replace(secret, "[redacted-key]") if secret else out


class OpenAICompatClient:
    """POST /chat/completions against any OpenAI-compatible provider (xAI, OpenAI, ...)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key_env: str = "NEXUS_API_KEY",
        transport: HttpTransport | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.url = chat_completions_url(base_url or os.environ.get("NEXUS_BASE_URL") or "https://api.x.ai/v1")
        self.model = model or os.environ.get("NEXUS_MODEL") or "grok-4-latest"
        self.api_key_env = api_key_env
        self._transport = transport or _urllib_transport
        self.timeout = timeout

    def _key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()

    @property
    def has_key(self) -> bool:
        return bool(self._key())

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Return the assistant message dict (``content`` and optional ``tool_calls``)."""
        key = self._key()
        if not key:
            raise ChatError(f"no API key: set the {self.api_key_env} environment variable")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        try:
            status, payload = self._transport("POST", self.url, headers, body, self.timeout)
        except ChatError:
            raise
        except Exception as exc:  # network errors: never leak the key
            raise ChatError(_redact(f"could not reach {urllib.parse.urlsplit(self.url).hostname}: {exc}", key)) from None
        if status != 200:
            err = payload.get("error") if isinstance(payload, dict) else None
            msg = err.get("message") if isinstance(err, dict) else err
            raise ChatError(_redact(f"provider returned HTTP {status}: {str(msg or '')[:240]}", key))
        try:
            msg = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ChatError("provider reply had no choices[0].message") from None
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}


# ---------------------------------------------------------------- tools

PROPOSE_TOOL = {
    "type": "function",
    "function": {
        "name": "propose_action",
        "description": "Queue an outward action (post, send, buy, submit, delete) for the owner's approval. "
                       "It does not run until the owner approves it.",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "description": "post, send, buy, submit or delete"},
                "summary": {"type": "string", "description": "Plain words: exactly what will happen"},
                "payload": {"type": "object", "description": "Details the executor needs"},
            },
            "required": ["kind", "summary"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class Reply:
    content: str
    mode: str                       # "live" or "demo"
    tool_calls: list[dict] = field(default_factory=list)
    pending_approvals: list[int] = field(default_factory=list)


class ChatSession:
    """One conversation. Optionally drives a GatedBrowser and the approval queue as tools."""

    def __init__(
        self,
        client: OpenAICompatClient,
        *,
        system: str = DEFAULT_SYSTEM,
        browser: Any | None = None,      # nexus_core.browser.GatedBrowser
        queue: ApprovalQueue | None = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        self.client = client
        self.system = system
        self.browser = browser
        self.queue = queue
        self.max_rounds = max_rounds
        self.turns: list[list[dict]] = []

    def tools(self) -> list[dict]:
        out: list[dict] = []
        if self.browser is not None:
            out += self.browser.tools()
        if self.queue is not None:
            out.append(PROPOSE_TOOL)
        return out

    def _context(self) -> list[dict]:
        msgs = [{"role": "system", "content": self.system}]
        for turn in self.turns[-HISTORY_TURNS:]:
            msgs.extend(turn)
        return msgs

    @staticmethod
    def demo_reply(text: str) -> str:
        echoed = text if len(text) <= 280 else text[:277] + "..."
        return ("I'm in offline demo mode because no API key is set. "
                "Set the API key environment variable to talk to a model. Here is your message back: " + echoed)

    def _run_tool(self, name: str, args: dict) -> tuple[dict, int | None]:
        if name == "propose_action" and self.queue is not None:
            try:
                item = self.queue.propose(str(args.get("kind", "")), str(args.get("summary", "")),
                                          args.get("payload") if isinstance(args.get("payload"), dict) else {},
                                          source="chat")
            except ApprovalError as exc:
                return {"ok": False, "error": str(exc)}, None
            return {"ok": True, "pending_approval": item.id,
                    "note": f"Queued as #{item.id}; it runs only after the owner approves it."}, item.id
        if self.browser is not None and name in {t["function"]["name"] for t in self.browser.tools()}:
            res = self.browser.run(name, args)
            return res, res.get("pending_approval")
        return {"ok": False, "error": f"unknown tool: {name}"}, None

    def send(self, text: str) -> Reply:
        text = str(text or "").strip()
        if not text:
            raise ChatError("type a message first")
        if not self.client.has_key:
            reply = self.demo_reply(text)
            self.turns.append([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
            return Reply(reply, "demo")
        turn: list[dict] = [{"role": "user", "content": text}]
        self.turns.append(turn)
        tools = self.tools()
        calls_made: list[dict] = []
        pending: list[int] = []
        for _ in range(self.max_rounds):
            msg = self.client.complete(self._context(), tools or None)
            entry: dict[str, Any] = {"role": "assistant", "content": msg["content"]}
            if msg["tool_calls"]:
                entry["tool_calls"] = msg["tool_calls"]
            turn.append(entry)
            if not msg["tool_calls"]:
                return Reply(msg["content"], "live", calls_made, pending)
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result, pid = self._run_tool(name, args if isinstance(args, dict) else {})
                if pid is not None:
                    pending.append(int(pid))
                calls_made.append({"name": name, "args": args, "ok": bool(result.get("ok"))})
                turn.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                             "content": json.dumps(result, default=str)[:8000]})
        return Reply("Stopped after too many tool rounds without a final answer.", "live", calls_made, pending)


def run_repl(session: ChatSession, input_fn: Callable[[str], str] = input,
             output_fn: Callable[[str], None] = print) -> None:
    """Terminal adapter: blank line or EOF quits."""
    output_fn(f"nexus-core chat ({'live' if session.client.has_key else 'demo'} mode). Blank line to quit.")
    while True:
        try:
            line = input_fn("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not line:
            return
        try:
            reply = session.send(line)
        except ChatError as exc:
            output_fn(f"[error] {exc}")
            continue
        output_fn(reply.content)
        if reply.pending_approvals:
            output_fn("waiting for approval: " + ", ".join(f"#{i}" for i in reply.pending_approvals))
