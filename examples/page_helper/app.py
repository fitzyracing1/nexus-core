"""page_helper: the smallest useful app built on nexus-core.

It reads web pages and summarises them, and it can draft a post about a page.
The post is never sent: it lands in the approval queue (dry run).

    python examples/page_helper/app.py "summarise https://example.com"
    python examples/page_helper/app.py            # interactive

Environment (all optional):
    NEXUS_API_KEY        LLM key (without it the chat runs in offline demo mode)
    NEXUS_BASE_URL       https OpenAI-compatible base URL (default https://api.x.ai/v1)
    NEXUS_MODEL          model name (default grok-4-latest)
    NEXUS_BRIDGE_TOKEN   set to drive your real Chrome through a running nexus-ai bridge;
                         without it a fake in-memory browser is used
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from nexus_core import ApprovalQueue, BridgeDriver, ChatSession, FakeDriver, GatedBrowser, OpenAICompatClient
from nexus_core.chat import run_repl
from nexus_core.seeds import SeedPack

HERE = Path(__file__).resolve().parent

DEMO_PAGE = {
    "h1": {"tag": "h1", "text": "Example Domain"},
    "p": {"tag": "p", "text": "This domain is for use in illustrative examples in documents."},
    "#share": {"tag": "button", "text": "Share", "attrs": {"id": "share"}},
}


@dataclass
class App:
    queue: ApprovalQueue
    seeds: SeedPack
    browser: GatedBrowser
    chat: ChatSession

    def ask(self, task: str):
        chosen = self.seeds.route(task, limit=1)
        if chosen:
            self.chat.system = self.seeds.prepare(task, chosen, agent_id="page-helper")
        return chosen, self.chat.send(task)


def build_app(*, db: str | Path = ":memory:", driver=None, client: OpenAICompatClient | None = None) -> App:
    # 1. approvals: every outward action is queued; the example never leaves dry-run mode.
    queue = ApprovalQueue(db, dry_run=True)
    # 2. seeds: only seeds signed by keys in trust.json and pinned in uasp.lock load.
    #    Permissions are denied by default; this app grants web.read, and grants the
    #    high-risk social.post only to the post-draft seed (which can still only *propose* posts).
    seeds = SeedPack(HERE, allowed_permissions={"web.read", "social.post"},
                     approved_high_risk={("post-draft", "social.post")})
    # 3. browser: real Chrome through the nexus-ai bridge if configured, otherwise a fake page.
    if driver is None:
        driver = BridgeDriver() if os.environ.get("NEXUS_BRIDGE_TOKEN") else FakeDriver(DEMO_PAGE, "https://example.com")
    browser = GatedBrowser(driver, queue)
    # 4. chat: OpenAI-compatible client, key from env only.
    chat = ChatSession(client or OpenAICompatClient(), browser=browser, queue=queue)
    return App(queue, seeds, browser, chat)


def main(argv: list[str]) -> int:
    app = build_app(db=os.environ.get("PAGE_HELPER_DB", ":memory:"))
    for r in app.seeds.reports():
        print(f"seed {r.seed_id}: {'verified' if r.ok else 'REFUSED: ' + '; '.join(r.problems)}")
    if argv:
        chosen, reply = app.ask(" ".join(argv))
        print(f"seeds used: {', '.join(chosen) or 'none'} ({reply.mode} mode)")
        print(reply.content)
    else:
        run_repl(app.chat)
    for item in app.queue.pending():
        print(f"waiting for approval #{item.id} [{item.kind}]: {item.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
