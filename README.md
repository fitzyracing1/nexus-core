# nexus-core

The shared base for building AI apps. A new app starts from four small modules
instead of from scratch:

| Module | What it gives an app | Came from |
| --- | --- | --- |
| `nexus_core.browser` | The Nexus AI browser-driver interface (navigate, read page, click, type, screenshot, tabs). Clicks and keystrokes that could **submit, buy, post, log in or delete** are queued for approval instead of running. | [nexus-ai](https://github.com/fitzyracing1/nexus-ai) (`bridge.py` protocol, `grok_client.py` actions and tool schema) |
| `nexus_core.chat` | A chat loop with an OpenAI-compatible client (xAI, OpenAI, ...), tool calling, a short rolling history and an offline demo mode. Key from env only, https only. | [nexus-chat](https://github.com/fitzyracing1/nexus-chat) (`js/api.js`, `js/chat.js`) and nexus-ai `grok_client.py` |
| `nexus_core.seeds` | Skills as **signed seeds**: Ed25519 signature, trust store, `uasp.lock` pin, injection scan, permissions denied by default. | [uasp](https://github.com/fitzyracing1/uasp), used as a **pinned dependency**, not copied |
| `nexus_core.approvals` | One queue for every outward action: propose, list, approve, reject. **Dry run by default.** | the siteless core outbox pattern (`queue.mjs`) |

Plus `examples/page_helper/`, a tiny app built on all four.

## Architecture

```mermaid
flowchart LR
    user([User]) --> chat[chat<br/>ChatSession + OpenAICompatClient]
    chat -- system prompt from verified seeds --> seeds[seeds<br/>SeedPack]
    seeds -- uses --> uasp[(uasp<br/>pinned git dependency)]
    chat -- tool calls --> browser[browser<br/>GatedBrowser + RiskPolicy]
    chat -- propose_action --> approvals
    browser -- read-only actions --> driver[BrowserDriver<br/>BridgeDriver / FakeDriver]
    browser -- risky actions --> approvals[approvals<br/>ApprovalQueue]
    owner([Owner]) -- approve / reject --> approvals
    approvals -- live mode only, after approval --> executors[executors<br/>browser click, app publishers]
    executors --> driver
    driver --> bridge[nexus-ai bridge<br/>127.0.0.1:17777] --> chrome[Chrome extension]
```

Nothing outward happens on a model's say-so. The model can only *propose*;
the owner approves one exact item; and even then nothing runs unless the app
built its queue with `dry_run=False`.

## Why Python

nexus-ai's working parts (the bridge, the Grok tool-calling client and the
setup page) are Python; uasp is a Python package, so it can be a real pinned
dependency instead of copied or re-implemented code; and the siteless approval
pattern is small enough to port. nexus-chat is a static JavaScript page, but
the part core needs from it (the OpenAI-compatible request, key redaction,
rolling history, demo mode) is about a hundred lines and ports cleanly. The
Chrome extension stays in nexus-ai and is reached through the bridge's HTTP
protocol, so core needs no JavaScript at all. Standard library only, apart
from uasp (which brings `cryptography`).

## Install

```bash
pip install -e ".[dev]"     # pulls uasp from github at a pinned commit
python -m pytest -q
```

uasp is pinned in `pyproject.toml` to commit `79c77f8` (uasp main, the merge
of PR #2). Bump it on purpose, after reviewing uasp changes.

## Safety defaults

- **Approvals:** `ApprovalQueue()` is dry run. `approve()` needs a named
  approver, runs the executor at most once, records failures, and keeps an
  audit log. Rejected items can never run. The `nexus-core queue` CLI is
  always dry run; live execution only happens inside the app that registered
  the executors.
- **Browser:** reading is direct; `click` targets are inspected first (tag,
  text, type, href ...) and anything that looks like buy / post / login /
  delete / submit is queued. Enter key presses, typing with `submit=true`, and
  typing into password, one-time-code or card fields are queued. A click on
  a target that cannot be read is treated as a submission. Plain http is
  allowed only for a bridge on 127.0.0.1/localhost.
- **Chat:** the API key is read from `NEXUS_API_KEY` only (never an argument,
  never stored, redacted from every error). Provider URLs must be https.
- **Seeds:** only the app's own `trust.json` is trusted; uasp's bundled
  example seeds are not loaded; unsigned, tampered, re-signed, unpinned or
  injection-flagged seeds are refused; permissions are denied by default and
  high-risk ones (`post`, `send`, `payments`, ...) need per-seed approval.
  Even an approved `post` seed can only propose a post.
- nexus-ai's paid-tier license check (`license.py`) is **not** in core. If a
  bridge answers with its free-tier limit, core reports it as an error.

## Build a new app on nexus-core

The full version is `examples/page_helper/app.py` (about 80 lines).

**1. Make the app folder and its trust file.** Generate a publisher key with
uasp and keep it outside the repo (mode 0600):

```bash
uasp keygen --out ~/keys/my-app.pem          # prints the PUBLIC key only
```

Put the public key in `my_app/trust.json`:

```json
{"version": 1, "keys": [{"public_key": "<base64 public key>", "name": "me"}]}
```

**2. Write skills as seeds, sign them, pin them.**

```bash
uasp new my-skill --out my_app/seeds-src/my-skill.seed.json   # or write the JSON by hand
uasp sign --key ~/keys/my-app.pem my_app/seeds-src/my-skill.seed.json
uasp install --dir my_app --trust my_app/trust.json my_app/seeds-src/my-skill.seed.json
nexus-core seeds --dir my_app                              # OK / FAIL per seed
```

Commit `trust.json`, `uasp.lock` and `.uasp/seeds/`. Never commit the key.

**3. Wire the four modules.**

```python
from nexus_core import ApprovalQueue, BridgeDriver, ChatSession, GatedBrowser, OpenAICompatClient
from nexus_core.seeds import SeedPack

queue = ApprovalQueue("my_app/queue.db")                 # dry run until you say otherwise
seeds = SeedPack("my_app", allowed_permissions={"web.read"})
browser = GatedBrowser(BridgeDriver(), queue)            # needs NEXUS_BRIDGE_TOKEN + a running nexus-ai bridge
chat = ChatSession(OpenAICompatClient(), browser=browser, queue=queue)

task = "summarise https://example.com"
chat.system = seeds.prepare(task, seeds.route(task, limit=1))
reply = chat.send(task)
print(reply.content, reply.pending_approvals)
```

**4. Give outward actions an executor, and review the queue.**

```python
queue.register_executor("post", my_publisher)            # called only after approve() in live mode
for item in queue.pending():
    print(item.id, item.kind, item.summary)
queue.approve(item_id, approved_by="owner")              # dry run: returns what would run
```

Switch to `ApprovalQueue(..., dry_run=False)` only when the app is ready to
act for real, and keep the approve step behind an explicit owner yes.

## Environment

| Variable | Used by | Default |
| --- | --- | --- |
| `NEXUS_API_KEY` | chat | none: offline demo mode |
| `NEXUS_BASE_URL` | chat | `https://api.x.ai/v1` |
| `NEXUS_MODEL` | chat | `grok-4-latest` |
| `NEXUS_BRIDGE_URL` | browser | `http://127.0.0.1:17777` |
| `NEXUS_BRIDGE_TOKEN` | browser | none (the bridge rejects commands without it) |

## Example app

```bash
python examples/page_helper/app.py "summarise https://example.com"
python examples/page_helper/app.py "draft a post about this page"
```

Without keys it runs in demo mode against a fake page. Its two seeds are signed
with a **throwaway test key** (`ed25519:349662c23a8a33e0`) generated only for
this example; it is not Joshua Almeida's key. Re-sign with your own key and
replace `trust.json` before real use.

## License

Copyright (c) 2026 Joshua Martin Almeida. All rights reserved. See
[LICENSE](LICENSE). It is not MIT because core builds on uasp (all rights
reserved, patent pending consideration) and on the paid Nexus AI product. The
license can be changed later.
