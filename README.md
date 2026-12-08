# nexus-core

The shared base for building AI apps. A new app starts from five small modules
instead of from scratch:

| Module | What it gives an app | Came from |
| --- | --- | --- |
| `nexus_core.browser` | The Nexus AI browser-driver interface (navigate, read page, click, type, screenshot, tabs). Clicks and keystrokes that could **submit, buy, post, log in or delete** are queued for approval instead of running. | [nexus-ai](https://github.com/fitzyracing1/nexus-ai) (`bridge.py` protocol, `grok_client.py` actions and tool schema) |
| `nexus_core.chat` | A chat loop with an OpenAI-compatible client (xAI, OpenAI, ...), tool calling, a short rolling history and an offline demo mode. Key from env only, https only. | [nexus-chat](https://github.com/fitzyracing1/nexus-chat) (`js/api.js`, `js/chat.js`) and nexus-ai `grok_client.py` |
| `nexus_core.seeds` | Skills as **signed seeds**: Ed25519 signature, trust store, `uasp.lock` pin, injection scan, permissions denied by default. | [uasp](https://github.com/fitzyracing1/uasp), used as a **pinned dependency**, not copied |
| `nexus_core.models` | **Tiny signed models** whose weights are *rebuilt from a generator seed plus scales* (the subbit approach, 0.09 to 0.6 bits per weight) instead of being shipped. Each is a signed *model seed*. `run()` works offline on the CPU. Optional extra. | [subbit](https://github.com/fitzyracing1/subbit), [nexus-ai-sub-nano](https://github.com/fitzyracing1/nexus-ai-sub-nano) (both pinned dependencies), [subbit-seeds](https://github.com/fitzyracing1/subbit-seeds), [seed-library](https://github.com/fitzyracing1/seed-library) |
| `nexus_core.approvals` | One queue for every outward action: propose, list, approve, reject. **Dry run by default.** | the siteless core outbox pattern (`queue.mjs`) |

Plus two tiny example apps: `examples/page_helper/` (browser, chat, seeds, approvals) and `examples/local_models/` (the `models` module).

## Architecture

```mermaid
flowchart LR
    user([User]) --> chat[chat<br/>ChatSession + OpenAICompatClient]
    chat -- system prompt from verified seeds --> seeds[seeds<br/>SeedPack]
    seeds -- uses --> uasp[(uasp<br/>pinned git dependency)]
    chat -. optional local checks .-> models[models<br/>ModelPack + TinyModel<br/>small classifiers, not LLMs]
    models -- same signing, lock, trust flow --> uasp
    models -- rebuilds weights with --> subbit[(subbit + nexus-ai-sub-nano<br/>pinned git dependencies)]
    subbit --> mfiles[/packed .sbl1 files<br/>2.7 to 15.6 KB/]
    chat -- tool calls --> browser[browser<br/>GatedBrowser + RiskPolicy]
    chat -- propose_action --> approvals
    browser -- read-only actions --> driver[BrowserDriver<br/>BridgeDriver / FakeDriver]
    browser -- risky actions --> approvals[approvals<br/>ApprovalQueue]
    owner([Owner]) -- approve / reject --> approvals
    approvals -- live mode only, after approval --> executors[executors<br/>browser click, app publishers]
    executors --> driver
    driver --> bridge[nexus-ai bridge<br/>127.0.0.1:17777] --> chrome[Chrome extension]
```

`models` never goes through the approval queue because it has no outward
effect: it is local, offline compute on data the app hands it. Everything that
talks to an LLM still goes through `chat`.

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


## Models: tiny signed classifiers (not language models)

`nexus_core.models` was the original idea behind nexus-core: ship tiny models
as a **seed plus scales** and rebuild the weights on the device.

**Be clear about what these are.** They are small classifiers: a handwritten
digit reader (MNIST) and a repairer for corrupted IPv4 headers. They are **not
language models** and cannot chat, reason or follow instructions. Their job in
core is cheap, offline, signed, tiny-download inference that an app can use for
local checks (read a digit, sanity-check a header). All LLM chat still goes
through `chat`.

### How a model is stored and rebuilt

[subbit](https://github.com/fitzyracing1/subbit) cuts each weight matrix into
blocks. For every block it stores only a 12-bit index into a pseudo-random
candidate list (regenerated from a generator seed with PCG64) and a 4-bit
scale. Loading regenerates every weight matrix, so a 235,146-parameter
network is a 2.7 to 15.6 KB file instead of about 940 KB of float32.

### Each model is a signed model seed

A model is a uasp seed document (`category: model`) signed with Ed25519,
pinned in `uasp.lock` and checked against a trust store, through the same
`uasp.SeedStore` flow as the `seeds` module. Its `inputs` hold the record:

| field | meaning |
| --- | --- |
| `generator_seed` | the PRNG base seed the weights are rebuilt from |
| `scales_sha256` | hash of the stored seed indices, scale levels and scale ranges |
| `weights_sha256` | hash of the **rebuilt** weights (float32) |
| `file_sha256` | hash of the packed `.sbl1` file |
| `architecture`, `block`, `seed_bits`, `scale_bits` | layout |
| `expected_accuracy`, `expected_metric` | what it scored when it was built, and on what |
| `source_repo`, `source_commit`, `source_file` | where the packed file comes from |
| `codec_repo`, `codec_commit` | the subbit commit that rebuilds it |
| `leaderboard_repo`, `leaderboard_commit` | (MNIST) the subbit-seeds sweep it comes from |

`ModelPack.load()` refuses a model that is unsigned, tampered with (record or
file), from an unknown signer, not pinned in the lockfile, flagged by the uasp
scanner, built from other commits than the ones core pins, or whose rebuilt
weights, scales, generator seed or architecture do not match the record. The
packed file may only come from the `nexus_ai_sub_nano` package, and the path
cannot leave it. Hashes are stored as dash-separated groups of 8 characters
because uasp's scanner blocks long unbroken hex runs as possible hidden payloads;
the scanner is not changed or bypassed.

### Install and use

```bash
pip install -e ".[dev,models]"
pip install --no-deps -r requirements-models.txt     # subbit + nexus-ai-sub-nano at pinned commits
```

`--no-deps` is needed because nexus-ai-sub-nano's own metadata points at subbit
`main` with no commit, which pip treats as a conflict with the pinned subbit.
The models extra is optional: the other four modules do not need numpy.

```python
from nexus_core.models import ModelPack

pack = ModelPack("examples/local_models")             # trust.json + uasp.lock + .uasp/seeds
digits = pack.load("mnist-digits-0-53")               # verifies, then rebuilds the weights
print(digits.run(images)["labels"])                   # images: (N, 784) or (N, 28, 28) pixels
print(digits.info)

ip = pack.load("ipv4-header-recovery")
print(ip.run(header_bytes, erased=erased_mask))       # [{"src": "a.b.c.d", "dst": "a.b.c.d"}]
```

Make your own model seed: `nexus-core models describe --kind mnist-mlp --file models/0.53.sbl1
--id my-model --accuracy 0.97 --metric "..." --out my.seed.json`, then `uasp sign`, then
`uasp install` (the same flow as skill seeds), and check with `nexus-core models check --dir <app>`.

### Measured sizes and accuracies

Measured on this repo's pinned dependencies (rebuilt from seeds, scored on the full
10,000-image MNIST test set; sizes are the `.sbl1` file):

| model seed | generator seed | file size | bits/weight | accuracy | subbit-seeds leaderboard |
| --- | --- | --- | --- | --- | --- |
| `mnist-digits-0-53` | 1587 | 15,607 B | 0.528 | **97.01%** | 97.01% |
| `mnist-digits-0-28` | 117 | 8,271 B | 0.279 | **94.69%** | 94.69% |
| `mnist-digits-0-09` | 407 | 2,770 B | 0.092 | **88.04%** | 88.04% |
| `ipv4-header-recovery` | 2 | 6,741 B | 0.582 | 71.5% of addresses exactly right on mixed synthetic corruption | n/a |

The header model is only a little better than the checksum-guided baseline that
ships with nexus-ai-sub-nano (for example 66% vs 63% with two bytes erased, 73% vs 72%
at 1% bit flips). It is a demo of the mechanism. All header data is synthetic and generated
locally; nothing here captures or intercepts traffic.

[seed-library](https://github.com/fitzyracing1/seed-library) (a shared catalog so models
store only indexes) is **not** integrated: it ships no packaged model files, and its
README is clear that the information moves into the shared library rather than disappearing.
It is a candidate for a later version. subbit-seeds is used as the reference for the MNIST
generator seeds and expected accuracies.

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
- **Models:** same signing/lock/trust flow; the rebuilt weights must match the pinned hash; model files can only come from the pinned `nexus_ai_sub_nano` package.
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

**3. Wire the modules** (four shown; add `ModelPack` the same way if you need local models).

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
python examples/local_models/app.py        # needs the models extra; fully offline
```

Without keys it runs in demo mode against a fake page. Its two seeds are signed
with a **throwaway test key** (`ed25519:349662c23a8a33e0`) generated only for
these examples (the model seeds use the same key); it is not Joshua Almeida's key. Re-sign with your own key and
replace `trust.json` before real use.

## License

Copyright (c) 2026 Joshua Martin Almeida. All rights reserved. See
[LICENSE](LICENSE). It is not MIT because core builds on uasp (all rights
reserved, patent pending consideration) and on the paid Nexus AI product. The
license can be changed later.
