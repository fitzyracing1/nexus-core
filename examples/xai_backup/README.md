# xai_backup: nexus-core as a backup when the xAI API is down

This example uses the `on_unavailable` hook **proposed** for the official xAI Python SDK
([fork branch](https://github.com/fitzyracing1/xai-sdk-python/tree/feature/on-unavailable-hook)).
The hook is not in a released `xai-sdk` yet, so `requirements.txt` pins the fork commit.
If the hook changes or is not accepted upstream, this example changes with it.

The SDK already retries `UNAVAILABLE` errors (5 attempts, up to 1 s backoff) and xAI's global
endpoint already routes between regions. The hook runs only when a request is *still* failing
after all that, so it is a last resort, not a load balancer.

```python
from xai_sdk import Client
from nexus_core.chat import OpenAICompatClient
from nexus_core.approvals import ApprovalQueue
from backup import make_on_unavailable

backup = OpenAICompatClient("https://your-backup-provider/v1", "their-model", api_key_env="BACKUP_API_KEY")

# Answer from the backup provider straight away:
client = Client(on_unavailable=make_on_unavailable(backup))

# Or: queue each prompt for the owner's approval before it goes to another provider.
client = Client(on_unavailable=make_on_unavailable(backup, queue=ApprovalQueue("approvals.db")))
```

What it does and doesn't do:

- **Plain text chat only.** `chat.sample()` and `chat.stream()` with system/user/assistant text.
  Tools, images, files, `n > 1`, search and other server-side features make the hook return
  `None`, so the SDK raises the original error instead of a fake answer.
- **The backup is your choice.** Any https OpenAI-compatible endpoint, key from an environment
  variable (`nexus_core.chat` rules). Sending prompts to a different provider shares your users'
  data with that provider; the approval-queue mode exists for when that needs a human yes.
- **Streams are not stitched.** If xAI fails after a stream has already started, the error is raised.
- **The backup answer is a different model.** Expect different quality, pricing and policies.
- **Tiny models are not used.** `nexus_core.models` are small offline classifiers (digits, packet
  headers), not language models, so they can't stand in for Grok.

Run the offline demo (fake backup transport, a dead local port as "xAI", no network or key):

```bash
pip install --no-deps -r examples/xai_backup/requirements.txt
python examples/xai_backup/app.py
```
