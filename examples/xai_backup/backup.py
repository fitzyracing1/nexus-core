"""A user-side backup for the official xAI Python SDK, built on nexus-core.

This plugs into the ``on_unavailable`` hook proposed for ``xai-sdk`` (see README.md in
this folder). The SDK calls the hook only when a request is still failing with
``UNAVAILABLE`` after its own retries, i.e. when the xAI API looks down.

What the hook does, in order:

1. Anything that is not a plain text chat request (other RPCs, tools, images, files,
   n > 1, server-side features) returns ``None``, so the SDK re-raises the original
   error. The backup never pretends to do something it can't.
2. With an ``ApprovalQueue``: sending the conversation to a different provider is
   treated as an outward action. The prompt is queued as a ``send`` item for the owner
   to approve, and the caller gets a short assistant message saying so. Nothing leaves
   the machine until the owner approves it (and the queue is in live mode).
3. Without a queue: the conversation is sent to the backup ``OpenAICompatClient``
   (https only, key from an environment variable) and its answer is returned in the
   SDK's own response type, so ``chat.sample()`` / ``chat.stream()`` keep working.

nexus-core's tiny models (``nexus_core.models``) are small offline classifiers, not
language models, so they are deliberately *not* used as a chat backup here.
"""
from __future__ import annotations

from typing import Any, Callable

from nexus_core.approvals import ApprovalQueue
from nexus_core.chat import ChatError, OpenAICompatClient

GET_COMPLETION = "/xai_api.Chat/GetCompletion"
GET_COMPLETION_CHUNK = "/xai_api.Chat/GetCompletionChunk"

# Request fields the backup can honour. If any other field is set, the backup declines.
_SUPPORTED_FIELDS = {"messages", "model", "max_tokens", "temperature", "top_p", "user", "n"}

_ROLES = {
    "ROLE_USER": "user",
    "ROLE_ASSISTANT": "assistant",
    "ROLE_SYSTEM": "system",
    "ROLE_DEVELOPER": "system",
}


def request_to_openai_messages(request: Any) -> list[dict] | None:
    """Convert an xAI ``GetCompletionsRequest`` to OpenAI-style messages, or ``None`` if unsupported."""
    from xai_sdk.proto import chat_pb2

    set_fields = {field.name for field, _ in request.ListFields()}
    if set_fields - _SUPPORTED_FIELDS or request.n > 1:
        return None
    messages = []
    for message in request.messages:
        role = _ROLES.get(chat_pb2.MessageRole.Name(message.role))
        if role is None or message.tool_calls or message.encrypted_content:
            return None
        parts = []
        for content in message.content:
            if content.WhichOneof("content") != "text":
                return None
            parts.append(content.text)
        messages.append({"role": role, "content": "".join(parts)})
    return messages or None


def _response(text: str, model: str) -> Any:
    from xai_sdk.proto import chat_pb2

    return chat_pb2.GetChatCompletionResponse(
        id="nexus-core-backup",
        model=model,
        outputs=[
            chat_pb2.CompletionOutput(
                index=0,
                message=chat_pb2.CompletionMessage(content=text, role=chat_pb2.MessageRole.ROLE_ASSISTANT),
            )
        ],
    )


def _chunks(text: str, model: str) -> list[Any]:
    from xai_sdk.proto import chat_pb2

    return [
        chat_pb2.GetChatCompletionChunk(
            id="nexus-core-backup",
            model=model,
            outputs=[
                chat_pb2.CompletionOutputChunk(
                    index=0, delta=chat_pb2.Delta(content=text, role=chat_pb2.MessageRole.ROLE_ASSISTANT)
                )
            ],
        )
    ]


def make_on_unavailable(
    backup: OpenAICompatClient | None = None,
    *,
    queue: ApprovalQueue | None = None,
    log: Callable[[str], None] = lambda _msg: None,
) -> Callable[[Any], Any]:
    """Build an ``on_unavailable`` hook for ``xai_sdk.Client`` / ``AsyncClient``."""
    if backup is None and queue is None:
        raise ValueError("give a backup OpenAICompatClient, an ApprovalQueue, or both")

    if queue is not None and backup is not None:
        def _send(payload: dict) -> dict:
            return backup.complete(payload["messages"])

        queue.register_executor("send", _send, name="xai-backup")

    def on_unavailable(call: Any) -> Any:
        if call.method not in (GET_COMPLETION, GET_COMPLETION_CHUNK):
            return None
        messages = request_to_openai_messages(call.request)
        if messages is None:
            log(f"xAI unavailable; backup declined {call.method} (unsupported request)")
            return None

        if queue is not None:
            target = backup.url if backup is not None else "a backup provider"
            item = queue.propose(
                "send",
                f"xAI API unavailable: send this conversation ({len(messages)} messages) to {target}",
                {"messages": messages, "xai_model": call.request.model},
                source="xai-backup",
                executor="xai-backup",
            )
            log(f"xAI unavailable; queued approval #{item.id}")
            text = (
                "The xAI API is unavailable right now. Your request was queued for approval "
                f"(item #{item.id}) instead of being sent to another provider."
            )
            model = "nexus-core-approval-queue"
        else:
            assert backup is not None
            try:
                text = backup.complete(messages)["content"]
            except ChatError as exc:
                log(f"xAI unavailable and the backup failed too: {exc}")
                return None  # re-raise the original xAI error
            model = backup.model
            log(f"xAI unavailable; answered by backup model {model}")

        return _chunks(text, model) if call.streaming else _response(text, model)

    return on_unavailable
