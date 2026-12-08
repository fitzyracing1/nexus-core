"""nexus-core: the shared base for building AI apps.

Modules:
  approvals  queue for every outward action (dry run by default)
  browser    nexus-ai browser-driver interface with risky actions gated
  chat       OpenAI-compatible chat loop (key from env, https only)
  seeds      signed skills through the uasp dependency
  models     tiny signed classifiers rebuilt from seeds (optional extra; not LLMs)
"""
from .approvals import ApprovalError, ApprovalQueue, Item
from .browser import BridgeDriver, BrowserDriver, FakeDriver, GatedBrowser, RiskPolicy
from .chat import ChatError, ChatSession, OpenAICompatClient, Reply

__version__ = "0.1.0"

__all__ = [
    "ApprovalError", "ApprovalQueue", "Item",
    "BridgeDriver", "BrowserDriver", "FakeDriver", "GatedBrowser", "RiskPolicy",
    "ChatError", "ChatSession", "OpenAICompatClient", "Reply",
    "__version__",
]
