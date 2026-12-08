"""Configuration for hosts that run nexus-core for an AI agent (the MCP server and the queue CLI).

Precedence, highest first: explicit arguments (command-line flags), environment variables,
the JSON config file, defaults. Relative paths in the config file are relative to the file.

Secrets never live in the config file. A file that contains a key, token, secret or password
field is refused. Secrets come from the environment only: NEXUS_API_KEY, NEXUS_BRIDGE_TOKEN.

Config file (all fields optional):

    {
      "app_dir": ".",                         # holds trust.json, uasp.lock, .uasp/seeds (skills and models)
      "trust_path": "trust.json",
      "queue_db": ".nexus-core/queue.db",     # the approval queue (SQLite); a human reviews it with the CLI
      "bridge_url": "http://127.0.0.1:17777", # the nexus-ai bridge
      "browser_driver": "bridge",             # or "fake" (in-memory demo page)
      "models_dir": ".",
      "seed_permissions": ["web.read"],       # permissions the HOST grants to seeds (deny by default)
      "approved_high_risk": ["post-draft:social.post"],
      "chat": {"base_url": "https://api.x.ai/v1", "model": "grok-4-latest"}
    }
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

CONFIG_ENV = "NEXUS_CORE_CONFIG"
DEFAULT_QUEUE_RELPATH = Path(".nexus-core") / "queue.db"
_SECRETISH = re.compile(r"api_?key|token|secret|passw", re.I)
_FIELDS = {"app_dir", "trust_path", "queue_db", "bridge_url", "browser_driver", "models_dir",
           "seed_permissions", "approved_high_risk", "chat"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    app_dir: Path
    trust_path: Path
    queue_db: Path
    bridge_url: str | None = None
    browser_driver: str = "bridge"
    models_dir: Path | None = None
    seed_permissions: frozenset[str] = frozenset()
    approved_high_risk: frozenset[tuple[str, str]] = frozenset()
    chat_base_url: str | None = None
    chat_model: str | None = None
    source: str = "defaults"
    notes: tuple[str, ...] = field(default=(), compare=False)

    def public(self) -> dict[str, Any]:
        """The resolved config, safe to print (no secrets exist in it)."""
        return {
            "app_dir": str(self.app_dir), "trust_path": str(self.trust_path), "queue_db": str(self.queue_db),
            "bridge_url": self.bridge_url or "http://127.0.0.1:17777 (default)",
            "browser_driver": self.browser_driver, "models_dir": str(self.models_dir or self.app_dir),
            "seed_permissions": sorted(self.seed_permissions),
            "approved_high_risk": sorted(f"{s}:{p}" for s, p in self.approved_high_risk),
            "chat_base_url": self.chat_base_url, "chat_model": self.chat_model, "config_file": self.source,
        }


def _check_no_secrets(doc: Any, where: str = "config") -> None:
    if isinstance(doc, dict):
        for k, v in doc.items():
            if _SECRETISH.search(str(k)):
                raise ConfigError(
                    f"{where}.{k}: secrets must not be in the config file; set them as environment variables "
                    "(NEXUS_API_KEY, NEXUS_BRIDGE_TOKEN)")
            _check_no_secrets(v, f"{where}.{k}")
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            _check_no_secrets(v, f"{where}[{i}]")


def _split(value: str | list | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    return [str(p).strip() for p in value if str(p).strip()]


def _pairs(items: list[str]) -> frozenset[tuple[str, str]]:
    out = set()
    for item in items:
        if ":" not in item:
            raise ConfigError(f"approved_high_risk entries look like seed_id:permission, got {item!r}")
        sid, perm = item.split(":", 1)
        out.add((sid.strip(), perm.strip()))
    return frozenset(out)


def load_config(config_path: str | Path | None = None, *, env: Mapping[str, str] | None = None,
                app_dir: str | Path | None = None, trust_path: str | Path | None = None,
                queue_db: str | Path | None = None, bridge_url: str | None = None,
                cwd: str | Path | None = None) -> Config:
    env = os.environ if env is None else env
    base = Path(cwd) if cwd else Path.cwd()
    path_str = str(config_path) if config_path else env.get(CONFIG_ENV)
    doc: dict[str, Any] = {}
    root = base
    source = "none"
    if path_str:
        p = Path(path_str)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{p}: invalid JSON: {exc.msg}") from exc
        if not isinstance(doc, dict):
            raise ConfigError(f"{p}: top level must be an object")
        _check_no_secrets(doc, p.name)
        unknown = sorted(set(doc) - _FIELDS)
        if unknown:
            raise ConfigError(f"{p}: unknown field(s): {', '.join(unknown)}")
        root = p.resolve().parent
        source = str(p)

    def pick(arg: Any, env_name: str, key: str) -> Any:
        if arg is not None:
            return arg
        if env.get(env_name):
            return env[env_name]
        return doc.get(key)

    def as_path(v: Any, default: Path | None, rel_to: Path) -> Path | None:
        if v is None or v == "":
            return default
        if str(v) == ":memory:":          # SQLite in-memory queue (nothing for a human to review)
            return Path(":memory:")
        q = Path(str(v)).expanduser()
        return q if q.is_absolute() else (rel_to / q)

    # explicit flags and env are relative to the working directory; file values to the file
    def rel_for(arg: Any, env_name: str) -> Path:
        return base if (arg is not None or env.get(env_name)) else root

    app = as_path(pick(app_dir, "NEXUS_APP_DIR", "app_dir"), root, rel_for(app_dir, "NEXUS_APP_DIR")) or root
    trust = as_path(pick(trust_path, "NEXUS_TRUST_PATH", "trust_path"), app / "trust.json",
                    rel_for(trust_path, "NEXUS_TRUST_PATH"))
    db = as_path(pick(queue_db, "NEXUS_QUEUE_DB", "queue_db"), app / DEFAULT_QUEUE_RELPATH,
                 rel_for(queue_db, "NEXUS_QUEUE_DB"))
    models_dir = as_path(pick(None, "NEXUS_MODELS_DIR", "models_dir"), None, rel_for(None, "NEXUS_MODELS_DIR"))
    driver = str(pick(None, "NEXUS_BROWSER_DRIVER", "browser_driver") or "bridge").lower()
    if driver not in ("bridge", "fake"):
        raise ConfigError("browser_driver must be 'bridge' or 'fake'")
    chat = doc.get("chat") or {}
    if not isinstance(chat, dict):
        raise ConfigError("chat must be an object")
    perms = _split(env.get("NEXUS_SEED_PERMISSIONS")) or _split(doc.get("seed_permissions"))
    risky = _split(env.get("NEXUS_APPROVED_HIGH_RISK")) or _split(doc.get("approved_high_risk"))
    return Config(
        app_dir=app, trust_path=trust, queue_db=db,
        bridge_url=pick(bridge_url, "NEXUS_BRIDGE_URL", "bridge_url"),
        browser_driver=driver, models_dir=models_dir,
        seed_permissions=frozenset(perms), approved_high_risk=_pairs(risky),
        chat_base_url=chat.get("base_url"), chat_model=chat.get("model"), source=source,
    )
