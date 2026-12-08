"""Skills as signed seeds, through the uasp dependency.

nexus-core does not copy any uasp code. uasp (github.com/fitzyracing1/uasp,
all rights reserved, patent pending consideration) is installed as a pinned
git dependency (see pyproject.toml) and used through its public API:

  signature (Ed25519) -> trust store -> uasp.lock pin -> injection scan -> permissions

``SeedPack`` is a thin wrapper that fixes the safe defaults for an app:
- no bundled uasp example seeds (``include_bundled=False``): an app trusts only its own seeds
- the app's own trust file only (no implicit extra keys)
- unsigned seeds refused unless the app explicitly opts in
- permissions denied by default; high-risk permissions need per-seed approval

A seed permission is not a licence to act: even an approved ``post`` seed can
only *propose* a post; the approval queue still decides.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import uasp
    from uasp import SecurityError, SeedRouter, SeedRuntime, SeedStore
    from uasp import PermissionError as SeedPermissionError
except ImportError as exc:  # pragma: no cover - exercised only when the dependency is missing
    raise ImportError(
        "nexus_core.seeds needs the uasp package. Install nexus-core with pip so its pinned "
        "git dependency is installed: pip install -e ."
    ) from exc

__all__ = ["SeedPack", "SeedReport", "SecurityError", "SeedPermissionError", "uasp_version"]


def uasp_version() -> str:
    return getattr(uasp, "__version__", "unknown")


@dataclass(frozen=True)
class SeedReport:
    seed_id: str
    ok: bool
    signer: str
    problems: tuple[str, ...]


class SeedPack:
    """The verified skills of one app.

    Layout inside ``project_dir`` (uasp's own format):
      uasp.lock                  pins sha256 + version + signer of every installed seed
      .uasp/seeds/*.seed.json    installed seed files
    plus a trust file (default ``<project_dir>/trust.json``) listing approved publisher keys.
    """

    def __init__(
        self,
        project_dir: str | Path,
        *,
        trust_path: str | Path | None = None,
        allowed_permissions: set[str] | frozenset[str] = frozenset(),
        approved_high_risk: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
        allow_unsigned: bool = False,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.trust_path = Path(trust_path) if trust_path else self.project_dir / "trust.json"
        if not self.trust_path.is_file():
            raise SecurityError(f"trust file not found: {self.trust_path} (an app must say which publisher keys it trusts)")
        self.allowed_permissions = set(allowed_permissions)
        self.approved_high_risk = set(approved_high_risk)
        self._store = SeedStore(self.project_dir, trust_path=self.trust_path,
                                allow_unsigned=allow_unsigned, include_bundled=False)

    # ---- inspection
    def ids(self) -> list[str]:
        return self._store.ids()

    def category(self, seed_id: str) -> str:
        return self._store.get(seed_id).seed.category

    def describe(self, seed_id: str) -> dict:
        seed = self._store.get(seed_id).seed
        return {"seed_id": seed.seed_id, "version": seed.version, "description": seed.description,
                "tags": list(seed.tags), "required_permissions": list(seed.required_permissions)}

    def skill_ids(self) -> list[str]:
        """Skill seeds only: tiny model seeds (category 'model', see nexus_core.models) are excluded."""
        return [s for s in self.ids() if self.category(s) != "model"]

    def report(self, seed_id: str) -> SeedReport:
        v = self._store.verdict(seed_id)
        return SeedReport(seed_id, v.ok, v.signer, tuple(v.problems()) if not v.ok else ())

    def reports(self) -> list[SeedReport]:
        return [self.report(sid) for sid in self.ids()]

    def verified_ids(self) -> list[str]:
        return [r.seed_id for r in self.reports() if r.ok]

    # ---- install
    def install(self, source: str | Path) -> SeedReport:
        """Install a seed file (refused if unsigned, tampered, from an unknown signer, or flagged by the scanner)."""
        verdict = self._store.install(str(source))
        return self.report(verdict.seed_id)

    # ---- use
    def route(self, task: str, *, limit: int = 3) -> list[str]:
        """Suggest verified seeds for a task (uasp's SeedRouter over verified seeds only)."""
        router = SeedRouter(self._store.registry(verified_only=True))
        skills = set(self.skill_ids())
        return [s.seed_id for s in router.recommend(task, limit=limit + len(self.ids())) if s.seed_id in skills][:limit]

    def prepare(self, task: str, seed_ids: list[str], *, agent_id: str = "nexus-core-app") -> str:
        """Return system instructions built from verified, permitted seeds.

        Raises ``SecurityError`` for any seed that is unsigned, tampered, untrusted,
        unpinned or flagged, and ``SeedPermissionError`` for permissions the app has not granted.
        """
        self._store.require_usable(list(seed_ids))
        for sid in seed_ids:
            if self.category(sid) == "model":
                raise SecurityError(f"seed '{sid}' is a model seed, not a skill; load it with nexus_core.models")
        runtime = SeedRuntime(self._store.registry(verified_only=True),
                              allowed_permissions=self.allowed_permissions,
                              approved_high_risk=self.approved_high_risk)
        return runtime.prepare(agent_id=agent_id, task=task, seed_ids=list(seed_ids)).system_instructions
