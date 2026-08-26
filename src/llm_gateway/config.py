"""Gateway configuration, and reloading it without a restart.

Limits and fallback chains are operational levers, not code. The moment raising a
team's rate limit requires a deploy, someone raises it by editing production, or by
not raising it — and the second one is worse, because the gateway becomes the thing
standing between a team and their launch.

**Reloading is atomic and validated first.** A new config is parsed and validated into
a complete object before anything swaps; a malformed file leaves the running config in
place and reports why. A gateway that half-applies a config is a gateway that
rate-limits against one team's limits and bills against another's.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from llm_gateway.models import ModelSpec, ProviderSpec, Team


class FallbackChain(BaseModel):
    """Where to go when the preferred model cannot be served.

    Chains are per TIER rather than per model on purpose: a chain named for a specific
    model has to be rewritten every time a model is retired, and the thing a caller
    actually needs is "something of roughly this capability".
    """

    tier: str
    models: list[str]

    @model_validator(mode="after")
    def _non_empty(self) -> "FallbackChain":
        if not self.models:
            raise ValueError(f"fallback chain for tier {self.tier!r} is empty")
        return self


class GatewayConfig(BaseModel):
    providers: dict[str, ProviderSpec] = Field(default_factory=dict)
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    teams: dict[str, Team] = Field(default_factory=dict)
    fallback: dict[str, FallbackChain] = Field(default_factory=dict)
    version: str = "0"

    @model_validator(mode="after")
    def _referential_integrity(self) -> "GatewayConfig":
        """Catch dangling references at load, not at 3am.

        A fallback chain naming a retired model, or a model naming a provider that no
        longer exists, is silent until the exact moment the primary fails — which is
        to say, until the only moment the fallback mattered.
        """
        problems: list[str] = []
        for name, model in self.models.items():
            if model.provider not in self.providers:
                problems.append(f"model {name!r} names unknown provider {model.provider!r}")
        for tier, chain in self.fallback.items():
            for entry in chain.models:
                if entry not in self.models:
                    problems.append(f"fallback tier {tier!r} names unknown model {entry!r}")
        for team_id, team in self.teams.items():
            for entry in team.allowed_models:
                if entry not in self.models:
                    problems.append(f"team {team_id!r} allows unknown model {entry!r}")
        if problems:
            raise ValueError("config has dangling references:\n  " + "\n  ".join(problems))
        return self

    def team_for_key(self, api_key: str) -> Team | None:
        return next((t for t in self.teams.values() if t.api_key == api_key), None)

    def chain_for(self, model_name: str) -> list[str]:
        """The fallback order for a model: itself first, then its tier's chain with
        itself removed."""
        model = self.models.get(model_name)
        if model is None:
            return []
        chain = self.fallback.get(model.tier)
        rest = [m for m in (chain.models if chain else []) if m != model_name]
        return [model_name, *rest]


def load(path: str | Path) -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for key, cls in (("providers", ProviderSpec), ("models", ModelSpec), ("teams", Team)):
        section = raw.get(key) or {}
        # Let the key be the id, so the file does not repeat itself and cannot disagree
        # with itself.
        raw[key] = {
            name: cls.model_validate({**body, **_identity(cls, name)})
            for name, body in section.items()
        }
    raw["fallback"] = {
        tier: FallbackChain(tier=tier, models=models)
        for tier, models in (raw.get("fallback") or {}).items()
    }
    return GatewayConfig.model_validate(raw)


def _identity(cls: type[BaseModel], name: str) -> dict:
    if cls is Team:
        return {"id": name}
    return {"name": name}


class ConfigStore:
    """Holds the live config and swaps it atomically on reload."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._config = load(self._path)
        self._mtime = self._path.stat().st_mtime

    @property
    def current(self) -> GatewayConfig:
        return self._config

    def reload_if_changed(self) -> tuple[bool, str]:
        """Returns (reloaded, message). Never raises: a bad config on disk must not
        take down a gateway that is currently serving fine on the old one."""
        try:
            mtime = self._path.stat().st_mtime
        except OSError as exc:
            return False, f"config unreadable, keeping the running one: {exc}"
        if mtime == self._mtime:
            return False, "unchanged"
        try:
            candidate = load(self._path)
        except Exception as exc:  # noqa: BLE001
            return False, f"new config REJECTED, still serving the old one: {exc}"
        self._config, self._mtime = candidate, mtime
        return True, f"reloaded config version {candidate.version}"
