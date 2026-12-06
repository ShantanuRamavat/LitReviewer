"""
Versioned prompt store.

Layout::

    app/prompts/
      registry.json                  # {"research/synthesizer": "v2", ...}  ← active versions
      research/synthesizer/v1.md     # immutable once committed
      research/synthesizer/v2.md

Rules
-----
- A prompt file is never edited after it has been evaluated: changes go into a
  new ``vN.md`` and the registry is bumped.  Old versions stay for A/B runs.
- ``PROMPT_VERSIONS='{"research/synthesizer": "v1"}'`` pins a version at
  runtime without editing the registry (used by eval to compare versions).
- Prompts may use ``$variables`` (``string.Template``); unknown variables are
  left untouched so literal ``{`` / ``}`` in JSON examples are safe.
- ``prompt_fingerprint()`` hashes every active prompt — the eval scripts store
  it with each result so any score can be traced back to exact prompt text.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

from app.config import get_settings

PROMPTS_DIR = Path(__file__).parent
_REGISTRY_PATH = PROMPTS_DIR / "registry.json"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def render(self, **variables: object) -> str:
        return Template(self.text).safe_substitute(**{k: str(v) for k, v in variables.items()})


def load_registry() -> dict[str, str]:
    with _REGISTRY_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def active_version(name: str) -> str:
    pinned = get_settings().prompt_versions.get(name)
    if pinned:
        return pinned
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"Prompt {name!r} is not in app/prompts/registry.json")
    return registry[name]


@lru_cache(maxsize=256)
def _read(name: str, version: str) -> str:
    path = PROMPTS_DIR / name / f"{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def get_prompt(name: str, version: str | None = None) -> Prompt:
    """Return the active (or requested) version of prompt ``name``."""
    v = version or active_version(name)
    return Prompt(name=name, version=v, text=_read(name, v))


def list_versions(name: str) -> list[str]:
    return sorted(p.stem for p in (PROMPTS_DIR / name).glob("v*.md"))


def active_prompts() -> dict[str, str]:
    """``{name: version}`` for every registered prompt, after runtime pins."""
    return {name: active_version(name) for name in load_registry()}


def prompt_fingerprint() -> str:
    """Short hash over every active prompt's name, version and text."""
    h = hashlib.sha256()
    for name, version in sorted(active_prompts().items()):
        h.update(f"{name}@{version}\n".encode())
        h.update(_read(name, version).encode("utf-8"))
    return h.hexdigest()[:12]
