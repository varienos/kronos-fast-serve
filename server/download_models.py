"""Build-time downloader & available-model manifest helper.

Bakes selected Kronos weights into the image so the running container needs zero
network access, and writes ``available_models.json`` under ``HF_HOME`` so runtime
health checks, preloading, and request validation reflect the exact baked subset.

Usage (Dockerfile):
  HF_HOME=/models KRONOS_DOWNLOAD_MODELS=mini,small python download_models.py
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from validation import MODELS

MANIFEST_FILENAME = "available_models.json"


def validate_model_list(models: Sequence[str]) -> list[str]:
    """Validate a non-empty sequence of exact model names without CSV splitting."""
    if isinstance(models, str | bytes) or not isinstance(models, Sequence) or not models:
        raise ValueError("model list must be a non-empty sequence of model names")
    validated: list[str] = []
    valid = ", ".join(MODELS)
    for item in models:
        if not isinstance(item, str) or item not in MODELS:
            raise ValueError(f"unknown model '{item}'; expected one of: {valid}")
        if item not in validated:
            validated.append(item)
    return validated


def resolve_models(spec: str | None) -> list[str]:
    """Parse a comma-separated model list; defaults to all supported models when empty/None."""
    if spec is None or not spec.strip():
        return list(MODELS)
    parts = [raw.strip() for raw in spec.split(",") if raw.strip()]
    if not parts:
        raise ValueError("model spec must select at least one model")
    return validate_model_list(parts)


def manifest_path(hf_home: str | Path | None = None) -> Path:
    base = hf_home if hf_home is not None else os.environ.get("HF_HOME", "")
    root = Path(base) if str(base).strip() else Path.home() / ".cache" / "huggingface"
    return root / MANIFEST_FILENAME


def write_manifest(models: Sequence[str], hf_home: str | Path | None = None) -> Path:
    validated = validate_model_list(models)
    target = manifest_path(hf_home)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"models": validated}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def read_manifest(hf_home: str | Path | None = None) -> list[str] | None:
    """Read and strictly validate ``<HF_HOME>/available_models.json`` if present."""
    path = manifest_path(hf_home)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("models") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"invalid model manifest at {path}")
    return validate_model_list(raw)


def load_available_models(
    *,
    env_spec: str | None = None,
    hf_home: str | Path | None = None,
) -> list[str]:
    """Resolve models enabled in the current environment.

    If ``<HF_HOME>/available_models.json`` exists, it defines the upper bound of
    baked weights: an explicit ``KRONOS_AVAILABLE_MODELS`` env var may narrow
    that set, but cannot widen it to unbaked models.
    """
    baked = read_manifest(hf_home)
    spec = os.environ.get("KRONOS_AVAILABLE_MODELS") if env_spec is None else env_spec
    if spec is not None and spec.strip():
        requested = resolve_models(spec)
        if baked is not None:
            missing = [name for name in requested if name not in baked]
            if missing:
                raise ValueError(
                    f"KRONOS_AVAILABLE_MODELS requests unbaked model(s): {', '.join(missing)}"
                )
        return requested
    if baked is not None:
        return baked
    return list(MODELS)


def main() -> int:
    from huggingface_hub import snapshot_download

    selected = resolve_models(os.environ.get("KRONOS_DOWNLOAD_MODELS"))
    repos = sorted({repo for name in selected for repo in MODELS[name][:2]})
    for repo in repos:
        path = snapshot_download(repo_id=repo)
        print(f"downloaded {repo} -> {path}", flush=True)
    target = write_manifest(selected)
    print(f"wrote manifest {target}: {','.join(selected)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
