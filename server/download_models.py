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
from pathlib import Path

from validation import MODELS

MANIFEST_FILENAME = "available_models.json"


def resolve_models(spec: str | None) -> list[str]:
    """Parse a comma-separated model list; defaults to all supported models."""
    if spec is None or not spec.strip():
        return list(MODELS)
    selected: list[str] = []
    for raw in spec.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in MODELS:
            valid = ", ".join(MODELS)
            raise ValueError(f"unknown model '{name}'; expected one of: {valid}")
        if name not in selected:
            selected.append(name)
    if not selected:
        raise ValueError("KRONOS_DOWNLOAD_MODELS must select at least one model")
    return selected


def manifest_path(hf_home: str | Path | None = None) -> Path:
    base = hf_home if hf_home is not None else os.environ.get("HF_HOME", "")
    root = Path(base) if str(base).strip() else Path.home() / ".cache" / "huggingface"
    return root / MANIFEST_FILENAME


def write_manifest(models: list[str], hf_home: str | Path | None = None) -> Path:
    validated = resolve_models(",".join(models))
    target = manifest_path(hf_home)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"models": validated}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def load_available_models(
    *,
    env_spec: str | None = None,
    hf_home: str | Path | None = None,
) -> list[str]:
    """Resolve models baked into the current environment.

    Order: explicit ``KRONOS_AVAILABLE_MODELS`` env -> ``<HF_HOME>/available_models.json``
    manifest written at build time -> all models in ``MODELS``.
    """
    spec = os.environ.get("KRONOS_AVAILABLE_MODELS") if env_spec is None else env_spec
    if spec is not None and spec.strip():
        return resolve_models(spec)
    path = manifest_path(hf_home)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data.get("models") if isinstance(data, dict) else None
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw) or not raw:
            raise ValueError(f"invalid model manifest at {path}")
        return resolve_models(",".join(raw))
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
