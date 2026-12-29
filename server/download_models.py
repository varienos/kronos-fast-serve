"""Build-time downloader: bakes selected Kronos weights into the image (no runtime download).

Usage (Dockerfile):
  HF_HOME=/models KRONOS_DOWNLOAD_MODELS=mini,small,base python download_models.py
"""

from __future__ import annotations

import os
import sys

from validation import MODELS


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


def main() -> int:
    from huggingface_hub import snapshot_download

    selected = resolve_models(os.environ.get("KRONOS_DOWNLOAD_MODELS"))
    repos = sorted({repo for name in selected for repo in MODELS[name][:2]})
    for repo in repos:
        path = snapshot_download(repo_id=repo)
        print(f"downloaded {repo} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
