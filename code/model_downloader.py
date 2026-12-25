#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Downloader
================

Model lookup, downloading, and caching from HuggingFace Hub.
Standard wheels include checkpoints; missing models are downloaded on first use.
"""

import os
import sys
import logging
import platform
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url
from tqdm.auto import tqdm
from model_registry import DEFAULT_HF_REPO as BUILTIN_HF_REPO, MODEL_FILENAMES

logger = logging.getLogger(__name__)

# Default HuggingFace repository for AdiFind models.
# Override with ADIFIND_HF_REPO environment variable.
DEFAULT_HF_REPO = os.environ.get("ADIFIND_HF_REPO", BUILTIN_HF_REPO)

# Model definitions: model name → checkpoint filename on HuggingFace
_MODELS = MODEL_FILENAMES


def _default_cache_dir() -> Path:
    """Return the platform-appropriate default cache directory."""
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "adifind" / "models"


def _cache_dir_path() -> Path:
    return Path(os.environ.get("ADIFIND_CACHE_DIR", str(_default_cache_dir())))


def get_cache_dir() -> Path:
    """Return the model cache directory, creating it if needed."""
    cache_dir = _cache_dir_path()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _bundled_model_path(checkpoint: str) -> Path:
    return Path(__file__).resolve().parent / "adifind_models" / checkpoint


def _fmt_bytes(n: float) -> str:
    """Format a byte count as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _download_with_progress(repo_id: str, filename: str, cache_dir: Path,
                            token: str = None, label: str = None) -> Path:
    """Download a file from HuggingFace Hub with a live progress display.

    Uses a notebook widget or a single terminal line when available. Redirected
    output receives only start and completion messages.
    """
    display_name = label or filename

    url = hf_hub_url(repo_id=repo_id, filename=filename)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest = cache_dir / filename
    tmp_path = None

    try:
        with requests.get(url, headers=headers, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))

            fd, tmp_path = tempfile.mkstemp(dir=str(cache_dir), suffix=".part")
            os.close(fd)

            downloaded = 0
            start = time.time()
            with tqdm(
                total=total or None,
                desc=display_name,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                file=sys.stdout,
                dynamic_ncols=True,
                mininterval=0.5,
                disable=None,
                leave=True,
            ) as progress:
                redirected_output = progress.disable
                if redirected_output:
                    print(f"Downloading {display_name} ...", flush=True)

                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)
                        progress.update(len(chunk))

        # Atomic rename on success
        Path(tmp_path).replace(dest)
        if redirected_output:
            elapsed = time.time() - start
            print(
                f"Downloaded {display_name}: {_fmt_bytes(downloaded)} in {elapsed:.1f}s "
                f"({_fmt_bytes(downloaded / elapsed if elapsed > 0 else 0)}/s)",
                flush=True,
            )
        return dest

    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def ensure_model(model_name: str, checkpoint: str = None, repo_id: str = None, token: str = None) -> Path:
    """
    Ensure a model checkpoint is available locally, downloading from
    HuggingFace Hub if necessary.

    Args:
        model_name: One of "adipocyte", "tumor", "tissue".
        checkpoint: Override checkpoint filename. Defaults to the
                    standard filename for the given model.
        repo_id:    HuggingFace repo ID. Defaults to ADIFIND_HF_REPO
                    env var or the built-in default.
        token:      Optional HuggingFace API token for the download request.

    Returns:
        Path to the local checkpoint file.

    Raises:
        ValueError: If model_name is unknown.
        OSError: If download fails and no cached copy exists.
    """
    if model_name not in MODEL_FILENAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(MODEL_FILENAMES.keys())}"
        )

    checkpoint = checkpoint or MODEL_FILENAMES[model_name]
    repo_id = repo_id or DEFAULT_HF_REPO

    # Check the cache before bundled files to preserve explicit local overrides.
    cache_dir = _cache_dir_path()
    local_path = cache_dir / checkpoint

    if local_path.exists():
        logger.info("Using cached %s model: %s", model_name, local_path)
        return local_path

    if repo_id == BUILTIN_HF_REPO and checkpoint == MODEL_FILENAMES[model_name]:
        bundled_path = _bundled_model_path(checkpoint)
        if bundled_path.is_file():
            logger.info("Using bundled %s model: %s", model_name, bundled_path)
            return bundled_path

    cache_dir = get_cache_dir()

    # Download from AdiFind on HuggingFace Hub
    logger.info("Downloading %s model from https://huggingface.co/%s", model_name, repo_id)
    logger.info("File: %s", checkpoint)

    # Resolve authentication token (explicit > env var)
    hf_token = token or os.environ.get("HF_TOKEN")
    
    # Friendly display names for the progress output
    _LABELS = {"adipocyte": "Adipocyte model", "tissue": "Tissue guidance model", "tumor": "Tumor model"}

    try:
        downloaded = _download_with_progress(
            repo_id=repo_id,
            filename=checkpoint,
            cache_dir=cache_dir,
            token=hf_token,
            label=_LABELS.get(model_name, model_name),
        )
        logger.info("%s model downloaded to: %s", model_name.capitalize(), downloaded)
        return downloaded
    except requests.HTTPError as e:
        status_code = getattr(getattr(e, "response", None), "status_code", None)
        if status_code in (401, 403):
            message = (
                f"Access to Hugging Face repo '{repo_id}' was denied while downloading "
                f"'{checkpoint}'. Check the repository ID, network or proxy access, "
                "or provide the canonical local "
                f"checkpoint via ADIFIND_{model_name.upper()}_MODEL_DIR."
            )
            logger.error(message)
            raise PermissionError(message) from e
        raise
    except Exception as e:
        logger.error("Failed to download %s model: %s", model_name, e)
        logger.error("You can manually place the checkpoint at: %s", local_path)
        logger.error("Or set ADIFIND_%s_MODEL_DIR environment variable.", model_name.upper())
        raise


def ensure_all_models(repo_id: str = None) -> dict:
    """
    Download all models. Useful for pre-caching before offline use.

    Returns:
        Dict mapping model name to local Path.
    """
    results = {}
    for name in MODEL_FILENAMES:
        try:
            results[name] = ensure_model(name, repo_id=repo_id)
        except Exception as e:
            logger.warning("Could not download %s model: %s", name, e)
    return results


def download_all_models() -> None:
    """Download all canonical checkpoints, stopping if any download fails."""
    for name in MODEL_FILENAMES:
        ensure_model(name)
