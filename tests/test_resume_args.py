#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for resumed batch argument restoration."""

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from main import _apply_saved_batch_args


def test_apply_saved_batch_args_preserves_current_resume_failed_flag():
    args = SimpleNamespace(
        resume_batch=r"E:\run\batch_summary\state.json",
        resume_failed=True,
        tissue_guidance=False,
    )
    saved_args = {
        "resume_batch": None,
        "resume_failed": False,
        "tissue_guidance": True,
    }

    _apply_saved_batch_args(args, saved_args)

    assert args.resume_batch == r"E:\run\batch_summary\state.json"
    assert args.resume_failed is True
    assert args.tissue_guidance is True
