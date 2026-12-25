#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for label-mapping lock acquisition and release behavior."""

import errno
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import system_utils
from system_utils import CrossInstanceMemoryManager, MemoryManager


def test_memory_manager_acquires_and_releases_label_mapping_lock(tmp_path):
    manager = MemoryManager(lock_dir=str(tmp_path))
    lock_path = Path(manager.label_mapping_lock_path)

    handle = manager.acquire_label_mapping_lock(timeout=1)
    try:
        assert lock_path.exists()
        handle.file_obj.seek(0)
        contents = handle.file_obj.read()
        assert "PID:" in contents
        assert "Time:" in contents
    finally:
        manager.release_label_mapping_lock(handle)

    assert not lock_path.exists()


def test_cross_instance_manager_uses_same_label_mapping_lock_helper(tmp_path):
    manager = CrossInstanceMemoryManager(lock_dir=str(tmp_path))
    lock_path = Path(manager.label_mapping_lock_path)

    handle = manager.acquire_label_mapping_lock(timeout=1)
    try:
        assert lock_path.exists()
    finally:
        manager.release_label_mapping_lock(handle)

    assert not lock_path.exists()


def test_label_mapping_lock_contention_times_out_with_last_error(tmp_path, monkeypatch):
    manager = MemoryManager(lock_dir=str(tmp_path))

    def always_busy(lock_file, lock_path):
        error = OSError(errno.EACCES, "Permission denied")
        raise system_utils._LabelMappingLockBusy(f"busy: {lock_path}") from error

    monkeypatch.setattr(system_utils, "_lock_label_mapping_file", always_busy)

    with pytest.raises(TimeoutError) as exc_info:
        manager.acquire_label_mapping_lock(timeout=0.01)

    message = str(exc_info.value)
    assert manager.label_mapping_lock_path in message
    assert "Last lock error" in message
    assert "Permission denied" in message


def test_label_mapping_lock_open_failure_is_not_retried(tmp_path, monkeypatch):
    manager = MemoryManager(lock_dir=str(tmp_path))
    calls = []

    def fail_open(lock_path):
        calls.append(lock_path)
        raise RuntimeError(
            f"Could not open label mapping lock file at {lock_path}: Permission denied"
        )

    monkeypatch.setattr(system_utils, "_open_label_mapping_lock_file", fail_open)

    with pytest.raises(RuntimeError, match="Permission denied"):
        manager.acquire_label_mapping_lock(timeout=60)

    assert calls == [manager.label_mapping_lock_path]


def test_label_mapping_lock_release_tolerates_closed_and_missing_file(tmp_path):
    manager = MemoryManager(lock_dir=str(tmp_path))
    lock_path = Path(manager.label_mapping_lock_path)
    handle = manager.acquire_label_mapping_lock(timeout=1)

    handle.file_obj.close()
    if lock_path.exists():
        os.remove(lock_path)

    manager.release_label_mapping_lock(handle)
    assert not lock_path.exists()
