"""Offline tests for corrupt JSON backup-before-reset protection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import factory_engineer
import memory_store
from factory_engineer import FactoryTicketQueue
from memory_store import DriverMemoryStore, TrackPBStore


@pytest.mark.parametrize(
    "cls,filename,expected_key,expected_default",
    [
        (DriverMemoryStore, "driver_memory.json", "tracks", {}),
        (TrackPBStore, "track_pbs.json", "tracks", {}),
        (FactoryTicketQueue, "factory_queue.json", "tickets", []),
    ],
)
def test_corrupt_json_creates_backup_and_resets_default(
    tmp_path: Path,
    capsys,
    cls,
    filename: str,
    expected_key: str,
    expected_default,
) -> None:
    target = tmp_path / filename
    corrupt_bytes = b'{"version": 1, "broken": [1, 2, '
    target.write_bytes(corrupt_bytes)

    store = cls(target)

    backups = list(tmp_path.glob(f"{target.stem}.corrupt-*.json"))
    assert len(backups) == 1
    backup_file = backups[0]
    assert backup_file.read_bytes() == corrupt_bytes

    # Active file must now contain valid default JSON structure
    reloaded = json.loads(target.read_text(encoding="utf-8"))
    assert reloaded["version"] == 1
    assert reloaded[expected_key] == expected_default
    assert store._data[expected_key] == expected_default

    captured = capsys.readouterr()
    assert backup_file.name in captured.out


@pytest.mark.parametrize(
    "cls,mod,filename",
    [
        (DriverMemoryStore, memory_store, "driver_memory.json"),
        (TrackPBStore, memory_store, "track_pbs.json"),
        (FactoryTicketQueue, factory_engineer, "factory_queue.json"),
    ],
)
def test_backup_failure_aborts_destructive_reset(
    tmp_path: Path,
    monkeypatch,
    cls,
    mod,
    filename: str,
) -> None:
    target = tmp_path / filename
    corrupt_bytes = b"{not valid json at all!!!"
    target.write_bytes(corrupt_bytes)

    def _fail_copy2(src, dst):
        raise OSError("Simulated disk full during backup")

    monkeypatch.setattr(mod.shutil, "copy2", _fail_copy2)

    with pytest.raises(OSError, match="Simulated disk full"):
        cls(target)

    # Original corrupt file must NOT be overwritten when backup fails
    assert target.read_bytes() == corrupt_bytes
    assert list(tmp_path.glob(f"{target.stem}.corrupt-*.json")) == []
