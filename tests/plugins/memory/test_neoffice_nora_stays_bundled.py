# //// Neoffice — added file (no upstream equivalent): the `nora` memory provider is found where Hermes looks (M3).
"""The ``nora`` memory provider is a bundled provider, loaded without a manifest, and its bound is one module object.

Runs in the fork's own test environment (it imports ``plugins.memory``, which needs the whole tree). The light tests of
the provider are in test_neoffice_nora_provider.py.
"""
import importlib
import sys
from pathlib import Path

from hermes_cli import memory_provider_migration
from plugins.memory import find_provider_dir, load_memory_provider


def test_nora_resolves_to_the_bundled_copy():
    found = find_provider_dir("nora")
    assert found is not None and found.parts[-3:] == ("plugins", "memory", "nora")
    assert not (found / "plugin.yaml").exists()  # a bundled provider needs none (plan M3 v5)


def test_the_catalog_migration_sees_nora_present(tmp_path: Path):
    assert memory_provider_migration.provider_present("nora", tmp_path)


def test_the_loader_hands_a_nora_provider_and_one_bound(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    first = load_memory_provider("nora", register_skills=False)
    second = load_memory_provider("nora", register_skills=False)
    assert first is not None and second is not None and first is not second
    assert first.name == "nora"
    bound = importlib.import_module("plugins.memory.nora.bound")
    assert sys.modules["plugins.memory.nora"].__dict__["_bound"] is bound
# //// END Neoffice ////
