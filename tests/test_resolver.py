from __future__ import annotations

import struct
import zlib

from fallout_localizer.scanner.game import (
    ResourceKind,
    ResourceRelation,
    read_resource,
    resolve_path,
    scan_installation,
)


def _build_dat2(files: list[tuple[str, bytes]]) -> bytes:
    data_region = bytearray()
    entries = bytearray()

    for name, raw in files:
        offset = len(data_region)
        packed = zlib.compress(raw)
        data_region.extend(packed)
        name_b = name.encode("cp1252")
        entries.extend(struct.pack("<I", len(name_b)))
        entries.extend(name_b)
        entries.extend(struct.pack("<BIII", 1, len(raw), len(packed), offset))

    tree_size = len(entries) + 4
    total = len(data_region) + 4 + len(entries) + 8

    return (
        bytes(data_region)
        + struct.pack("<I", len(files))
        + bytes(entries)
        + struct.pack("<II", tree_size, total)
    )


def _make_install(tmp_path):
    (tmp_path / "DATA/TEXT/ENGLISH/GAME").mkdir(parents=True)
    (tmp_path / "Extras").mkdir()
    (tmp_path / "MASTER.DAT").write_bytes(
        _build_dat2([
            ("TEXT\\ENGLISH\\GAME\\SAME.MSG", b"same"),
            ("TEXT\\ENGLISH\\GAME\\CHANGED.MSG", b"old"),
            ("TEXT\\ENGLISH\\GAME\\BASE.MSG", b"base"),
        ])
    )
    (tmp_path / "CRITTER.DAT").write_bytes(_build_dat2([("ART\\CRITTER.FRM", b"frm")]))
    (tmp_path / "DATA/TEXT/ENGLISH/GAME/SAME.MSG").write_bytes(b"same")
    (tmp_path / "DATA/TEXT/ENGLISH/GAME/CHANGED.MSG").write_bytes(b"new")
    (tmp_path / "DATA/TEXT/ENGLISH/GAME/NEW.MSG").write_bytes(b"new-only")
    (tmp_path / "Extras/IGNORED.MSG").write_bytes(b"ignore me")
    (tmp_path / "fallout.cfg").write_text(
        """[system]\nmaster_dat=MASTER.DAT\ncritter_dat=CRITTER.DAT\nmaster_patches=DATA\ncritter_patches=DATA\n""",
        encoding="cp1252",
    )


def test_scanner_uses_configured_data_and_ignores_extras(tmp_path):
    _make_install(tmp_path)
    result = scan_installation(tmp_path)
    paths = {item.virtual_path.casefold() for item in result.resources}
    assert "ignored.msg" not in paths
    assert "text/english/game/new.msg" in paths
    assert result.layout.config_path is not None
    assert len(result.layout.patch_paths) == 1


def test_resolver_classifies_identical_modified_and_new(tmp_path):
    _make_install(tmp_path)
    result = scan_installation(tmp_path)

    same = resolve_path(result, "TEXT/ENGLISH/GAME/SAME.MSG", hashes=True)
    changed = resolve_path(result, "TEXT/ENGLISH/GAME/CHANGED.MSG", hashes=True)
    new = resolve_path(result, "TEXT/ENGLISH/GAME/NEW.MSG", hashes=True)
    base = resolve_path(result, "TEXT/ENGLISH/GAME/BASE.MSG", hashes=True)

    assert same.relation is ResourceRelation.IDENTICAL
    assert changed.relation is ResourceRelation.MODIFIED
    assert new.relation is ResourceRelation.NEW
    assert base.relation is ResourceRelation.UNIQUE
    assert same.selected.kind is ResourceKind.LOOSE
    assert read_resource(result, changed.selected) == b"new"
    assert len(changed.shadowed) == 1


def test_effective_resource_count_deduplicates_overrides(tmp_path):
    _make_install(tmp_path)
    result = scan_installation(tmp_path)
    effective = result.resolve(hashes=False)

    assert len(result.resources) == 7
    assert len(effective) == 5
