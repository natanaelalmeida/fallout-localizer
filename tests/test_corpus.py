from __future__ import annotations

import struct
import zlib

from fallout_localizer.corpus.text import CorpusParseStatus, build_text_corpus
from fallout_localizer.scanner.game import ResourceRelation, scan_installation


def _build_dat2(files: list[tuple[str, bytes]]) -> bytes:
    data_region = bytearray()
    descriptors = bytearray()
    for name, raw in files:
        offset = len(data_region)
        packed = zlib.compress(raw)
        data_region.extend(packed)
        name_b = name.encode("cp1252")
        descriptors.extend(struct.pack("<I", len(name_b)))
        descriptors.extend(name_b)
        descriptors.extend(struct.pack("<BIII", 1, len(raw), len(packed), offset))

    tree_size = len(descriptors) + 4
    total_size = len(data_region) + 4 + len(descriptors) + 8
    return (
        bytes(data_region)
        + struct.pack("<I", len(files))
        + bytes(descriptors)
        + struct.pack("<II", tree_size, total_size)
    )


def test_builds_effective_english_corpus_and_prefers_patch(tmp_path):
    base_msg = b"{100}{}{Old text}\r\n{101}{}{Second line}\r\n"
    patch_msg = b"{100}{}{Patched text}\r\n{101}{}{Second line}\r\n"
    game_msg = b"{1}{}{Inventory}\r\n"

    (tmp_path / "MASTER.DAT").write_bytes(
        _build_dat2([
            ("TEXT\\ENGLISH\\DIALOG\\NPC.MSG", base_msg),
            ("TEXT\\ENGLISH\\GAME\\INVENTRY.MSG", game_msg),
            ("TEXT\\FRENCH\\DIALOG\\NPC.MSG", b"{100}{}{Bonjour}\r\n"),
        ])
    )
    (tmp_path / "DATA/TEXT/ENGLISH/DIALOG").mkdir(parents=True)
    (tmp_path / "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG").write_bytes(patch_msg)
    (tmp_path / "fallout.cfg").write_text(
        "[system]\nmaster_dat=MASTER.DAT\nmaster_patches=DATA\n",
        encoding="cp1252",
    )

    scan = scan_installation(tmp_path)
    corpus = build_text_corpus(scan, language="ENGLISH")

    assert len(corpus.files) == 2
    assert corpus.total_entries == 3
    npc = next(item for item in corpus.files if item.filename == "NPC.MSG")
    assert npc.source_kind == "loose"
    assert npc.source == "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG"
    assert npc.entry_count == 2
    assert npc.parse_status is CorpusParseStatus.OK
    assert npc.relation is ResourceRelation.OVERRIDE
    assert npc.sha256 is not None


def test_records_duplicate_ids_and_raw_lines(tmp_path):
    (tmp_path / "DATA/TEXT/ENGLISH/GAME").mkdir(parents=True)
    (tmp_path / "DATA/TEXT/ENGLISH/GAME/TEST.MSG").write_bytes(
        b"# comment\r\n{1}{}{Hello world}\r\n{1}{}{Again}\r\n"
    )
    (tmp_path / "fallout.cfg").write_text(
        "[system]\nmaster_patches=DATA\n",
        encoding="cp1252",
    )

    scan = scan_installation(tmp_path, include_dat=False)
    corpus = build_text_corpus(scan, language="ENGLISH")

    item = corpus.files[0]
    assert item.entry_count == 2
    assert item.raw_line_count == 1
    assert item.duplicate_ids == [1]
    assert item.word_count == 3


def test_decode_error_is_manifested_not_raised(tmp_path):
    (tmp_path / "DATA/TEXT/ENGLISH/GAME").mkdir(parents=True)
    (tmp_path / "DATA/TEXT/ENGLISH/GAME/BAD.MSG").write_bytes(
        b"{1}{}{Bad byte: \x81}\r\n"
    )
    (tmp_path / "fallout.cfg").write_text(
        "[system]\nmaster_patches=DATA\n",
        encoding="cp1252",
    )

    scan = scan_installation(tmp_path, include_dat=False)
    corpus = build_text_corpus(scan, language="ENGLISH", encoding="cp1252")

    assert len(corpus.files) == 1
    assert corpus.files[0].parse_status is CorpusParseStatus.DECODE_ERROR
    assert corpus.files[0].sha256 is not None


def test_corpus_fingerprint_depends_on_effective_content(tmp_path):
    path = tmp_path / "DATA/TEXT/ENGLISH/GAME/TEST.MSG"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{1}{}{Alpha}\n")
    (tmp_path / "fallout.cfg").write_text(
        "[system]\nmaster_patches=DATA\n", encoding="cp1252"
    )

    first = build_text_corpus(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )
    first_fingerprint = first.fingerprint

    path.write_bytes(b"{1}{}{Beta}\n")
    second = build_text_corpus(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )

    assert second.fingerprint != first_fingerprint
