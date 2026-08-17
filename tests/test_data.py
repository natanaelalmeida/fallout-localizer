from __future__ import annotations

import struct
import zlib

from fallout_localizer.archives.dat import DatFormat, open_dat


def _build_dat2(files: list[tuple[str, bytes, bool]]) -> bytes:
    data_region = bytearray()
    entries = bytearray()
    for name, raw, compressed in files:
        offset = len(data_region)
        packed = zlib.compress(raw, 9) if compressed else raw
        data_region.extend(packed)
        name_bytes = name.encode("cp1252")
        entries.extend(struct.pack("<I", len(name_bytes)))
        entries.extend(name_bytes)
        entries.extend(struct.pack("<BIII", int(compressed), len(raw), len(packed), offset))
    tree_size = len(entries) + 4
    total_size = len(data_region) + 4 + len(entries) + 8
    return bytes(data_region) + struct.pack("<I", len(files)) + bytes(entries) + struct.pack("<II", tree_size, total_size)


def _build_dat1_single(directory: str, name: str, raw: bytes, *, compressed: bool) -> bytes:
    dir_b = directory.encode("cp1252")
    name_b = name.encode("cp1252")
    header_prefix = (
        struct.pack(">IIII", 1, 1, 0, 0)
        + bytes([len(dir_b)]) + dir_b
        + struct.pack(">IIII", 1, 1, 16, 0)
    )
    if compressed:
        packed = struct.pack(">h", -len(raw)) + raw
        flags = 0x40
        packed_field = len(packed)
    else:
        packed = raw
        flags = 0x20
        packed_field = 0
    descriptor_size = 1 + len(name_b) + 16
    offset = len(header_prefix) + descriptor_size
    descriptor = bytes([len(name_b)]) + name_b + struct.pack(">IIII", flags, offset, len(raw), packed_field)
    return header_prefix + descriptor + packed


def test_dat2_autodetect_and_read(tmp_path):
    path = tmp_path / "master.dat"
    path.write_bytes(_build_dat2([
        ("text\\english\\dialog\\foo.msg", b"{100}{}{Hello}\r\n", True),
        ("art\\foo.frm", b"abc", False),
    ]))
    archive = open_dat(path)
    assert archive.format is DatFormat.DAT2
    assert len(archive.entries) == 2
    assert archive.read("text/english/dialog/foo.msg") == b"{100}{}{Hello}\r\n"
    assert archive.read("ART/FOO.FRM") == b"abc"


def test_dat1_autodetect_uncompressed(tmp_path):
    path = tmp_path / "master.dat"
    raw = b"{100}{}{Hello}\r\n"
    path.write_bytes(_build_dat1_single("text\\english\\dialog", "foo.msg", raw, compressed=False))
    archive = open_dat(path)
    assert archive.format is DatFormat.DAT1
    assert archive.read("text/english/dialog/foo.msg") == raw


def test_dat1_lzss_literal_subblock(tmp_path):
    path = tmp_path / "master.dat"
    raw = b"Fallout DAT1 literal test"
    path.write_bytes(_build_dat1_single("text\\english\\dialog", "foo.msg", raw, compressed=True))
    archive = open_dat(path)
    assert archive.format is DatFormat.DAT1
    assert archive.entries[0].compressed is True
    assert archive.read(archive.entries[0]) == raw
