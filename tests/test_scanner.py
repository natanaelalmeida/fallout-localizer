from __future__ import annotations

import struct
import zlib

from fallout_localizer.scanner.game import ResourceKind, read_resource, scan_installation


def _build_dat2(name: str, raw: bytes) -> bytes:
    packed = zlib.compress(raw)
    name_b = name.encode("cp1252")
    entry = (
        struct.pack("<I", len(name_b))
        + name_b
        + struct.pack("<BIII", 1, len(raw), len(packed), 0)
    )
    tree_size = len(entry) + 4
    total = len(packed) + 4 + len(entry) + 8
    return packed + struct.pack("<I", 1) + entry + struct.pack("<II", tree_size, total)


def test_scans_configured_loose_and_dat_resources(tmp_path):
    (tmp_path / "DATA/text/english/game").mkdir(parents=True)
    loose = tmp_path / "DATA/text/english/game/loose.msg"
    loose.write_bytes(b"{1}{}{Loose}\n")

    dat = tmp_path / "MASTER.DAT"
    dat.write_bytes(
        _build_dat2(
            "text\\english\\dialog\\inside.msg",
            b"{2}{}{Inside DAT}\n",
        )
    )
    (tmp_path / "fallout.cfg").write_text(
        "[system]\nmaster_dat=MASTER.DAT\nmaster_patches=DATA\n",
        encoding="cp1252",
    )

    result = scan_installation(tmp_path)

    assert len(result.archives) == 1
    assert len(result.msg_files()) == 2

    by_name = {resource.virtual_path.casefold(): resource for resource in result.msg_files()}
    assert by_name["text/english/game/loose.msg"].kind is ResourceKind.LOOSE
    assert by_name["text/english/dialog/inside.msg"].kind is ResourceKind.DAT2
    assert read_resource(
        result, by_name["text/english/dialog/inside.msg"]
    ) == b"{2}{}{Inside DAT}\n"
