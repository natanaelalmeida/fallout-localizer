from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import struct
import zlib


class DatFormatError(ValueError):
    """Raised when a file is not a supported Fallout DAT1/DAT2 archive."""


class DatFormat(str, Enum):
    DAT1 = "dat1"
    DAT2 = "dat2"


@dataclass(frozen=True, slots=True)
class DatEntry:
    path: str
    compressed: bool
    unpacked_size: int
    packed_size: int
    offset: int

    @property
    def normalized_path(self) -> str:
        return self.path.replace("\\", "/").lstrip("/")


@dataclass(slots=True)
class DatArchive:
    path: Path
    format: DatFormat
    entries: list[DatEntry]

    def by_path(self, path: str) -> DatEntry:
        wanted = _normalize_lookup(path)
        matches = [e for e in self.entries if _normalize_lookup(e.path) == wanted]
        if not matches:
            raise KeyError(path)

        return matches[-1]

    def read(self, entry_or_path: DatEntry | str) -> bytes:
        entry = entry_or_path if isinstance(entry_or_path, DatEntry) else self.by_path(entry_or_path)
        stored_size = (
            entry.packed_size
            if (entry.compressed or self.format is DatFormat.DAT2)
            else entry.unpacked_size
        )

        with self.path.open("rb") as stream:
            stream.seek(entry.offset)
            data = stream.read(stored_size)

        if len(data) != stored_size:
            raise DatFormatError(f"{self.path}: truncated data for {entry.path!r}: expected {stored_size}, got {len(data)}")

        if not entry.compressed:
            result = data
        elif self.format is DatFormat.DAT1:
            result = _decompress_dat1_lzss(data, entry.unpacked_size)
        else:
            try:
                result = zlib.decompress(data)
            except zlib.error as exc:
                raise DatFormatError(
                    f"{self.path}: zlib decompression failed for {entry.path!r}"
                ) from exc

        if len(result) != entry.unpacked_size:
            raise DatFormatError(
                f"{self.path}: size mismatch for {entry.path!r}: expected {entry.unpacked_size}, got {len(result)}"
            )
        return result


def open_dat(path: str | Path, *, format: DatFormat | str | None = None) -> DatArchive:
    path = Path(path)
    if path.stat().st_size == 0:
        raise DatFormatError(f"{path}: empty DAT file")

    requested = DatFormat(format) if format is not None else None
    if requested is DatFormat.DAT1:
        return _open_dat1(path)

    if requested is DatFormat.DAT2:
        return _open_dat2(path)

    try:
        return _open_dat2(path)
    except (DatFormatError, struct.error, UnicodeDecodeError):
        pass

    try:
        return _open_dat1(path)
    except (DatFormatError, struct.error, UnicodeDecodeError) as exc:
        raise DatFormatError(f"{path}: not a supported Fallout DAT1/DAT2 archive") from exc


def _normalize_lookup(path: str) -> str:
    return path.replace("\\", "/").lstrip("/").casefold()


def _read_exact(stream, size: int, what: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise DatFormatError(f"unexpected EOF while reading {what}")
    return data


def _read_u8(stream) -> int:
    return _read_exact(stream, 1, "u8")[0]


def _read_u32_be(stream) -> int:
    return struct.unpack(">I", _read_exact(stream, 4, "big-endian u32"))[0]


def _read_u32_le(stream) -> int:
    return struct.unpack("<I", _read_exact(stream, 4, "little-endian u32"))[0]


def _read_len8_string(stream) -> str:
    length = _read_u8(stream)
    return _read_exact(stream, length, "DAT1 string").decode("cp1252", errors="strict")


def _decode_filename(raw: bytes) -> str:
    return raw.decode("cp1252", errors="strict")


def _validate_entry(entry: DatEntry, archive_size: int, *, dat1: bool) -> None:
    stored = entry.packed_size if (entry.compressed or not dat1) else entry.unpacked_size
    if entry.offset > archive_size or entry.offset + stored > archive_size:
        raise DatFormatError(f"entry {entry.path!r} points outside archive (offset={entry.offset}, size={stored}, archive={archive_size})")


def _open_dat1(path: Path) -> DatArchive:
    archive_size = path.stat().st_size
    entries: list[DatEntry] = []

    with path.open("rb") as stream:
        directory_count = _read_u32_be(stream)
        if directory_count == 0 or directory_count > 100_000:
            raise DatFormatError(f"{path}: implausible DAT1 directory count: {directory_count}")

        _read_exact(stream, 12, "DAT1 directory header")
        directories = [_read_len8_string(stream) for _ in range(directory_count)]

        for directory in directories:
            file_count = _read_u32_be(stream)
            if file_count > 1_000_000:
                raise DatFormatError(f"{path}: implausible DAT1 file count: {file_count}")

            _read_exact(stream, 12, "DAT1 directory descriptor")

            for _ in range(file_count):
                name = _read_len8_string(stream)
                flags = _read_u32_be(stream)
                offset = _read_u32_be(stream)
                unpacked_size = _read_u32_be(stream)
                packed_field = _read_u32_be(stream)

                compressed = flags != 0x20
                packed_size = packed_field if compressed else unpacked_size
                full_path = name if directory in ("", ".") else f"{directory.rstrip('/\\')}\\{name}"

                entry = DatEntry(full_path, compressed, unpacked_size, packed_size, offset)
                _validate_entry(entry, archive_size, dat1=True)
                entries.append(entry)

        if entries:
            tree_end = stream.tell()
            first_data = min(e.offset for e in entries)
            if tree_end > first_data:
                raise DatFormatError(f"{path}: DAT1 metadata overlaps data (tree_end={tree_end}, first_data={first_data})")

    return DatArchive(path=path, format=DatFormat.DAT1, entries=entries)


def _open_dat2(path: Path) -> DatArchive:
    archive_size = path.stat().st_size
    if archive_size < 12:
        raise DatFormatError(f"{path}: too small for DAT2")

    with path.open("rb") as stream:
        stream.seek(-8, 2)
        tree_size = _read_u32_le(stream)
        declared_size = _read_u32_le(stream)

        if declared_size != archive_size:
            raise DatFormatError(
                f"{path}: DAT2 size signature mismatch (declared={declared_size}, actual={archive_size})"
            )
        if tree_size < 4 or tree_size > archive_size - 8:
            raise DatFormatError(f"{path}: invalid DAT2 tree size: {tree_size}")

        tree_start = archive_size - tree_size - 8
        stream.seek(tree_start)
        file_count = _read_u32_le(stream)
        if file_count > 5_000_000:
            raise DatFormatError(f"{path}: implausible DAT2 file count: {file_count}")

        entries: list[DatEntry] = []
        for _ in range(file_count):
            name_length = _read_u32_le(stream)
            if name_length == 0 or name_length > 32_768:
                raise DatFormatError(f"{path}: invalid DAT2 filename length: {name_length}")

            name = _decode_filename(_read_exact(stream, name_length, "DAT2 filename"))
            compressed_byte = _read_u8(stream)
            if compressed_byte not in (0, 1):
                raise DatFormatError(f"{path}: invalid DAT2 compression flag {compressed_byte} for {name!r}")

            unpacked_size = _read_u32_le(stream)
            packed_size = _read_u32_le(stream)
            offset = _read_u32_le(stream)
            entry = DatEntry(name, bool(compressed_byte), unpacked_size, packed_size, offset)
            _validate_entry(entry, archive_size, dat1=False)
            entries.append(entry)

        expected_tree_size_pos = archive_size - 8
        if stream.tell() != expected_tree_size_pos:
            raise DatFormatError(f"{path}: DAT2 tree length mismatch (parsed_to={stream.tell()}, expected={expected_tree_size_pos})")

    return DatArchive(path=path, format=DatFormat.DAT2, entries=entries)


def _decompress_dat1_lzss(data: bytes, expected_size: int) -> bytes:
    src = memoryview(data)
    pos = 0
    output = bytearray()

    while pos < len(src) and len(output) < expected_size:
        if pos + 2 > len(src):
            raise DatFormatError("truncated DAT1 LZSS block descriptor")

        descriptor = struct.unpack(">h", src[pos:pos + 2])[0]
        pos += 2

        if descriptor == 0:
            break

        if descriptor < 0:
            literal_size = -descriptor
            end = pos + literal_size
            if end > len(src):
                raise DatFormatError("truncated DAT1 literal block")

            output.extend(src[pos:end])
            pos = end
            continue

        block_end = pos + descriptor
        if block_end > len(src):
            raise DatFormatError("truncated DAT1 compressed block")

        dictionary = bytearray(b" " * 4096)
        dict_out = 4096 - 18

        while pos < block_end and len(output) < expected_size:
            flags = src[pos]
            pos += 1

            for _ in range(8):
                if pos >= block_end or len(output) >= expected_size:
                    break

                if flags & 1:
                    byte = src[pos]
                    pos += 1
                    output.append(byte)
                    dictionary[dict_out] = byte
                    dict_out = (dict_out + 1) & 0xFFF
                else:
                    if pos + 2 > block_end:
                        raise DatFormatError("truncated DAT1 LZSS back-reference")

                    low = src[pos]
                    packed = src[pos + 1]
                    pos += 2
                    dict_in = low | ((packed & 0xF0) << 4)
                    length = (packed & 0x0F) + 3

                    for _ in range(length):
                        if len(output) >= expected_size:
                            break
                        byte = dictionary[dict_in]
                        output.append(byte)
                        dictionary[dict_out] = byte
                        dict_in = (dict_in + 1) & 0xFFF
                        dict_out = (dict_out + 1) & 0xFFF
                flags >>= 1
        pos = block_end

    if len(output) != expected_size:
        raise DatFormatError(f"DAT1 LZSS size mismatch: expected {expected_size}, got {len(output)}")
    return bytes(output)
