from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Iterable

_ENTRY_RE = re.compile(
    r"^(?P<prefix>\s*)"
    r"\{(?P<id>\d+)\}"
    r"\{(?P<sound>[^}]*)\}"
    r"\{(?P<text>.*)\}"
    r"(?P<suffix>\s*)$"
)


class MsgParseError(ValueError):
    pass


@dataclass(slots=True)
class RawLine:
    raw: str


@dataclass(slots=True)
class MsgEntry:
    message_id: int
    sound: str
    text: str
    prefix: str = ""
    suffix: str = ""
    original_raw: str | None = None
    dirty: bool = False

    def set_text(self, value: str) -> None:
        if value != self.text:
            self.text = value
            self.dirty = True

    def set_sound(self, value: str) -> None:
        if value != self.sound:
            self.sound = value
            self.dirty = True

    def render(self) -> str:
        if not self.dirty and self.original_raw is not None:
            return self.original_raw

        return (
            f"{self.prefix}"
            f"{{{self.message_id}}}"
            f"{{{self.sound}}}"
            f"{{{self.text}}}"
            f"{self.suffix}"
        )


Node = RawLine | MsgEntry

@dataclass(slots=True)
class MsgDocument:
    nodes: list[Node] = field(default_factory=list)
    newline: str = "\n"
    had_final_newline: bool = True
    encoding: str = "cp1252"

    @property
    def entries(self) -> list[MsgEntry]:
        return [node for node in self.nodes if isinstance(node, MsgEntry)]

    def by_id(self, message_id: int) -> MsgEntry:
        matches = [entry for entry in self.entries if entry.message_id == message_id]
        if not matches:
            raise KeyError(message_id)

        if len(matches) > 1:
            raise MsgParseError(f"duplicate message id: {message_id}")

        return matches[0]

    def validate(self, *, strict_duplicates: bool = True) -> None:
        if not strict_duplicates:
            return

        seen: set[int] = set()
        duplicates: set[int] = set()

        for entry in self.entries:
            if entry.message_id in seen:
                duplicates.add(entry.message_id)
            seen.add(entry.message_id)

        if duplicates:
            ids = ", ".join(str(x) for x in sorted(duplicates))
            raise MsgParseError(f"duplicate message ids: {ids}")


def _detect_newline(text: str) -> str:
    match = re.search(r"\r\n|\n|\r", text)
    return match.group(0) if match else "\n"


def parse_msg(
    text: str,
    *,
    strict_duplicates: bool = True,
    encoding: str = "cp1252",
) -> MsgDocument:
    newline = _detect_newline(text)
    had_final_newline = text.endswith(("\n", "\r"))

    lines = text.splitlines()
    if not lines and text == "":
        lines = []

    nodes: list[Node] = []
    for line_number, raw in enumerate(lines, start=1):
        match = _ENTRY_RE.match(raw)
        if match is None:
            nodes.append(RawLine(raw=raw))
            continue

        try:
            message_id = int(match.group("id"))
        except ValueError as e:
            raise MsgParseError(f"invalid message id at line {line_number}: {match.group('id')!r}") from e

        nodes.append(
            MsgEntry(
                message_id=message_id,
                sound=match.group("sound"),
                text=match.group("text"),
                prefix=match.group("prefix"),
                suffix=match.group("suffix"),
                original_raw=raw,
            )
        )

    document = MsgDocument(
        nodes=nodes,
        newline=newline,
        had_final_newline=had_final_newline,
        encoding=encoding,
    )

    document.validate(strict_duplicates=strict_duplicates)
    return document

def write_msg(document: MsgDocument) -> str:
    rendered = document.newline.join(
        node.render() if isinstance(node, MsgEntry) else node.raw
        for node in document.nodes
    )

    if document.had_final_newline and document.nodes:
        rendered += document.newline

    return rendered

def parse_msg_bytes(
    data: bytes,
    *,
    encoding: str = "cp1252",
    strict_duplicates: bool = True,
) -> MsgDocument:
    text = data.decode(encoding, errors="strict")
    return parse_msg(
        text,
        strict_duplicates=strict_duplicates,
        encoding=encoding,
    )

def write_msg_bytes(document: MsgDocument) -> bytes:
    return write_msg(document).encode(document.encoding, errors="strict")


def load_msg(
    path: str | Path,
    *,
    encoding: str = "cp1252",
    strict_duplicates: bool = True,
) -> MsgDocument:
    return parse_msg_bytes(
        Path(path).read_bytes(),
        encoding=encoding,
        strict_duplicates=strict_duplicates,
    )


def save_msg(document: MsgDocument, path: str | Path) -> None:
    Path(path).write_bytes(write_msg_bytes(document))