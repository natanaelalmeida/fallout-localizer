from __future__ import annotations

import hashlib
import re

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable
from pathlib import Path

from anyio.streams import file
from tomlkit import item

from fallout_localizer.formats.msg import MsgParseError, RawLine, parse_msg_bytes
from fallout_localizer.scanner.game import (
    ResolvedResource,
    ResourceRelation,
    ScanResult,
    read_resource,
)


_TEXT_PATH_RE = re.compile(
    r"^TEXT/(?P<language>[^/]+)/(?P<domain>[^/]+)/(?P<name>.+\.MSG)$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)


class CorpusParseStatus(str, Enum):
    OK = "ok"
    UNCLASSIFIED = "unclassified"
    DECODE_ERROR = "decode_error"
    PARSE_ERROR = "parse_error"
    READ_ERROR = "read_error"


@dataclass(slots=True)
class CorpusFile:
    virtual_path: str
    language: str
    domain: str
    filename: str
    source_kind: str
    source: str
    relation: ResourceRelation
    size: int
    sha256: str | None
    parse_status: CorpusParseStatus
    encoding: str
    entry_count: int = 0
    raw_line_count: int = 0
    empty_entry_count: int = 0
    voiced_entry_count: int = 0
    word_count: int = 0
    character_count: int = 0
    duplicate_ids: list[int] = field(default_factory=list)
    error: str | None = None

    @property
    def classified(self):
        return self.language is not None and self.domain is not None


@dataclass(slots=True)
class TextCorpus:
    root: Path
    encoding: str
    files: list[CorpusFile]
    unique_text_count: int = 0
    scan_errors: list[str] = field(default_factory=list)

    @property
    def parsed_files(self):
        return [
            item
            for item in self.files
            if item.parse_status in (CorpusParseStatus.OK, CorpusParseStatus.UNCLASSIFIED)
        ]

    @property
    def total_entries(self):
        return sum(item.entry_count for item in self.parsed_files)

    @property
    def total_words(self):
        return sum(item.word_count for item in self.parsed_files)

    @property
    def total_characters(self):
        return sum(item.character_count for item in self.parsed_files)

    @property
    def total_bytes(self):
        return sum(item.size for item in self.files)

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        for item in sorted(self.files, key=lambda value: value.virtual_path.casefold()):
            digest.update(item.virtual_path.casefold().encode("utf-8"))
            digest.update(b"\0")
            digest.update((item.sha256 or "<unreadable>").encode("ascii", errors="strict"))
            digest.update(b"\n")

        return digest.hexdigest()


    def by_language_domain(self) -> Counter[tuple[str, str]]:
        return Counter(
            (item.language, item.domain)
            for item in self.files
            if item.classified
        )

    def parse_status_counts(self) -> Counter[str]:
        return Counter(item.parse_status.value for item in self.files)


def classify_text_path(path: str) -> tuple[str | None, str | None, str]:
    normalized = path.replace("\\", "/").lstrip("/")
    match = _TEXT_PATH_RE.match(normalized)
    if not match:
        return None, None, Path(normalized).name

    return (
        match.group("language").upper(),
        match.group("domain").upper(),
        match.group("name"),
    )


def _duplicate_ids(ids: Iterable[int]) -> list[int]:
    counts = Counter(ids)
    return sorted(message_id for message_id, count in counts.items() if count > 1)


def _word_count(texts: Iterable[str]) -> int:
    return sum(len(_WORD_RE.findall(text)) for text in texts)


def _selected_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _portable_source(scan: ScanResult, resource: ResolvedResource) -> str:
    selected = resource.selected
    try:
        relative = selected.container.resolve().relative_to(scan.root.resolve()).as_posix()
    except ValueError:
        relative = str(selected.container)

    if selected.archive_entry is not None:
        return f"{relative}::{resource.virtual_path}"

    return relative

def build_text_corpus(
        scan: ScanResult,
        *,
        language: str | None = None,
        domain: str | None = None,
        encoding: str = "cp1252",
        include_unclassified: bool = False,
) -> TextCorpus:
    language_filter = language.upper() if language else None
    domain_filter = domain.upper() if domain else None

    resolved = [
        item
        for item in scan.resolve(hashes=False)
        if item.virtual_path.casefold().endswith(".msg")
    ]

    files: list[CorpusFile] = []
    unique_texts: set[str] = set()

    for resource in resolved:
        file_language, file_domain, filename = classify_text_path(resource.virtual_path)

        if file_language is None or file_domain is None:
            if not include_unclassified:
                continue
        else:
            if language_filter and file_language != language_filter:
                continue
            if domain_filter and file_domain != domain_filter:
                continue

        base = dict(
            virtual_path=resource.virtual_path,
            language=file_language,
            domain=file_domain,
            filename=filename,
            source_kind=resource.selected.kind.value,
            source=_portable_source(scan, resource),
            relation=resource.relation,
            size=resource.selected.size,
            encoding=encoding,
        )

        try:
            data = read_resource(scan, resource.selected)
        except (OSError, KeyError, ValueError) as exc:
            files.append(
                CorpusFile(
                    **base,
                    sha256=None,
                    parse_status=CorpusParseStatus.READ_ERROR,
                    error=str(exc),
                )
            )
            continue

        digest = _selected_sha256(data)

        try:
            document = parse_msg_bytes(
                data,
                encoding=encoding,
                strict_duplicates=False,
            )
        except UnicodeDecodeError as e:
            files.append(
                CorpusFile(
                    **base,
                    sha256=digest,
                    parse_status=CorpusParseStatus.DECODE_ERROR,
                    error=str(e),
                )
            )
            continue
        except MsgParseError as exc:
            files.append(
                CorpusFile(
                    **base,
                    sha256=digest,
                    parse_status=CorpusParseStatus.PARSE_ERROR,
                    error=str(exc),
                )
            )
            continue

        entries = document.entries
        texts = [entry.text for entry in entries]
        unique_texts.update(texts)
        raw_lines = [node for node in document.nodes if isinstance(node, RawLine)]
        duplicate_ids = _duplicate_ids(entry.message_id for entry in entries)

        files.append(
            CorpusFile(
                **base,
                sha256=digest,
                parse_status=(CorpusParseStatus.OK if file_language is not None else CorpusParseStatus.UNCLASSIFIED),
                entry_count=len(entries),
                raw_line_count=len(raw_lines),
                empty_entry_count=sum(1 for entry in entries if not entry.text.strip()),
                voiced_entry_count=sum(1 for entry in entries if bool(entry.sound.strip())),
                word_count=_word_count(texts),
                character_count=sum(len(text) for text in texts),
                duplicate_ids=duplicate_ids,
            ),
        )

    files.sort(key=lambda item: item.virtual_path.casefold())
    return TextCorpus(
        root=scan.root,
        encoding=encoding,
        files=files,
        unique_text_count=len(unique_texts),
        scan_errors=list(scan.errors),
    )
