from __future__ import annotations

import hashlib
import re

from collections import Counter
from dataclasses import dataclass, field
from os.path import relpath
from pathlib import Path
from typing import Iterable

from fallout_localizer.corpus import CorpusParseStatus
from fallout_localizer.corpus.text import build_text_corpus, classify_text_path
from fallout_localizer.formats.msg import parse_msg_bytes
from fallout_localizer.scanner.game import (
    ResolvedResource,
    ResourceRelation,
    ScanResult,
    read_resource,
)

_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
_DATASET_SCHEMA = "fallout-localizer-localization-dataset-v1"

@dataclass(slots=True)
class LocalizationUnit:
    unit_id: str
    unit_key: str
    virtual_path: str
    language: str
    domain: str
    message_id: int
    occurrence: int
    sound: str
    source_text: str
    source_text_sha256: str
    source_file_sha256: str
    source_kind: str
    source: str
    relation: ResourceRelation
    word_count: int
    character_count: int
    is_empty: bool
    exact_match_count: int = 1

    @property
    def translatable(self) -> bool:
        return not self.is_empty

@dataclass(slots=True)
class LocalizationDataset:
    root: Path
    language: str | None
    domain: str | None
    encoding: str
    corpus_fingerprint: str
    files: int
    units: list[LocalizationUnit]
    scan_errors: list[str] = field(default_factory=list)

    @property
    def total_units(self) -> int:
        return len(self.units)

    @property
    def non_empty_units(self) -> int:
        return sum(1 for unit in self.units if unit.translatable)

    @property
    def empty_units(self) -> int:
        return self.total_units - self.non_empty_units

    @property
    def unique_non_empty_texts(self) -> int:
        return len({unit.source_text for unit in self.units if unit.translatable})

    @property
    def exact_match_reusable_occurrences(self) -> int:
        counts = Counter(unit.source_text for unit in self.units if unit.translatable)
        return sum(count - 1 for count in counts.values() if count > 1)

    @property
    def exact_match_reuse_ratio(self) -> float:
        if not self.non_empty_units:
            return 0.0

        return self.exact_match_reusable_occurrences / self.non_empty_units

    @property
    def total_words(self) -> int:
        return sum(unit.word_count for unit in self.units)

    @property
    def total_characters(self) -> int:
        return sum(unit.character_count for unit in self.units)

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update(self.corpus_fingerprint.encode("ascii"))
        digest.update(b"\n")

        for unit in sorted(self.units, key=lambda item: item.unit_id):
            digest.update(unit.unit_id.encode("ascii"))
            digest.update(b"\0")
            digest.update(unit.source_text_sha256.encode("ascii"))
            digest.update(b"\n")

        return digest.hexdigest()

    def by_domain(self) -> Counter[str]:
        return Counter(unit.domain for unit in self.units)


def _normalize_virtual(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unit_identity(virtual_path: str, message_id: int, occurrence: int) -> tuple[str, str]:
    normalized = _normalize_virtual(virtual_path)
    seed = f"{normalized.casefold()}\0{message_id}\0{occurrence}".encode("utf-8")
    unit_id = "u_" + hashlib.sha256(seed).hexdigest()[:32]
    suffix = f"@{occurrence}" if occurrence else ""
    unit_key = f"{normalized}#{message_id}{suffix}"
    return unit_id, unit_key


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _portable_source(scan: ScanResult, resource: ResolvedResource) -> str:
    selected = resource.selected

    try:
        relative = selected.container.resolve().relative_to(scan.root.resolve()).as_posix()
    except ValueError:
        relative = str(selected.container)

    if selected.archive_entry is not None:
        return f"{relative}::{resource.virtual_path}"

    return relative


def _effective_text_resources(
        scan: ScanResult,
        *,
        language: str | None,
        domain: str | None
) -> list[ResolvedResource]:
    language_filter = language.upper() if language else None
    domain_filter = domain.upper() if domain else None
    selected: list[ResolvedResource] = []

    for resource in scan.resolve(hashes=False):
        if not resource.virtual_path.casefold().endswith(".msg"):
            continue

        file_language, file_domain, _ = classify_text_path(resource.virtual_path)
        if file_language is None or file_domain is None:
            continue

        if language_filter and file_language != language:
            continue

        if domain_filter and file_domain != domain_filter:
            continue

        selected.append(resource)

    selected.sort(key=lambda item: item.virtual_path.casefold())
    return selected


def build_localization_dataset(
    scan: ScanResult,
    *,
    language: str | None = None,
    domain: str | None = None,
    encoding: str = "cp1252",
) -> LocalizationDataset:
    corpus = build_text_corpus(
        scan,
        language=language,
        domain=domain,
        encoding=encoding
    )

    failed = [item for item in corpus.files if item.parse_status != CorpusParseStatus.OK]
    if failed:
        details = "; ".join(f"{item.virtual_path}: {item.parse_status.value}" for item in failed[:5])
        raise ValueError(f"cannot build localization dataset from invalid corpus: {details}")

    corpus_by_path = {item.virtual_path.casefold(): item for item in corpus.files}
    units: list[LocalizationUnit] = []

    for resource in _effective_text_resources(scan, language=language, domain=domain):
        file_language, file_domain, _ = classify_text_path(resource.virtual_path)
        assert file_language is not None and file_domain is not None
        file_record = corpus_by_path[resource.virtual_path.casefold()]
        assert file_record.sha256 is not None

        data = read_resource(scan, resource.selected)
        document = parse_msg_bytes(data, encoding=encoding, strict_duplicates=False)
        occurrences: Counter[int] = Counter()

        for entry in document.entries:
            occurrence = occurrences[entry.message_id]
            occurrences[entry.message_id] += 1
            unit_id, unit_key = _unit_identity(resource.virtual_path, entry.message_id, occurrence)

            text_hash = _text_sha256(entry.text)
            units.append(
                LocalizationUnit(
                    unit_id=unit_id,
                    unit_key=unit_key,
                    virtual_path=_normalize_virtual(resource.virtual_path),
                    language=file_language,
                    domain=file_domain,
                    message_id=entry.message_id,
                    occurrence=occurrence,
                    sound=entry.sound,
                    source_text=entry.text,
                    source_text_sha256=text_hash,
                    source_file_sha256=file_record.sha256,
                    source_kind=resource.selected.kind.value,
                    source=_portable_source(scan, resource),
                    relation=resource.relation,
                    word_count=_word_count(entry.text),
                    character_count=len(entry.text),
                    is_empty=not bool(entry.text.strip()),
                )
            )

    exact_counts = Counter(unit.source_text for unit in units if unit.translatable)
    for unit in units:
        if unit.translatable:
            unit.exact_match_count = exact_counts[unit.source_text]

    units.sort(
        key=lambda item: (
            item.virtual_path.casefold(),
            item.message_id,
            item.occurrence
        )
    )

    return LocalizationDataset(
        root=scan.root,
        language=language.upper() if language else None,
        domain=domain.upper() if domain else None,
        encoding=encoding,
        corpus_fingerprint=corpus.fingerprint,
        files=len(corpus.files),
        units=units,
        scan_errors=list(scan.errors),
    )


def localization_unit_payload(unit: LocalizationUnit) -> dict:
    return {
        "schema": _DATASET_SCHEMA,
        "unit_id": unit.unit_id,
        "unit_key": unit.unit_key,
        "virtual_path": unit.virtual_path,
        "language": unit.language,
        "domain": unit.domain,
        "message_id": unit.message_id,
        "occurrence": unit.occurrence,
        "sound": unit.sound,
        "source_text": unit.source_text,
        "source_text_sha256": unit.source_text_sha256,
        "source_file_sha256": unit.source_file_sha256,
        "source_kind": unit.source_kind,
        "source": unit.source,
        "relation": unit.relation.value,
        "word_count": unit.word_count,
        "character_count": unit.character_count,
        "is_empty": unit.is_empty,
        "translatable": unit.translatable,
        "exact_match_count": unit.exact_match_count,
    }


def dataset_summary_payload(dataset: LocalizationDataset) -> dict:
    groups = []
    for domain, count in sorted(dataset.by_domain().items()):
        domain_units = [unit for unit in dataset.units if unit.domain == domain]
        non_empty = [unit for unit in domain_units if unit.translatable]
        unique = len({unit.source_text for unit in non_empty})
        reusable = len(non_empty) - unique
        groups.append(
            {
                "domain": domain,
                "units": count,
                "non_empty_units": len(non_empty),
                "unique_non_empty_texts": unique,
                "exact_match_reusable_occurrences": reusable,
                "exact_match_reuse_ratio": reusable / len(non_empty) if non_empty else 0.0,
                "words": sum(unit.word_count for unit in domain_units),
            }
        )

    return {
        "schema": _DATASET_SCHEMA,
        "selection": {
            "language": dataset.language,
            "domain": dataset.domain,
            "encoding": dataset.encoding,
        },
        "corpus_fingerprint_sha256": dataset.corpus_fingerprint,
        "dataset_fingerprint_sha256": dataset.fingerprint,
        "summary": {
            "files": dataset.files,
            "units": dataset.total_units,
            "non_empty_units": dataset.non_empty_units,
            "empty_units": dataset.empty_units,
            "unique_non_empty_texts": dataset.unique_non_empty_texts,
            "exact_match_reusable_occurrences": dataset.exact_match_reusable_occurrences,
            "exact_match_reuse_ratio": dataset.exact_match_reuse_ratio,
            "words": dataset.total_words,
            "characters": dataset.total_characters,
            "groups": groups,
        },
        "scan_errors": dataset.scan_errors,
    }

