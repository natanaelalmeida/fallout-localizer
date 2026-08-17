from __future__ import annotations

import hashlib
from configparser import ConfigParser
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from fallout_localizer.archives.dat import DatArchive, DatEntry, DatFormatError, open_dat


class ResourceKind(str, Enum):
    LOOSE = "loose"
    DAT1 = "dat1"
    DAT2 = "dat2"


class ResourceRelation(str, Enum):
    UNIQUE = "unique"
    NEW = "new"
    IDENTICAL = "identical"
    MODIFIED = "modified"
    OVERRIDE = "override"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class InstallationLayout:
    root: Path
    config_path: Path | None
    archive_paths: tuple[Path, ...]
    patch_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class ResourceCandidate:
    virtual_path: str
    kind: ResourceKind
    container: Path
    size: int
    priority: int
    packed_size: int | None = None
    compressed: bool = False
    archive_entry: DatEntry | None = None

    @property
    def extension(self):
        return Path(self.virtual_path).suffix.lower()

    @property
    def source_name(self):
        if self.kind is ResourceKind.LOOSE:
            return str(self.container)

        return f"{self.container}::{self.virtual_path}"


ScannedResource = ResourceCandidate

@dataclass(frozen=True, slots=True)
class ResolvedResource:
    virtual_path: str
    selected: ResourceCandidate
    shadowed: list[ResourceCandidate]
    relation: ResourceRelation
    selected_sha256: str | None = None
    shadowed_sha256:list[str] = field(default_factory=list)

@dataclass(slots=True)
class ScanResult:
    root: Path
    layout: InstallationLayout
    resources: list[ResourceCandidate] = field(default_factory=list)
    archives: list[DatArchive] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def find(self, suffix: str) -> list[ResourceCandidate]:
        wanted = suffix.lower()
        return [
            resource
            for resource in self.resources
            if resource.virtual_path.lower().endswith(wanted)
        ]

    def msg_files(self) -> list[ResourceCandidate]:
        return self.find(".msg")

    def resolve(self, *, hashes: bool = False) -> list[ResolvedResource]:
        return resolve_resources(self, hashes=hashes)

    def effective_msg_file(self, *, hashes: bool = False) -> list[ResolvedResource]:
        return [
            resource
            for resource in self.resolve(hashes=hashes)
            if resource.virtual_path.casefold().endswith(".msg")
        ]

def _normalize_virtual(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def _lookup_key(path: str) -> str:
    return _normalize_virtual(path).casefold()

def _find_case_insensitive(parent: Path, relative: str) -> Path:
    candidate = parent / relative
    if candidate.exists():
        return candidate

    current = parent
    for part in Path(relative.replace("\\", "/")).parts:
        if not current.is_dir():
            return candidate

        match = next(
            (child for child in current.iterdir() if child.name.casefold() == part.casefold()),
            None,
        )

        if match is None:
            return candidate

        current = match

    return current

def _read_layout(root: Path) -> InstallationLayout:
    config_path = _find_case_insensitive(root, "fallout.cfg")
    archive_names: list[str] = []
    patch_names: list[str] = []

    if config_path.is_file():
        parser = ConfigParser(interpolation=None)
        parser.read(config_path, encoding="cp1252")

        if parser.has_section("system"):
            system = parser["system"]
            for key in ("master_dat", "critter_dat"):
                value = system.get(key, "").strip()
                if value:
                    archive_names.append(value)

            for key in ("master_patches", "critter_patches"):
                value = system.get(key, "").strip()
                if value:
                    patch_names.append(value)

    if not archive_names:
        archive_names = ["MASTER.DAT", "CRITTER.DAT"]

    if not patch_names:
        patch_names = ["DATA"]

    archive_paths: list[Path] = []
    seen_archives: set[str] = set()

    for name in archive_names:
        path = _find_case_insensitive(root, name)
        key = str(path.resolve() if path.exists() else path).casefold()
        if key not in seen_archives:
            seen_archives.add(key)
            archive_paths.append(path)

    patch_paths: list[Path] = []
    seen_patches: set[str] = set()

    for name in patch_names:
        path = _find_case_insensitive(root, name)
        key = str(path.resolve() if path.exists() else path).casefold()
        if key not in seen_patches:
            seen_patches.add(key)
            patch_paths.append(path)

    return InstallationLayout(
        root,
        config_path,
        tuple(archive_paths),
        tuple(patch_paths)
    )


def scan_installation(root: str | Path, *, include_loose: bool = True, include_dat: bool = True) -> ScanResult:
    root = Path(root).resolve()
    layout = _read_layout(root)
    result = ScanResult(root=root, layout=layout)

    if include_dat:
        for dat_path in layout.archive_paths:
            if not dat_path.is_file():
                result.errors.append(f"configured DAT not found: {dat_path}")
                continue

            try:
                archive = open_dat(dat_path)
            except (DatFormatError, OSError) as e:
                result.errors.append(f"{dat_path}: {e}")
                continue

            result.archives.append(archive)
            kind = ResourceKind.DAT1 if archive.format.value == "dat1" else ResourceKind.DAT2

            for entry in archive.entries:
                result.resources.append(
                    ResourceCandidate(
                        virtual_path=_normalize_virtual(entry.normalized_path),
                        kind=kind,
                        container=dat_path,
                        size=entry.unpacked_size,
                        packed_size=entry.packed_size,
                        compressed=entry.compressed,
                        priority=100,
                        archive_entry=entry,
                    )
                )


    if include_loose:
        for patch_index, patch_root in enumerate(layout.patch_paths):
            if not patch_root.is_dir():
                result.errors.append(f"configured patch directory {patch_root} does not exist")
                continue

            priority = 200 + patch_index

            for path in patch_root.rglob("*"):
                if not path.is_file():
                    continue

                result.resources.append(
                    ResourceCandidate(
                        virtual_path=path.relative_to(patch_root).as_posix(),
                        kind=ResourceKind.LOOSE,
                        container=path,
                        size=path.stat().st_size,
                        priority=priority,
                    )
                )

    return result


def read_resource(result: ScanResult, resource: ResourceCandidate) -> bytes:
    if resource.kind is ResourceKind.LOOSE:
        return resource.container.read_bytes()

    archive = next(
        archive
        for archive in result.archives
        if archive.path.resolve() == resource.container.resolve()
    )

    if resource.archive_entry is not None:
        return archive.read(resource.archive_entry)

    return archive.read(resource.virtual_path)


def resource_sha256(result: ScanResult, resource: ScannedResource) -> str:
    return hashlib.sha256(read_resource(result, resource)).hexdigest()

def resolve_resources(result: ScanResult, *, hashes: bool = False) -> list[ResolvedResource]:
    grouped: dict[str, list[ResourceCandidate]] = {}
    display_path: dict[str, str] = {}

    for resource in result.resources:
        key = _lookup_key(resource.virtual_path)
        grouped.setdefault(key, []).append(resource)
        display_path.setdefault(key, _normalize_virtual(resource.virtual_path))

    resolved: list[ResolvedResource] = []
    for key in sorted(grouped):
        candidates = grouped[key]
        max_priority = max(candidate.priority for candidate in candidates)
        winners = [candidate for candidate in candidates if candidate.priority == max_priority]

        winners.sort(key=lambda item: (str(item.container).casefold(), item.virtual_path.casefold()))
        selected = winners[-1]
        shadowed = [candidate for candidate in candidates if candidate is not selected]
        shadowed.sort(key=lambda item: (-item.priority, str(item.container).casefold()))

        selected_hash: str | None = None
        shadowed_hashes: list[str] = []

        if len(winners) > 1:
            relation = ResourceRelation.AMBIGUOUS
        elif not shadowed:
            relation = (
                ResourceRelation.NEW
                if selected.kind is ResourceKind.LOOSE
                else ResourceRelation.UNIQUE
            )
        elif hashes:
            selected_hash = resource_sha256(result, selected)
            shadowed_hashes = [resource_sha256(result, item) for item in shadowed]
            relation = (
                ResourceRelation.IDENTICAL
                if all(value == selected_hash for value in shadowed_hashes)
                else ResourceRelation.MODIFIED
            )
        else:
            relation = ResourceRelation.OVERRIDE

        resolved.append(
            ResolvedResource(
                virtual_path=display_path[key],
                selected=selected,
                shadowed=shadowed,
                relation=relation,
                selected_sha256=selected_hash,
                shadowed_sha256=shadowed_hashes,
            )
        )

    return resolved

def resolve_path(result: ScanResult, virtual_path: str, *, hashes: bool = True) -> ResolvedResource:
    wanted = _lookup_key(virtual_path)
    for resource in resolve_resources(result, hashes=hashes):
        if _lookup_key(resource.virtual_path) == wanted:
            return resource

    raise KeyError(virtual_path)
