from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
import hashlib
from tracemalloc import DomainFilter

from pip._internal.models import candidate

from fallout_localizer.localization.dataset import LocalizationDataset, LocalizationUnit


class TranslationMemoryScope(str, Enum):
    DOMAIN = "domain"
    GLOBAL = "global"


class ReusePolicy(str, Enum):
    GAME_EXACT_CANDIDATE = "game_exact_candidate"
    DIALOG_CONTEXT_REQUIRED = "dialog_context_required"
    CROSS_DOMAIN_BLOCKED = "cross_domain_blocked"
    OTHER_REVIEW_REQUIRED = "other_review_required"


@dataclass(frozen=True, slots=True)
class ExactMatchGroup:
    group_id: str
    source_text: str
    source_text_sha256: str
    units: tuple[LocalizationUnit, ...]
    domains: tuple[str, ...]
    files: tuple[str, ...]
    policy: ReusePolicy

    @property
    def occurrences(self) -> int:
        return len(self.units)

    @property
    def reusable_occurrences(self) -> int:
        return max(0, self.occurrences - 1)

    @property
    def cross_domain(self) -> bool:
        return len(self.domains) > 1


@dataclass(frozen=True, slots=True)
class ExactTranslationMemoryIndex:
    dataset: LocalizationDataset
    scope: TranslationMemoryScope
    groups: list[ExactMatchGroup]

    @property
    def non_empty_units(self) -> int:
        return self.dataset.non_empty_units

    @property
    def reusable_occurrences(self) -> int:
        return sum(group.reusable_occurrences for group in self.groups)

    @property
    def reuse_ratio(self) -> float:
        if not self.non_empty_units:
            return 0.0

        return self.reusable_occurrences / self.non_empty_units

    @property
    def repeated_groups(self) -> list[ExactMatchGroup]:
        return [group for group in self.groups if group.occurrences > 1]

    def lookup(self, unit: LocalizationUnit) -> ExactMatchGroup | None:
        for group in self.groups:
            if any(candidate.unit_id == unit.unit_id for candidate in group.units):
                return group

        return None

def __group_id(scope: TranslationMemoryScope, key: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(scope.value.encode("ascii"))
    digest.update(b"\0")

    for part in key:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")

    return "tm_" + digest.hexdigest()[:32]


def _policy_for(units: tuple[LocalizationUnit, ...]) -> ReusePolicy:
    domains = {unit.domain for unit in units}
    if len(domains) > 1:
        return ReusePolicy.CROSS_DOMAIN_BLOCKED

    if domains == {"GAME"}:
        return ReusePolicy.GAME_EXACT_CANDIDATE

    if domains == {"DIALOG"}:
        return ReusePolicy.DIALOG_CONTEXT_REQUIRED

    return ReusePolicy.OTHER_REVIEW_REQUIRED

def build_exact_translation_memory(
        dataset: LocalizationDataset,
        *,
        scope: TranslationMemoryScope | str = TranslationMemoryScope.DOMAIN
) -> ExactTranslationMemoryIndex:
    scope = TranslationMemoryScope(scope)
    buckets: dict[tuple[str, ...], list[LocalizationUnit]] = defaultdict(list)

    for unit in dataset.units:
        if not unit.translatable:
            continue

        if scope is TranslationMemoryScope.DOMAIN:
            key = (unit.domain, unit.source_text)
        else:
            key = (unit.source_text,)

        buckets[key].append(unit)

    groups: list[ExactMatchGroup] = []
    for key, raw_units in buckets.items():
        units = tuple(
            sorted(
                raw_units,
                key=lambda unit: (
                    unit.virtual_path.casefold(),
                    unit.message_id,
                    unit.occurrence
                )
            ),
        )

        source_text = units[0].source_text
        groups.append(
            ExactMatchGroup(
                group_id=__group_id(scope, key),
                source_text=source_text,
                source_text_sha256=units[0].source_text_sha256,
                units=units,
                domains=tuple(sorted({unit.domain for unit in units})),
                files=tuple(sorted({unit.virtual_path for unit in units}, key=str.casefold)),
                policy=_policy_for(units),
            )
        )

    groups.sort(
        key=lambda group: (
            -group.occurrences,
            group.domains,
            group.source_text.casefold(),
            group.group_id,
        )
    )

    return ExactTranslationMemoryIndex(dataset, scope, groups)


def translation_memory_analysis(dataset: LocalizationDataset) -> dict:
    domain = build_exact_translation_memory(dataset, scope=TranslationMemoryScope.DOMAIN)
    global_index = build_exact_translation_memory(dataset, scope=TranslationMemoryScope.GLOBAL)

    cross_domain_groups = [group for group in global_index.groups if group.cross_domain]
    domain_policy_reuse = Counter()
    domain_policy_groups = Counter()

    for group in domain.repeated_groups:
        domain_policy_reuse[group.policy.value] += group.reusable_occurrences
        domain_policy_groups[group.policy.value] += 1

    incremental_cross_domain = global_index.reusable_occurrences - domain.reusable_occurrences

    return {
        "schema": "fallout-localizer-tm-analysis-v1",
        "dataset_fingerprint_sha256": dataset.fingerprint,
        "non_empty_units": dataset.non_empty_units,
        "domain_scoped": {
            "keys": len(domain.groups),
            "repeated_groups": len(domain.repeated_groups),
            "reusable_occurrences": domain.reusable_occurrences,
            "reuse_ratio": domain.reuse_ratio,
            "policy_reusable_occurrences": dict(domain_policy_reuse),
            "policy_repeated_groups": dict(domain_policy_groups),
        },
        "global": {
            "keys": len(global_index.groups),
            "repeated_groups": len(global_index.repeated_groups),
            "reusable_occurrences": global_index.reusable_occurrences,
            "reuse_ratio": global_index.reuse_ratio,
        },
        "cross_domain": {
            "shared_texts": len(cross_domain_groups),
            "incremental_reusable_occurrences": incremental_cross_domain,
            "incremental_reuse_ratio": (
                incremental_cross_domain / dataset.non_empty_units
                if dataset.non_empty_units
                else 0.0
            ),
        },
    }

def exact_match_group_payload(group: ExactMatchGroup) -> dict:
    return {
        "schema": "fallout-localizer-tm-group-v1",
        "group_id": group.group_id,
        "source_text": group.source_text,
        "source_text_sha256": group.source_text_sha256,
        "occurrences": group.occurrences,
        "reusable_occurrences": group.reusable_occurrences,
        "domains": list(group.domains),
        "files": list(group.files),
        "policy": group.policy.value,
        "units": [
            {
                "unit_id": unit.unit_id,
                "unit_key": unit.unit_key,
                "domain": unit.domain,
                "virtual_path": unit.virtual_path,
                "message_id": unit.message_id,
                "occurrence": unit.occurrence,
            }
            for unit in group.units
        ],
    }