from __future__ import annotations

import hashlib
import re

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath

from fallout_localizer.localization.dataset import LocalizationDataset, LocalizationUnit

CLASSIFIER_VERSION = "semantic-rules-v1"
_CONTROL_MARKER_RE = re.compile(r"^\*\*[A-Z][A-Z0-9_-]*\*\*$", re.ASCII)

class SemanticClass(str, Enum):
    EMPTY = "empty"
    CONTROL_MARKER = "control_marker"
    DIALOGUE = "dialogue"
    COMBAT = "combat"
    PIPBOY = "pipboy"
    PROTOTYPE_ITEM = "prototype_item"
    PROTOTYPE_CRITTER = "prototype_critter"
    PROTOTYPE_SCENERY = "prototype_scenery"
    PROTOTYPE_WALL = "prototype_wall"
    PROTOTYPE_TILE = "prototype_tile"
    PROTOTYPE_MISC = "prototype_misc"
    PROTOTYPE_GENERIC = "prototype_generic"
    SKILL = "skill"
    SKILLDEX = "skilldex"
    STAT = "stat"
    TRAIT = "trait"
    PERK = "perk"
    WORLD_MAP = "world_map"
    MAP = "map"
    SCRIPT = "script"
    SCRIPT_NAME = "script_name"
    UI_SYSTEM = "ui_system"
    GAME_OTHER = "game_other"


class TranslationPolicy(str, Enum):
    SKIP = "skip"
    PRESERVE = "preserve"
    TRANSLATE = "translate"
    CONTEXT_REQUIRED = "context_required"
    REVIEW = "review"


@dataclass(frozen=True, slots=True)
class SemanticAnnotation:
    unit_id: str
    unit_key: str
    semantic_class: SemanticClass
    translation_policy: TranslationPolicy
    confidence: float
    rule_id: str
    source_file: str


@dataclass(slots=True)
class SemanticClassification:
    dataset: LocalizationDataset
    annotations: list[SemanticAnnotation]
    classifier_version: str = CLASSIFIER_VERSION

    @property
    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.dataset.fingerprint.encode("ascii"))
        digest.update(b"\0")
        digest.update(self.classifier_version.encode("ascii"))
        digest.update(b"\n")

        for annotation in sorted(self.annotations, key=lambda item: item.unit_id):
            digest.update(annotation.unit_id.encode("ascii"))
            digest.update(b"\0")
            digest.update(annotation.semantic_class.value.encode("ascii"))
            digest.update(b"\0")
            digest.update(annotation.translation_policy.value.encode("ascii"))
            digest.update(b"\0")
            digest.update(annotation.rule_id.encode("utf-8"))
            digest.update(b"\n")

        return digest.hexdigest()


    def annotation_by_unit_id(self) -> dict[str, SemanticAnnotation]:
        return {item.unit_id: item for item in self.annotations}

    def policy_counts(self) -> Counter[str]:
        return Counter(item.translation_policy.value for item in self.annotations)

    def class_counts(self) -> Counter[str]:
        return Counter(item.semantic_class.value for item in self.annotations)


_GAME_FILE_CLASSES: dict[str, SemanticClass] = {
    "COMBAT.MSG": SemanticClass.COMBAT,
    "COMBATAI.MSG": SemanticClass.COMBAT,
    "PIPBOY.MSG": SemanticClass.PIPBOY,
    "PRO_ITEM.MSG": SemanticClass.PROTOTYPE_ITEM,
    "PRO_CRIT.MSG": SemanticClass.PROTOTYPE_CRITTER,
    "PRO_SCEN.MSG": SemanticClass.PROTOTYPE_SCENERY,
    "PRO_WALL.MSG": SemanticClass.PROTOTYPE_WALL,
    "PRO_TILE.MSG": SemanticClass.PROTOTYPE_TILE,
    "PRO_MISC.MSG": SemanticClass.PROTOTYPE_MISC,
    "PROTO.MSG": SemanticClass.PROTOTYPE_GENERIC,
    "SKILL.MSG": SemanticClass.SKILL,
    "SKILLDEX.MSG": SemanticClass.SKILLDEX,
    "STAT.MSG": SemanticClass.STAT,
    "TRAIT.MSG": SemanticClass.TRAIT,
    "PERK.MSG": SemanticClass.PERK,
    "WORLDMAP.MSG": SemanticClass.WORLD_MAP,
    "MAP.MSG": SemanticClass.MAP,
    "SCRIPT.MSG": SemanticClass.SCRIPT,
    "SCRNAME.MSG": SemanticClass.SCRIPT_NAME,
    "LSGAME.MSG": SemanticClass.UI_SYSTEM,
    "SCRNSET.MSG": SemanticClass.UI_SYSTEM,
}


def _source_file(unit: LocalizationUnit) -> str:
    return PurePosixPath(unit.virtual_path.replace("\\", "/")).name.upper()

def classify_unit(unit: LocalizationUnit) -> SemanticAnnotation:
    source_file = _source_file(unit)

    if unit.is_empty:
        return SemanticAnnotation(
            unit_id=unit.unit_id,
            unit_key=unit.unit_key,
            semantic_class=SemanticClass.EMPTY,
            translation_policy=TranslationPolicy.SKIP,
            confidence=1.0,
            rule_id="unit.empty",
            source_file=source_file,
        )

    if source_file == "PIPBOY.MSG" and _CONTROL_MARKER_RE.match(unit.source_text):
        return SemanticAnnotation(
            unit_id=unit.unit_id,
            unit_key=unit.unit_key,
            semantic_class=SemanticClass.CONTROL_MARKER,
            translation_policy=TranslationPolicy.PRESERVE,
            confidence=1.0,
            rule_id="pipboy.control_marker",
            source_file=source_file,
        )

    if unit.domain.upper() == "DIALOG":
        return SemanticAnnotation(
            unit_id=unit.unit_id,
            unit_key=unit.unit_key,
            semantic_class=SemanticClass.DIALOGUE,
            translation_policy=TranslationPolicy.CONTEXT_REQUIRED,
            confidence=1.0,
            rule_id="domain.dialog",
            source_file=source_file,
        )

    if unit.domain.upper() == "GAME":
        semantic_class = _GAME_FILE_CLASSES.get(source_file)
        if semantic_class is not None:
            return SemanticAnnotation(
                unit_id=unit.unit_id,
                unit_key=unit.unit_key,
                semantic_class=semantic_class,
                translation_policy=TranslationPolicy.TRANSLATE,
                confidence=0.95,
                rule_id=f"game.file.{source_file.casefold()}",
                source_file=source_file,
            )

        return SemanticAnnotation(
            unit_id=unit.unit_id,
            unit_key=unit.unit_key,
            semantic_class=SemanticClass.GAME_OTHER,
            translation_policy=TranslationPolicy.REVIEW,
            confidence=0.25,
            rule_id="game.file.unknown",
            source_file=source_file,
        )

    return SemanticAnnotation(
        unit_id=unit.unit_id,
        unit_key=unit.unit_key,
        semantic_class=SemanticClass.GAME_OTHER,
        translation_policy=TranslationPolicy.REVIEW,
        confidence=0.0,
        rule_id="domain.unknown",
        source_file=source_file,
    )


def classify_dataset(dataset: LocalizationDataset) -> SemanticClassification:
    annotations = [classify_unit(unit) for unit in dataset.units]
    annotations.sort(key=lambda item: item.unit_id)
    return SemanticClassification(dataset, annotations)


def semantic_annotation_payload(annotation: SemanticAnnotation) -> dict:
    return {
        "schema": "fallout-localizer-semantic-annotation-v1",
        "classifier_version": CLASSIFIER_VERSION,
        "unit_id": annotation.unit_id,
        "unit_key": annotation.unit_key,
        "semantic_class": annotation.semantic_class.value,
        "translation_policy": annotation.translation_policy.value,
        "confidence": annotation.confidence,
        "rule_id": annotation.rule_id,
        "source_file": annotation.source_file,
    }


def semantic_summary_payload(classification: SemanticClassification) -> dict:
    dataset = classification.dataset
    annotations_by_id = classification.annotation_by_unit_id()

    class_rows = []
    by_class: dict[SemanticClass, list[LocalizationUnit]] = defaultdict(list)

    for unit in dataset.units:
        annotation = annotations_by_id[unit.unit_id]
        by_class[annotation.semantic_class].append(unit)

    for semantic_class in sorted(by_class, key=lambda item: item.value):
        units = by_class[semantic_class]
        annotation = [annotations_by_id[unit.unit_id] for unit in units]
        policies = Counter(item.translation_policy.value for item in annotation)
        class_rows.append(
            {
                "semantic_class": semantic_class.value,
                "units": len(units),
                "non_empty_units": sum(not unit.is_empty for unit in units),
                "words": sum(unit.word_count for unit in units),
                "files": len({unit.virtual_path for unit in units}),
                "policies": dict(sorted(policies.items())),
            }
        )

    unknown_units = [
        unit
        for unit in dataset.units
        if annotations_by_id[unit.unit_id].semantic_class == SemanticClass.GAME_OTHER
    ]

    unknown_files = sorted({unit.virtual_path for unit in unknown_units},  key=str.casefold)

    eligible_policies = {
        TranslationPolicy.TRANSLATE,
        TranslationPolicy.CONTEXT_REQUIRED,
        TranslationPolicy.REVIEW,
    }

    eligible_units = [
        unit
        for unit in dataset.units
        if annotations_by_id[unit.unit_id].translation_policy in eligible_policies
           and not unit.is_empty
    ]

    class_scoped_counts = Counter(
        (annotations_by_id[unit.unit_id].semantic_class.value, unit.source_text)
        for unit in eligible_units
    )

    class_scoped_unique = len(class_scoped_counts)
    class_scoped_reusable = sum(count - 1 for count in class_scoped_counts.values() if count > 1)

    policy_counts = classification.policy_counts()
    return {
        "schema": "fallout-localizer-semantic-summary-v1",
        "classifier_version": classification.classifier_version,
        "dataset_fingerprint_sha256": dataset.fingerprint,
        "classification_fingerprint_sha256": classification.fingerprint,
        "summary": {
            "units": dataset.total_units,
            "policy_counts": dict(sorted(policy_counts.items())),
            "translation_eligible_units": len(eligible_units),
            "class_scoped_unique_texts": class_scoped_unique,
            "class_scoped_reusable_occurrences": class_scoped_reusable,
            "class_scoped_reuse_ratio": (
                class_scoped_reusable / len(eligible_units) if eligible_units else 0.0
            ),
            "semantic_classes": class_rows,
            "unknown_game_files": unknown_files,
            "unknown_game_units": len(unknown_units),
        },
    }