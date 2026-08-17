from pathlib import Path

from fallout_localizer.localization.classification import (
    CLASSIFIER_VERSION,
    SemanticClass,
    TranslationPolicy,
    classify_dataset,
    classify_unit,
    semantic_summary_payload,
)
from fallout_localizer.localization.dataset import LocalizationDataset, LocalizationUnit
from fallout_localizer.scanner.game import ResourceRelation


def _unit(*, path: str, domain: str, text: str, message_id: int = 100) -> LocalizationUnit:
    return LocalizationUnit(
        unit_id=f"u_{abs(hash((path, message_id, text))) & 0xffffffff:08x}",
        unit_key=f"{path}#{message_id}",
        virtual_path=path,
        language="ENGLISH",
        domain=domain,
        message_id=message_id,
        occurrence=0,
        sound="",
        source_text=text,
        source_text_sha256="a" * 64,
        source_file_sha256="b" * 64,
        source_kind="dat1",
        source="MASTER.DAT::" + path,
        relation=ResourceRelation.UNIQUE,
        word_count=len(text.split()),
        character_count=len(text),
        is_empty=not bool(text.strip()),
    )


def _dataset(units: list[LocalizationUnit]) -> LocalizationDataset:
    return LocalizationDataset(
        root=Path("."),
        language="ENGLISH",
        domain=None,
        encoding="cp1252",
        corpus_fingerprint="c" * 64,
        files=len({unit.virtual_path for unit in units}),
        units=units,
    )


def test_dialogue_requires_context():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/DIALOG/TYCHO.MSG", domain="DIALOG", text="No.")
    )
    assert annotation.semantic_class is SemanticClass.DIALOGUE
    assert annotation.translation_policy is TranslationPolicy.CONTEXT_REQUIRED


def test_prototype_wall_uses_file_rule():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/GAME/PRO_WALL.MSG", domain="GAME", text="Wall")
    )
    assert annotation.semantic_class is SemanticClass.PROTOTYPE_WALL
    assert annotation.translation_policy is TranslationPolicy.TRANSLATE


def test_pipboy_control_marker_is_preserved():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/GAME/PIPBOY.MSG", domain="GAME", text="**END-PAR**")
    )
    assert annotation.semantic_class is SemanticClass.CONTROL_MARKER
    assert annotation.translation_policy is TranslationPolicy.PRESERVE


def test_combatai_is_combat():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/GAME/COMBATAI.MSG", domain="GAME", text="Ow!")
    )
    assert annotation.semantic_class is SemanticClass.COMBAT
    assert annotation.translation_policy is TranslationPolicy.TRANSLATE


def test_unknown_game_file_requires_review():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/GAME/MYSTERY.MSG", domain="GAME", text="Mystery")
    )
    assert annotation.semantic_class is SemanticClass.GAME_OTHER
    assert annotation.translation_policy is TranslationPolicy.REVIEW


def test_empty_unit_is_skipped_before_file_rules():
    annotation = classify_unit(
        _unit(path="TEXT/ENGLISH/GAME/PIPBOY.MSG", domain="GAME", text="")
    )
    assert annotation.semantic_class is SemanticClass.EMPTY
    assert annotation.translation_policy is TranslationPolicy.SKIP


def test_summary_excludes_preserved_control_marker_from_tm_eligible_units():
    units = [
        _unit(path="TEXT/ENGLISH/GAME/PIPBOY.MSG", domain="GAME", text="**END-PAR**", message_id=1),
        _unit(path="TEXT/ENGLISH/GAME/PIPBOY.MSG", domain="GAME", text="**END-PAR**", message_id=2),
        _unit(path="TEXT/ENGLISH/GAME/COMBATAI.MSG", domain="GAME", text="Ow!", message_id=3),
        _unit(path="TEXT/ENGLISH/GAME/COMBATAI.MSG", domain="GAME", text="Ow!", message_id=4),
    ]
    result = classify_dataset(_dataset(units))
    payload = semantic_summary_payload(result)

    assert payload["classifier_version"] == CLASSIFIER_VERSION
    assert payload["summary"]["translation_eligible_units"] == 2
    assert payload["summary"]["class_scoped_reusable_occurrences"] == 1


def test_classification_fingerprint_is_stable():
    dataset = _dataset([
        _unit(path="TEXT/ENGLISH/GAME/PRO_ITEM.MSG", domain="GAME", text="Knife"),
    ])
    a = classify_dataset(dataset)
    b = classify_dataset(dataset)
    assert a.fingerprint == b.fingerprint
