from __future__ import annotations

from fallout_localizer.localization.dataset import build_localization_dataset
from fallout_localizer.localization.memory import (
    ReusePolicy,
    TranslationMemoryScope,
    build_exact_translation_memory,
    translation_memory_analysis,
)
from fallout_localizer.scanner.game import scan_installation


def _write_cfg(root):
    (root / "fallout.cfg").write_text(
        "[system]\nmaster_patches=DATA\n",
        encoding="cp1252",
    )


def _dataset(tmp_path):
    dialog = tmp_path / "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG"
    dialog.parent.mkdir(parents=True)
    dialog.write_bytes(
        b"{100}{}{Shared}\n"
        b"{101}{}{Dialog only}\n"
        b"{102}{}{Dialog only}\n"
    )
    game = tmp_path / "DATA/TEXT/ENGLISH/GAME/UI.MSG"
    game.parent.mkdir(parents=True)
    game.write_bytes(
        b"{1}{}{Shared}\n"
        b"{2}{}{Game only}\n"
        b"{3}{}{Game only}\n"
        b"{4}{}{Game only}\n"
        b"{5}{}{}\n"
    )
    _write_cfg(tmp_path)
    return build_localization_dataset(
        scan_installation(tmp_path, include_dat=False),
        language="ENGLISH",
    )


def test_domain_scoped_memory_does_not_merge_cross_domain_text(tmp_path):
    dataset = _dataset(tmp_path)
    index = build_exact_translation_memory(dataset, scope=TranslationMemoryScope.DOMAIN)

    shared = [group for group in index.groups if group.source_text == "Shared"]
    assert len(shared) == 2
    assert {group.domains for group in shared} == {("DIALOG",), ("GAME",)}
    assert all(group.occurrences == 1 for group in shared)


def test_global_memory_marks_cross_domain_group_as_blocked(tmp_path):
    dataset = _dataset(tmp_path)
    index = build_exact_translation_memory(dataset, scope=TranslationMemoryScope.GLOBAL)

    shared = next(group for group in index.groups if group.source_text == "Shared")
    assert shared.occurrences == 2
    assert shared.domains == ("DIALOG", "GAME")
    assert shared.policy is ReusePolicy.CROSS_DOMAIN_BLOCKED


def test_domain_policies_separate_game_and_dialog(tmp_path):
    dataset = _dataset(tmp_path)
    index = build_exact_translation_memory(dataset, scope=TranslationMemoryScope.DOMAIN)

    dialog = next(group for group in index.groups if group.source_text == "Dialog only")
    game = next(group for group in index.groups if group.source_text == "Game only")

    assert dialog.policy is ReusePolicy.DIALOG_CONTEXT_REQUIRED
    assert dialog.reusable_occurrences == 1
    assert game.policy is ReusePolicy.GAME_EXACT_CANDIDATE
    assert game.reusable_occurrences == 2


def test_analysis_quantifies_cost_of_blocking_cross_domain_reuse(tmp_path):
    dataset = _dataset(tmp_path)
    analysis = translation_memory_analysis(dataset)

    # Non-empty: 7. Domain-scoped reuse = 1 dialog + 2 game = 3.
    assert analysis["non_empty_units"] == 7
    assert analysis["domain_scoped"]["reusable_occurrences"] == 3

    # Global gains one additional reuse from "Shared" across DIALOG/GAME.
    assert analysis["global"]["reusable_occurrences"] == 4
    assert analysis["cross_domain"]["shared_texts"] == 1
    assert analysis["cross_domain"]["incremental_reusable_occurrences"] == 1
