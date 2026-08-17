from __future__ import annotations

from fallout_localizer.localization.dataset import (
    build_localization_dataset,
    dataset_summary_payload,
    localization_unit_payload,
)
from fallout_localizer.scanner.game import scan_installation


def _write_cfg(root):
    (root / "fallout.cfg").write_text(
        "[system]\nmaster_patches=DATA\n",
        encoding="cp1252",
    )


def test_builds_stable_units_and_exact_match_metadata(tmp_path):
    dialog = tmp_path / "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG"
    dialog.parent.mkdir(parents=True)
    dialog.write_bytes(
        b"{100}{}{Hello there}\r\n"
        b"{101}{VOICE1}{Repeated}\r\n"
        b"{102}{}{Repeated}\r\n"
        b"{103}{}{}\r\n"
    )
    game = tmp_path / "DATA/TEXT/ENGLISH/GAME/UI.MSG"
    game.parent.mkdir(parents=True)
    game.write_bytes(b"{1}{}{Repeated}\r\n{2}{}{Inventory}\r\n")
    _write_cfg(tmp_path)

    dataset = build_localization_dataset(
        scan_installation(tmp_path, include_dat=False),
        language="ENGLISH",
    )

    assert dataset.files == 2
    assert dataset.total_units == 6
    assert dataset.non_empty_units == 5
    assert dataset.empty_units == 1
    assert dataset.unique_non_empty_texts == 3
    assert dataset.exact_match_reusable_occurrences == 2
    assert dataset.exact_match_reuse_ratio == 2 / 5

    repeated = [u for u in dataset.units if u.source_text == "Repeated"]
    assert len(repeated) == 3
    assert all(u.exact_match_count == 3 for u in repeated)
    assert next(u for u in dataset.units if u.message_id == 103).exact_match_count == 1


def test_unit_id_is_stable_when_source_text_changes(tmp_path):
    path = tmp_path / "DATA/TEXT/ENGLISH/GAME/TEST.MSG"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{10}{}{Alpha}\n")
    _write_cfg(tmp_path)

    first = build_localization_dataset(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )
    first_unit = first.units[0]

    path.write_bytes(b"{10}{}{Beta}\n")
    second = build_localization_dataset(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )
    second_unit = second.units[0]

    assert second_unit.unit_id == first_unit.unit_id
    assert second_unit.unit_key == first_unit.unit_key
    assert second_unit.source_text_sha256 != first_unit.source_text_sha256
    assert second.corpus_fingerprint != first.corpus_fingerprint
    assert second.fingerprint != first.fingerprint


def test_duplicate_message_ids_get_distinct_occurrences(tmp_path):
    path = tmp_path / "DATA/TEXT/ENGLISH/GAME/DUP.MSG"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{10}{}{First}\n{10}{}{Second}\n")
    _write_cfg(tmp_path)

    dataset = build_localization_dataset(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )

    assert [u.occurrence for u in dataset.units] == [0, 1]
    assert len({u.unit_id for u in dataset.units}) == 2
    assert dataset.units[0].unit_key.endswith("#10")
    assert dataset.units[1].unit_key.endswith("#10@1")


def test_payloads_are_portable_and_grouped_by_domain(tmp_path):
    path = tmp_path / "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{7}{VOICE}{Hello world}\n")
    _write_cfg(tmp_path)

    dataset = build_localization_dataset(
        scan_installation(tmp_path, include_dat=False), language="ENGLISH"
    )
    unit_payload = localization_unit_payload(dataset.units[0])
    summary = dataset_summary_payload(dataset)

    assert unit_payload["source"] == "DATA/TEXT/ENGLISH/DIALOG/NPC.MSG"
    assert unit_payload["source_text"] == "Hello world"
    assert unit_payload["translatable"] is True
    assert unit_payload["exact_match_count"] == 1
    assert summary["summary"]["groups"][0]["domain"] == "DIALOG"
    assert summary["summary"]["units"] == 1
