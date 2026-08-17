import pytest

from fallout_localizer.formats.msg import (
    MsgParseError,
    parse_msg,
    parse_msg_bytes,
    write_msg,
    write_msg_bytes,
)


def test_parses_records():
    source = "{100}{}{Hello.}\n{101}{VOICE}{World.}\n"
    doc = parse_msg(source)

    assert len(doc.entries) == 2
    assert doc.entries[0].message_id == 100
    assert doc.entries[0].sound == ""
    assert doc.entries[0].text == "Hello."
    assert doc.entries[1].sound == "VOICE"


def test_preserves_braces_inside_text():
    source = "{100}{}{Text with {braces} inside.}\n"
    doc = parse_msg(source)
    assert doc.entries[0].text == "Text with {braces} inside."


def test_lossless_roundtrip_for_untouched_document():
    source = (
        "# comment\r\n"
        "  {100}{}{Hello.}  \r\n"
        "\r\n"
        "{101}{VOICE}{World.}\r\n"
    )
    doc = parse_msg(source)
    assert write_msg(doc) == source


def test_edit_only_changes_target_record():
    source = "# comment\n{100}{}{Hello.}\n{101}{}{World.}\n"
    doc = parse_msg(source)
    doc.by_id(100).set_text("Olá.")

    result = write_msg(doc)

    assert result == "# comment\n{100}{}{Olá.}\n{101}{}{World.}\n"


def test_duplicate_ids_fail_in_strict_mode():
    source = "{100}{}{A}\n{100}{}{B}\n"
    with pytest.raises(MsgParseError, match="duplicate"):
        parse_msg(source)


def test_duplicate_ids_can_be_loaded_for_forensics():
    source = "{100}{}{A}\n{100}{}{B}\n"
    doc = parse_msg(source, strict_duplicates=False)
    assert len(doc.entries) == 2


def test_cp1252_bytes_roundtrip():
    source = "{100}{}{Café não está aqui.}\r\n".encode("cp1252")
    doc = parse_msg_bytes(source, encoding="cp1252")
    assert write_msg_bytes(doc) == source


def test_unrepresentable_character_fails_loudly():
    doc = parse_msg("{100}{}{Hello}\n", encoding="cp1252")
    doc.by_id(100).set_text("Olá 😀")

    with pytest.raises(UnicodeEncodeError):
        write_msg_bytes(doc)
