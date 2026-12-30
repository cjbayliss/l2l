# SPDX-License-Identifier: CC0-1.0

import json

import pytest

from l2l.errors import GlossaryReplyError, describe
from l2l.glossary import (
    GLOSSARY_ENTRY_TYPES,
    GLOSSARY_EXTRACTION_MAXIMUM_OUTPUT_TOKENS,
    MAXIMUM_GLOSSARY_ENTRIES,
    AllGlossaryTypes,
    GlossaryEntry,
    MissingGlossaryText,
    SelectedGlossaryTypes,
    SubstitutableGlossaryEntry,
    SuppliedGlossaryText,
    entries_to_json_text,
    extraction_user_message,
    glossary_extraction_parameters,
    glossary_response_format,
    instruction_with_glossary,
    integrate_glossary_reply,
    merge_glossary_entries,
    parse_glossary_document,
    parse_model_glossary_reply,
    render_glossary_block,
    select_glossary_entries_for_texts,
    substitutable_glossary_entries,
    substitute_glossary_terms,
    untranslated_glossary_entries,
)
from l2l.json_values import JsonObject, JsonValue, is_json_object, is_string_array
from l2l.monads import Err, Ok


def entry(
    original: str,
    translated: str | None = None,
    pronouns: str | None = None,
    entry_type: str = "other",
    notes: str | None = None,
) -> GlossaryEntry:
    document: dict[str, JsonValue] = {"original": original, "type": entry_type}
    if translated is not None:
        document["translated"] = translated
    if pronouns is not None:
        document["pronouns"] = pronouns
    if notes is not None:
        document["notes"] = notes
    result = parse_glossary_document("g.json", [document])
    assert isinstance(result, Ok)
    return result.value[0]


def test_parse_glossary_document_normalizes_entries() -> None:
    result = parse_glossary_document(
        "g.json",
        [
            {
                "original": "林黛玉",
                "translated": "Lin Daiyu",
                "pronouns": "she/her",
                "type": "character",
                "notes": "protagonist of the story",
                "extra": 3,
            },
            {"original": "金陵", "translated": "Nanjing", "type": "place"},
            {"original": "拳法"},
        ],
    )
    assert isinstance(result, Ok)
    assert result.value == (
        GlossaryEntry(
            original="林黛玉",
            translated=SuppliedGlossaryText("Lin Daiyu"),
            pronouns=SuppliedGlossaryText("she/her"),
            type="character",
            notes=SuppliedGlossaryText("protagonist of the story"),
        ),
        GlossaryEntry(
            original="金陵",
            translated=SuppliedGlossaryText("Nanjing"),
            pronouns=MissingGlossaryText(),
            type="place",
        ),
        GlossaryEntry(
            original="拳法",
            translated=MissingGlossaryText(),
            pronouns=MissingGlossaryText(),
            type="other",
        ),
    )
    assert parse_glossary_document("g.json", []) == Ok(())


def test_supplied_and_missing_glossary_text_remain_distinct() -> None:
    supplied = entry("南京", "Nanjing")
    missing = entry("拳法")
    assert supplied.translated == SuppliedGlossaryText("Nanjing")
    assert missing.translated == MissingGlossaryText()
    serialized = json.loads(entries_to_json_text((supplied, missing)))
    assert [item["translated"] for item in serialized] == ["Nanjing", None]


@pytest.mark.parametrize(
    ("document", "fragment"),
    [
        ({"original": "x"}, "glossary must be a JSON array"),
        (["x"], "glossary entry 1 must be an object"),
        ([{"translated": "x"}], 'needs a non-empty "original"'),
        ([{"original": "x", "type": "vehicle"}], "has invalid type 'vehicle'"),
        ([{"original": "x", "type": ""}], "has invalid type ''"),
        ([{"original": "x", "translated": 3}], "invalid value(s) for: translated"),
        ([{"original": "x", "pronouns": 3}], "invalid value(s) for: pronouns"),
        ([{"original": "x", "notes": 3}], "invalid value(s) for: notes"),
        (
            [{"original": "x", "pronouns": 3, "notes": 4}],
            "invalid value(s) for: pronouns, notes",
        ),
        (
            [{"original": "x", "translated": 3, "type": "vehicle"}],
            "invalid value(s) for: translated",
        ),
        (
            [{"original": "x", "translated": 3, "type": ""}],
            "invalid value(s) for: translated",
        ),
    ],
)
def test_parse_glossary_document_rejects_invalid_documents(
    document: JsonValue, fragment: str
) -> None:
    result = parse_glossary_document("g.json", document)
    assert isinstance(result, Err)
    assert fragment in describe(result.error)


def test_parse_glossary_document_rejects_blank_optional_text() -> None:
    result = parse_glossary_document(
        "g.json",
        [{"original": "拳法", "translated": "  ", "pronouns": "", "notes": None}],
    )
    assert isinstance(result, Err)
    assert (
        "invalid value(s) for: translated, pronouns; translated, pronouns, and "
        "notes must be null or a non-blank string" in describe(result.error)
    )


def test_parse_glossary_document_errors_carry_the_file_path() -> None:
    result = parse_glossary_document("book.json", [{"original": 3}])
    assert isinstance(result, Err)
    assert describe(result.error).startswith("l2l: book.json:")


def test_parse_glossary_document_drops_later_duplicate_entries() -> None:
    result = parse_glossary_document(
        "g.json",
        [
            {"original": "南京", "translated": "Nanjing", "type": "place"},
            {"original": "甲", "translated": "Alpha", "type": "other"},
            {"original": "南京", "translated": "Nanking", "type": "place"},
        ],
    )
    assert isinstance(result, Ok)
    assert [item.original for item in result.value] == ["南京", "甲"]
    assert result.value[0].translated == SuppliedGlossaryText("Nanjing")


def test_merge_later_entry_replaces_earlier_wholesale() -> None:
    merged = merge_glossary_entries(
        (
            (entry("甲", translated="Alpha", pronouns="she/her"), entry("乙", "Bee")),
            (entry("甲", translated="Aleph"),),
        )
    )
    assert [item.original for item in merged] == ["甲", "乙"]
    assert merged[0].translated == SuppliedGlossaryText("Aleph")
    assert merged[1].translated == SuppliedGlossaryText("Bee")


def test_render_glossary_block_and_instruction_integration() -> None:
    block = render_glossary_block(
        (
            entry(
                "林黛玉",
                "Lin Daiyu",
                "she/her",
                "character",
                "the heroine",
            ),
            entry("南京", "Nanjing", entry_type="place"),
            entry("100", "one hundred"),
        )
    )
    assert block.startswith("Glossary (mandatory):")
    assert (
        '- 林黛玉 = "Lin Daiyu" (pronouns: she/her) (type: character) '
        "(notes: the heroine)"
    ) in block
    assert '- 南京 = "Nanjing" (type: place)' in block
    assert '- 100 = "one hundred"' in block
    assert instruction_with_glossary("Translate.", ()) == "Translate."
    combined = instruction_with_glossary(
        "Translate.", (entry("南京", "Nanjing", entry_type="place"),)
    )
    assert combined.startswith("Translate.\n\nGlossary (mandatory):")
    assert '- 南京 = "Nanjing" (type: place)' in combined


def test_select_glossary_entries_for_texts_selects_longest_matches_in_order() -> None:
    entries = (
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
        entry("黛玉", "Daiyu", "she/her", "character"),
        entry("大观园", "Grand View Garden", entry_type="place"),
        entry("大观", "Grand View", entry_type="place"),
        entry("拳法"),
    )
    assert select_glossary_entries_for_texts(entries, ("林黛玉走进大观园。",)) == (
        entries[0],
        entries[2],
    )
    assert select_glossary_entries_for_texts(entries, ("黛玉练拳法。",)) == (
        entries[1],
        entries[4],
    )
    assert select_glossary_entries_for_texts(entries, ("大观园很美。",)) == (
        entries[2],
    )
    assert select_glossary_entries_for_texts(
        entries, ("黛玉练拳法。", "林黛玉来了。")
    ) == (
        entries[0],
        entries[1],
        entries[4],
    )
    assert select_glossary_entries_for_texts(entries, ()) == ()


def test_untranslated_glossary_entries_flags_leftover_originals() -> None:
    entries = (
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
        entry("拳法"),
        entry("TCP", "TCP"),
    )
    assert untranslated_glossary_entries(entries, "Lin Daiyu smiled.") == ()
    assert untranslated_glossary_entries(entries, "林黛玉 smiled.") == (entries[0],)
    assert untranslated_glossary_entries(entries, "拳法 and TCP") == ()


def test_substitutable_glossary_entries_skips_unrendered_entries() -> None:
    entries = (
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
        entry("拳法"),
        entry("TCP", "TCP"),
        entry("金陵", entry_type="place"),
    )
    assert substitutable_glossary_entries(entries) == (
        SubstitutableGlossaryEntry("林黛玉", "Lin Daiyu"),
    )


def test_substitute_glossary_terms_prefers_longest_original() -> None:
    entries = (
        entry("黛玉", "Daiyu", "she/her", "character"),
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
    )
    assert substitute_glossary_terms(entries, "林黛玉遇见黛玉。") == (
        "Lin Daiyu遇见Daiyu。"
    )


def test_substitute_glossary_terms_replaces_every_occurrence() -> None:
    entries = (entry("南京", "Nanjing", entry_type="place"),)
    assert substitute_glossary_terms(entries, "南京到南京。") == "Nanjing到Nanjing。"
    assert substitute_glossary_terms(entries, "金陵到金陵。") == "金陵到金陵。"


def test_substitute_glossary_terms_without_entries_returns_text() -> None:
    text = "你好南京。"
    assert substitute_glossary_terms((), text) == text
    assert substitute_glossary_terms((entry("拳法"),), text) == text


def test_substitute_glossary_terms_does_not_rescan_output() -> None:
    entries = (
        entry("A", "B"),
        entry("B", "C"),
    )
    assert substitute_glossary_terms(entries, "AAA") == "BBB"


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"entries": [{"original": "南京", "translated": "Nanjing", '
        '"pronouns": null, "type": "place"}]}\n```',
        '[{"original": "南京", "translated": "Nanjing", "type": "place"}]',
        'Here are the entries: [{"original": "南京", "translated": "Nanjing", '
        '"type": "place"}]',
    ],
)
def test_parse_model_glossary_reply_accepts_supported_envelopes(reply: str) -> None:
    result = parse_model_glossary_reply(reply, "out.json")
    assert isinstance(result, Ok)
    assert result.value == (entry("南京", "Nanjing", entry_type="place"),)


def test_parse_model_glossary_reply_keeps_notes() -> None:
    result = parse_model_glossary_reply(
        '[{"original": "拳法", "translated": null, "pronouns": null, '
        '"notes": "a martial art", "type": "other"}]',
        "out.json",
    )
    assert isinstance(result, Ok)
    assert result.value == (entry("拳法", notes="a martial art"),)


def test_parse_model_glossary_reply_rejects_a_non_array_wrapper() -> None:
    result = parse_model_glossary_reply('{"entries": 3}', "out.json")
    assert isinstance(result, Err)
    assert "entries" in describe(result.error)


def test_parse_model_glossary_reply_rejects_a_reply_without_entries() -> None:
    result = parse_model_glossary_reply('{"nope": 1}', "out.json")
    assert isinstance(result, Err)
    assert 'model reply must be {"entries": [...]} or a bare JSON array' in describe(
        result.error
    )


@pytest.mark.parametrize(
    ("reply", "fragment"),
    [
        ("no names here", "model reply is not valid JSON"),
        ('[{"original": ', "model reply is not valid JSON"),
        ("[123]", "glossary entry 1 must be an object"),
        ('[{"original": "x", "type": "vehicle"}]', "has invalid type 'vehicle'"),
    ],
)
def test_parse_model_glossary_reply_rejects_invalid_replies(
    reply: str, fragment: str
) -> None:
    result = parse_model_glossary_reply(reply, "out.json")
    assert isinstance(result, Err)
    assert fragment in describe(result.error)


def test_reply_errors_are_glossary_reply_errors() -> None:
    result = parse_model_glossary_reply("not json", "out.json")
    assert isinstance(result, Err)
    assert isinstance(result.error, GlossaryReplyError)
    assert result.error.pass_name == "out.json"


def test_entries_to_json_text_round_trips() -> None:
    entries = (
        entry("林黛玉", "Lin Daiyu", "she/her", "character", "the heroine"),
        entry("南京", "Nanjing", entry_type="place"),
        entry("拳法", pronouns="it"),
    )
    text = entries_to_json_text(entries)
    assert text.endswith("\n")
    # The round-trip through the real parser fails if any field, notes
    # included, is dropped or mangled by serialization.
    assert parse_glossary_document("g.json", json.loads(text)) == Ok(entries)


def test_extraction_user_message_carries_source_only() -> None:
    assert (
        extraction_user_message("French", "hello")
        == "Target language: French\n\nSource text:\nhello"
    )


def test_integrate_glossary_reply_appends_new_entries() -> None:
    existing = (
        entry("南京", "Nanjing", entry_type="place"),
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
    )
    extracted = (
        entry("拳法", pronouns="it"),
        entry("大观园", "Grand View Garden", entry_type="place"),
        entry("南京", "Nanking", entry_type="place"),
    )
    merged = integrate_glossary_reply(existing, extracted)
    assert [item.original for item in merged] == [
        "南京",
        "林黛玉",
        "拳法",
        "大观园",
    ]
    assert merged[0].translated == SuppliedGlossaryText("Nanjing")
    assert integrate_glossary_reply(existing, ()) == existing


def test_integrate_glossary_reply_filters_by_type() -> None:
    existing = (entry("南京", "Nanjing", entry_type="place"),)
    extracted = (
        entry("林黛玉", "Lin Daiyu", "she/her", "character"),
        entry("大观园", "Grand View Garden", entry_type="place"),
        entry("拳法", pronouns="it"),
    )
    merged = integrate_glossary_reply(
        existing, extracted, SelectedGlossaryTypes(("character",))
    )
    assert [item.original for item in merged] == ["南京", "林黛玉"]
    assert integrate_glossary_reply(
        existing, extracted, AllGlossaryTypes()
    ) == existing + tuple(extracted)


def schema_at(node: object, *path: str) -> JsonObject:
    current = node
    for key in path:
        assert is_json_object(current)
        current = current[key]

    assert is_json_object(current)
    return current


def glossary_entry_schema() -> JsonObject:
    response_format = glossary_response_format()
    return schema_at(
        response_format,
        "json_schema",
        "schema",
        "properties",
        "entries",
        "items",
    )


def test_glossary_response_format_is_strict_mode_compliant() -> None:
    entry_schema = glossary_entry_schema()
    assert entry_schema["additionalProperties"] is False
    required = entry_schema["required"]
    assert is_string_array(required)
    assert sorted(required) == [
        "notes",
        "original",
        "pronouns",
        "translated",
        "type",
    ]
    assert schema_at(entry_schema, "properties", "type")["enum"] == list(
        GLOSSARY_ENTRY_TYPES
    )
    for key in ("translated", "pronouns", "notes"):
        assert schema_at(entry_schema, "properties", key)["type"] == [
            "string",
            "null",
        ]

    response_format = glossary_response_format()
    assert response_format["type"] == "json_schema"
    json_schema = schema_at(response_format, "json_schema")
    assert json_schema["name"] == "glossary_entries"
    assert json_schema["strict"] is True
    reply_schema = schema_at(response_format, "json_schema", "schema")
    assert reply_schema["type"] == "object"
    assert reply_schema["required"] == ["entries"]
    reply_entries_property = schema_at(
        response_format, "json_schema", "schema", "properties", "entries"
    )
    assert reply_entries_property["maxItems"] == MAXIMUM_GLOSSARY_ENTRIES
    assert reply_entries_property["items"] == entry_schema
    assert glossary_response_format(True) == {}


def test_glossary_extraction_parameters_keep_configured_overrides() -> None:
    merged = glossary_extraction_parameters(
        {"max_tokens": 4096, "reasoning_effort": "high"}
    )
    assert merged["max_tokens"] == 4096
    assert merged["reasoning_effort"] == "high"
    assert merged["max_tokens"] != GLOSSARY_EXTRACTION_MAXIMUM_OUTPUT_TOKENS


def test_glossary_extraction_parameters_default_to_the_output_bound() -> None:
    assert glossary_extraction_parameters({}) == {
        "max_tokens": GLOSSARY_EXTRACTION_MAXIMUM_OUTPUT_TOKENS
    }
