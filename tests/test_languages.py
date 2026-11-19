# SPDX-License-Identifier: CC0-1.0

from l2l.languages import (
    AUTO_SOURCE,
    MIXED_SOURCE,
    TargetLanguage,
    UnknownTargetLanguage,
    instruction_uses_target_language,
    normalized_language_name,
    normalized_source_language,
    parse_source_language,
    parse_target_language,
    script_description,
    scripts_description,
    source_language_description,
    source_language_scripts,
    source_language_text,
    target_language_scripts,
)


def test_normalized_language_name_strips_decorations_and_case() -> None:
    assert normalized_language_name("  English  ") == "english"
    assert normalized_language_name("ENGLISH") == "english"
    assert normalized_language_name("Chinese (Simplified)") == "chinese simplified"
    assert normalized_language_name("zh-CN") == "zh cn"
    assert normalized_language_name("") == ""


def test_target_language_scripts_resolve_names_codes_and_variants() -> None:
    expected_scripts = (
        ("English", ("Latn",)),
        ("en", ("Latn",)),
        ("eng", ("Latn",)),
        ("French", ("Latn",)),
        ("fr", ("Latn",)),
        ("Chinese", ("Hani",)),
        ("zh", ("Hani",)),
        ("Mandarin", ("Hani",)),
        ("Cantonese", ("Hani",)),
        ("Russian", ("Cyrl",)),
        ("uk", ("Cyrl",)),
        ("Arabic", ("Arab",)),
        ("Farsi", ("Arab",)),
        ("Greek", ("Grek",)),
        ("Hebrew", ("Hebr",)),
        ("Thai", ("Thai",)),
        ("Hindi", ("Deva",)),
        ("Bengali", ("Beng",)),
        ("Tamil", ("Taml",)),
        ("Telugu", ("Telu",)),
        ("Kannada", ("Knda",)),
        ("Malayalam", ("Mlym",)),
        ("Gujarati", ("Gujr",)),
        ("Punjabi", ("Guru",)),
        ("Sinhala", ("Sinh",)),
        ("Lao", ("Laoo",)),
        ("Burmese", ("Mymr",)),
        ("Khmer", ("Khmr",)),
        ("Georgian", ("Geor",)),
        ("Armenian", ("Armn",)),
        ("Amharic", ("Ethi",)),
        ("Tibetan", ("Tibt",)),
        ("Japanese", ("Hani", "Hira", "Kana")),
        ("ja", ("Hani", "Hira", "Kana")),
        ("jpn", ("Hani", "Hira", "Kana")),
        ("Korean", ("Hang", "Hani")),
        ("ko", ("Hang", "Hani")),
        ("kor", ("Hang", "Hani")),
        ("ja-Jpan", ("Hani", "Hira", "Kana")),
        ("ja-Hrkt", ("Hira", "Kana")),
        ("ko-Kore", ("Hang", "Hani")),
        ("ko-Jamo", ("Hang",)),
        ("zh-Hans", ("Hani",)),
        ("zh-Hant", ("Hani",)),
        ("zh-Hanb", ("Hani", "Bopo")),
        ("SIMPLIFIED CHINESE", ("Hani",)),
        ("Traditional Chinese", ("Hani",)),
        ("chinese-simplified", ("Hani",)),
        ("English (US)", ("Latn",)),
        ("sr-Latn", ("Latn",)),
        ("pa-Arab", ("Arab",)),
        ("Klingon", ("Latn",)),
    )
    assert all(
        target_language_scripts(parse_target_language(language)) == scripts
        for language, scripts in expected_scripts
    )


def test_target_language_scripts_are_empty_for_unknown_names() -> None:
    for language in (
        "Zorblaxian",
        "not a language",
        "Devanagari",
        "Cyrillic",
        "",
        "und",
        "mul",
        "zxx",
    ):
        assert target_language_scripts(parse_target_language(language)) == ()


def test_script_descriptions() -> None:
    assert script_description("Latn") == "Latin"
    assert script_description("Hira") == "Hiragana"
    assert script_description("Kana") == "Katakana"
    assert script_description("Hani") == "Han"
    assert script_description("Zzzz") == "Unknown"
    assert script_description("NotACode") == "NotACode"
    assert scripts_description(("Hani", "Hira", "Kana")) == "Han, Hiragana, Katakana"
    assert scripts_description(("Latn",)) == "Latin"
    assert scripts_description(()) == "unknown"


def test_parse_target_language_carries_base_region_and_scripts() -> None:
    assert parse_target_language("en-US") == TargetLanguage(
        text="en-US", base="en", region="US", scripts=("Latn",)
    )

    assert parse_target_language("Japanese") == TargetLanguage(
        text="Japanese", base="ja", region="", scripts=("Hani", "Hira", "Kana")
    )


def test_parse_target_language_keeps_the_raw_text() -> None:
    assert parse_target_language("  English  ").text == "  English  "


def test_parse_target_language_marks_unknown_names_as_unrecognized() -> None:
    for value in ("Zorblaxian", "not a language", "", "Devanagari"):
        assert parse_target_language(value) == UnknownTargetLanguage(text=value)


def test_parse_target_language_recognizes_non_language_codes_without_scripts() -> None:
    # "und" parses to an empty language, so no base is known.
    assert parse_target_language("und") == TargetLanguage(
        text="und", base="", region="", scripts=()
    )
    for value in ("mul", "zxx"):
        assert parse_target_language(value) == TargetLanguage(
            text=value, base=value, region="", scripts=()
        )


def test_parse_source_language_resolves_aliases_and_explicit_values() -> None:
    assert parse_source_language(" Guess ") is AUTO_SOURCE
    assert parse_source_language("DETECT") is AUTO_SOURCE
    assert parse_source_language("und") is AUTO_SOURCE
    assert parse_source_language(" MUL ") is MIXED_SOURCE
    assert parse_source_language("Mul") is MIXED_SOURCE
    chinese = parse_source_language("Chinese (Simplified)")
    assert isinstance(chinese, TargetLanguage)
    assert chinese.text == "Chinese (Simplified)"
    assert chinese.base == "zh"
    assert chinese.scripts == ("Hani",)
    zh_cn = parse_source_language(" zh-CN ")
    assert isinstance(zh_cn, TargetLanguage)
    assert zh_cn.text == "zh-CN"


def test_source_language_text_round_trips_the_normalized_value() -> None:
    assert source_language_text(AUTO_SOURCE) == "auto"
    assert source_language_text(MIXED_SOURCE) == "mixed"
    assert source_language_text(parse_source_language(" Spanish ")) == "Spanish"


def test_source_language_description_distinguishes_variants() -> None:
    assert source_language_description(AUTO_SOURCE) == (
        "the source language (identify it from the text)"
    )
    assert source_language_description(MIXED_SOURCE) == (
        "the source languages (identify the language of each passage)"
    )
    assert source_language_description(parse_source_language("Spanish")) == "Spanish"


def test_instruction_uses_target_language() -> None:
    assert instruction_uses_target_language(
        "Translate into {target_language}.", parse_target_language("Chinese")
    )
    assert instruction_uses_target_language(
        "Translate into English.", parse_target_language("English")
    )
    assert instruction_uses_target_language(
        "Translate into FRENCH.", parse_target_language("French")
    )
    assert instruction_uses_target_language(
        "Traduire en chinese simplified.", parse_target_language("Chinese (Simplified)")
    )
    assert not instruction_uses_target_language(
        "Translate.", parse_target_language("English")
    )
    assert not instruction_uses_target_language(
        "Translate into German.", parse_target_language("English")
    )


def test_normalized_source_language_recognizes_aliases_only() -> None:
    assert normalized_source_language(" Guess ") == "auto"
    assert normalized_source_language("DETECT") == "auto"
    assert normalized_source_language("und") == "auto"
    assert normalized_source_language(" MUL ") == "mixed"
    assert normalized_source_language("Mul") == "mixed"
    assert normalized_source_language("Chinese (Simplified)") == "Chinese (Simplified)"
    assert normalized_source_language(" zh-CN ") == "zh-CN"


def test_source_language_scripts_resolve_explicit_and_empty_specials() -> None:
    assert source_language_scripts(parse_source_language("Chinese")) == ("Hani",)
    assert source_language_scripts(parse_source_language(" zh ")) == ("Hani",)
    assert source_language_scripts(parse_source_language("Zorblaxian")) == ()
    assert source_language_scripts(parse_source_language("auto")) == ()
    assert source_language_scripts(parse_source_language("guess")) == ()
    assert source_language_scripts(parse_source_language("mixed")) == ()
    assert source_language_scripts(parse_source_language(" MUL ")) == ()
