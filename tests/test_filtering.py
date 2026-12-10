# SPDX-License-Identifier: CC0-1.0

import re

from l2l.config.documents import parse_document, parse_filter_table
from l2l.errors import describe
from l2l.filtering import (
    DuplicateParagraphsFilter,
    EmptiedFilterOutcome,
    FilterRemoval,
    FilterScript,
    FilterSettings,
    KeptFilterOutcome,
    PatternFilter,
    RejoinParagraphsFilter,
    ShortParagraphsFilter,
    duplicate_paragraph_removals,
    filter_paragraphs,
    joined_text,
    rejoin_paragraph_removals,
    removal_counts,
    short_paragraph_removals,
    spec_removals,
)
from l2l.monads import Err, Ok
lazy from l2l.config.models import DocumentResult
lazy from l2l.json_values import JsonObject


def parsed_document(document: JsonObject, path: str = "config.toml") -> DocumentResult:
    return parse_document(path, document)


def test_removal_helpers_normalize_whitespace() -> None:
    paragraphs = ("First\tparagraph", "Noise", "First  paragraph")
    assert duplicate_paragraph_removals(paragraphs) == ()
    assert short_paragraph_removals((" \t ", "ab", " a b ", "abcd"), 3) == (0, 1)


def test_duplicate_paragraph_removals_drops_repeats_of_the_previous_only() -> None:
    paragraphs = ("Same", "Same  ", "Different", "Same", "Same", "Different", "Same")
    assert duplicate_paragraph_removals(paragraphs) == (1, 4)
    assert duplicate_paragraph_removals(()) == ()
    assert duplicate_paragraph_removals(("Only",)) == ()


def test_spec_removals_handles_each_kind() -> None:
    paragraphs = ("keep", "remove 12", "keep")
    duplicate = DuplicateParagraphsFilter()
    pattern = PatternFilter(re.compile(r"\d+"))
    short = ShortParagraphsFilter(7)
    assert spec_removals(duplicate, paragraphs) == ()
    assert spec_removals(pattern, paragraphs) == (1,)
    assert spec_removals(short, paragraphs) == (0, 2)
    assert spec_removals(PatternFilter(re.compile(r"nomatch")), paragraphs) == ()
    assert spec_removals(RejoinParagraphsFilter(), paragraphs) == ()


def test_filter_paragraphs_composes_filters_and_canonicalizes_separators() -> None:
    text = "First\n\nDrop 12\n\n\nFirst\n\nFirst\n\nTiny\n\nLast paragraph"
    verdict = filter_paragraphs(
        text,
        (
            DuplicateParagraphsFilter(),
            PatternFilter(re.compile(r"Drop|Tiny")),
            ShortParagraphsFilter(5),
        ),
    )
    assert isinstance(verdict, KeptFilterOutcome)
    outcome = verdict.outcome
    assert outcome.text == "First\n\nFirst\n\nLast paragraph"
    assert outcome.paragraph_count == 6
    assert tuple((removal.index, removal.kind) for removal in outcome.removals) == (
        (3, "duplicate_paragraphs"),
        (1, "pattern"),
        (4, "pattern"),
    )
    assert removal_counts(outcome.removals) == (
        ("duplicate_paragraphs", 1),
        ("pattern", 2),
    )
    kept = filter_paragraphs("One\n\n\nTwo", ())
    assert isinstance(kept, KeptFilterOutcome)
    assert kept.outcome.text == "One\n\nTwo"


def test_filter_paragraphs_reports_an_emptied_document() -> None:
    verdict = filter_paragraphs(
        "Everything must go", (PatternFilter(re.compile(".*")),)
    )
    assert isinstance(verdict, EmptiedFilterOutcome)
    assert verdict.outcome.text == ""
    assert verdict.outcome.removals == (
        FilterRemoval(0, "pattern", "Everything must go"),
    )


def test_joined_text_only_separates_ascii_word_wraps() -> None:
    assert joined_text("hello", "world") == "hello world"
    assert joined_text("说了一句：", "“去高铁站。”") == "说了一句：“去高铁站。”"
    assert joined_text("翻出几十块灵石，", "21岁喜当妈：别找我了。") == (
        "翻出几十块灵石，21岁喜当妈：别找我了。"
    )


def test_rejoin_paragraph_removals_merges_continuations_only() -> None:
    paragraphs = (
        "系统理直气壮的道：",
        "“说了你肯定经常问我。”",
        "姓名：林晚星",
        "性别：女",
        "最后又翻出几十块灵石，",
        "将东西都收好。",
        "她低声道：“我很失望，",
        "你竟然瞒着我。”",
    )
    rebuilt, removals = rejoin_paragraph_removals(paragraphs)
    assert rebuilt == (
        "系统理直气壮的道：“说了你肯定经常问我。”",
        "姓名：林晚星",
        "性别：女",
        "最后又翻出几十块灵石，将东西都收好。",
        "她低声道：“我很失望，你竟然瞒着我。”",
    )
    assert tuple(removal.index for removal in removals) == (1, 5, 7)
    assert all(removal.kind == "rejoin_paragraphs" for removal in removals)


def test_rejoin_paragraph_removals_stops_at_typo_unclosed_quote() -> None:
    paragraphs = (
        "白颖：“行，你回去好好和我哥说说。",
        "“好，我知道。”",
        "晚上关门以后，收拾完把店里剩下的菜让嫂子带回了家去。",
    )
    rebuilt, removals = rejoin_paragraph_removals(paragraphs)
    assert rebuilt == paragraphs
    assert removals == ()


def test_rejoin_paragraph_removals_joins_lines_inside_paragraphs() -> None:
    rebuilt, removals = rejoin_paragraph_removals(
        ("他说道：\n“你好。”", "广告位招租\n性别：女")
    )
    assert rebuilt == ("他说道：“你好。”", "广告位招租\n性别：女")
    assert removals == ()


def test_filter_paragraphs_rejoins_before_removal_filters() -> None:
    text = "他说道：\n“你好。”\n广告位招租\n性别：女"
    verdict = filter_paragraphs(
        text, (RejoinParagraphsFilter(), PatternFilter(re.compile(r"广告")))
    )
    assert isinstance(verdict, KeptFilterOutcome)
    outcome = verdict.outcome
    assert outcome.text == "他说道：“你好。”\n\n性别：女"
    assert outcome.paragraph_count == 4
    assert tuple((removal.index, removal.kind) for removal in outcome.removals) == (
        (1, "rejoin_paragraphs"),
        (1, "pattern"),
    )


def test_filter_paragraphs_rejoins_without_punctuation_loss() -> None:
    verdict = filter_paragraphs("他说道：\n“你好。”", (RejoinParagraphsFilter(),))
    assert isinstance(verdict, KeptFilterOutcome)
    assert verdict.outcome.text == "他说道：“你好。”"
    assert verdict.outcome.removals == (
        FilterRemoval(1, "rejoin_paragraphs", "“你好。”"),
    )


def test_parse_filter_table_accepts_script_and_all_filter_forms() -> None:
    result = parse_filter_table(
        "f",
        {
            "script": "python3 'clean chapter.py' --fast",
            "filters": [
                "duplicate_paragraphs",
                {"kind": "duplicate_paragraphs"},
                {"kind": "pattern", "pattern": "^advert"},
                {"kind": "short_paragraphs", "minimum_characters": 4},
            ],
        },
    )
    assert isinstance(result, Ok)
    assert result.value.script == FilterScript(
        ("python3", "clean chapter.py", "--fast")
    )
    assert result.value.filters == (
        DuplicateParagraphsFilter(),
        DuplicateParagraphsFilter(),
        PatternFilter(re.compile("^advert")),
        ShortParagraphsFilter(4),
    )

    array_command = parse_filter_table("f", {"script": ["python3", "clean.py"]})
    assert array_command == Ok(
        FilterSettings(script=FilterScript(("python3", "clean.py")))
    )


def test_parse_filter_table_accepts_rejoin_paragraphs_shorthand_and_table() -> None:
    shorthand = parse_filter_table("f", {"filters": ["rejoin_paragraphs"]})
    assert isinstance(shorthand, Ok)
    assert shorthand.value.filters == (RejoinParagraphsFilter(),)

    table = parse_filter_table("f", {"filters": [{"kind": "rejoin_paragraphs"}]})
    assert isinstance(table, Ok)
    assert table.value.filters == (RejoinParagraphsFilter(),)


def test_parse_filter_table_rejects_invalid_tables_and_empty_settings() -> None:
    invalid: tuple[tuple[object, str], ...] = (
        (None, "must be a table"),
        ({"unknown": True}, "unknown key"),
        ({"filters": "duplicate_paragraphs"}, "filters must be an array"),
        ({"filters": None}, "filters must be an array"),
        ({"filters": []}, "filters must not be empty"),
        ({}, "requires at least one"),
        ({"script": None}, "script must be"),
        ({"script": []}, "script must be"),
        ({"script": [""]}, "script must be"),
        ({"script": ""}, "script must be"),
        ({"script": "'unterminated"}, "not valid syntax"),
    )
    for table, message in invalid:
        result = parse_filter_table("f", table)
        assert isinstance(result, Err)
        assert message in describe(result.error)


def test_parse_filter_table_rejects_invalid_filter_specs() -> None:
    invalid = (
        ("pattern", "must be"),
        ({"pattern": "x"}, "filter kind must be one of"),
        ({"kind": "unknown"}, "filter kind must be one of"),
        (
            {"kind": "duplicate_paragraphs", "minimum_characters": 3},
            "unknown or inapplicable",
        ),
        ({"kind": "pattern"}, "requires pattern"),
        ({"kind": "pattern", "pattern": ""}, "non-empty string"),
        ({"kind": "pattern", "pattern": "["}, "pattern is invalid"),
        (
            {"kind": "short_paragraphs"},
            "requires minimum_characters",
        ),
        (
            {"kind": "short_paragraphs", "minimum_characters": True},
            "positive integer",
        ),
        (
            {"kind": "short_paragraphs", "minimum_characters": 0},
            "positive integer",
        ),
    )
    for spec, message in invalid:
        result = parse_filter_table("f", {"filters": [spec]})
        assert isinstance(result, Err)
        assert message in describe(result.error)


def test_document_filter_parsing_reads_the_config_document() -> None:
    document = parsed_document(
        {
            "target_language": "English",
            "filter": {
                "filters": [{"kind": "short_paragraphs", "minimum_characters": 3}]
            },
        }
    )
    scripted = parsed_document(
        {"target_language": "English", "filter": {"script": ["python3", "selected.py"]}}
    )
    without_filter = parsed_document({"target_language": "English"})
    assert isinstance(document, Ok)
    assert document.value.filter == FilterSettings(filters=(ShortParagraphsFilter(3),))
    assert isinstance(scripted, Ok)
    assert scripted.value.filter == FilterSettings(
        script=FilterScript(("python3", "selected.py"))
    )
    assert isinstance(without_filter, Ok)
    assert without_filter.value.filter == FilterSettings()


def test_document_filter_parsing_propagates_parse_errors() -> None:
    invalid = parsed_document(
        {"target_language": "English", "filter": {"filters": ["unknown"]}}
    )
    assert isinstance(invalid, Err)
    assert "duplicate_paragraphs" in describe(invalid.error)

    null_filter = parsed_document({"target_language": "English", "filter": None})
    assert isinstance(null_filter, Err)
    assert "[filter] must be a table" in describe(null_filter.error)
