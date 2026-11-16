# SPDX-License-Identifier: CC0-1.0

import pytest

from l2l.http import build_chat_payload
from l2l.messages import (
    unit_no_source_message,
    unit_passed_through_message,
    usage_line,
)
from l2l.monads import NOTHING, Just
from l2l.plans import (
    build_ascii_fix_user,
    build_ascii_retry_user,
    build_pass_user,
    build_unit_retry_user,
    context_parts,
    script_mismatch_problem,
    unit_output_problem,
)
from l2l.settings import build_settings
from l2l.text import (
    AsciiDrop,
    Usage,
    add_usage,
    cache_key,
    chars_per_token,
    dominant_script,
    drop_non_ascii,
    ensure_blank_line_separators,
    estimate_tokens,
    excerpt,
    has_letters,
    is_cjk_char,
    letter_script,
    make_chunks,
    non_ascii_sample,
    paragraph_groups,
    paragraph_is_in_target_script,
    parse_cost,
    parse_tokens,
    regroup_by_plan,
    source_script,
    split_paragraphs,
    split_sentences,
    split_to_budget,
    split_units_to_budget,
    to_ascii_mechanical,
    unit_separators,
    untranslated_paragraph,
    usage_add,
    usage_delta,
)


def test_split_paragraphs_detects_separators() -> None:
    assert split_paragraphs("a\n\nb\n\nc") == (("a", "b", "c"), ("\n\n", "\n\n"))
    assert split_paragraphs("a\nb\nc") == (("a", "b", "c"), ("\n", "\n"))
    assert split_paragraphs("a\nb\n\nc") == (("a\nb", "c"), ("\n\n",))


def test_ensure_blank_line_separators() -> None:
    assert ensure_blank_line_separators("a\nb") == "a\n\nb"
    assert ensure_blank_line_separators("a\nb\n\nc") == "a\nb\n\nc"


def test_make_chunks_respects_budget_and_keeps_oversized_paragraphs() -> None:
    assert make_chunks(("a", "b", "c"), 2) == (("a", "b"), ("c",))
    assert make_chunks(("a", "b"), 10) == (("a", "b"),)
    assert make_chunks(("a", "longer"), 1) == (("a",), ("longer",))


def test_paragraph_groups_follows_the_budget_when_grouping_is_zero() -> None:
    assert paragraph_groups(("a", "b", "c"), 0, 2) == (("a", "b"), ("c",))
    assert paragraph_groups(("a", "b"), 0, 10) == (("a", "b"),)


def test_paragraph_groups_batches_n_paragraphs_per_call() -> None:
    assert paragraph_groups(("a", "b", "c", "d", "e"), 2, 100) == (
        ("a", "b"),
        ("c", "d"),
        ("e",),
    )
    assert paragraph_groups(("a", "b", "c"), 3, 100) == (("a", "b", "c"),)


def test_paragraph_groups_splits_oversized_batches_to_the_budget() -> None:
    assert paragraph_groups(("a", "longer", "b", "c"), 2, 2) == (
        ("a",),
        ("longer",),
        ("b", "c"),
    )


def test_paragraph_groups_single_paragraphs_per_call() -> None:
    assert paragraph_groups(("a", "b", "c"), 1, 100) == (("a",), ("b",), ("c",))


def test_split_sentences() -> None:
    assert split_sentences("一。二。三", "。") == ("一。", "二。", "三")
    assert split_sentences("a! b? c.", "!?.") == ("a!", " b?", " c.")


def test_split_to_budget() -> None:
    pieces = split_to_budget("一。二。三。", 2, "。")
    assert pieces == ("一。", "二。", "三。")


def test_split_units_to_budget() -> None:
    units = split_units_to_budget(("一。二。", "三。"), 2, "。")
    assert units == ("一。", "二。", "三。")


def test_unit_separators() -> None:
    plan = (("a", "b"), ("c",))
    assert unit_separators(plan, ("s1", "s2", "s3")) == ("s2", "")


def test_regroup_by_plan() -> None:
    plan = (("a", "b"), ("c",))
    groups = regroup_by_plan(("a", "b", "c"), plan)
    assert groups == Just((("a", "b"), ("c",)))
    assert regroup_by_plan(("a", "b"), plan) == NOTHING


def test_estimate_tokens() -> None:
    assert estimate_tokens("中文") == 2
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("中文abc") == 3
    assert estimate_tokens("한국어") == 3
    assert estimate_tokens("ありがとう") == 5
    assert estimate_tokens("привет") == 2


def test_chars_per_token_by_script() -> None:
    assert chars_per_token("中") == 1
    assert chars_per_token("。") == 1
    assert chars_per_token("한") == 1
    assert chars_per_token("あ") == 1
    assert chars_per_token("ก") == 2
    assert chars_per_token("a") == 4
    assert chars_per_token("п") == 4


def test_is_cjk_char() -> None:
    assert is_cjk_char("中")
    assert is_cjk_char("。")
    assert not is_cjk_char("a")
    assert not is_cjk_char(" ")
    assert not is_cjk_char("한")


def test_default_sentence_boundaries_cover_other_scripts() -> None:
    boundaries = build_settings().sentence_boundary_characters
    assert split_sentences("أهلاً؟ وسؤال؟", boundaries) == ("أهلاً؟", " وسؤال؟")
    assert split_sentences("एक। दो।", boundaries) == ("एक।", " दो।")


def test_non_ascii_sample() -> None:
    assert non_ascii_sample("abé×中", 3) == "é×中"
    assert non_ascii_sample("abc") == ""


def test_to_ascii_mechanical() -> None:
    character_map = build_settings().ascii_character_map
    assert to_ascii_mechanical("café — «x»…", character_map) == 'cafe - "x"...'


def test_drop_non_ascii_paths() -> None:
    character_map = build_settings().ascii_character_map
    assert drop_non_ascii("fine", character_map, 3, 0) == ("fine", NOTHING)
    fixed, drop = drop_non_ascii("café", character_map, 3, 0)
    assert fixed == "cafe"
    assert drop == NOTHING
    kept, drop = drop_non_ascii("a 中 b", character_map, 3, 1)
    assert kept == "a b"
    assert drop == Just(AsciiDrop(1, "中", 3))


def test_usage_add_accumulates_usages() -> None:
    total = usage_add(Usage(10, 5, 0.5), Usage(4, 9, 0.25))
    assert total == Usage(14, 14, 0.75)


def test_usage_line_and_delta() -> None:
    start = Usage(10, 5, 0.5)
    end = Usage(14, 9, 0.9)
    assert usage_delta(start, end) == pytest.approx((4, 4, 0.4))
    line = usage_line("Done", 30.0, 4, 4, 0.4)
    assert line.startswith("Done: 30.0s")


def test_parse_cost_falls_back_to_zero() -> None:
    assert parse_cost(0.25) == 0.25
    assert parse_cost(None) == 0.0
    assert parse_cost("nope") == 0.0
    assert parse_cost([]) == 0.0


def test_parse_tokens_coerces_and_falls_back_to_zero() -> None:
    assert parse_tokens(5) == 5
    assert parse_tokens("12") == 12
    assert parse_tokens(2.9) == 2
    assert parse_tokens(True) == 0
    assert parse_tokens(None) == 0
    assert parse_tokens("nope") == 0


def test_add_usage_accumulates() -> None:
    total = add_usage(Usage(10, 5, 0.5), {"prompt_tokens": 4, "cost": 0.25})
    assert total == Usage(14, 5, 0.75)
    tolerated = add_usage(Usage(), {"cost": "bad"})
    assert tolerated == Usage(0, 0, 0.0)


def test_add_usage_tolerates_non_integer_token_reports() -> None:
    total = add_usage(
        Usage(1, 1, 0.0), {"prompt_tokens": "7", "completion_tokens": 2.5}
    )
    assert total == Usage(8, 3, 0.0)


def test_build_chat_payload() -> None:
    payload = build_chat_payload("m", "s", "u", {"temperature": 1, "x": None})
    assert payload["model"] == "m"
    assert payload["temperature"] == 1
    assert "x" not in payload
    messages = payload["messages"]
    assert isinstance(messages, tuple)
    assert messages[0] == {"role": "system", "content": "s"}


def test_build_pass_user() -> None:
    user = build_pass_user("src", "draft", " brief ")
    assert user == (
        "brief\n\nSource text:\n<<<SOURCE\nsrc\nSOURCE>>>\n\nCurrent draft:\ndraft"
    )
    same = build_pass_user("src", "src", None)
    assert same == "<<<SOURCE\nsrc\nSOURCE>>>"
    blank = build_pass_user("src", None, "   ")
    assert blank == "<<<SOURCE\nsrc\nSOURCE>>>"


def test_unit_output_problem_accepts_matching_reply() -> None:
    settings = build_settings()
    problem = unit_output_problem("你好。\n\n世界。", "Hello.\n\nWorld.", settings, 0)
    assert problem == NOTHING


def test_unit_output_problem_skips_plausibility_without_source_words() -> None:
    settings = build_settings()
    problem = unit_output_problem("！？。—", "Hello there, friend.", settings, 0)
    assert problem == NOTHING


def test_unit_output_problem_flags_empty_reply() -> None:
    settings = build_settings()
    problem = unit_output_problem("你好。", "   ", settings, 0)
    assert isinstance(problem, Just)
    assert "empty" in problem.value


def test_unit_output_problem_flags_paragraph_mismatch() -> None:
    settings = build_settings()
    extra = unit_output_problem("你好。", "Hello.\n\nWorld.", settings, 0)
    assert isinstance(extra, Just)
    assert "has 2 paragraph(s) but the source has 1" in extra.value
    missing = unit_output_problem("你好。\n\n世界。", "Hello.", settings, 0)
    assert isinstance(missing, Just)
    assert "has 1 paragraph(s) but the source has 2" in missing.value


def test_unit_output_problem_skips_count_when_disabled() -> None:
    settings = build_settings()
    problem = unit_output_problem("你好。", "Hello.\n\nWorld.", settings, None)
    assert problem == NOTHING


def test_unit_output_problem_applies_tolerance() -> None:
    settings = build_settings()
    within = unit_output_problem(
        "你好。\n\n世界。", "One.\n\nTwo.\n\nThree.", settings, 1
    )
    assert within == NOTHING
    beyond = unit_output_problem(
        "你好。\n\n世界。", "One.\n\nTwo.\n\nThree.\n\nFour.", settings, 1
    )
    assert isinstance(beyond, Just)
    assert "has 4 paragraph(s) but the source has 2 (allowed ±1)" in beyond.value


def test_unit_output_problem_flags_implausible_length() -> None:
    settings = build_settings()
    problem = unit_output_problem("嗯。", "word " * 40, settings, 0)
    assert isinstance(problem, Just)
    assert "tokens" in problem.value


def test_context_parts_and_build_pass_user_with_context() -> None:
    assert context_parts((), "src") == ()
    user = build_pass_user("src", None, None, ("before", "after"))
    assert user.count("reference only") == 1
    assert "before\n\nafter" in user
    assert "as exactly 1 paragraph(s)" in user
    assert user.endswith("<<<SOURCE\nsrc\nSOURCE>>>")

    labeled = build_pass_user("src", None, None, ("after",), ("before",))
    assert "Already-translated context" in labeled
    assert labeled.count("reference only") == 2
    assert labeled.index("Already-translated") < labeled.index("Context paragraphs")
    assert labeled.index("before") < labeled.index("after")
    assert labeled.endswith("<<<SOURCE\nsrc\nSOURCE>>>")

    assert (
        build_pass_user("src", None, None, (), ("before",)).count("reference only") == 1
    )
    assert build_pass_user("src", None, None, (), ()).count("reference only") == 0


def test_build_unit_retry_user_includes_translated_context() -> None:
    user = build_unit_retry_user(
        "src", "src", (), "bad reply", "the reply was empty", ("earlier",)
    )
    assert "Already-translated context" in user
    assert "earlier" in user
    assert user.index("Already-translated") < user.index("<<<SOURCE")


def test_build_unit_retry_user_includes_problem_and_reply() -> None:
    user = build_unit_retry_user("src", "src", (), "bad reply", "the reply was empty")
    assert "the reply was empty" in user
    assert "rejected reply" in user
    assert "as exactly 1 paragraph(s)" in user
    assert "<<<SOURCE\nsrc\nSOURCE>>>" in user
    assert user.endswith("the translation of the source text.")


def test_build_unit_retry_user_uses_numeric_source_paragraph_count() -> None:
    user = build_unit_retry_user(
        "first\n\nsecond\n\nthird", None, (), "bad reply", "problem"
    )
    assert "as exactly 3 paragraph(s)" in user
    assert "as exactly one paragraph" not in user


def test_build_unit_retry_user_keeps_rejected_reply_after_the_source() -> None:
    user = build_unit_retry_user("src", "draft", (), "bad reply", "problem")
    assert user.index("<<<SOURCE") < user.index("rejected reply")


def test_script_mismatch_problem() -> None:
    problem = script_mismatch_problem("你好。", "Hello.", "你好。", "Chinese")
    assert isinstance(problem, Just)
    assert "source language (Han script)" in problem.value
    assert script_mismatch_problem("你好。", "Hello.", "World.", "Chinese") == NOTHING
    assert script_mismatch_problem("你好。", "你好。", "你好。", "Chinese") == NOTHING
    assert script_mismatch_problem("123", "Hi", "123", "Chinese") == NOTHING


def test_script_mismatch_problem_uses_expected_source_scripts() -> None:
    explicit = script_mismatch_problem(
        "こんにちは。", "Hello.", "こんにちは。", "Japanese"
    )
    assert isinstance(explicit, Just)
    assert "Hiragana script" in explicit.value

    auto = script_mismatch_problem("你好。", "Hello.", "你好。", "auto")
    assert isinstance(auto, Just)
    assert auto == script_mismatch_problem("你好。", "Hello.", "你好。", "mixed")

    unknown = script_mismatch_problem("你好。", "Hello.", "你好。", "Zorblaxian")
    assert unknown == auto

    observed = script_mismatch_problem("你好。", "こんにちは。", "你好。", "Zorblaxian")
    assert isinstance(observed, Just)
    assert "Han script" in observed.value

    same_script = script_mismatch_problem("你好。", "你好。", "你好。", "Zorblaxian")
    assert same_script == NOTHING


def test_cache_key_distinguishes_context() -> None:
    base = cache_key("你好。", "m", "salt", "你好。")
    repeated = cache_key("你好。", "m", "salt", "你好。", context="世界。")
    assert base != repeated
    assert repeated == cache_key("你好。", "m", "salt", "你好。", context="世界。")


def test_build_ascii_fix_user_is_language_agnostic() -> None:
    user = build_ascii_fix_user("原文", "output")
    assert "ASCII" in user
    assert "English" not in user
    assert "原文" in user
    assert "output" in user


def test_build_ascii_retry_user_is_language_agnostic() -> None:
    user = build_ascii_retry_user("原文", "output", "résumé")
    assert "English" not in user
    assert "ASCII characters only" in user
    assert "é" in user
    assert "原文" in user
    assert "output" in user


def test_has_letters() -> None:
    assert has_letters("你好。")
    assert has_letters("Hello.")
    assert not has_letters("12.3")
    assert not has_letters("--- ……")


def test_letter_script_buckets_letters_by_script() -> None:
    assert letter_script("A") == "Latn"
    assert letter_script("а") == "Cyrl"
    assert letter_script("α") == "Grek"
    assert letter_script("あ") == "Hira"
    assert letter_script("ア") == "Kana"
    assert letter_script("ｱ") == "Kana"
    assert letter_script("中") == "Hani"
    assert letter_script("م") == "Arab"
    assert letter_script("א") == "Hebr"
    assert letter_script("ก") == "Thai"
    assert letter_script("ह") == "Deva"
    assert letter_script("7") == ""
    assert letter_script("!") == ""
    assert letter_script(chr(0x0378)) == ""


def test_dominant_script_picks_the_most_frequent_script() -> None:
    assert dominant_script("Hello, world!") == "Latn"
    assert dominant_script("你好，世界！") == "Hani"
    assert dominant_script("café") == "Latn"
    assert dominant_script("12.3 ---") == ""


def test_source_script_uses_the_dominant_paragraph_script() -> None:
    assert source_script(("你好。", "世界。")) == "Hani"
    assert source_script(("Hello.", "World.")) == "Latn"
    assert source_script(("12.3", "---")) == ""


def test_untranslated_paragraph_flags_echo_with_punctuation_drift() -> None:
    character_map = build_settings().ascii_character_map
    target_scripts = ("Latn",)
    source = "你好，世界！"
    assert untranslated_paragraph(source, "你好，世界！", target_scripts, character_map)
    assert untranslated_paragraph(source, "你好,世界!  ", target_scripts, character_map)
    assert not untranslated_paragraph(
        source, "Hello, world!", target_scripts, character_map
    )
    assert not untranslated_paragraph(
        source, "Hi. World.", target_scripts, character_map
    )


def test_untranslated_paragraph_flags_output_without_target_script() -> None:
    character_map = build_settings().ascii_character_map
    assert untranslated_paragraph("你好。", "。", ("Latn",), character_map)
    assert untranslated_paragraph("你好。", "……", ("Latn",), character_map)
    assert untranslated_paragraph("你好。", "", ("Latn",), character_map)
    assert untranslated_paragraph("你好。", "。", (), character_map)
    assert not untranslated_paragraph("你好。", "世界。", ("Hani",), character_map)


def test_untranslated_paragraph_accepts_non_latin_targets() -> None:
    character_map = build_settings().ascii_character_map
    target_scripts = ("Cyrl",)
    assert not untranslated_paragraph(
        "你好。", "Привет.", target_scripts, character_map
    )
    assert not untranslated_paragraph(
        "你好。", "Привет!", target_scripts, character_map
    )
    assert untranslated_paragraph("你好。", "Hello.", target_scripts, character_map)
    assert untranslated_paragraph("你好。", "……", target_scripts, character_map)
    assert untranslated_paragraph("你好。", "你好！", target_scripts, character_map)


def test_untranslated_paragraph_accepts_multiscript_targets() -> None:
    character_map = build_settings().ascii_character_map
    target_scripts = ("Hira", "Kana", "Hani")
    assert not untranslated_paragraph(
        "Hello.", "こんにちは世界。", target_scripts, character_map
    )
    assert not untranslated_paragraph(
        "Hello.", "世界です。", target_scripts, character_map
    )
    assert untranslated_paragraph("Hello.", "Hola.", target_scripts, character_map)


def test_untranslated_paragraph_accepts_letterless_output_with_numbers() -> None:
    character_map = build_settings().ascii_character_map
    target_scripts = ("Latn",)
    assert not untranslated_paragraph(
        "2078年！", "2078!", target_scripts, character_map
    )
    assert not untranslated_paragraph(
        "2078年！", "The year 2078!", target_scripts, character_map
    )
    assert untranslated_paragraph("2078年！", "！", target_scripts, character_map)
    assert untranslated_paragraph("2078年！", "……", target_scripts, character_map)


def test_untranslated_paragraph_ignores_letterless_sources() -> None:
    character_map = build_settings().ascii_character_map
    for source in ("12", "---", "……", "...!"):
        assert not untranslated_paragraph(source, source, ("Latn",), character_map)


def test_untranslated_paragraph_falls_back_to_ascii_for_unknown_targets() -> None:
    character_map = build_settings().ascii_character_map
    assert not untranslated_paragraph("你好。", "Hello.", (), character_map)
    assert untranslated_paragraph("你好。", "你好！", (), character_map)
    assert untranslated_paragraph("你好。", "……", (), character_map)


def test_paragraph_is_in_target_script_accepts_target_script_paragraphs() -> None:
    assert paragraph_is_in_target_script("BIU!", ("Latn",))
    assert paragraph_is_in_target_script("BIU.", ("Latn",))
    assert paragraph_is_in_target_script("Hello.", ())
    assert paragraph_is_in_target_script("Привет.", ("Cyrl",))
    assert paragraph_is_in_target_script("こんにちは世界。", ("Hira", "Kana", "Hani"))
    assert paragraph_is_in_target_script("世界です。", ("Hira", "Kana", "Hani"))


def test_paragraph_is_in_target_script_rejects_other_scripts() -> None:
    assert not paragraph_is_in_target_script("哔！", ("Latn",))
    assert not paragraph_is_in_target_script("他说得对，BIU!", ("Latn",))
    assert not paragraph_is_in_target_script("……", ("Latn",))
    assert not paragraph_is_in_target_script("你好。", ())
    assert not paragraph_is_in_target_script("Hello.", ("Hira", "Kana", "Hani"))


def test_excerpt_collapses_and_truncates() -> None:
    assert excerpt("a\n\n b\tc") == "a b c"
    assert excerpt("x" * 80) == "x" * 60 + "..."
    assert excerpt("short") == "short"


def test_unit_no_source_message_reports_the_pass_through() -> None:
    assert unit_no_source_message("polish", 2, 5) == (
        "l2l: [polish] unit 2/5 has no matching source; passing it through unchanged"
    )


def test_unit_passed_through_message_reports_the_pass_through() -> None:
    assert unit_passed_through_message("polish", 2, 5) == (
        "l2l: [polish] unit 2/5 has no translatable text; passing it through unchanged"
    )


def test_unit_output_problem_enforces_maximum_characters() -> None:
    settings = build_settings()
    assert unit_output_problem("你好。", "short", settings, None, 10) == NOTHING
    assert unit_output_problem("你好。", "x" * 10, settings, None, 10) == NOTHING
    over = unit_output_problem("你好。", "x" * 11, settings, None, 10)
    assert isinstance(over, Just)
    assert over.value == "paragraph 1 has 11 characters but the limit is at most 10"
    output = "short\n\n" + "y" * 21 + "\n\n" + "z" * 31
    problem = unit_output_problem("你好。", output, settings, None, 20)
    assert isinstance(problem, Just)
    assert problem.value == "paragraph 2 has 21 characters but the limit is at most 20"
