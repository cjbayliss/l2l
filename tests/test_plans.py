# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import replace

from fakes import (
    FakeHttp,
    make_console,
    make_context,
    single_paragraph_pass,
    translate_pass,
    update_pass,
)

from l2l.glossary import GlossaryEntry
from l2l.monads import Just, Nothing
from l2l.plans import (
    TRANSLATED_CONTEXT_TOKEN_BUDGET,
    earlier_passes_translated_text,
    glossary_term_problem,
    plan_information_message,
    plan_retranslation_calls,
    plan_unit_calls,
    resolve_work_groups,
    suffix_within_token_budget,
    target_script_problem,
)
from l2l.prompts import instruction_with_languages
from l2l.report import plan_report
from l2l.settings import PassDefinition
from l2l.text import estimate_tokens, unit_separators


def test_plan_unit_calls_builds_keys_and_context() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    plan = (("一。",), ("二。",), ("三。",))
    separators = unit_separators(plan, ("s1", "s2", "s3"))
    calls = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        (("一。",), ("二。",), ("三。",)),
        separators,
        None,
    )
    assert [call.source_chunk for call in calls] == ["一。", "二。", "三。"]
    assert [call.analysis for call in calls] == [None, None, None]
    assert [call.context for call in calls] == [(), (), ()]
    assert [call.trailing_separator for call in calls] == ["s1", "s2", ""]
    assert len({call.key for call in calls}) == 3
    briefed = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        (("一。",), ("二。",), ("三。",)),
        separators,
        "Brief.",
    )
    assert [call.analysis for call in briefed] == ["Brief.", "Brief.", "Brief."]
    assert [call.key for call in briefed] != [call.key for call in calls]


def test_plan_retranslation_calls_targets_flagged_paragraphs() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    sources = ("一。", "二。", "三。")
    calls = plan_retranslation_calls(
        run_context,
        single_paragraph_pass(),
        sources,
        sources,
        (0, 2),
        ("s1", "s2", "s3"),
        None,
    )
    assert [call.source_chunk for call in calls] == ["一。", "三。"]
    assert [call.work_chunk for call in calls] == ["一。", "三。"]
    assert [call.index for call in calls] == [0, 1]
    assert [call.total for call in calls] == [2, 2]
    assert [call.trailing_separator for call in calls] == ["s1", "s3"]
    assert [call.context for call in calls] == [("二。",), ("二。",)]
    assert len({call.key for call in calls}) == 2
    plan = (("一。",), ("二。",), ("三。",))
    unit_calls = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        plan,
        unit_separators(plan, ("s1", "s2", "s3")),
        None,
    )
    assert calls[0].key != unit_calls[0].key
    assert calls[1].key != unit_calls[2].key


def test_plan_report_lists_units_and_keys() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    text = "你好。\n\n世界。"
    report = plan_report(run_context, (translate_pass(), single_paragraph_pass()), text)
    lines = report.splitlines()
    assert lines[0].startswith("source: 8 character(s), 2 paragraph(s)")
    assert "pass 1/2 [translate]" in lines[1]
    assert "mode=translate" in lines[1]
    assert "source budget" in lines[1]
    assert "unit 1/1: ~7 source tokens, cache key " in lines[2]
    assert "pass 2/2 [translate]" in lines[3]
    assert "mode=translate, 2 unit(s)" in lines[3]
    assert "unit 1/2:" in lines[4]
    assert "unit 2/2:" in lines[5]


def test_plan_report_reports_analysis_pass() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    analysis = PassDefinition("prep", "Brief.", "analysis", {}, None, False)
    report = plan_report(run_context, (analysis,), "你好。")
    assert "pass 1/1 [prep]" in report
    assert "mode=analysis" in report
    assert "1 call with the whole document" in report


def test_plan_report_exposes_budget_violations() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open, maximum_tokens=200)
    report = plan_report(run_context, (translate_pass(),), "a" * 1200)
    assert "source budget ~183 tokens" in report
    assert (
        "warning: [translate] paragraph 1 is ~300 source tokens, "
        "over the ~183-token source budget" in report
    )


def test_plan_report_reserves_draft_space_in_later_passes() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open, maximum_tokens=400)
    paragraph = "a" * 400
    text = paragraph + "\n\n" + paragraph
    report = plan_report(
        run_context, (translate_pass(), translate_pass("polish")), text
    )
    assert "pass 1/2 [translate]" in report
    assert "1 unit(s)" in report
    assert "pass 2/2 [polish]" in report
    assert "2 unit(s)" in report


def test_resolve_work_groups_regroups_single_paragraph_batches_independently() -> None:
    paragraphs = ("一。", "二。", "三。")
    stale_plan = (("一。", "二。"),)
    groups, warning = resolve_work_groups(1, paragraphs, stale_plan, "p", 100)
    assert groups == (("一。",), ("二。",), ("三。",))
    assert isinstance(warning, Just)


def test_resolve_work_groups_regroups_budget_batches_independently() -> None:
    paragraphs = tuple("一。" for _ in range(5))
    stale_plan = (("一。",),)
    groups, warning = resolve_work_groups(0, paragraphs, stale_plan, "p", 1)
    assert all(len(group) == 1 for group in groups)
    assert len(groups) == 5
    assert isinstance(warning, Just)


def test_resolve_work_groups_keeps_matching_plan() -> None:
    paragraphs = ("一。", "二。")
    plan = (("一。",), ("二。",))
    groups, warning = resolve_work_groups(0, paragraphs, plan, "p", 100)
    assert groups == (("一。",), ("二。",))
    assert isinstance(warning, Nothing)


def test_plan_information_message_mentions_paragraphs_per_call() -> None:
    budget_grouped = plan_information_message(
        translate_pass(), ("一。", "二。", "三。"), (("一。", "二。"), ("三。",))
    )
    assert budget_grouped == "l2l: [translate] 3 paragraph(s) in 2 call(s)"

    per_call = plan_information_message(
        replace(translate_pass(), paragraphs_per_call=2),
        ("一。", "二。", "三。"),
        (("一。", "二。"), ("三。",)),
    )
    assert per_call == (
        "l2l: [translate] 3 paragraph(s) in 2 call(s), up to 2 paragraph(s) per call"
    )


def test_plan_report_shows_update_glossary_pass() -> None:
    console, _stderr = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    report = plan_report(
        run_context,
        (update_pass(target_language="Chinese"), translate_pass()),
        "你好。",
    )
    assert "pass 1/2 [glossary]" in report
    assert "target language Chinese" in report
    assert "mode=update_glossary" in report
    assert "pass 2/2 [translate]" in report
    assert "target language English" in report


def test_plan_report_update_glossary_falls_back_to_context_language() -> None:
    console, _stderr = make_console()
    run_context = make_context(console, FakeHttp([]).open, target_language="French")
    report = plan_report(run_context, (update_pass(),), "你好。")
    assert "target language French" in report


def test_target_script_problem_accepts_expected_scripts() -> None:
    assert isinstance(target_script_problem("Hello.", "English", ("Latn",)), Nothing)
    assert isinstance(target_script_problem("Привет.", "Russian", ("Cyrl",)), Nothing)
    assert isinstance(
        target_script_problem("こんにちは世界。", "Japanese", ("Hira", "Kana", "Hani")),
        Nothing,
    )
    assert isinstance(target_script_problem("2078", "English", ("Latn",)), Nothing)
    assert isinstance(target_script_problem("Hello.", "Zorblaxian", ()), Nothing)


def test_target_script_problem_rejects_other_scripts() -> None:
    problem = target_script_problem("你好。", "English", ("Latn",))
    assert isinstance(problem, Just)
    assert "not in the target language" in problem.value
    assert "English" in problem.value
    assert "Latin" in problem.value

    assert isinstance(target_script_problem("Привет.", "Chinese", ("Hani",)), Just)
    assert isinstance(
        target_script_problem("Hello.", "Japanese", ("Hira", "Kana", "Hani")), Just
    )


def test_glossary_term_problem_flags_untranslated_terms() -> None:
    entries = (
        GlossaryEntry("林黛玉", "Lin Daiyu", "she/her", "character"),
        GlossaryEntry("大观园", "Grand View Garden", None, "place"),
    )
    assert isinstance(glossary_term_problem("Lin Daiyu smiled.", entries), Nothing)

    problem = glossary_term_problem("林黛玉 walked in 大观园.", entries)
    assert isinstance(problem, Just)
    assert "untranslated glossary term" in problem.value
    assert '林黛玉" (use "Lin Daiyu")' in problem.value
    assert '大观园" (use "Grand View Garden")' in problem.value

    many = tuple(
        GlossaryEntry(f"名字{index}", f"Name {index}", None, "other")
        for index in range(5)
    )
    sampled = glossary_term_problem("名字0名字1名字2名字3名字4", many)
    assert isinstance(sampled, Just)
    assert "名字0" in sampled.value
    listed_all = all(f"名字{index}" in sampled.value for index in range(5))
    assert not listed_all, "the message should sample, not list every term"


def test_instruction_with_languages_substitutes_both_placeholders() -> None:
    assert (
        instruction_with_languages(
            "Translate {source_language} to {target_language}. "
            "Keep JSON braces {like: this}.",
            "Chinese",
            "English",
        )
        == "Translate Chinese to English. Keep JSON braces {like: this}."
    )
    assert (
        instruction_with_languages(
            "Translate {source_language} to {target_language}.",
            "auto",
            "English",
        )
        == "Translate the source language (identify it from the text) to English."
    )
    assert (
        instruction_with_languages(
            "Translate {source_language} to {target_language}.",
            "mixed",
            "English",
        )
        == "Translate the source languages (identify the language of each "
        "passage) to English."
    )


def test_plan_keys_differ_by_effective_language() -> None:
    console, _ = make_console()
    plan = (("一。",),)
    separators = unit_separators(plan, ("s1",))
    english_context = make_context(console, FakeHttp([]).open)
    chinese_context = make_context(
        console, FakeHttp([]).open, target_language="Chinese"
    )
    english_calls = plan_unit_calls(
        english_context, single_paragraph_pass(), plan, plan, separators, None
    )
    chinese_calls = plan_unit_calls(
        chinese_context, single_paragraph_pass(), plan, plan, separators, None
    )
    overridden_calls = plan_unit_calls(
        english_context,
        replace(single_paragraph_pass(), target_language="Chinese"),
        plan,
        plan,
        separators,
        None,
    )
    assert english_calls[0].key != chinese_calls[0].key
    assert overridden_calls[0].key == chinese_calls[0].key


def test_retranslation_keys_differ_by_effective_language() -> None:
    console, _ = make_console()
    sources = ("你好。",)
    english_context = make_context(console, FakeHttp([]).open)
    chinese_context = make_context(
        console, FakeHttp([]).open, target_language="Chinese"
    )
    english_calls = plan_retranslation_calls(
        english_context, single_paragraph_pass(), sources, sources, (0,), ("s1",), None
    )
    chinese_calls = plan_retranslation_calls(
        chinese_context, single_paragraph_pass(), sources, sources, (0,), ("s1",), None
    )
    assert english_calls[0].key != chinese_calls[0].key


def test_translated_context_helpers() -> None:
    assert suffix_within_token_budget((), 100) == ()
    assert suffix_within_token_budget(("a b", "c d"), 100) == ("a b", "c d")
    assert suffix_within_token_budget(("a b", "c d"), 1) == ("c d",)
    assert suffix_within_token_budget(("a b", "c d"), 0) == ()
    assert not earlier_passes_translated_text(frozenset())
    assert not earlier_passes_translated_text(frozenset({"analysis"}))
    assert not earlier_passes_translated_text(
        frozenset({"analysis", "update_glossary"})
    )
    assert earlier_passes_translated_text(frozenset({"translate"}))
    assert earlier_passes_translated_text(frozenset({"analysis", "translate"}))


def test_translate_pass_uses_previous_output_as_translated_context() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    plan = (("一。", "二。"), ("三。", "四。"))
    translated_groups = (("One.", "Two."), ("Three.", "Four."))
    separators = unit_separators(plan, ("s1", "s2", "s3", "s4"))
    calls = plan_unit_calls(
        run_context,
        translate_pass(),
        plan,
        translated_groups,
        separators,
        None,
        earlier_pass_modes=frozenset({"translate"}),
    )
    assert calls[0].translated_context == ()
    assert calls[1].translated_context == ("One.", "Two.")
    first_pass = plan_unit_calls(
        run_context,
        translate_pass(),
        plan,
        translated_groups,
        separators,
        None,
    )
    assert [call.translated_context for call in first_pass] == [(), ()]
    assert calls[1].key != first_pass[1].key


def test_single_paragraph_pass_uses_rolling_translated_context() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    plan = (("一。",), ("二。",), ("三。",))
    translated_groups = (("One.",), ("Two.",), ("Three.",))
    separators = unit_separators(plan, ("s1", "s2", "s3"))
    calls = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        translated_groups,
        separators,
        None,
        earlier_pass_modes=frozenset({"translate"}),
    )
    assert [call.context for call in calls] == [(), (), ()]
    assert [call.translated_context for call in calls] == [
        (),
        ("One.",),
        ("Two.",),
    ]
    first_pass = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        translated_groups,
        separators,
        None,
    )
    assert [call.translated_context for call in first_pass] == [(), (), ()]


def test_translated_context_skips_paragraphs_over_token_budget() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    oversized = "word " * 500
    assert estimate_tokens(oversized) > TRANSLATED_CONTEXT_TOKEN_BUDGET
    plan = ((oversized,), ("二。",))
    translated_groups = ((oversized,), ("Two.",))
    separators = unit_separators(plan, ("s1", "s2"))
    calls = plan_unit_calls(
        run_context,
        single_paragraph_pass(),
        plan,
        translated_groups,
        separators,
        None,
        earlier_pass_modes=frozenset({"translate"}),
    )
    assert calls[1].translated_context == ()
    assert calls[1].context == ()


def test_plan_keys_differ_by_source_language_but_not_auto_aliases() -> None:
    console, _ = make_console()
    plan = (("一。",),)
    separators = unit_separators(plan, ("s1",))
    auto_context = make_context(console, FakeHttp([]).open)
    chinese_context = make_context(
        console, FakeHttp([]).open, source_language="Chinese"
    )
    guess_context = make_context(console, FakeHttp([]).open, source_language="guess")
    mixed_context = make_context(console, FakeHttp([]).open, source_language="mixed")
    auto_calls = plan_unit_calls(
        auto_context, single_paragraph_pass(), plan, plan, separators, None
    )
    chinese_calls = plan_unit_calls(
        chinese_context, single_paragraph_pass(), plan, plan, separators, None
    )
    guess_calls = plan_unit_calls(
        guess_context, single_paragraph_pass(), plan, plan, separators, None
    )
    mixed_calls = plan_unit_calls(
        mixed_context, single_paragraph_pass(), plan, plan, separators, None
    )
    assert auto_calls[0].key != chinese_calls[0].key
    assert guess_calls[0].key == auto_calls[0].key
    assert mixed_calls[0].key != auto_calls[0].key


def test_retranslation_keys_differ_by_source_language() -> None:
    console, _ = make_console()
    sources = ("你好。",)
    flagged = (0,)
    separators = ("s1",)
    auto_calls = plan_retranslation_calls(
        make_context(console, FakeHttp([]).open),
        single_paragraph_pass(),
        sources,
        sources,
        flagged,
        separators,
        None,
    )
    chinese_calls = plan_retranslation_calls(
        make_context(console, FakeHttp([]).open, source_language="Chinese"),
        single_paragraph_pass(),
        sources,
        sources,
        flagged,
        separators,
        None,
    )
    assert auto_calls[0].key != chinese_calls[0].key
