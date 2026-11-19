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

from l2l.glossary import GlossaryEntry, MissingGlossaryText, SuppliedGlossaryText
from l2l.languages import (
    AUTO_SOURCE,
    MIXED_SOURCE,
    parse_source_language,
    parse_target_language,
)
from l2l.plans import (
    TRANSLATED_CONTEXT_TOKEN_BUDGET,
    AlignedWorkGroups,
    DraftText,
    MissingSource,
    NoDraft,
    OutsideTolerance,
    PassthroughParagraph,
    RegroupedWorkGroups,
    TranslatableChunk,
    UnitCall,
    WithinTolerance,
    build_unit_call,
    earlier_passes_translated_text,
    glossary_term_problem,
    paragraph_count_verdict,
    plan_information_message,
    plan_retranslation_calls,
    plan_unit_calls,
    resolve_work_groups,
    suffix_within_token_budget,
    target_script_problem,
    unit_source,
)
from l2l.prompts import instruction_with_parsed_languages
from l2l.report import plan_report
from l2l.settings import (
    AnalysisOperation,
    ParagraphsPerCall,
    PassDefinition,
    TokenBudgetGrouping,
)
from l2l.text import (
    VALIDATED_OUTPUT,
    UnvalidatedOutput,
    cache_key,
    estimate_tokens,
    unit_separators,
)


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
        "",
    )
    assert [call.source_chunk for call in calls] == ["一。", "二。", "三。"]
    assert [call.analysis for call in calls] == ["", "", ""]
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
        "",
    )
    assert [call.source_chunk for call in calls] == ["一。", "三。"]
    assert [call.draft for call in calls] == [NoDraft(), NoDraft()]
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
        "",
    )
    assert calls[0].key != unit_calls[0].key
    assert calls[1].key != unit_calls[2].key


def test_build_unit_call_separates_draft_state_from_cache_salt() -> None:
    def call(work_chunk: str) -> UnitCall:
        return build_unit_call(
            "model",
            {},
            "salt",
            (),
            0,
            0,
            1,
            "source",
            work_chunk,
            (),
            "",
        )

    drafted = call("draft")
    assert drafted.draft == DraftText("draft")
    assert drafted.key == cache_key("source", "model", "salt", "draft")
    aligned = call("source")
    assert aligned.draft == NoDraft()
    assert aligned.key == cache_key("source", "model", "salt", "source")
    empty = call("")
    assert empty.draft == NoDraft()
    assert empty.key == cache_key("source", "model", "salt")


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
    analysis = PassDefinition(
        name="prep",
        instruction="Brief.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )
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
    match resolve_work_groups(ParagraphsPerCall(1), paragraphs, stale_plan, "p", 100):
        case RegroupedWorkGroups(groups=groups, warning=warning):
            assert groups == (("一。",), ("二。",), ("三。",))
            assert "paragraph count changed" in warning

        case AlignedWorkGroups():
            raise AssertionError("expected independent regrouping")


def test_resolve_work_groups_regroups_budget_batches_independently() -> None:
    paragraphs = tuple("一。" for _ in range(5))
    stale_plan = (("一。",),)
    match resolve_work_groups(TokenBudgetGrouping(), paragraphs, stale_plan, "p", 1):
        case RegroupedWorkGroups(groups=groups, warning=warning):
            assert all(len(group) == 1 for group in groups)
            assert len(groups) == 5
            assert "paragraph count changed" in warning

        case AlignedWorkGroups():
            raise AssertionError("expected independent regrouping")


def test_resolve_work_groups_keeps_matching_plan() -> None:
    paragraphs = ("一。", "二。")
    plan = (("一。",), ("二。",))
    match resolve_work_groups(TokenBudgetGrouping(), paragraphs, plan, "p", 100):
        case AlignedWorkGroups(groups=groups):
            assert groups == (("一。",), ("二。",))

        case RegroupedWorkGroups():
            raise AssertionError("unexpected regrouping")


def test_plan_information_message_mentions_paragraphs_per_call() -> None:
    budget_grouped = plan_information_message(
        translate_pass(), ("一。", "二。", "三。"), (("一。", "二。"), ("三。",))
    )
    assert budget_grouped == "l2l: [translate] 3 paragraph(s) in 2 call(s)"

    per_call = plan_information_message(
        replace(translate_pass(), paragraph_grouping=ParagraphsPerCall(2)),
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


def test_plan_report_update_glossary_uses_the_pass_target_language() -> None:
    console, _stderr = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    report = plan_report(
        run_context, (update_pass(target_language="French"),), "你好。"
    )
    assert "target language French" in report


def test_target_script_problem_accepts_expected_scripts() -> None:
    assert target_script_problem("Hello.", "English", ("Latn",)) == VALIDATED_OUTPUT
    assert target_script_problem("Привет.", "Russian", ("Cyrl",)) == VALIDATED_OUTPUT
    assert (
        target_script_problem("こんにちは世界。", "Japanese", ("Hira", "Kana", "Hani"))
        == VALIDATED_OUTPUT
    )
    assert target_script_problem("2078", "English", ("Latn",)) == VALIDATED_OUTPUT
    assert target_script_problem("Hello.", "Zorblaxian", ()) == VALIDATED_OUTPUT


def test_target_script_problem_rejects_other_scripts() -> None:
    problem = target_script_problem("你好。", "English", ("Latn",))
    assert isinstance(problem, UnvalidatedOutput)
    assert "not in the target language" in problem.problem
    assert "English" in problem.problem
    assert "Latin" in problem.problem

    assert isinstance(
        target_script_problem("Привет.", "Chinese", ("Hani",)), UnvalidatedOutput
    )
    assert isinstance(
        target_script_problem("Hello.", "Japanese", ("Hira", "Kana", "Hani")),
        UnvalidatedOutput,
    )


def test_glossary_term_problem_flags_untranslated_terms() -> None:
    entries = (
        GlossaryEntry(
            "林黛玉",
            SuppliedGlossaryText("Lin Daiyu"),
            SuppliedGlossaryText("she/her"),
            "character",
        ),
        GlossaryEntry(
            "大观园",
            SuppliedGlossaryText("Grand View Garden"),
            MissingGlossaryText(),
            "place",
        ),
    )
    assert glossary_term_problem("Lin Daiyu smiled.", entries) == VALIDATED_OUTPUT

    problem = glossary_term_problem("林黛玉 walked in 大观园.", entries)
    assert isinstance(problem, UnvalidatedOutput)
    assert "untranslated glossary term" in problem.problem
    assert '林黛玉" (use "Lin Daiyu")' in problem.problem
    assert '大观园" (use "Grand View Garden")' in problem.problem

    many = tuple(
        GlossaryEntry(
            f"名字{index}",
            SuppliedGlossaryText(f"Name {index}"),
            MissingGlossaryText(),
            "other",
        )
        for index in range(5)
    )
    sampled = glossary_term_problem("名字0名字1名字2名字3名字4", many)
    assert isinstance(sampled, UnvalidatedOutput)
    assert "名字0" in sampled.problem
    listed_all = all(f"名字{index}" in sampled.problem for index in range(5))
    assert not listed_all, "the message should sample, not list every term"


def test_instruction_with_parsed_languages_substitutes_both_placeholders() -> None:
    assert (
        instruction_with_parsed_languages(
            "Translate {source_language} to {target_language}. "
            "Keep JSON braces {like: this}.",
            parse_source_language("Chinese"),
            parse_target_language("English"),
        )
        == "Translate Chinese to English. Keep JSON braces {like: this}."
    )
    assert (
        instruction_with_parsed_languages(
            "Translate {source_language} to {target_language}.",
            AUTO_SOURCE,
            parse_target_language("English"),
        )
        == "Translate the source language (identify it from the text) to English."
    )
    assert (
        instruction_with_parsed_languages(
            "Translate {source_language} to {target_language}.",
            MIXED_SOURCE,
            parse_target_language("English"),
        )
        == "Translate the source languages (identify the language of each "
        "passage) to English."
    )


def test_plan_keys_differ_by_effective_language() -> None:
    console, _ = make_console()
    plan = (("一。",),)
    separators = unit_separators(plan, ("s1",))
    context = make_context(console, FakeHttp([]).open)
    english_calls = plan_unit_calls(
        context, single_paragraph_pass(), plan, plan, separators, ""
    )
    chinese_calls = plan_unit_calls(
        context,
        replace(single_paragraph_pass(), target=parse_target_language("Chinese")),
        plan,
        plan,
        separators,
        "",
    )
    assert english_calls[0].key != chinese_calls[0].key


def test_retranslation_keys_differ_by_effective_language() -> None:
    console, _ = make_console()
    sources = ("你好。",)
    context = make_context(console, FakeHttp([]).open)
    english_calls = plan_retranslation_calls(
        context, single_paragraph_pass(), sources, sources, (0,), ("s1",), ""
    )
    chinese_calls = plan_retranslation_calls(
        context,
        replace(single_paragraph_pass(), target=parse_target_language("Chinese")),
        sources,
        sources,
        (0,),
        ("s1",),
        "",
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
        "",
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
        "",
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
        "",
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
        "",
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
        "",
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
        auto_context, single_paragraph_pass(), plan, plan, separators, ""
    )
    chinese_calls = plan_unit_calls(
        chinese_context, single_paragraph_pass(), plan, plan, separators, ""
    )
    guess_calls = plan_unit_calls(
        guess_context, single_paragraph_pass(), plan, plan, separators, ""
    )
    mixed_calls = plan_unit_calls(
        mixed_context, single_paragraph_pass(), plan, plan, separators, ""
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
        "",
    )
    chinese_calls = plan_retranslation_calls(
        make_context(console, FakeHttp([]).open, source_language="Chinese"),
        single_paragraph_pass(),
        sources,
        sources,
        flagged,
        separators,
        "",
    )
    assert auto_calls[0].key != chinese_calls[0].key


def test_unit_source_classifies_source_chunks() -> None:
    assert unit_source("", "fallback") == MissingSource(passthrough="fallback")
    assert unit_source("<hr>", "<hr>") == PassthroughParagraph(passthrough="<hr>")
    assert unit_source("一。", "一。") == TranslatableChunk(text="一。")


def test_paragraph_count_verdict_matches_tolerance() -> None:
    assert paragraph_count_verdict(3, 3, 0) == WithinTolerance()
    assert paragraph_count_verdict(4, 3, 1) == WithinTolerance()
    assert paragraph_count_verdict(5, 3, 1) == OutsideTolerance(count=5)
