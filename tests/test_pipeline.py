# SPDX-License-Identifier: CC0-1.0

import io
import json
import threading
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, final
lazy from collections.abc import Callable, Mapping
lazy from pathlib import Path

from fakes import (
    FakeHttp,
    FakePlainResponse,
    FakeStreamResponse,
    make_console,
    make_context,
    single_paragraph_pass,
    stream_chunks,
    translate_pass,
    update_pass,
    with_usage,
)

from l2l.errors import (
    InvalidOutputError,
    TranslationError,
    describe,
    fail_http,
)
from l2l.exit_state import ExitKind, ExitState, exit_message_text
from l2l.glossary import GlossaryEntry, MissingGlossaryText, SuppliedGlossaryText
from l2l.http import chat
from l2l.json_values import JsonArray, JsonObject, JsonValue, is_json_object
from l2l.languages import parse_target_language
from l2l.monads import (
    IO,
    Err,
    Ok,
    Result,
    fold_io,
    io_pure,
    io_result,
)
from l2l.pipeline import (
    KeptInTargetScript,
    ParagraphCountsMatch,
    ParagraphCountsMismatch,
    State,
    TranslatedReply,
    UnresolvedReply,
    analyze_document,
    classify_retranslation_reply,
    conclude_pass_result,
    conclude_state,
    retranslation_check,
    run_pipeline,
    state_with_output,
)
from l2l.prompts import ParagraphToleranceWithin
from l2l.settings import (
    AnalysisOperation,
    ParagraphsPerCall,
    PassDefinition,
    ReviewOperation,
    TranslateOperation,
)
from l2l.text import (
    THINK_OPEN,
    VALIDATED_OUTPUT,
    UnvalidatedOutput,
    Usage,
)
lazy from l2l.console import Console

if TYPE_CHECKING:
    from l2l.context import HttpRequest, HttpResponse


def final_message(state: ExitState) -> str:
    return exit_message_text(state.message)


PARAGRAPH_TRANSLATIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "一。": "One.",
        "二。": "Two.",
        "三。": "Three.",
        "四。": "Four.",
        "五。": "Five.",
    }
)


def request_content(request: HttpRequest) -> str:
    content: str = json.loads(request.body)["messages"][1]["content"]
    return content


def translated_chunks(request: HttpRequest) -> str:
    return "\n\n".join(
        translation
        for source, translation in PARAGRAPH_TRANSLATIONS.items()
        if source in request_content(request)
    )


def batched_pass(concurrent_calls: int) -> PassDefinition:
    return replace(
        translate_pass(),
        paragraph_grouping=ParagraphsPerCall(3),
        concurrent_calls=concurrent_calls,
    )


@final
class GatedHttp:
    def __init__(
        self,
        delay_response: Callable[[HttpRequest], None] = lambda request: None,
    ) -> None:
        self.requests: list[HttpRequest] = []
        self.delay_response = delay_response
        self.peak_in_flight = 0
        self.lock = threading.Lock()
        self.in_flight = 0

    def open(
        self, request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        with self.lock:
            self.requests.append(request)
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        self.delay_response(request)
        with self.lock:
            self.in_flight -= 1
        return Ok(
            FakeStreamResponse(
                with_usage(stream_chunks(translated_chunks(request)), USAGE)
            )
        )


def batched_source() -> str:
    return "一。\n\n二。\n\n三。\n\n四。\n\n五。"


def run_batched_pass(
    console: Console,
    open_http: Callable[[HttpRequest, float], Result[HttpResponse, TranslationError]],
    pass_definition: PassDefinition,
) -> tuple[ExitState, str]:
    run_context = make_context(console, open_http)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (pass_definition,), batched_source(), 0.0, stdout
    ).run()
    return state, stdout.getvalue()


USAGE: Final = {"prompt_tokens": 5, "completion_tokens": 6, "cost": 0.2}


def test_fold_io_short_circuits_on_error() -> None:
    calls: list[int] = []

    def step(pair: tuple[int, None], item: int) -> IO[Result[tuple[int, None], str]]:
        calls.append(item)
        if item == 1:
            return io_result(Err("boom"))

        return io_pure(Ok((pair[0] + 1, None)))

    outcome = fold_io(range(4), step, Ok((0, None))).run()
    assert isinstance(outcome, Err)
    assert outcome.error == "boom"
    assert calls == [0, 1]


def test_chat_streamed_reports_usage() -> None:
    console, _stderr = make_console()
    http = FakeHttp([FakeStreamResponse(with_usage(stream_chunks("Hi"), USAGE))])
    run_context = make_context(console, http.open)
    result = chat(run_context, "sys", "user text", "m", {}, Usage()).run()
    assert isinstance(result, Ok)
    assert result.value.text == "Hi"
    assert result.value.usage == Usage(5, 6, 0.2)


def test_chat_streamed_filters_think_prefix() -> None:
    console, _stderr = make_console()
    chunks = stream_chunks("<think>h</think>", "Body")
    http = FakeHttp([FakeStreamResponse(with_usage(chunks, USAGE))])
    run_context = make_context(console, http.open)
    result = chat(run_context, "sys", "user text", "m", {}, Usage()).run()
    assert isinstance(result, Ok)
    assert result.value.text == "Body"


def test_chat_plain_when_stream_disabled() -> None:
    console, _stderr = make_console()
    body: JsonObject = {
        "choices": [{"message": {"content": "Plain"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
    }
    http = FakeHttp([FakePlainResponse(body)])
    run_context = make_context(console, http.open)
    result = chat(run_context, "s", "u", "m", {"stream": False}, Usage()).run()
    assert isinstance(result, Ok)
    assert result.value.text == "Plain"
    payload = json.loads(http.requests[0].body)
    assert payload["stream"] is False


def test_chat_plain_swallows_unterminated_think_prefix() -> None:
    console, _stderr = make_console()
    body: JsonObject = {
        "choices": [{"message": {"content": THINK_OPEN + "reasoning without close"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
    }
    http = FakeHttp([FakePlainResponse(body)])
    run_context = make_context(console, http.open)
    result = chat(run_context, "s", "u", "m", {"stream": False}, Usage()).run()
    assert isinstance(result, Ok)
    assert result.value.text == ""


def test_chat_rejects_oversized_request() -> None:
    console, _stderr = make_console()
    http = FakeHttp([])
    run_context = make_context(console, http.open, maximum_tokens=1)
    result = chat(run_context, "s", "u", "m", {}, Usage()).run()
    assert isinstance(result, Err)
    assert "over the 1-token budget" in describe(result.error)
    assert http.requests == []


def test_run_pipeline_runs_analysis_before_translation() -> None:
    console, _stderr = make_console()
    brief = with_usage(stream_chunks("Names: Qin Yu."), USAGE)
    translated = with_usage(stream_chunks("Hello."), USAGE)
    http = FakeHttp([FakeStreamResponse(brief), FakeStreamResponse(translated)])
    run_context = make_context(console, http.open)
    analysis = PassDefinition(
        name="prep",
        instruction="Summarise.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (analysis, translate_pass()), "你好。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n"
    second_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "Names: Qin Yu." in second_user


def test_run_pipeline_wraps_analysis_failure() -> None:
    console, stderr = make_console()

    def open_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        return fail_http("unreachable", "down")

    run_context = make_context(console, open_fail)
    analysis = PassDefinition(
        name="prep",
        instruction="Summarise.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )
    state = run_pipeline(run_context, (analysis,), "你好。", 0.0, io.StringIO()).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    stderr.getvalue()
    assert "pass [prep] failed" in final_message(state)
    assert "could not reach endpoint: down" in final_message(state)


def test_run_pipeline_drops_non_ascii_after_failed_repairs() -> None:
    console, stderr = make_console()
    stubborn = "中 x"
    http = FakeHttp(
        [FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE))]
        + [
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE))
            for _ in range(3)
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(ascii_output=True),), "文本。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == " x\n"
    logged = stderr.getvalue()
    assert "still contained non-ASCII characters (中) after 3 LLM attempts" in logged
    assert len(http.requests) == 4


def test_replies_in_the_source_or_a_third_script_are_repaired() -> None:
    for reply in ("你好。", "Привет."):
        console, stderr = make_console()
        http = FakeHttp(
            [
                FakeStreamResponse(with_usage(stream_chunks(reply), USAGE)),
                FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            ]
        )
        run_context = make_context(console, http.open, verbose=True)
        stdout = io.StringIO()
        state = run_pipeline(
            run_context, (translate_pass(),), "你好。", 0.0, stdout
        ).run()
        assert state.kind is ExitKind.SUCCESS
        assert stdout.getvalue() == "Hello.\n"
        assert len(http.requests) == 2
        assert "not in the target language" in stderr.getvalue()


def test_unit_accepts_multiscript_output_for_japanese() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(
                with_usage(stream_chunks("こんにちは。\n\n世界です。"), USAGE)
            )
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(target_language="Japanese"),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "こんにちは。\n\n世界です。\n"
    assert len(http.requests) == 1


def test_translate_pass_batches_paragraphs_per_call() -> None:
    console, stderr = make_console(live=True)
    http = FakeHttp(
        [
            FakeStreamResponse(
                with_usage(stream_chunks("One.\n\nTwo.\n\nThree."), USAGE)
            ),
            FakeStreamResponse(with_usage(stream_chunks("Four.\n\nFive."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, verbose=True)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (replace(translate_pass(), paragraph_grouping=ParagraphsPerCall(3)),),
        "一。\n\n二。\n\n三。\n\n四。\n\n五。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n\nThree.\n\nFour.\n\nFive.\n"
    assert len(http.requests) == 2
    logged = stderr.getvalue()
    assert (
        "l2l: [translate] 5 paragraph(s) in 2 call(s), up to 3 paragraph(s) per call"
        in logged
    )
    assert "paragraphs: [3/5]" in logged


def test_concurrent_pass_runs_chunk_calls_in_parallel() -> None:
    console, _stderr = make_console(live=True)
    both_calls_in_flight = threading.Barrier(2)

    def hold_in_barrier(request: HttpRequest) -> None:
        both_calls_in_flight.wait(timeout=5.0)

    http = GatedHttp(delay_response=hold_in_barrier)
    state, stdout = run_batched_pass(console, http.open, batched_pass(2))
    assert state.kind is ExitKind.SUCCESS
    assert stdout == "One.\n\nTwo.\n\nThree.\n\nFour.\n\nFive.\n"
    assert http.peak_in_flight == 2
    view = console.status.view.value
    assert (view.paragraphs_done, view.paragraphs_total) == (5, 5)


def test_concurrent_pass_preserves_call_order() -> None:
    console, _stderr = make_console()
    slower_chunk_released = threading.Event()

    def hold_first_chunk(request: HttpRequest) -> None:
        if "一。" in request_content(request):
            slower_chunk_released.wait(timeout=5.0)
        else:
            slower_chunk_released.set()

    http = GatedHttp(delay_response=hold_first_chunk)
    state, stdout = run_batched_pass(console, http.open, batched_pass(2))
    assert state.kind is ExitKind.SUCCESS
    assert stdout == "One.\n\nTwo.\n\nThree.\n\nFour.\n\nFive.\n"
    assert len(http.requests) == 2


def test_concurrent_pass_reports_the_first_in_order_error() -> None:
    console, _stderr = make_console()

    def open_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        if "一。" in request_content(request):
            return fail_http("unreachable", "first down")
        return fail_http("unreachable", "second down")

    state, stdout = run_batched_pass(console, open_fail, batched_pass(2))
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout == ""
    assert "failed on unit 1" in final_message(state)
    assert "first down" in final_message(state)


def test_paragraph_count_mismatch_demotes_batches_to_one_paragraph_per_call() -> None:
    console, stderr = make_console()
    stubborn = "One.\n\nTwo.\n\nThree."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("One."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Two."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (
            replace(
                translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),
                paragraph_grouping=ParagraphsPerCall(3),
            ),
        ),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n"
    logged = stderr.getvalue()
    assert "output has 3 paragraph(s), source has 2" in logged
    assert "re-running the pass with one call per paragraph" in logged
    assert len(http.requests) == 5


def test_retranslation_uses_the_configured_target_scripts() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Привет.\n\nHello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Мир."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Russian"),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Привет.\n\nМир.\n"
    assert len(http.requests) == 2
    logged = stderr.getvalue()
    assert "target language Russian (scripts: Cyrillic)" in logged
    assert "1 of 2 paragraph(s) look untranslated" in logged


def test_retranslation_retranslates_an_echoed_paragraph() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(
                with_usage(stream_chunks("Hello.\n\n世界。\n\nThree."), USAGE)
            ),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True),),
        "你好。\n\n世界。\n\n三。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n\nThree.\n"
    assert len(http.requests) == 2
    logged = stderr.getvalue()
    assert "1 of 3 paragraph(s) look untranslated" in logged
    assert "(more than half)" not in logged
    retry = json.loads(http.requests[1].body)
    assert retry["messages"][0]["content"] == "T."
    retry_user = retry["messages"][1]["content"]
    assert retry_user.startswith("Context paragraphs (reference only")
    assert "你好。" in retry_user
    assert "三。" in retry_user
    assert "as exactly 1 paragraph(s)" in retry_user
    assert retry_user.endswith("<<<SOURCE\n世界。\nSOURCE>>>")


def test_ascii_stage_preserves_retranslation_validated_and_problem() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("(world)."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, best_effort=True)
    pass_definition = translate_pass(ascii_output=True, retranslate_untranslated=True)
    state = State(
        text="Hello.\n\n世界。",
        analysis="",
        usage=Usage(),
        verdict=VALIDATED_OUTPUT,
        glossary=(),
    )

    def refuse_retry(
        accumulated: Usage, retry_started: float
    ) -> IO[Result[State, TranslationError]]:
        raise AssertionError("same-mode retry must not run")

    result = conclude_state(
        run_context, pass_definition, state, ("你好。", "世界。"), refuse_retry, 0
    ).run()
    assert isinstance(result, Ok)
    assert result.value.text == "Hello.\n\n(world)."
    match result.value.verdict:
        case UnvalidatedOutput(problem):
            assert "世界。" in problem

        case _:
            raise AssertionError("expected an unvalidated verdict")
    assert len(http.requests) == 4


def test_retranslation_accepts_non_latin_targets() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [FakeStreamResponse(with_usage(stream_chunks("Привет.\n\nМир."), USAGE))]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Russian"),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Привет.\n\nМир.\n"
    assert len(http.requests) == 1
    assert "look untranslated" not in stderr.getvalue()


def test_retranslation_retranslates_only_flagged_paragraphs() -> None:
    console, _ = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\n世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    assert len(http.requests) == 2


def test_retranslation_fails_when_paragraph_still_untranslated() -> None:
    console, stderr = make_console()
    echo = "你好。\n\n世界。"
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Zorblaxian"),),
        echo,
        0.0,
        io.StringIO(),
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert len(http.requests) == 4
    logged = stderr.getvalue()
    assert "2 of 2 paragraph(s) look untranslated (more than half)" in logged
    assert (
        "target language Zorblaxian (scripts unknown), source script Han; "
        "using the ASCII-letter rule" in logged
    )
    assert "still untranslated after retranslation" in final_message(state)
    assert "keeping the last reply" not in logged
    assert "你好。" in final_message(state)


def test_retranslation_ignores_letterless_paragraphs() -> None:
    cases = (
        ("English", "你好。\n\n2078年！", ["Hello.\n\n2078!"], "Hello.\n\n2078!\n", 1),
        (
            "Zorblaxian",
            "你好。\n\n123",
            ["你好。\n\n123", "Hello."],
            "Hello.\n\n123\n",
            2,
        ),
    )
    for target_language, source, replies, expected, expected_calls in cases:
        console, stderr = make_console()
        http = FakeHttp(
            [
                FakeStreamResponse(with_usage(stream_chunks(reply), USAGE))
                for reply in replies
            ]
        )
        run_context = make_context(console, http.open, verbose=True)
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (
                translate_pass(
                    retranslate_untranslated=True, target_language=target_language
                ),
            ),
            source,
            0.0,
            stdout,
        ).run()
        assert state.kind is ExitKind.SUCCESS
        assert stdout.getvalue() == expected
        assert len(http.requests) == expected_calls
        if expected_calls == 1:
            assert "look untranslated" not in stderr.getvalue()


def test_retranslation_accepts_paragraph_already_in_target_script() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nBIU!"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("BIU!"), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, verbose=True)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True),),
        "你好。\n\nBIU！",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nBIU!\n"
    assert len(http.requests) == 2
    assert "already in the target script" in stderr.getvalue()


def test_retranslation_target_script_results_are_cached(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run() -> tuple[ExitState, str, int]:
        console, _ = make_console()
        http = FakeHttp(
            [
                FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nBIU!"), USAGE)),
                FakeStreamResponse(with_usage(stream_chunks("BIU!"), USAGE)),
            ]
        )
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (translate_pass(retranslate_untranslated=True),),
            "你好。\n\nBIU！",
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = run()
    second_state, second_output, second_calls = run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (2, 0)
    assert first_output == second_output == "Hello.\n\nBIU!\n"


def test_retranslation_best_effort_keeps_untranslated_paragraph() -> None:
    console, stderr = make_console()
    echo = "你好。\n\n世界。"
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, best_effort=True)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Zorblaxian"),),
        echo,
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "你好。\n\n世界。\n"
    assert "keeping the last reply" in stderr.getvalue()
    assert len(http.requests) == 4


def test_retranslation_is_skipped_by_default_or_on_paragraph_mismatch() -> None:
    cases = (
        (
            translate_pass(target_language="Zorblaxian"),
            "你好。\n\n世界。",
            "你好。\n\n世界。",
        ),
        (
            translate_pass(retranslate_untranslated=True, target_language="Zorblaxian"),
            "你好。\n\n世界。",
            "Hello.\n\n世界。\n\n世界。",
        ),
    )
    for pass_definition, source, reply in cases:
        console, _ = make_console()
        http = FakeHttp([FakeStreamResponse(with_usage(stream_chunks(reply), USAGE))])
        run_context = make_context(console, http.open)
        stdout = io.StringIO()
        state = run_pipeline(run_context, (pass_definition,), source, 0.0, stdout).run()
        assert state.kind is ExitKind.SUCCESS
        assert len(http.requests) == 1
        assert stdout.getvalue()


def test_retranslation_runs_before_ascii_enforcement() -> None:
    console, _ = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("你好，世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks('Hello, "world".'), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(ascii_output=True, retranslate_untranslated=True),),
        "你好，世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == 'Hello, "world".\n'
    assert len(http.requests) == 2


def test_retranslation_results_are_cached(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run() -> tuple[ExitState, str, int]:
        console, _ = make_console()
        echo = "你好。\n\n世界。"
        http = FakeHttp(
            [
                FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
                FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
                FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
                FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
            ]
        )
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (
                translate_pass(
                    retranslate_untranslated=True, target_language="Zorblaxian"
                ),
            ),
            "你好。\n\n世界。",
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = run()
    second_state, second_output, second_calls = run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (4, 0)
    assert first_output == second_output == "Hello.\n\nWorld.\n"


def test_retranslation_majority_retries_pass_then_succeeds() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("你好。\n\n世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Zorblaxian"),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    assert len(http.requests) == 2
    logged = stderr.getvalue()
    assert "2 of 2 paragraph(s) look untranslated (more than half)" in logged
    assert "retranslating them" not in logged


def test_retranslation_majority_retries_then_falls_back_per_paragraph() -> None:
    console, stderr = make_console()
    echo = "你好。\n\n世界。"
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True, target_language="Zorblaxian"),),
        echo,
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    assert len(http.requests) == 4
    logged = stderr.getvalue()
    assert logged.count("(more than half)") == 1
    assert "2 of 2 paragraph(s) look untranslated; retranslating them" in logged


def test_retranslation_majority_retry_uses_fresh_cache_keys(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    echo = "你好。\n\n世界。"

    def first_run() -> tuple[ExitState, str, int]:
        console, _ = make_console()
        http = FakeHttp(
            [
                FakeStreamResponse(with_usage(stream_chunks(echo), USAGE)),
                FakeStreamResponse(
                    with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)
                ),
            ]
        )
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (translate_pass(retranslate_untranslated=True),),
            echo,
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    def second_run() -> tuple[ExitState, str, int]:
        console, _ = make_console()
        http = FakeHttp([FakeStreamResponse(with_usage(stream_chunks("BAD"), USAGE))])
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (translate_pass(retranslate_untranslated=True),),
            echo,
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = first_run()
    second_state, second_output, second_calls = second_run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (2, 0)
    assert first_output == second_output == "Hello.\n\nWorld.\n"


def test_retranslation_does_not_replay_an_echo_cached_by_the_pass(
    tmp_path: Path,
) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run(replies: list[FakeStreamResponse]) -> tuple[ExitState, str, int]:
        console, _ = make_console()
        http = FakeHttp(replies)
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (single_paragraph_pass(retranslate_untranslated=True),),
            "你好。",
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = run(
        [
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
        ]
    )
    second_state, second_output, second_calls = run(
        [FakeStreamResponse(with_usage(stream_chunks("SURPRISE"), USAGE))]
    )
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (2, 0)
    assert first_output == second_output == "Hello.\n"


def test_failed_retranslation_is_not_cached(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run(replies: list[FakeStreamResponse]) -> tuple[ExitState, int]:
        console, _ = make_console()
        http = FakeHttp(replies)
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        state = run_pipeline(
            run_context,
            (
                single_paragraph_pass(
                    retranslate_untranslated=True, target_language="Zorblaxian"
                ),
            ),
            "你好。",
            0.0,
            io.StringIO(),
        ).run()
        return state, len(http.requests)

    first_state, first_calls = run(
        [
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
        ]
    )
    second_state, second_calls = run(
        [FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE))]
    )
    assert (first_state.kind, second_state.kind) == (
        ExitKind.RUNTIME_ERROR,
        ExitKind.RUNTIME_ERROR,
    )
    assert (first_calls, second_calls) == (3, 1)
    # the retried unit call succeeds and is cached; the failed retranslation
    # reply is not, which is why the second run still needs one request
    assert len(list(cache_directory.glob("*.txt"))) == 2


def test_analysis_brief_participates_in_cache_identity(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run(
        analysis_instruction: str, replies: list[FakeStreamResponse]
    ) -> tuple[ExitState, str, int]:
        console, _ = make_console()
        http = FakeHttp(replies)
        run_context = make_context(
            console,
            http.open,
            cache_directory=str(cache_directory),
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context,
            (
                PassDefinition(
                    name="prep",
                    instruction=analysis_instruction,
                    operation=AnalysisOperation(),
                    parameters={},
                    model="model-x",
                    ascii=False,
                    target=parse_target_language("English"),
                ),
                translate_pass(),
            ),
            "你好。",
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = run(
        "Glossary: 你好 = Alice.",
        [
            FakeStreamResponse(with_usage(stream_chunks("Use Alice."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Alice says hello."), USAGE)),
        ],
    )
    second_state, second_output, second_calls = run(
        "Glossary: 你好 = Bob.",
        [
            FakeStreamResponse(with_usage(stream_chunks("Use Bob."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Bob says hello."), USAGE)),
        ],
    )
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (2, 2)
    assert first_output == "Alice says hello.\n"
    assert second_output == "Bob says hello.\n"


def test_retranslation_majority_retry_applies_to_single_paragraph_passes() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("你好。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (
            single_paragraph_pass(
                retranslate_untranslated=True, target_language="Zorblaxian"
            ),
        ),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    assert len(http.requests) == 4
    logged = stderr.getvalue()
    assert (
        "2 of 2 paragraph(s) look untranslated (more than half); "
        "re-running the pass" in logged
    )


def test_retranslation_at_exact_half_keeps_per_paragraph_path() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(
                with_usage(stream_chunks("Hello.\n\n世界。\n\nWarm.\n\n冬天。"), USAGE)
            ),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Winter."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(retranslate_untranslated=True),),
        "你好。\n\n世界。\n\n春天。\n\n冬天。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n\nWarm.\n\nWinter.\n"
    assert len(http.requests) == 3
    logged = stderr.getvalue()
    assert "2 of 4 paragraph(s) look untranslated; retranslating them" in logged
    assert "(more than half)" not in logged


def test_retranslation_skips_analysis_passes() -> None:
    console, _ = make_console()
    brief = with_usage(stream_chunks("Brief."), USAGE)
    http = FakeHttp([FakeStreamResponse(brief)])
    run_context = make_context(console, http.open)
    analysis = PassDefinition(
        name="prep",
        instruction="Summarise.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
        retranslate_untranslated=True,
    )
    stdout = io.StringIO()
    state = run_pipeline(run_context, (analysis,), "你好。", 0.0, stdout).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "你好。\n"
    assert len(http.requests) == 1


def test_ascii_enforcement_skips_analysis_passes() -> None:
    console, _ = make_console()
    brief = with_usage(stream_chunks("Brief."), USAGE)
    http = FakeHttp([FakeStreamResponse(brief)])
    run_context = make_context(console, http.open)
    analysis = PassDefinition(
        name="prep",
        instruction="Summarise.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=True,
        target=parse_target_language("English"),
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (analysis,), "你好。\n\n世界。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "你好。\n\n世界。\n"
    assert len(http.requests) == 1


def test_run_pipeline_translates_and_logs_verbose_progress() -> None:
    console, stderr = make_console()
    chunks = with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)
    http = FakeHttp([FakeStreamResponse(chunks)])
    run_context = make_context(console, http.open, verbose=True)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(),), "你好。\n\n世界。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    logged = stderr.getvalue()
    assert "l2l: [translate] unit 1/1 done" in logged
    assert "TOTAL" in final_message(state)


def test_run_pipeline_reports_unit_failure() -> None:
    console, stderr = make_console()

    def open_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        return fail_http("unreachable", "down")

    run_context = make_context(console, open_fail)
    state = run_pipeline(
        run_context, (translate_pass(),), "你好。", 0.0, io.StringIO()
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    stderr.getvalue()
    assert "failed on unit 1" in final_message(state)
    assert "could not reach endpoint: down" in final_message(state)


def test_ensure_paragraphs_propagates_a_failed_first_attempt() -> None:
    console, _stderr = make_console()

    def open_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        return fail_http("unreachable", "down")

    run_context = make_context(console, open_fail)
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。",
        0.0,
        io.StringIO(),
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert "failed on unit 1" in final_message(state)


def test_ensure_paragraphs_reports_a_failed_retry_attempt() -> None:
    console, stderr = make_console()
    stubborn = "One.\n\nTwo.\n\nThree."
    requests: list[HttpRequest] = []

    def open_thrice_then_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        requests.append(request)
        if len(requests) <= 3:
            return Ok(FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)))

        return fail_http("unreachable", "down")

    run_context = make_context(console, open_thrice_then_fail)
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。\n\n世界。",
        0.0,
        io.StringIO(),
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    logged = stderr.getvalue()
    assert "re-running the pass with one call per paragraph" in logged
    assert "failed on unit 1" in final_message(state)
    assert len(requests) == 6


def test_single_paragraph_pass_validation_modes() -> None:
    stubborn = "One.\n\nTwo."
    for best_effort, expected_kind, expected_output, expected_log in (
        (True, ExitKind.SUCCESS, stubborn + "\n", "continuing"),
        (
            False,
            ExitKind.RUNTIME_ERROR,
            "",
            "still failed validation after 2 repair attempt(s)",
        ),
    ):
        console, stderr = make_console()
        http = FakeHttp(
            [FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE))] * 3
        )
        run_context = make_context(console, http.open, best_effort=best_effort)
        stdout = io.StringIO()
        merged = PassDefinition(
            name="translate",
            instruction="T.",
            operation=TranslateOperation(),
            parameters={},
            model="model-x",
            ascii=False,
            target=parse_target_language("English"),
            paragraph_tolerance=ParagraphToleranceWithin(0),
            paragraph_grouping=ParagraphsPerCall(1),
        )
        state = run_pipeline(run_context, (merged,), "你好。", 0.0, stdout).run()
        assert state.kind is expected_kind
        assert stdout.getvalue() == expected_output
        logged = stderr.getvalue()
        assert "failed validation 2 time(s)" in logged
        assert "output has 2 paragraph(s), source has 1" in logged
        terminal_log = (
            logged if state.kind is ExitKind.SUCCESS else final_message(state)
        )
        assert expected_log in terminal_log
        assert len(http.requests) == 3


def test_conclude_pass_result_attaches_the_pass_name_to_invalid_output() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    state = State(
        text="One.\n\nTwo.",
        analysis="",
        usage=Usage(),
        verdict=UnvalidatedOutput("bad shape"),
        glossary=(),
    )
    result = conclude_pass_result(run_context, translate_pass(), Ok(state))
    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidOutputError)
    assert result.error.pass_name == "translate"
    assert result.error.attempts == run_context.settings.unit_fix_attempts
    assert result.error.problem == "bad shape"


def test_single_paragraph_pass_after_growth_passes_units_without_source() -> None:
    console, _ = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(), single_paragraph_pass()), "你好。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.World.\n"
    assert len(http.requests) == 2
    users = [
        json.loads(request.body)["messages"][1]["content"] for request in http.requests
    ]
    assert "你好。" in users[1]


def test_refine_pass_echoing_source_language_is_repaired_with_draft() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("你好。\n\n世界。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("你好。\n\n世界。"), USAGE)),
            FakeStreamResponse(
                with_usage(stream_chunks("Hello again.\n\nWorld again."), USAGE)
            ),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    refine = PassDefinition(
        name="refine",
        instruction="R.",
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
        retranslate_untranslated=False,
    )
    state = run_pipeline(
        run_context, (translate_pass(), refine), "你好。\n\n世界。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello again.\n\nWorld again.\n"
    assert len(http.requests) == 4
    initial_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "Source text:\n<<<SOURCE\n你好。\n\n世界。\nSOURCE>>>" in initial_user
    assert "Current draft:\nHello.\n\nWorld." in initial_user
    retry_user = json.loads(http.requests[2].body)["messages"][1]["content"]
    assert "does not satisfy the output rules" in retry_user
    assert (
        "the reply is not in the target language (English: Latin script)" in retry_user
    )
    assert "as exactly 2 paragraph(s)" in retry_user
    assert "<<<SOURCE\n你好。\n\n世界。\nSOURCE>>>" in retry_user
    assert "Current draft (correct this where the problem requires it):\n" in retry_user
    assert "Hello.\n\nWorld." in retry_user
    assert "rejected reply" in retry_user
    assert retry_user.index("<<<SOURCE") < retry_user.index("rejected reply")
    assert "failed validation" not in stderr.getvalue()


def test_run_pipeline_cache_hit(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    chunks = with_usage(stream_chunks("Hello."), USAGE)

    def run() -> tuple[ExitState, str, int]:
        console, _stderr = make_console()
        http = FakeHttp([FakeStreamResponse(chunks)])
        run_context = make_context(
            console, http.open, cache_directory=str(cache_directory)
        )
        stdout = io.StringIO()
        state = run_pipeline(
            run_context, (translate_pass(),), "你好。", 0.0, stdout
        ).run()
        return state, stdout.getvalue(), len(http.requests)

    first_state, first_output, first_calls = run()
    second_state, second_output, second_calls = run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert (first_calls, second_calls) == (1, 0)
    assert first_output == second_output == "Hello.\n"


def test_analysis_fails_fast_when_document_needs_multiple_parts() -> None:
    console, _stderr = make_console()
    http = FakeHttp([])
    run_context = make_context(console, http.open, maximum_tokens=40)
    analysis_pass = PassDefinition(
        name="prep",
        instruction="Brief.",
        operation=AnalysisOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
    )
    result = analyze_document(
        run_context, analysis_pass, (), "一。二。三。四。", Usage()
    ).run()
    assert isinstance(result, Err)
    assert "requires analysis in" in describe(result.error)
    assert http.requests == []


def test_ensure_paragraphs_retries_pass_in_paragraph_mode() -> None:
    console, stderr = make_console()
    stubborn = "One.\n\nTwo.\n\nThree."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    logged = stderr.getvalue()
    assert "output has 3 paragraph(s), source has 2" in logged
    assert "re-running the pass with one call per paragraph" in logged
    assert "failed validation 2 time(s)" in logged
    assert len(http.requests) == 5


def test_ensure_paragraphs_best_effort_warns_when_retry_still_differs() -> None:
    console, stderr = make_console()
    stubborn = "One.\n\nTwo.\n\nThree."
    hello = "Hello.\n\nSurprise."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(hello), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(hello), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(hello), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, best_effort=True)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nSurprise.\n\nWorld.\n"
    logged = stderr.getvalue()
    assert "still differs (3 vs 2)" in logged
    assert "continuing" in logged
    assert len(http.requests) == 7


def test_strict_translate_pass_escalates_before_failing_on_exhaustion() -> None:
    console, stderr = make_console()
    stubborn = "One.\n\nTwo.\n\nThree."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(stubborn), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout.getvalue() == ""
    logged = stderr.getvalue()
    assert "re-running the pass with one call per paragraph" in logged
    assert "failed validation 2 time(s)" in logged
    assert "pass [translate] output still failed validation" in final_message(state)
    assert len(http.requests) == 9


def test_unit_validation_repairs_hallucinated_paragraph(tmp_path: Path) -> None:
    console, _stderr = make_console()
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    http = FakeHttp(
        [
            FakeStreamResponse(
                with_usage(
                    stream_chunks(
                        "# T.\n\n Shen Yue never expected Qin Yu to say"
                        " that.\n\n She froze for a moment."
                    ),
                    USAGE,
                )
            ),
            FakeStreamResponse(with_usage(stream_chunks("Chapter 4: Ruined."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, cache_directory=str(cache_directory))
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (single_paragraph_pass(),),
        "第413章 被亲妈祸害的女孩 2",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Chapter 4: Ruined.\n"
    assert len(http.requests) == 2
    first_user = json.loads(http.requests[0].body)["messages"][1]["content"]
    assert "reference only" not in first_user
    retry_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "does not satisfy the output rules" in retry_user
    assert "Shen Yue" in retry_user
    cached = list(cache_directory.glob("*.txt"))
    assert len(cached) == 1
    assert cached[0].read_text(encoding="utf-8") == "Chapter 4: Ruined."


def test_unit_validation_strict_mode_fails_and_skips_cache(tmp_path: Path) -> None:
    console, stderr = make_console()
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    bad = "One.\n\nTwo."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, cache_directory=str(cache_directory))
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (single_paragraph_pass(),), "你好。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout.getvalue() == ""
    logged = stderr.getvalue()
    assert "failed validation 2 time(s)" in logged
    assert "pass [translate] output still failed validation" in final_message(state)
    assert "still failed validation after 2 repair attempt(s)" in final_message(state)
    assert len(http.requests) == 3
    assert list(cache_directory.glob("*.txt")) == []


def test_unit_validation_best_effort_warns_and_skips_cache(tmp_path: Path) -> None:
    console, stderr = make_console()
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    bad = "One.\n\nTwo."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(bad), USAGE)),
        ]
    )
    run_context = make_context(
        console,
        http.open,
        cache_directory=str(cache_directory),
        best_effort=True,
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (single_paragraph_pass(),), "你好。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n"
    logged = stderr.getvalue()
    assert "failed validation 2 time(s)" in logged
    assert "uncached" in logged
    assert len(http.requests) == 3
    assert list(cache_directory.glob("*.txt")) == []


def test_strict_mode_fails_the_run_on_empty_replies() -> None:
    console, stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(""), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(""), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(""), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    merged = PassDefinition(
        name="translate",
        instruction="T.",
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
        paragraph_tolerance=ParagraphToleranceWithin(0),
        paragraph_grouping=ParagraphsPerCall(1),
    )
    state = run_pipeline(run_context, (merged,), "你好。", 0.0, stdout).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout.getvalue() == ""
    logged = stderr.getvalue()
    assert "the reply was empty" in logged
    assert "pass [translate] output still failed validation" in final_message(state)
    assert "still failed validation after 2 repair attempt(s)" in final_message(state)
    assert len(http.requests) == 3


def test_unit_validation_repairs_dropped_chunk_paragraph() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello.\n\nWorld."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(0)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    assert len(http.requests) == 2
    retry_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "has 1 paragraph(s) but the source has 2" in retry_user


def test_paragraph_check_disabled_without_ensure_paragraphs() -> None:
    console, stderr = make_console()
    http = FakeHttp([FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE))])
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(),), "你好。\n\n世界。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n"
    assert len(http.requests) == 1
    assert "paragraph(s), source has" not in stderr.getvalue()


def test_ensure_paragraphs_tolerance_accepts_small_drift() -> None:
    console, stderr = make_console()
    drifting = "One.\n\nTwo.\n\nThree."
    http = FakeHttp([FakeStreamResponse(with_usage(stream_chunks(drifting), USAGE))])
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(1)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == drifting + "\n"
    assert len(http.requests) == 1
    assert "output has" not in stderr.getvalue()


def test_ensure_paragraphs_tolerance_exceeded_retries_in_paragraph_mode() -> None:
    console, stderr = make_console()
    wild = "One.\n\nTwo.\n\nThree.\n\nFour."
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks(wild), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(wild), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks(wild), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("World."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (translate_pass(paragraph_tolerance=ParagraphToleranceWithin(1)),),
        "你好。\n\n世界。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n\nWorld.\n"
    logged = stderr.getvalue()
    assert "output has 4 paragraph(s), source has 2 (allowed ±1)" in logged
    assert "re-running the pass with one call per paragraph" in logged
    assert len(http.requests) == 5


def test_paragraph_mode_stays_strict_despite_tolerance() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("One.\n\nTwo."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("One."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    merged = PassDefinition(
        name="translate",
        instruction="T.",
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language("English"),
        paragraph_tolerance=ParagraphToleranceWithin(0),
        paragraph_grouping=ParagraphsPerCall(1),
    )
    state = run_pipeline(run_context, (merged,), "你好。", 0.0, stdout).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n"
    assert len(http.requests) == 2
    retry_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "has 2 paragraph(s) but the source has 1" in retry_user
    assert "(allowed" not in retry_user


def test_unit_validation_rejects_implausible_length() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("word " * 40), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Okay."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (single_paragraph_pass(),), "嗯。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Okay.\n"
    assert len(http.requests) == 2
    retry_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "tokens against a source" in retry_user


def test_single_paragraph_pass_supplies_no_neighbour_context() -> None:
    console, _stderr = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("One."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Two."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Three."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (single_paragraph_pass(),), "一。\n\n二。\n\n三。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n\nThree.\n"
    users = [
        json.loads(request.body)["messages"][1]["content"] for request in http.requests
    ]
    assert all("reference only" not in user for user in users)
    assert users[0].count("一。") == 1
    assert "二。" not in users[0]
    assert "三。" not in users[0]
    assert users[1].count("二。") == 1
    assert "一。" not in users[1]
    assert "三。" not in users[1]
    assert users[2].count("三。") == 1
    assert "一。" not in users[2]
    assert "二。" not in users[2]


def test_chunk_planning_splits_paragraphs_to_request_budget() -> None:
    console, stderr = make_console()
    paragraph = "a" * 600
    text = paragraph + "\n\n" + paragraph
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("One."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Two."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, maximum_tokens=200)
    stdout = io.StringIO()
    state = run_pipeline(run_context, (translate_pass(),), text, 0.0, stdout).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n"
    assert len(http.requests) == 2
    tagged_paragraph = f"<<<SOURCE\n{paragraph}\nSOURCE>>>"
    assert (
        json.loads(http.requests[0].body)["messages"][1]["content"] == tagged_paragraph
    )
    assert (
        json.loads(http.requests[1].body)["messages"][1]["content"] == tagged_paragraph
    )
    assert "budget" not in stderr.getvalue()


def test_chunk_planning_fails_fast_on_oversized_paragraph() -> None:
    console, _stderr = make_console()
    http = FakeHttp([])
    run_context = make_context(console, http.open, maximum_tokens=200)
    state = run_pipeline(
        run_context, (translate_pass(),), "a" * 1200, 0.0, io.StringIO()
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert http.requests == []
    assert "pass [translate] failed" in final_message(state)
    assert "over the 200-token budget" in final_message(state)


def test_later_pass_with_draft_splits_to_request_budget() -> None:
    console, stderr = make_console()
    paragraph = "a" * 400
    text = paragraph + "\n\n" + paragraph
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("One.\n\nTwo."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("One."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Two."), USAGE)),
        ]
    )
    run_context = make_context(console, http.open, maximum_tokens=400)
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(), translate_pass("polish")), text, 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "One.\n\nTwo.\n"
    assert len(http.requests) == 3
    assert "budget" not in stderr.getvalue()


def glossary_pairs(
    document: JsonArray,
) -> list[tuple[JsonValue, JsonValue | None]]:
    return [
        (item["original"], item.get("translated"))
        for item in document
        if is_json_object(item)
    ]


def test_run_pipeline_updates_glossary_mid_run(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text(
        '[{"original": "南京", "translated": "Nanjing"}]', encoding="utf-8"
    )
    extraction = FakeStreamResponse(
        with_usage(
            stream_chunks(
                "```json\n"
                + json.dumps(
                    [
                        {"original": "南京", "translated": "Nanking"},
                        {
                            "original": "大观园",
                            "translated": "Grand View Garden",
                        },
                    ],
                    ensure_ascii=False,
                )
                + "\n```"
            ),
            USAGE,
        )
    )
    http = FakeHttp(
        [
            extraction,
            FakeStreamResponse(with_usage(stream_chunks("Brief."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE)),
        ]
    )
    console, _stderr = make_console()
    run_context = make_context(
        console,
        http.open,
        glossary_entries=(
            GlossaryEntry(
                "南京", SuppliedGlossaryText("Nanjing"), MissingGlossaryText(), "other"
            ),
        ),
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (
            update_pass(target_language="Chinese", output_path=str(glossary)),
            PassDefinition(
                name="prep",
                instruction="Brief.",
                operation=AnalysisOperation(),
                parameters={},
                model="model-x",
                ascii=False,
                target=parse_target_language("English"),
            ),
            translate_pass(),
            single_paragraph_pass("review", operation=ReviewOperation()),
        ),
        "你好南京大观园。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n"

    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert glossary_pairs(document) == [
        ("南京", "Nanjing"),
        ("大观园", "Grand View Garden"),
    ]

    extraction_payload = json.loads(http.requests[0].body)
    extraction_user = extraction_payload["messages"][1]["content"]
    assert "Target language: Chinese" in extraction_user
    assert "Already known names" not in extraction_user
    assert "你好南京大观园。" in extraction_user

    for request in http.requests[1:]:
        system = json.loads(request.body)["messages"][0]["content"]
        assert "Glossary (mandatory)" in system
        assert '- 南京 = "Nanjing"' in system
        assert '- 大观园 = "Grand View Garden"' in system

    total_line = next(
        line for line in final_message(state).splitlines() if line.startswith("TOTAL")
    )
    assert "prompt=20" in total_line
    assert "completion=24" in total_line


def test_update_glossary_cached_reply_still_merges_and_writes(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    extraction = FakeStreamResponse(
        with_usage(
            stream_chunks(
                '[{"original": "大观园", "translated": "Grand View Garden"}]'
            ),
            USAGE,
        )
    )

    def run() -> tuple[ExitState, str]:
        console, _stderr = make_console()
        http = FakeHttp([extraction])
        stdout = io.StringIO()
        state = run_pipeline(
            make_context(
                console,
                http.open,
                cache_directory=str(cache_directory),
            ),
            (update_pass(output_path=str(glossary)),),
            "你好。",
            0.0,
            stdout,
        ).run()
        return state, stdout.getvalue()

    first_state, first_output = run()
    second_state, second_output = run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert first_output == second_output == "你好。\n"
    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert glossary_pairs(document) == [
        ("大观园", "Grand View Garden"),
    ]


def test_update_glossary_corrupt_cached_reply_logs_and_recomputes(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()

    def run() -> tuple[FakeHttp, ExitState, str]:
        console, stderr = make_console()
        extraction = FakeStreamResponse(
            with_usage(
                stream_chunks(
                    '[{"original": "大观园", "translated": "Grand View Garden"}]'
                ),
                USAGE,
            )
        )
        http = FakeHttp([extraction])
        stdout = io.StringIO()
        state = run_pipeline(
            make_context(
                console,
                http.open,
                cache_directory=str(cache_directory),
                verbose=True,
            ),
            (update_pass(output_path=str(glossary)),),
            "你好。",
            0.0,
            stdout,
        ).run()
        return http, state, stderr.getvalue()

    first_http, first_state, _first_log = run()
    assert first_state.kind is ExitKind.SUCCESS
    assert len(first_http.requests) == 1

    # A raw-text hit reaches translated_to_glossary_reply unparsed, so the
    # corruption must be logged and recomputed, not silently treated as a
    # clean cache miss.
    corrupted = 0
    for cache_file in cache_directory.glob("*.txt"):
        cache_file.write_text("kein JSON {{ 中", encoding="utf-8")
        corrupted += 1
    assert corrupted >= 1

    second_http, second_state, second_log = run()
    assert second_state.kind is ExitKind.SUCCESS
    assert len(second_http.requests) == 1
    assert "did not parse, recomputing" in second_log
    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert glossary_pairs(document) == [
        ("大观园", "Grand View Garden"),
    ]


def test_update_glossary_cache_respects_effective_target_language(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    extraction = FakeStreamResponse(
        with_usage(
            stream_chunks(
                '[{"original": "大观园", "translated": "Grand View Garden"}]'
            ),
            USAGE,
        )
    )

    def run(target_language: str) -> tuple[FakeHttp, ExitState]:
        console, _stderr = make_console()
        http = FakeHttp([extraction])
        stdout = io.StringIO()
        state = run_pipeline(
            make_context(
                console,
                http.open,
                cache_directory=str(cache_directory),
            ),
            (
                update_pass(
                    target_language=target_language,
                    output_path=str(glossary),
                ),
            ),
            "你好。",
            0.0,
            stdout,
        ).run()
        return http, state

    first_http, first_state = run("English")
    second_http, second_state = run("French")
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert len(first_http.requests) == 1
    assert len(second_http.requests) == 1
    second_payload = json.loads(second_http.requests[0].body)
    assert "Target language: French" in second_payload["messages"][1]["content"]


def test_state_with_output_preserves_identity_and_merges_validation() -> None:
    entry = GlossaryEntry(
        "name", SuppliedGlossaryText("name"), MissingGlossaryText(), "other"
    )
    state = State(
        text="old",
        analysis="brief",
        usage=Usage(),
        verdict=UnvalidatedOutput("prior"),
        glossary=(entry,),
    )
    updated = state_with_output(state, "new", Usage(prompt_tokens=1), VALIDATED_OUTPUT)
    assert updated.text == "new"
    assert updated.analysis == "brief"
    assert updated.glossary == (entry,)
    match updated.verdict:
        case UnvalidatedOutput(problem):
            assert problem == "prior"

        case _:
            raise AssertionError("expected the prior verdict to be preserved")
    newer = state_with_output(updated, "newer", Usage(), UnvalidatedOutput("fresh"))
    match newer.verdict:
        case UnvalidatedOutput(problem):
            assert problem == "fresh"

        case _:
            raise AssertionError("expected the fresh problem to win")


def test_text_pass_injects_only_chunk_selected_glossary_entries() -> None:
    console, _ = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("Daiyu arrives."), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Jinling is far."), USAGE)),
        ]
    )
    run_context = make_context(
        console,
        http.open,
        glossary_entries=(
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
            GlossaryEntry(
                "金陵", SuppliedGlossaryText("Jinling"), MissingGlossaryText(), "place"
            ),
        ),
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context,
        (single_paragraph_pass(),),
        "林黛玉走进大观园。\n\n金陵很远。",
        0.0,
        stdout,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Daiyu arrives.\n\nJinling is far.\n"
    assert len(http.requests) == 2
    first_system = json.loads(http.requests[0].body)["messages"][0]["content"]
    second_system = json.loads(http.requests[1].body)["messages"][0]["content"]
    assert "林黛玉" in first_system
    assert "Lin Daiyu" in first_system
    assert "大观园" in first_system
    assert "金陵" not in first_system
    assert "金陵" in second_system
    assert "Jinling" in second_system
    assert "林黛玉" not in second_system


def test_untranslated_glossary_term_triggers_repair() -> None:
    console, _ = make_console()
    http = FakeHttp(
        [
            FakeStreamResponse(with_usage(stream_chunks("林黛玉来了。"), USAGE)),
            FakeStreamResponse(with_usage(stream_chunks("Lin Daiyu arrived."), USAGE)),
        ]
    )
    run_context = make_context(
        console,
        http.open,
        glossary_entries=(
            GlossaryEntry(
                "林黛玉",
                SuppliedGlossaryText("Lin Daiyu"),
                SuppliedGlossaryText("she/her"),
                "character",
            ),
        ),
    )
    stdout = io.StringIO()
    state = run_pipeline(
        run_context, (translate_pass(),), "林黛玉来了。", 0.0, stdout
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Lin Daiyu arrived.\n"
    assert len(http.requests) == 2
    retry_user = json.loads(http.requests[1].body)["messages"][1]["content"]
    assert "untranslated glossary term" in retry_user
    assert "林黛玉" in retry_user
    assert "Lin Daiyu" in retry_user


def test_classify_retranslation_reply_distinguishes_kept_from_translated() -> None:
    assert classify_retranslation_reply("一。", "One.", ("Latn",), {}) == (
        TranslatedReply("One.")
    )
    assert classify_retranslation_reply("一。", "一。", ("Hani",), {}) == (
        KeptInTargetScript("一。")
    )
    assert classify_retranslation_reply("一。", "Привет.", ("Hani",), {}) == (
        UnresolvedReply()
    )


def test_retranslation_check_encodes_paragraph_count_comparison() -> None:
    console, _ = make_console()
    run_context = make_context(console, FakeHttp([]).open)
    matched = retranslation_check(
        run_context, translate_pass(), "One.\n\nTwo.", ("一。", "二。")
    )
    assert matched.counts == ParagraphCountsMatch(flagged=())
    mismatched = retranslation_check(
        run_context, translate_pass(), "一。\n\n二。\n\n三。", ("一。", "二。")
    )
    assert mismatched.counts == ParagraphCountsMismatch()
