# SPDX-License-Identifier: CC0-1.0

from typing import TYPE_CHECKING, final
lazy from collections.abc import Callable

from fakes import (
    FakeHttp,
    FakeStreamResponse,
    make_console,
    make_context,
    stream_chunks,
    with_usage,
)

from l2l.errors import TranslationError, describe
from l2l.http import (
    ProgressUpdate,
    StreamState,
    chat,
    collect_content_parts,
    collect_thinking_texts,
    drive_stream,
    extract_message,
    flatten_content_parts,
    ingest_raw_line,
    parse_chunk_delta,
    plain_reply,
    stream_step,
    stream_text,
    to_chat_reply,
)
from l2l.monads import (
    IO,
    NOTHING,
    Err,
    Just,
    Ok,
    Result,
    cons_to_tuple,
    fold_io,
    io_pure,
)
from l2l.text import (
    THINK_CLOSE,
    THINK_OPEN,
    SseDone,
    SseEvent,
    SseMalformed,
    SseState,
    ThinkState,
    Usage,
    split_think_close,
    sse_step,
    strip_think_tag,
    think_step,
)

if TYPE_CHECKING:
    from l2l.json_values import JsonArray, JsonObject

USAGE = {"prompt_tokens": 5, "completion_tokens": 6, "cost": 0.2}


def feed(state: StreamState, *texts: str) -> StreamState:
    for text in texts:
        result = stream_step(state, {"choices": [{"delta": {"content": text}}]})
        assert isinstance(result, Ok)
        state = result.value
    return state


def test_think_step_holds_partial_prefix() -> None:
    state, _thinking, visible = think_step(ThinkState(), "<th")
    assert visible == ""
    assert (state.scanning_opening_tag, state.inside_reasoning) == (True, False)

    state, _thinking, visible = think_step(state, "ink>hidden")
    assert visible == ""
    assert (state.scanning_opening_tag, state.inside_reasoning) == (True, True)


def test_think_step_close_across_chunks() -> None:
    state, _, _ = think_step(ThinkState(), "<think>abc")
    state, thinking, visible = think_step(state, "def</thi")
    assert visible == ""
    assert state.inside_reasoning

    state, thinking, visible = think_step(state, "nk>out")
    assert (thinking, visible) == (True, "out")
    assert (
        state.scanning_opening_tag,
        state.inside_reasoning,
        state.buffered_text,
    ) == (False, False, "")


def test_think_step_plain_text() -> None:
    _state, thinking, visible = think_step(ThinkState(), "Hello")
    assert (thinking, visible) == (False, "Hello")


def test_split_think_close_separates_reasoning_from_visible_text() -> None:
    assert split_think_close("reasoning" + THINK_CLOSE + "visible") == (
        "reasoning",
        "visible",
    )
    assert split_think_close("unterminated reasoning") is None


def test_think_step_leading_whitespace() -> None:
    state, _thinking, visible = think_step(ThinkState(), "  ")
    assert visible == ""
    state, _thinking, visible = think_step(state, "hi")
    assert visible == "  hi"


def test_think_step_bounds_whitespace_hold() -> None:
    state = ThinkState()
    for _ in range(10):
        state, _, visible = think_step(state, "        ")
        assert visible == ""

    assert len(state.buffered_text) <= len(THINK_CLOSE)
    state, _, visible = think_step(state, "hi")
    assert visible.endswith("hi")


def test_stream_step_filters_think_content() -> None:
    state = feed(StreamState(), "<think>secret ", "reasoning</think>", "Translation.")
    assert "".join(cons_to_tuple(state.contents)) == "Translation."


def test_stream_step_swallows_unterminated_think_block() -> None:
    state = feed(StreamState(), THINK_OPEN + "secret ", "more reasoning")
    assert "".join(cons_to_tuple(state.contents)) == ""
    assert stream_text(state) == ""


def test_stream_step_accumulates_reasoning_and_usage() -> None:
    state = StreamState()
    result = stream_step(
        state,
        {
            "choices": [{"delta": {"reasoning_content": "ponder"}}],
        },
    )
    assert isinstance(result, Ok)
    state = result.value
    assert cons_to_tuple(state.reasoning) == ("ponder",)
    assert state.progress_update == ProgressUpdate("Thinking", 1, "ponder")

    result = stream_step(
        state,
        {
            "choices": [{"delta": {"content": "Hi"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "cost": 0.5},
        },
    )
    assert isinstance(result, Ok)
    state = result.value
    assert cons_to_tuple(state.contents) == ("Hi",)
    assert state.reported_usage == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "cost": 0.5,
    }
    assert state.chunk_count == 2
    assert state.progress_update == ProgressUpdate("Working", 1, "")


def test_stream_step_content_part_list() -> None:
    state = StreamState()
    result = stream_step(
        state,
        {"choices": [{"delta": {"content": [{"type": "text", "text": "ok"}]}}]},
    )
    assert isinstance(result, Ok)
    assert cons_to_tuple(result.value.contents) == ("ok",)


def test_stream_step_reasoning_after_content_emits_no_progress() -> None:
    state = feed(StreamState(), "Hello")
    result = stream_step(
        state,
        {"choices": [{"delta": {"reasoning_content": "late thought"}}]},
    )
    assert isinstance(result, Ok)
    assert result.value.progress_update is None
    assert cons_to_tuple(result.value.reasoning) == ("late thought",)


def test_parse_chunk_delta_tolerates_malformed_chunks() -> None:
    assert parse_chunk_delta({}) == {}
    assert parse_chunk_delta({"choices": []}) == {}
    assert parse_chunk_delta({"choices": 5}) == {}
    assert parse_chunk_delta({"choices": [5]}) == {}


def test_ingest_raw_line_ignores_non_dict_chunks() -> None:
    state = feed(StreamState(), "keep")
    for raw in (
        b"data: [1,2,3]\n",
        b"\n",
        b'data: "x"\n',
        b"\n",
        b": keep-alive\n",
    ):
        result = ingest_raw_line(state, raw)
        assert isinstance(result, Ok)
        state = result.value

    assert cons_to_tuple(state.contents) == ("keep",)
    assert state.chunk_count == 1
    assert state.completed is False


def test_ingest_raw_line_reports_endpoint_error() -> None:
    result = ingest_raw_line(
        StreamState(),
        b'data: {"error": {"message": "overloaded"}}\n',
    )
    assert isinstance(result, Ok)
    dispatched = ingest_raw_line(result.value, b"\n")
    assert isinstance(dispatched, Err)
    assert "overloaded" in describe(dispatched.error)


def test_sse_step_assembles_frames_on_blank_lines() -> None:
    state = SseState()
    state, chunk = sse_step(state, b'data: {"choices": []}\n')
    assert chunk is None
    state, chunk = sse_step(state, b"\n")
    assert chunk == SseEvent({"choices": []})


def test_sse_step_joins_multi_line_data() -> None:
    state = SseState()
    state, _ = sse_step(state, b'data: {"a": \n')
    state, _ = sse_step(state, b"data:1}\n")
    state, chunk = sse_step(state, b"\r\n")
    assert chunk == SseEvent({"a": 1})


def test_sse_step_ignores_comments_and_other_fields() -> None:
    state = SseState()
    for raw in (b": keep-alive\n", b"event: ping\n", b"id: 42\n"):
        state, chunk = sse_step(state, raw)
        assert (state, chunk) == (SseState(), None)


def test_sse_step_ignores_blank_lines_without_pending_data() -> None:
    assert sse_step(SseState(), b"\n") == (SseState(), None)


def test_sse_step_ignores_empty_data_lines() -> None:
    state, chunk = sse_step(SseState(), b"data:\n")
    assert chunk is None
    state, chunk = sse_step(state, b"\n")
    assert (state, chunk) == (SseState(), None)


def test_sse_step_reports_malformed_json_frames() -> None:
    state, chunk = sse_step(SseState(), b"data: not json\n")
    assert chunk is None
    state, chunk = sse_step(state, b"\n")
    assert chunk == SseMalformed("not json")
    assert state == SseState()


def test_sse_step_marks_the_done_sentinel() -> None:
    state, chunk = sse_step(SseState(), b"data: [DONE]\n")
    assert chunk is None
    state, chunk = sse_step(state, b"\n")
    assert chunk == SseDone()


def test_ingest_raw_line_dispatches_completed_frames() -> None:
    result = ingest_raw_line(StreamState(), b'data: {"choices": []}\n')
    assert isinstance(result, Ok)
    assert result.value.sse == SseState(pending_data=('{"choices": []}',))

    result = ingest_raw_line(result.value, b"\n")
    assert isinstance(result, Ok)
    assert result.value.sse == SseState()


def test_ingest_raw_line_marks_the_done_sentinel() -> None:
    state = feed(StreamState(), "keep")
    result = ingest_raw_line(state, b"data: [DONE]\n")
    assert isinstance(result, Ok)
    dispatched = ingest_raw_line(result.value, b"\n")
    assert isinstance(dispatched, Ok)
    assert dispatched.value.completed is True
    assert cons_to_tuple(dispatched.value.contents) == ("keep",)


def test_ingest_raw_line_reports_malformed_frames() -> None:
    state = feed(StreamState(), "keep")
    result = ingest_raw_line(state, b"data: {broken\n")
    assert isinstance(result, Ok)
    dispatched = ingest_raw_line(result.value, b"\n")
    assert isinstance(dispatched, Err)
    assert "malformed" in describe(dispatched.error)


def test_strip_think_tag() -> None:
    content, think = strip_think_tag(THINK_OPEN + "hmm" + THINK_CLOSE + "Body")
    assert content == "Body"
    assert think == Just("hmm")
    content, think = strip_think_tag("Body")
    assert content == "Body"
    assert think == NOTHING


def test_strip_think_tag_swallows_unterminated_block() -> None:
    content, think = strip_think_tag(THINK_OPEN + "loose reasoning")
    assert content == ""
    assert think == Just("loose reasoning")

    content, think = strip_think_tag("  " + THINK_OPEN + "loose reasoning\n")
    assert content == ""
    assert think == Just("loose reasoning")


def test_plain_reply() -> None:
    body: JsonObject = {
        "choices": [
            {"message": {"role": "assistant", "content": "Hello", "reasoning": " why"}}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": 0.1},
    }
    result = plain_reply(body)
    assert isinstance(result, Ok)
    reply = result.value
    assert reply.content == "Hello"
    assert reply.reasoning == (" why",)
    assert reply.reported_usage is not None
    assert reply.reported_usage["cost"] == 0.1


def test_plain_reply_bad_shape() -> None:
    result = plain_reply({"nope": True})
    assert isinstance(result, Err)
    assert "unexpected response shape" in describe(result.error)


def test_plain_reply_rejects_a_non_object_body() -> None:
    result = plain_reply(["nope"])
    assert isinstance(result, Err)
    assert "unexpected response shape" in describe(result.error)


def test_extract_message_rejects_non_object_bodies() -> None:
    result = extract_message("nope")
    assert isinstance(result, Err)
    assert "unexpected response shape" in describe(result.error)


def test_extract_message_rejects_non_object_choices() -> None:
    result = extract_message({"choices": [3]})
    assert isinstance(result, Err)
    assert "unexpected response shape" in describe(result.error)


def test_extract_message_rejects_non_object_messages() -> None:
    result = extract_message({"choices": [{"message": 3}]})
    assert isinstance(result, Err)
    assert "unexpected response shape" in describe(result.error)


def test_collect_thinking_texts_ignores_non_array_thinking() -> None:
    assert collect_thinking_texts({"thinking": "nope"}) == ()


def test_plain_reply_rejects_non_string_content() -> None:
    body: JsonObject = {"choices": [{"message": {"role": "assistant", "content": 42}}]}
    result = plain_reply(body)
    assert isinstance(result, Err)
    assert "unexpected content type" in describe(result.error)


def test_plain_reply_rejects_a_response_truncated_by_length() -> None:
    body: JsonObject = {
        "choices": [{"message": {"content": "Partial"}, "finish_reason": "length"}]
    }
    result = plain_reply(body)
    assert isinstance(result, Err)
    assert "finish_reason=length" in describe(result.error)


def test_plain_reply_accepts_a_complete_finish_reason() -> None:
    body: JsonObject = {
        "choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]
    }
    result = plain_reply(body)
    assert isinstance(result, Ok)
    assert result.value.content == "Done"


def test_flatten_content_parts_with_thinking() -> None:
    content: JsonArray = [
        {"type": "thinking", "thinking": [{"text": " t1 "}]},
        {"type": "text", "text": "A"},
        {"type": "image_url", "image_url": {"url": "data:x"}},
        "B",
    ]
    texts, thoughts = flatten_content_parts(content)
    assert texts == "AB"
    assert thoughts == (" t1 ",)
    assert collect_content_parts(content) == (("A", "B"), (" t1 ",))


def test_drive_stream_progress_labels() -> None:
    events: list[tuple[str, int]] = []
    chunks = stream_chunks("<think>thought", "</think>answer")
    chunks.append({"choices": [{"delta": {}}], "usage": {"prompt_tokens": 1}})
    body = FakeStreamResponse(chunks)

    def on_progress(label: str, count: int) -> IO[None]:
        events.append((label, count))
        return io_pure(None)

    result = drive_stream(body, on_progress).run()
    assert isinstance(result, Ok)
    assert events == [("Thinking", 1), ("Thinking", 1)]


def test_drive_stream_emits_reasoning_text() -> None:
    events: list[tuple[str, int]] = []
    thoughts: list[str] = []
    chunks: list[JsonObject] = [
        {"choices": [{"delta": {"reasoning_content": "Check"}}]},
        {"choices": [{"delta": {"reasoning_content": " details.\n"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
    ]
    body = FakeStreamResponse(chunks)

    def on_progress(label: str, count: int) -> IO[None]:
        events.append((label, count))
        return io_pure(None)

    def on_reasoning(text: str) -> IO[None]:
        thoughts.append(text)
        return io_pure(None)

    result = drive_stream(body, on_progress, None, on_reasoning).run()
    assert isinstance(result, Ok)
    assert thoughts == ["Check", " details.\n"]
    assert events == [("Thinking", 1), ("Thinking", 1), ("Working", 1)]


def test_drive_stream_accepts_a_completed_stream() -> None:
    body = FakeStreamResponse(stream_chunks("Hi"))
    result = drive_stream(body, lambda label, count: io_pure(None)).run()
    assert isinstance(result, Ok)
    assert "".join(cons_to_tuple(result.value.contents)) == "Hi"
    assert result.value.completed is True


def test_drive_stream_rejects_a_stream_without_a_completion_event() -> None:
    body = FakeStreamResponse(stream_chunks("Hi"), terminated=False)
    result = drive_stream(body, lambda label, count: io_pure(None)).run()
    assert isinstance(result, Err)
    assert "without a completion event" in describe(result.error)


def test_drive_stream_rejects_a_stream_truncated_by_length() -> None:
    chunks: list[JsonObject] = [
        *stream_chunks("Hi"),
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    body = FakeStreamResponse(chunks)
    result = drive_stream(body, lambda label, count: io_pure(None)).run()
    assert isinstance(result, Err)
    assert "finish_reason=length" in describe(result.error)


def test_chat_streams_reasoning_live_when_verbose() -> None:
    console, stderr = make_console()
    chunks: list[JsonObject] = [
        {"choices": [{"delta": {"reasoning_content": "Check details.\n"}}]},
        {"choices": [{"delta": {"reasoning_content": "final thought"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
    ]
    http = FakeHttp([FakeStreamResponse(with_usage(chunks, USAGE))])
    run_context = make_context(console, http.open, verbose=True)
    result = chat(run_context, "sys", "user text", "m", {}, Usage()).run()
    assert isinstance(result, Ok)
    assert result.value.text == "Hi"
    assert stderr.getvalue() == "Check details.\nfinal thought\n"


def test_chat_hides_streamed_reasoning_without_verbose() -> None:
    console, stderr = make_console()
    chunks: list[JsonObject] = [
        {"choices": [{"delta": {"reasoning_content": "secret thoughts\n"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
    ]
    http = FakeHttp([FakeStreamResponse(with_usage(chunks, USAGE))])
    run_context = make_context(console, http.open)
    result = chat(run_context, "sys", "user text", "m", {}, Usage()).run()
    assert isinstance(result, Ok)
    assert "secret" not in stderr.getvalue()
    assert [
        event.text for event in cons_to_tuple(console.events.value) if event.raw
    ] == ["secret thoughts\n"]


def test_to_chat_reply_joins_reasoning_fragments_into_one_text() -> None:
    state = StreamState()
    for text in ("Most", "ly fine", ".\n\nSecond paragraph."):
        result = stream_step(
            state, {"choices": [{"delta": {"reasoning_content": text}}]}
        )
        assert isinstance(result, Ok)
        state = result.value

    reply = to_chat_reply(state)
    assert reply.reasoning == ("Mostly fine.\n\nSecond paragraph.",)
    assert reply.reasoning_shown


def test_to_chat_reply_without_reasoning_reports_none() -> None:
    reply = to_chat_reply(StreamState())
    assert reply.reasoning == ()
    assert reply.reasoning_shown


def test_drive_stream_stops_on_error_without_stepping_further() -> None:
    delivered: list[bytes] = []
    lines = [
        b'data: {"error": {"message": "boom"}}\n',
        b"\n",
        b"data: next\n",
    ]

    @final
    class CountingStreamResponse:
        def consume[S](
            self,
            step: Callable[[S, bytes], IO[Result[S, TranslationError]]],
            initial: Result[S, TranslationError],
        ) -> IO[Result[S, TranslationError]]:
            def advance(state: S, line: bytes) -> IO[Result[S, TranslationError]]:
                delivered.append(line)
                return step(state, line)

            return fold_io(lines, advance, initial)

    result = drive_stream(
        CountingStreamResponse(), lambda label, count: io_pure(None)
    ).run()
    assert isinstance(result, Err)
    assert "boom" in describe(result.error)
    assert delivered == lines[:2]
