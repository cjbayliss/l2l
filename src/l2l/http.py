# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import count
from types import MappingProxyType
from typing import Final, Protocol, final

import pycurl

from l2l import __version__
from l2l.context import Context, HttpRequest, HttpResponse, HttpStreamResponse
from l2l.effects import log_entry, log_error, log_request, run_log_write
from l2l.errors import (
    HttpError,
    HttpKind,
    HttpStatusError,
    NamedProvider,
    ProviderName,
    ProviderNotReported,
    RetryAfter,
    RetryAfterNotReported,
    RetryAfterValue,
    TranslationError,
    describe,
    fail_budget,
    fail_config,
    fail_http,
    fail_http_status,
)
from l2l.json_values import (
    JsonArray,
    JsonObject,
    JsonValue,
    is_json_array,
    is_json_object,
    is_json_value,
    is_string_array,
)
from l2l.monads import (
    IO,
    ConsList,
    Err,
    Ok,
    Reference,
    Result,
    cons,
    cons_all,
    cons_to_tuple,
    fold_io,
    fold_io_push,
    io_and_then,
    io_bind,
    io_catch_result,
    io_map,
    io_pair,
    io_pure,
    io_result,
    io_result_bind,
    io_result_map,
    line_push,
    modify_reference_with,
    new_reference,
    read_reference,
    reference_collector,
    reference_gate,
    reference_write_when,
    result_bind,
    result_either,
    result_map,
    result_sequence,
)
from l2l.text import (
    VALIDATED_OUTPUT,
    OutputVerdict,
    ReportedUsage,
    SeekingOpeningTag,
    SseDone,
    SseEvent,
    SseMalformed,
    SseState,
    ThinkingState,
    Translated,
    UnvalidatedOutput,
    Usage,
    UsageNotReported,
    ValidatedOutput,
    add_usage,
    estimate_tokens,
    parse_float,
    parse_reported_usage,
    sse_step,
    strip_think_tag,
    think_step,
)
lazy from l2l.console import Console
lazy from l2l.settings import Config


def transient(error: TranslationError) -> bool:
    match error:
        case HttpError(kind="unreachable"):
            return True

        case HttpStatusError(status=int(code)):
            return code == 429 or code >= 500

        case _:
            return False


def plan_backoff(base_delay: float, cap: float, attempts: int) -> tuple[float, ...]:
    def delay(index: int) -> float:
        exponential: float = base_delay * 2.0**index
        return min(exponential, cap)

    return tuple(delay(index) for index in range(max(attempts, 0)))


def retry_delay(error: TranslationError, planned: float) -> float:
    match error:
        case HttpStatusError(retry_after=RetryAfter(seconds=seconds)):
            return max(planned, seconds)

        case _:
            return planned


OPENROUTER_HOST: Final = "openrouter.ai"


def is_openrouter(config: Config) -> bool:
    return OPENROUTER_HOST in config.base_url


def failed_provider_name(error: TranslationError) -> ProviderName:
    match error:
        case HttpError(provider_name=provider_name):
            return provider_name

        case HttpStatusError(provider_name=provider_name):
            return provider_name

        case _:
            return ProviderNotReported()


@final
@dataclass(frozen=True, slots=True)
class ProviderRouting:
    parsed: JsonObject
    ignore: frozenset[str]


def parse_provider_routing(
    payload: JsonObject,
) -> Result[ProviderRouting, TranslationError]:
    if "provider" not in payload:
        return Ok(ProviderRouting(parsed=MappingProxyType({}), ignore=frozenset()))

    raw = payload["provider"]
    if not is_json_object(raw):
        return fail_config("provider must be an object")

    if "ignore" not in raw:
        return Ok(ProviderRouting(parsed=raw, ignore=frozenset()))

    ignored = raw["ignore"]
    if not is_string_array(ignored):
        return fail_config("provider.ignore must be a list of provider names")

    return Ok(ProviderRouting(parsed=raw, ignore=frozenset(ignored)))


def provider_routing_json(routing: ProviderRouting) -> JsonObject:
    return {**routing.parsed, "ignore": sorted(routing.ignore)}


def with_blocked_providers(
    config: Config, routing: ProviderRouting, blocked_providers: frozenset[str]
) -> ProviderRouting:
    if not is_openrouter(config) or not blocked_providers:
        return routing

    return replace(routing, ignore=routing.ignore | blocked_providers)


def block_failing_provider(run_context: Context, failure: TranslationError) -> IO[bool]:
    match failed_provider_name(failure):
        case NamedProvider(name=provider) if is_openrouter(run_context.config):

            def add_provider_when_absent(
                blocked: frozenset[str],
            ) -> tuple[frozenset[str], bool]:
                return (blocked | frozenset({provider}), provider not in blocked)

            def announce_blocked_provider(blocked_a_new_provider: bool) -> IO[bool]:
                if not blocked_a_new_provider:
                    return io_pure(False)

                return io_and_then(
                    run_context.console.log_verbose(
                        f"l2l: openrouter provider {provider} failed; added to the "
                        "blocklist, retrying without it"
                    ),
                    io_pure(True),
                )

            return io_bind(
                modify_reference_with(
                    run_context.provider_blocklist,
                    add_provider_when_absent,
                ),
                announce_blocked_provider,
            )

        case _:
            return io_pure(False)


USAGE_NOT_REPORTED: Final[Result[ReportedUsage, UsageNotReported]] = Err(
    UsageNotReported()
)

ProgressCallback = Callable[[str, int], IO[None]]
RawLineLogger = Callable[[bytes], IO[None]]
ReasoningLogger = Callable[[str], IO[None]]


def build_chat_payload(
    model: str, system: str, user: str, parameters: Mapping[str, JsonValue]
) -> JsonObject:
    return {
        "model": model,
        "messages": (
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ),
        **parameters,
    }


TRANSPORT_ERRORS: Final = (OSError, TimeoutError)

CONNECT_ERROR_CODES: Final = frozenset(
    {1, 3, 5, 6, 7, 35, 51, 58, 60, 61, 64, 66, 77, 83, 90, 96, 200}
)


def curl_error_detail(error: pycurl.error) -> str:
    match error.args:
        case (_, str(detail)):
            return detail

        case _:
            return str(error)


def curl_failure(error: pycurl.error, kind: HttpKind) -> Err[TranslationError]:
    match error.args:
        case (int(code), _) if code in CONNECT_ERROR_CODES:
            return fail_http("unreachable", curl_error_detail(error))

        case _:
            return fail_http(kind, curl_error_detail(error))


def environment_value(environment: Mapping[str, str], names: tuple[str, ...]) -> str:
    return next((environment[name] for name in names if environment.get(name)), "")


def proxy_for(url: str, environment: Mapping[str, str]) -> str:
    scheme = url.split(":", 1)[0].lower() if ":" in url else ""
    return environment_value(environment, (scheme + "_proxy", "all_proxy", "ALL_PROXY"))


def noproxy_for(environment: Mapping[str, str]) -> str:
    return environment_value(environment, ("no_proxy", "NO_PROXY"))


def unexpected_response(body: object) -> Err[TranslationError]:
    return fail_http("protocol", f"unexpected response shape: {str(body)[:500]}")


@final
@dataclass(frozen=True, slots=True)
class ParsedChatBody:
    content_text: str
    reasoning: tuple[str, ...]
    reported_usage: Result[ReportedUsage, UsageNotReported]


def parse_chat_body(body: JsonValue) -> Result[ParsedChatBody, TranslationError]:
    if not is_json_object(body):
        return unexpected_response(body)

    choices = body.get("choices")
    if not is_json_array(choices) or not choices:
        return unexpected_response(body)

    first_choice = choices[0]
    if not is_json_object(first_choice) or "message" not in first_choice:
        return unexpected_response(body)

    message = first_choice["message"]
    if not is_json_object(message) or "content" not in message:
        return unexpected_response(body)

    if first_choice.get("finish_reason") == "length":
        return fail_http("stream", "response truncated: finish_reason=length")

    def content_body(
        reasoning: tuple[str, ...], content_text: str, thinking_texts: tuple[str, ...]
    ) -> ParsedChatBody:
        return ParsedChatBody(
            content_text=content_text,
            reasoning=reasoning + thinking_texts,
            reported_usage=parse_reported_usage(body.get("usage")),
        )

    def content_reply(
        reasoning: tuple[str, ...],
    ) -> Result[ParsedChatBody, TranslationError]:
        match message["content"]:
            case str() as text:
                return Ok(content_body(reasoning, text, ()))

            case list(parts) if is_json_array(parts):
                return result_map(
                    collect_content_parts(parts),
                    lambda split: content_body(reasoning, "".join(split[0]), split[1]),
                )

            case other:
                return fail_http(
                    "protocol", f"unexpected content type: {type(other).__name__}"
                )

    return result_bind(message_reasoning_texts(message), content_reply)


def thinking_entry_text(entry: JsonValue) -> Result[str, TranslationError]:
    if not is_json_object(entry):
        return fail_http(
            "protocol", f"unexpected thinking entry type: {type(entry).__name__}"
        )

    match entry.get("text"):
        case str() as text if text:
            return Ok(text)

        case _:
            return fail_http("protocol", "thinking entry has no text")


def collect_thinking_texts(
    part: JsonObject,
) -> Result[tuple[str, ...], TranslationError]:
    thinking = part.get("thinking")
    if thinking is None:
        return Ok(())

    if not is_json_array(thinking):
        return fail_http(
            "protocol", f"unexpected thinking type: {type(thinking).__name__}"
        )

    return result_sequence(map(thinking_entry_text, thinking))


def collect_content_parts(
    parts: JsonArray,
) -> Result[tuple[tuple[str, ...], tuple[str, ...]], TranslationError]:
    def step(
        accumulated: Result[tuple[tuple[str, ...], tuple[str, ...]], TranslationError],
        part: JsonValue,
    ) -> Result[tuple[tuple[str, ...], tuple[str, ...]], TranslationError]:
        match accumulated:
            case Err(_):
                return accumulated

            case Ok((texts, thoughts)):
                if not is_json_object(part):
                    return fail_http(
                        "protocol",
                        f"unexpected content part type: {type(part).__name__}",
                    )

                if part.get("type") == "thinking":
                    return result_map(
                        collect_thinking_texts(part),
                        lambda found: (texts, thoughts + found),
                    )

                text = part.get("text")
                if isinstance(text, str) and text:
                    return Ok(((*texts, text), thoughts))

                # Content arrays may carry non-text parts (for example images)
                # with no usable "text"; they contribute nothing to a text
                # translation, so they are skipped rather than failing the reply.
                return Ok((texts, thoughts))

    initial: Result[tuple[tuple[str, ...], tuple[str, ...]], TranslationError] = Ok(
        ((), ())
    )
    return reduce(step, parts, initial)


REASONING_KEYS: Final = ("reasoning_content", "reasoning")


def reasoning_at(
    container: JsonObject, keep: Callable[[str], str]
) -> Result[str, TranslationError]:
    def from_key(key: str) -> Result[str, TranslationError]:
        match container.get(key):
            case None:
                return Ok("")

            case str() as value:
                return Ok(keep(value))

            case other:
                return fail_http(
                    "protocol", f"unexpected {key} type: {type(other).__name__}"
                )

    for key in REASONING_KEYS:
        match from_key(key):
            case Err(problem):
                return Err(problem)

            case Ok(text) if text:
                return Ok(text)

            case Ok(_):
                continue

    return Ok("")


def keep_raw(value: str) -> str:
    return value


def keep_trimmed(value: str) -> str:
    return value.rstrip()


def message_reasoning_texts(
    message: JsonObject,
) -> Result[tuple[str, ...], TranslationError]:
    return result_map(
        reasoning_at(message, keep_trimmed),
        lambda found: (found,) if found else (),
    )


def delta_text(
    delta: JsonObject,
) -> Result[str, TranslationError]:
    match delta.get("content"):
        case None:
            return Ok("")

        case str() as text:
            return Ok(text)

        case content if is_json_array(content):
            return joined_delta_text(content)

        case other:
            return fail_http(
                "stream", f"unexpected delta content type: {type(other).__name__}"
            )


def joined_delta_text(items: JsonArray) -> Result[str, TranslationError]:
    def append_text(
        accumulated: Result[str, TranslationError], item: JsonValue
    ) -> Result[str, TranslationError]:
        match accumulated:
            case Err(_):
                return accumulated

            case Ok(joined):
                if not is_json_object(item):
                    return fail_http(
                        "stream",
                        f"unexpected delta content item type: {type(item).__name__}",
                    )

                text = item.get("text")
                if not isinstance(text, str):
                    return fail_http("stream", "unexpected delta content text type")

                return Ok(joined + text)

    initial: Result[str, TranslationError] = Ok("")
    return reduce(append_text, items, initial)


@final
@dataclass(frozen=True, slots=True)
class FinishReason:
    reason: str


@final
@dataclass(frozen=True, slots=True)
class FinishReasonNotReported:
    pass


type FinishReasonValue = FinishReason | FinishReasonNotReported


@final
@dataclass(frozen=True, slots=True)
class ParsedChunk:
    finish_reason: FinishReasonValue
    content_text: str
    reasoning_text: str
    reported_usage: Result[ReportedUsage, UsageNotReported]


def parsed_first_choice(
    chunk: JsonObject, first_choice: JsonValue
) -> Result[ParsedChunk, TranslationError]:
    if not is_json_object(first_choice):
        return fail_http(
            "stream", f"unexpected choice type: {type(first_choice).__name__}"
        )

    raw_delta = first_choice.get("delta")
    if not is_json_object(raw_delta):
        return fail_http("stream", f"unexpected delta type: {type(raw_delta).__name__}")

    finish_reason: FinishReasonValue
    match first_choice.get("finish_reason"):
        case str() as reason:
            finish_reason = FinishReason(reason)

        case None:
            finish_reason = FinishReasonNotReported()

        case other:
            return fail_http(
                "stream", f"unexpected finish_reason type: {type(other).__name__}"
            )

    return result_bind(
        reasoning_at(raw_delta, keep_raw),
        lambda reasoning_text: result_map(
            delta_text(raw_delta),
            lambda content_text: ParsedChunk(
                finish_reason=finish_reason,
                content_text=content_text,
                reasoning_text=reasoning_text,
                reported_usage=parse_reported_usage(chunk.get("usage")),
            ),
        ),
    )


def parse_stream_chunk(chunk: JsonObject) -> Result[ParsedChunk, TranslationError]:
    choices: JsonValue = chunk.get("choices", [])
    match choices:
        case list(items) if is_json_array(items) and items:
            return parsed_first_choice(chunk, items[0])

        case []:
            return Ok(
                ParsedChunk(
                    finish_reason=FinishReasonNotReported(),
                    content_text="",
                    reasoning_text="",
                    reported_usage=parse_reported_usage(chunk.get("usage")),
                )
            )

        case other:
            return fail_http(
                "stream", f"unexpected choices type: {type(other).__name__}"
            )


@final
@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    label: str
    count: int
    reasoning: str = ""


@final
@dataclass(frozen=True, slots=True)
class StreamOpen:
    pass


@final
@dataclass(frozen=True, slots=True)
class StreamCompleted:
    finish_reason: FinishReasonValue


type StreamOutcome = StreamOpen | StreamCompleted


@final
@dataclass(frozen=True, slots=True)
class StreamState:
    reasoning: ConsList[str] = ()
    contents: ConsList[str] = ()
    reported_usage: Result[ReportedUsage, UsageNotReported] = USAGE_NOT_REPORTED
    chunk_count: int = 0
    content_started: bool = False
    think: ThinkingState = field(default_factory=SeekingOpeningTag)
    sse: SseState = field(default_factory=SseState)
    outcome: StreamOutcome = StreamOpen()
    progress_update: tuple[ProgressUpdate, ...] = ()


def stream_outcome_after_finish_reason(
    outcome: StreamOutcome, finish_reason: FinishReasonValue
) -> StreamOutcome:
    match finish_reason:
        case FinishReasonNotReported():
            return outcome

        case FinishReason():
            return StreamCompleted(finish_reason)


def stream_outcome_after_done(outcome: StreamOutcome) -> StreamOutcome:
    match outcome:
        case StreamCompleted():
            return outcome

        case StreamOpen():
            return StreamCompleted(FinishReasonNotReported())


def stream_text(state: StreamState) -> str:
    match state.think:
        case SeekingOpeningTag(buffered_text):
            visible_held_text = buffered_text

        case _:
            visible_held_text = ""

    return "".join(cons_to_tuple(state.contents)) + visible_held_text


def stream_step(
    state: StreamState, chunk: ParsedChunk
) -> Result[StreamState, TranslationError]:
    reported_usage = (
        chunk.reported_usage
        if isinstance(chunk.reported_usage, Ok)
        else state.reported_usage
    )
    if not chunk.reasoning_text and not chunk.content_text:
        return Ok(
            replace(
                state,
                reported_usage=reported_usage,
                outcome=stream_outcome_after_finish_reason(
                    state.outcome, chunk.finish_reason
                ),
                progress_update=(),
            )
        )

    think_state, thinking, visible = (
        think_step(state.think, chunk.content_text)
        if chunk.content_text
        else (state.think, False, "")
    )
    reasoning_texts: tuple[str, ...] = (
        (chunk.reasoning_text,) if chunk.reasoning_text else ()
    )
    thinking_progress = 1 if reasoning_texts and not state.content_started else 0
    text_progress = 1 if chunk.content_text else 0
    progress_update: tuple[ProgressUpdate, ...] = ()
    if thinking_progress or text_progress:
        label = (
            ("Thinking" if thinking else "Working")
            if chunk.content_text
            else "Thinking"
        )
        progress_update = (
            ProgressUpdate(
                label,
                thinking_progress + text_progress,
                "".join(reasoning_texts),
            ),
        )

    return Ok(
        replace(
            state,
            reasoning=cons_all(reasoning_texts, state.reasoning),
            contents=cons(visible, state.contents) if visible else state.contents,
            reported_usage=reported_usage,
            chunk_count=state.chunk_count + thinking_progress + text_progress,
            content_started=state.content_started or bool(chunk.content_text),
            think=think_state,
            outcome=stream_outcome_after_finish_reason(
                state.outcome, chunk.finish_reason
            ),
            progress_update=progress_update,
        )
    )


def ingest_raw_line(
    state: StreamState, raw_line: bytes
) -> Result[StreamState, TranslationError]:
    sse, frames = sse_step(state.sse, raw_line)
    updated = state if sse == state.sse else replace(state, sse=sse)
    match frames:
        case (SseDone(),):
            return Ok(
                replace(
                    updated,
                    outcome=stream_outcome_after_done(updated.outcome),
                    progress_update=(),
                )
            )

        case (SseMalformed() as malformed,):
            return fail_http("stream", f"malformed SSE data: {malformed.data[:200]!r}")

        case (SseEvent() as event,):
            error_payload = event.payload.get("error")
            if is_json_object(error_payload):
                return fail_http("stream", str(error_payload)[:500])

            return result_bind(
                parse_stream_chunk(event.payload),
                lambda chunk: stream_step(updated, chunk),
            )

        case _:
            return Ok(replace(updated, progress_update=()))


def require_completed_stream(
    state: StreamState,
) -> Result[StreamState, TranslationError]:
    match state.outcome:
        case StreamCompleted(FinishReason("length")):
            return fail_http("stream", "response truncated: finish_reason=length")

        case StreamCompleted():
            return Ok(state)

        case StreamOpen():
            return fail_http("stream", "stream ended without a completion event")


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class ChatReply:
    content: str
    reasoning: tuple[str, ...] = ()
    reported_usage: Result[ReportedUsage, UsageNotReported] = USAGE_NOT_REPORTED
    chunk_count: int = 0
    reasoning_shown: bool = False


def plain_reply(body: JsonValue) -> Result[ChatReply, TranslationError]:
    def reply_from(parsed: ParsedChatBody) -> Result[ChatReply, TranslationError]:
        return Ok(
            ChatReply(
                content=parsed.content_text,
                reasoning=parsed.reasoning,
                reported_usage=parsed.reported_usage,
            )
        )

    return result_bind(parse_chat_body(body), reply_from)


@final
@dataclass(frozen=True, slots=True)
class AcceptHeader:
    value: str


@final
@dataclass(frozen=True, slots=True)
class DefaultAccept:
    pass


type Accept = AcceptHeader | DefaultAccept
DEFAULT_ACCEPT: Final[Accept] = DefaultAccept()


def http_request(
    config: Config, payload: JsonObject, accept: Accept = DEFAULT_ACCEPT
) -> HttpRequest:
    accept_headers: Mapping[str, str] = {}
    match accept:
        case DefaultAccept():
            pass

        case AcceptHeader(value):
            accept_headers = {"Accept": value}

    headers = MappingProxyType(
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + config.api_key,
            "User-Agent": "l2l/" + __version__,
            **accept_headers,
        }
    )

    return HttpRequest(
        url=config.base_url + "/chat/completions",
        body=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )


def retry_after_seconds(raw: str) -> RetryAfterValue:
    def reported_seconds(seconds: float) -> RetryAfterValue:
        return RetryAfter(seconds) if seconds >= 0.0 else RetryAfterNotReported()

    return result_either(
        parse_float(raw), reported_seconds, lambda _problem: RetryAfterNotReported()
    )


def retry_after_header(lines: tuple[bytes, ...]) -> RetryAfterValue:
    def matching(line: bytes) -> bool:
        return line.lower().startswith(b"retry-after:")

    found = next((line for line in lines if matching(line)), None)
    if found is None:
        return RetryAfterNotReported()

    raw = found.split(b":", 1)[1].decode("ascii", "replace").strip()
    return retry_after_seconds(raw)


def is_status_line(line: bytes) -> bool:
    return line.startswith(b"HTTP/")


def is_error_status_line(line: bytes) -> bool:
    parts = line.split(None, 2)
    if not is_status_line(line) or len(parts) < 2:
        return False

    try:
        return int(parts[1]) >= 400
    except ValueError:
        return False


def append_bytes(collected: tuple[bytes, ...], item: bytes) -> tuple[bytes, ...]:
    return (*collected, item)


class CurlHandle(Protocol):
    def close(self) -> None: ...

    def getinfo(self, info: int) -> int: ...

    def perform(self) -> None: ...

    def setopt(self, option: int, value: object) -> None: ...


def configure_curl(
    request: HttpRequest,
    timeout: float,
    environment: Mapping[str, str],
    curl: CurlHandle,
    on_chunk: Callable[[bytes], None],
    on_header: Callable[[bytes], None],
) -> None:
    curl.setopt(pycurl.URL, request.url)
    curl.setopt(pycurl.POST, 1)
    curl.setopt(pycurl.POSTFIELDS, request.body)
    curl.setopt(
        pycurl.HTTPHEADER,
        [name + ": " + value for name, value in request.headers.items()],
    )
    curl.setopt(pycurl.CONNECTTIMEOUT_MS, int(timeout * 1000))
    curl.setopt(pycurl.LOW_SPEED_LIMIT, 1)
    curl.setopt(pycurl.LOW_SPEED_TIME, max(int(timeout), 1))
    curl.setopt(pycurl.NOSIGNAL, 1)
    curl.setopt(pycurl.FOLLOWLOCATION, 1)
    curl.setopt(pycurl.MAXREDIRS, 10)
    curl.setopt(pycurl.WRITEFUNCTION, on_chunk)
    curl.setopt(pycurl.HEADERFUNCTION, on_header)

    proxy = proxy_for(request.url, environment)
    if proxy:
        curl.setopt(pycurl.PROXY, proxy)

    noproxy = noproxy_for(environment)
    if noproxy:
        curl.setopt(pycurl.NOPROXY, noproxy)


@final
@dataclass(frozen=True, slots=True)
class ResponseTaps:
    chunks: Reference[tuple[bytes, ...]]
    header_lines: Reference[tuple[bytes, ...]]
    on_header: Callable[[bytes], None]


def response_taps() -> IO[ResponseTaps]:
    no_chunks: Final[tuple[bytes, ...]] = ()

    def with_chunks(
        chunks: Reference[tuple[bytes, ...]],
    ) -> IO[ResponseTaps]:
        def with_header_lines(
            header_lines: Reference[tuple[bytes, ...]],
        ) -> IO[ResponseTaps]:
            reset_body = reference_write_when(is_status_line, chunks, ())
            reset_headers = reference_write_when(is_status_line, header_lines, ())
            collect_header = reference_collector(append_bytes, header_lines)

            def on_header(line: bytes) -> None:
                reset_body(line)
                reset_headers(line)
                collect_header(line)

            return io_pure(
                ResponseTaps(
                    chunks=chunks, header_lines=header_lines, on_header=on_header
                )
            )

        return io_bind(new_reference(no_chunks), with_header_lines)

    return io_bind(new_reference(no_chunks), with_chunks)


def curl_transfer(
    curl: CurlHandle, kind: HttpKind
) -> IO[Result[int, TranslationError]]:
    def thunk() -> Result[int, TranslationError]:
        try:
            curl.perform()
            return Ok(curl.getinfo(pycurl.RESPONSE_CODE))
        except pycurl.error as error:
            return curl_failure(error, kind)
        finally:
            curl.close()

    return IO(thunk)


def status_failure(
    code: int, collected: tuple[bytes, ...], headers: tuple[bytes, ...]
) -> Err[TranslationError]:
    detail = b"".join(collected).decode("utf-8", "replace")[:500]
    return fail_http_status(
        detail,
        code,
        retry_after_header(headers),
        unsupported_stream_options="stream_options" in detail,
    )


@final
@dataclass(frozen=True, slots=True)
class CurlResponse:
    request: HttpRequest
    timeout: float
    environment: Mapping[str, str]
    new_curl: Callable[[], CurlHandle] = pycurl.Curl

    def body(self) -> IO[Result[bytes, TranslationError]]:
        def with_taps(taps: ResponseTaps) -> IO[Result[bytes, TranslationError]]:
            curl = self.new_curl()
            configure_curl(
                self.request,
                self.timeout,
                self.environment,
                curl,
                on_chunk=reference_collector(append_bytes, taps.chunks),
                on_header=taps.on_header,
            )

            def finish(code: int) -> IO[Result[bytes, TranslationError]]:
                def decide(
                    parts: tuple[tuple[bytes, ...], tuple[bytes, ...]],
                ) -> Result[bytes, TranslationError]:
                    collected, headers = parts
                    if code >= 400:
                        return status_failure(code, collected, headers)

                    return Ok(b"".join(collected))

                return io_map(
                    io_pair(
                        read_reference(taps.chunks),
                        read_reference(taps.header_lines),
                    ),
                    decide,
                )

            return io_result_bind(curl_transfer(curl, "unreachable"), finish)

        return io_bind(response_taps(), with_taps)

    def consume[S](
        self,
        step: Callable[[S, bytes], IO[Result[S, TranslationError]]],
        initial: Result[S, TranslationError],
    ) -> IO[Result[S, TranslationError]]:
        def with_taps(taps: ResponseTaps) -> IO[Result[S, TranslationError]]:
            def with_state(
                state: Reference[Result[S, TranslationError]],
            ) -> IO[Result[S, TranslationError]]:
                def with_remainder(
                    remainder: Reference[bytes],
                ) -> IO[Result[S, TranslationError]]:
                    def with_error_active(
                        error_active: Reference[bool],
                    ) -> IO[Result[S, TranslationError]]:
                        gated = reference_gate(error_active, fold_io_push(step, state))
                        feed = line_push(gated, remainder)
                        collect = reference_collector(append_bytes, taps.chunks)
                        arm = reference_write_when(
                            is_error_status_line, error_active, True
                        )
                        curl = self.new_curl()

                        def on_chunk(chunk: bytes) -> None:
                            collect(chunk)
                            feed(chunk)

                        def on_header(line: bytes) -> None:
                            taps.on_header(line)
                            arm(line)

                        configure_curl(
                            self.request,
                            self.timeout,
                            self.environment,
                            curl,
                            on_chunk=on_chunk,
                            on_header=on_header,
                        )

                        def emit_remainder(remaining: bytes) -> None:
                            if remaining:
                                gated(remaining)

                        def finish(code: int) -> IO[Result[S, TranslationError]]:
                            def decide(
                                parts: tuple[
                                    Result[S, TranslationError],
                                    tuple[tuple[bytes, ...], tuple[bytes, ...]],
                                ],
                            ) -> Result[S, TranslationError]:
                                outcome, rest = parts
                                collected, headers = rest
                                if code >= 400:
                                    return status_failure(code, collected, headers)

                                return outcome

                            def drained(_: None) -> IO[Result[S, TranslationError]]:
                                return io_map(
                                    io_pair(
                                        read_reference(state),
                                        io_pair(
                                            read_reference(taps.chunks),
                                            read_reference(taps.header_lines),
                                        ),
                                    ),
                                    decide,
                                )

                            return io_and_then(
                                io_map(read_reference(remainder), emit_remainder),
                                drained(None),
                            )

                        return io_result_bind(
                            curl_transfer(curl, "interrupted"), finish
                        )

                    return io_bind(new_reference(False), with_error_active)

                return io_bind(new_reference(b""), with_remainder)

            return io_bind(new_reference(initial), with_state)

        return io_bind(response_taps(), with_taps)


def curl_open(
    request: HttpRequest,
    timeout: float,
    environment: Mapping[str, str],
    new_curl: Callable[[], CurlHandle] = pycurl.Curl,
) -> Result[HttpResponse, TranslationError]:
    return Ok(CurlResponse(request, timeout, environment, new_curl))


def verbose_retry_log(
    run_context: Context, retry_number: int, retries: int, wait: float
) -> IO[None]:
    return run_context.console.log_verbose(
        f"l2l: transient failure; retry {retry_number}/{retries} in {wait:.1f}s"
    )


def with_retries[T](
    run_context: Context,
    retryable_action: Callable[[], IO[Result[T, TranslationError]]],
) -> IO[Result[T, TranslationError]]:
    delays = plan_backoff(
        run_context.settings.retry_base_delay,
        run_context.settings.retry_cap,
        run_context.settings.retry_attempts,
    )

    def run() -> Result[T, TranslationError]:
        outcome = retryable_action().run()
        index = 0
        blocked_provider_retries = 0
        attempts = len(delays) + run_context.settings.provider_block_attempts + 1
        for _ in range(attempts):
            if isinstance(outcome, Ok) or not transient(outcome.error):
                return outcome

            failure = outcome.error
            blocked_a_new_provider = block_failing_provider(run_context, failure).run()
            if (
                blocked_a_new_provider
                and blocked_provider_retries
                < run_context.settings.provider_block_attempts
            ):
                blocked_provider_retries += 1
            else:
                if index >= len(delays):
                    return outcome

                wait = retry_delay(failure, delays[index])
                verbose_retry_log(run_context, index + 1, len(delays), wait).run()
                run_context.sleep(wait).run()
                index += 1

            outcome = retryable_action().run()

        return outcome

    return IO(run)


def parse_json_body(
    body_result: Result[bytes, TranslationError],
) -> Result[tuple[str, JsonValue], TranslationError]:
    if isinstance(body_result, Err):
        return body_result

    try:
        text = body_result.value.decode("utf-8")
        loaded = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        return fail_http("protocol", f"invalid JSON response: {error}")

    if not is_json_value(loaded):
        return fail_http("protocol", "response body must contain only JSON values")

    return Ok((text, loaded))


def read_failure(error: Exception) -> Result[tuple[str, JsonValue], TranslationError]:
    if isinstance(error, TRANSPORT_ERRORS):
        return fail_http("unreachable", f"response read failed: {error}")

    return fail_http("protocol", f"{type(error).__name__}: {error}")


def log_failure[T](
    run_context: Context, outcome: Result[T, TranslationError]
) -> IO[Result[T, TranslationError]]:
    if isinstance(outcome, Ok):
        return io_result(outcome)

    return io_and_then(
        log_error(run_context.log, describe(outcome.error)), io_result(outcome)
    )


def http_post_json(
    run_context: Context, payload: JsonObject
) -> IO[Result[JsonValue, TranslationError]]:
    def opened() -> Result[HttpResponse, TranslationError]:
        return run_context.open_http(
            http_request(run_context.config, payload), run_context.config.timeout
        )

    def transferred(
        outcome: Result[HttpResponse, TranslationError],
    ) -> IO[Result[tuple[str, JsonValue], TranslationError]]:
        if isinstance(outcome, Err):
            return io_result(outcome)

        return io_catch_result(
            io_map(outcome.value.body(), parse_json_body), read_failure
        )

    def fetch_response_body() -> IO[Result[tuple[str, JsonValue], TranslationError]]:
        return io_bind(IO(opened), transferred)

    def record(
        outcome: Result[tuple[str, JsonValue], TranslationError],
    ) -> IO[Result[JsonValue, TranslationError]]:
        if isinstance(outcome, Err):
            return log_failure(run_context, outcome)

        body, loaded = outcome.value
        return io_and_then(
            log_entry(run_context.log, "RESPONSE", body), io_result(Ok(loaded))
        )

    return io_bind(
        io_and_then(log_request(run_context.log, payload), fetch_response_body()),
        record,
    )


def http_stream(
    run_context: Context,
    payload: JsonObject,
    drive: Callable[[HttpResponse], IO[Result[StreamState, TranslationError]]],
) -> IO[Result[StreamState, TranslationError]]:
    def open_stream(
        body: JsonObject, label: str
    ) -> IO[Result[HttpResponse, TranslationError]]:
        return io_and_then(
            log_request(run_context.log, body, label),
            IO(
                lambda: run_context.open_http(
                    http_request(
                        run_context.config,
                        body,
                        accept=AcceptHeader("text/event-stream"),
                    ),
                    run_context.config.timeout,
                )
            ),
        )

    def logged(
        opened: Result[HttpResponse, TranslationError],
    ) -> IO[Result[HttpResponse, TranslationError]]:
        return log_failure(run_context, opened)

    def respond(
        opened: Result[HttpResponse, TranslationError],
    ) -> IO[Result[StreamState, TranslationError]]:
        if isinstance(opened, Err):
            return io_result(opened)

        return drive(opened.value)

    def open_stream_and_respond(
        body: JsonObject, label: str
    ) -> IO[Result[StreamState, TranslationError]]:
        return io_bind(io_bind(open_stream(body, label), logged), respond)

    def decide(
        outcome: Result[StreamState, TranslationError],
    ) -> IO[Result[StreamState, TranslationError]]:
        match outcome:
            case Err(HttpStatusError(unsupported_stream_options=True)) if (
                "stream_options" in payload
            ):
                return open_stream_and_respond(
                    {
                        key: value
                        for key, value in payload.items()
                        if key != "stream_options"
                    },
                    "REQUEST (stream, retry)",
                )

            case _:
                return io_result(outcome)

    return io_bind(open_stream_and_respond(payload, "REQUEST (stream)"), decide)


def drive_stream(
    response: HttpStreamResponse,
    on_progress: ProgressCallback,
    on_raw_line: RawLineLogger,
    on_reasoning: ReasoningLogger,
) -> IO[Result[StreamState, TranslationError]]:
    def advance(
        state: StreamState, raw_line: bytes
    ) -> IO[Result[StreamState, TranslationError]]:
        def notify(
            outcome: Result[StreamState, TranslationError],
        ) -> IO[Result[StreamState, TranslationError]]:
            if isinstance(outcome, Err):
                return io_result(outcome)

            match outcome.value.progress_update:
                case (request, *_):

                    def after_reasoning(
                        _: None,
                    ) -> IO[Result[StreamState, TranslationError]]:
                        return io_and_then(
                            on_progress(request.label, request.count),
                            io_result(outcome),
                        )

                    if not request.reasoning:
                        return after_reasoning(None)

                    return io_bind(on_reasoning(request.reasoning), after_reasoning)

                case _:
                    return io_result(outcome)

        def after_log(_: None) -> IO[Result[StreamState, TranslationError]]:
            return io_bind(io_result(ingest_raw_line(state, raw_line)), notify)

        return io_bind(on_raw_line(raw_line), after_log)

    def flush(
        outcome: Result[StreamState, TranslationError],
    ) -> IO[Result[StreamState, TranslationError]]:
        if isinstance(outcome, Err):
            return io_result(outcome)

        return io_result(
            result_bind(ingest_raw_line(outcome.value, b""), require_completed_stream)
        )

    return io_bind(response.consume(advance, Ok(StreamState())), flush)


def collect_stream(
    run_context: Context, payload: JsonObject
) -> IO[Result[StreamState, TranslationError]]:
    def on_reasoning(text: str) -> IO[None]:
        return run_context.console.stream_reasoning(text)

    def note_progress(label: str, count: int) -> IO[None]:
        def continued(_: None) -> IO[None]:
            return run_context.console.progress(label, count)

        return (
            io_and_then(run_context.console.end_raw(), continued(None))
            if label == "Working"
            else run_context.console.progress(label, count)
        )

    def on_raw_line(raw_line: bytes) -> IO[None]:
        return run_log_write(run_context.log, raw_line.decode("utf-8", "replace"))

    def conclude(
        outcome: Result[StreamState, TranslationError],
    ) -> IO[Result[StreamState, TranslationError]]:
        def recorded(_: None) -> IO[Result[StreamState, TranslationError]]:
            if isinstance(outcome, Err):
                return log_failure(run_context, outcome)

            return io_and_then(run_log_write(run_context.log, "\n"), io_result(outcome))

        return io_and_then(run_context.console.end_raw(), recorded(None))

    def handle(error: Exception) -> Result[StreamState, TranslationError]:
        if isinstance(error, TRANSPORT_ERRORS):
            return fail_http("interrupted", str(error))

        return fail_http("protocol", f"{type(error).__name__}: {error}")

    def drive(response: HttpResponse) -> IO[Result[StreamState, TranslationError]]:
        return io_catch_result(
            io_bind(
                drive_stream(response, note_progress, on_raw_line, on_reasoning),
                conclude,
            ),
            handle,
        )

    return http_stream(run_context, payload, drive)


def log_all(console: Console, messages: tuple[str, ...]) -> IO[None]:
    def step(_: tuple[()], message: str) -> IO[Result[tuple[()], TranslationError]]:
        return io_and_then(console.log_verbose(message), io_result(Ok(())))

    def ignore_outcome(_: Result[tuple[()], TranslationError]) -> None:
        return None

    return io_map(fold_io(messages, step, Ok(())), ignore_outcome)


def parse_stream_flag(payload: JsonObject) -> Result[bool, TranslationError]:
    if "stream" not in payload:
        return Ok(True)

    match payload["stream"]:
        case bool(stream_flag):
            return Ok(stream_flag)

        case other:
            return fail_config(f"stream must be a boolean, not {type(other).__name__}")


EMPTY_RESPONSE_FORMAT: Final[Mapping[str, JsonValue]] = MappingProxyType({})


def ignore_raw_line(raw_line: bytes) -> IO[None]:
    return io_pure(None)


def ignore_reasoning(text: str) -> IO[None]:
    return io_pure(None)


def ignore_exhausted_repair(reply: str, problem: str) -> IO[None]:
    return io_pure(None)


def chat(
    run_context: Context,
    system: str,
    user: str,
    model: str,
    parameters: Mapping[str, JsonValue],
    usage: Usage,
    *,
    response_format: Mapping[str, JsonValue] = EMPTY_RESPONSE_FORMAT,
) -> IO[Result[Translated, TranslationError]]:
    estimated = estimate_tokens(system) + estimate_tokens(user)
    if estimated > run_context.config.maximum_tokens:
        return io_result(fail_budget(estimated, run_context.config.maximum_tokens))

    payload = build_chat_payload(model, system, user, parameters)
    if response_format:
        payload = {**payload, "response_format": dict(response_format)}

    stream_flag = parse_stream_flag(payload)
    if isinstance(stream_flag, Err):
        return io_result(Err(stream_flag.error))

    stream_requested = stream_flag.value

    routing_result = parse_provider_routing(payload)
    if isinstance(routing_result, Err):
        return io_result(Err(routing_result.error))

    provider_routing = routing_result.value

    def request_reply() -> IO[Result[ChatReply, TranslationError]]:
        def scoped_payload(blocked_providers: frozenset[str]) -> JsonObject:
            routing = with_blocked_providers(
                run_context.config, provider_routing, blocked_providers
            )
            if routing.ignore == provider_routing.ignore:
                return payload

            return {**payload, "provider": provider_routing_json(routing)}

        def reply_with_blocklist(
            blocked_providers: frozenset[str],
        ) -> IO[Result[ChatReply, TranslationError]]:
            request_payload = scoped_payload(blocked_providers)
            return (
                streamed_call(run_context, request_payload)
                if stream_requested
                else plain_call(run_context, request_payload)
            )

        return io_bind(
            read_reference(run_context.provider_blocklist), reply_with_blocklist
        )

    call = with_retries(run_context, request_reply)

    def stopped(
        reply_result: Result[ChatReply, TranslationError],
    ) -> IO[Result[Translated, TranslationError]]:
        return io_and_then(
            run_context.console.stop(),
            conclude_chat(run_context, reply_result, usage, estimated),
        )

    return io_and_then(run_context.console.start("Working"), io_bind(call, stopped))


def to_chat_reply(state: StreamState) -> ChatReply:
    joined = "".join(cons_to_tuple(state.reasoning))
    return ChatReply(
        content=stream_text(state),
        reasoning=(joined,) if joined.strip() else (),
        reported_usage=state.reported_usage,
        chunk_count=state.chunk_count,
        reasoning_shown=True,
    )


def streamed_call(
    run_context: Context, payload: JsonObject
) -> IO[Result[ChatReply, TranslationError]]:
    full_payload = {
        **payload,
        "stream": True,
        **(
            {}
            if "stream_options" in payload
            else {"stream_options": {"include_usage": True}}
        ),
    }

    return io_result_map(collect_stream(run_context, full_payload), to_chat_reply)


def plain_reply_from_body(
    body_result: Result[JsonValue, TranslationError],
) -> IO[Result[ChatReply, TranslationError]]:
    return io_result(result_bind(body_result, plain_reply))


def plain_call(
    run_context: Context,
    payload: JsonObject,
) -> IO[Result[ChatReply, TranslationError]]:
    return io_bind(http_post_json(run_context, payload), plain_reply_from_body)


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class RepairOutcome:
    text: str
    usage: Usage
    verdict: OutputVerdict


@final
@dataclass(frozen=True, slots=True)
class RepairPolicy:
    validate: Callable[[str], OutputVerdict]
    build_retry_user: Callable[[str, str], str]
    maximum_repairs: int
    on_repair: Callable[[int, str], IO[None]]
    on_exhausted: Callable[[str, str], IO[None]]


def exhausted_repair(
    policy: RepairPolicy, reply: Translated, problem: str
) -> IO[Result[RepairOutcome, TranslationError]]:
    announce = policy.on_exhausted(reply.text, problem)

    unvalidated_outcome: Result[RepairOutcome, TranslationError] = Ok(
        RepairOutcome(
            text=reply.text,
            usage=reply.usage,
            verdict=UnvalidatedOutput(problem),
        )
    )
    return io_and_then(announce, io_result(unvalidated_outcome))


def repaired_call(
    run_context: Context,
    model: str,
    parameters: Mapping[str, JsonValue],
    instruction: str,
    initial_user: str,
    policy: RepairPolicy,
) -> Callable[[Usage], IO[Result[RepairOutcome, TranslationError]]]:
    def request_initial_repair(
        usage: Usage,
    ) -> IO[Result[RepairOutcome, TranslationError]]:
        def run() -> Result[RepairOutcome, TranslationError]:
            user = initial_user
            request_usage = usage
            for failed in count(1):
                reply_result = chat(
                    run_context, instruction, user, model, parameters, request_usage
                ).run()
                if isinstance(reply_result, Err):
                    return reply_result

                reply = reply_result.value
                match policy.validate(reply.text):
                    case ValidatedOutput():
                        return Ok(
                            RepairOutcome(
                                text=reply.text,
                                usage=reply.usage,
                                verdict=VALIDATED_OUTPUT,
                            )
                        )

                    case UnvalidatedOutput(problem=problem):
                        if failed > policy.maximum_repairs:
                            return exhausted_repair(policy, reply, problem).run()

                        policy.on_repair(failed, problem).run()
                        user = policy.build_retry_user(reply.text, problem)
                        request_usage = reply.usage

            # count(1) never ends; reached only if the checker cannot prove
            # the loop body returns on every iteration
            raise AssertionError

        return IO(run)

    return request_initial_repair


def reply_usage(usage: Usage, reply: ChatReply, estimated: int) -> Usage:
    match reply.reported_usage:
        case Ok(reported):
            return add_usage(usage, reported)

        case Err(_):
            return add_usage(
                usage,
                ReportedUsage(
                    prompt_tokens=estimated,
                    completion_tokens=reply.chunk_count,
                ),
            )


def conclude_chat(
    run_context: Context,
    reply_result: Result[ChatReply, TranslationError],
    usage: Usage,
    estimated: int,
) -> IO[Result[Translated, TranslationError]]:
    if isinstance(reply_result, Err):
        return io_result(reply_result)

    reply = reply_result.value
    content, think_text = strip_think_tag(reply.content)
    think_texts: tuple[str, ...] = (think_text,) if think_text.strip() else ()

    def conclude(verbose: bool) -> IO[Result[Translated, TranslationError]]:
        messages = (
            tuple(
                text.rstrip() for text in reply.reasoning + think_texts if text.strip()
            )
            if verbose and not reply.reasoning_shown
            else ()
        )

        def finish(
            _: None,
        ) -> Result[Translated, TranslationError]:
            return Ok(Translated(content, reply_usage(usage, reply, estimated)))

        return io_map(log_all(run_context.console, messages), finish)

    return io_bind(read_reference(run_context.console.verbose), conclude)
