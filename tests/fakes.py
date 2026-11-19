# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import io
import json
import threading
import time
from typing import TYPE_CHECKING, Final, Protocol, final, runtime_checkable
lazy from collections.abc import Callable

import pycurl

from l2l.console import Console, StatusLine
from l2l.context import (
    CacheDisabled,
    Context,
    DirectoryCache,
    HttpRequest,
    HttpResponse,
    OpenHTTP,
)
from l2l.effects import RunLog, Sleep, disabled_run_log
from l2l.errors import TranslationError, fail_http
from l2l.http import CurlResponse
from l2l.languages import parse_source_language, parse_target_language
from l2l.monads import (
    IO,
    Ok,
    Result,
    fold_io,
    io_result,
    new_reference,
    write_reference,
)
from l2l.prompts import ParagraphTolerance, ParagraphToleranceWithin
from l2l.settings import (
    DEFAULT_PARAGRAPH_TOLERANCE,
    Config,
    ParagraphsPerCall,
    PassDefinition,
    PassOperation,
    TranslateOperation,
    UpdateGlossaryOperation,
    build_settings,
)
lazy from l2l.glossary import GlossaryEntry
lazy from l2l.json_values import JsonObject

if TYPE_CHECKING:
    from collections.abc import Sequence


DEFAULT_PASS_OPERATION: Final[PassOperation] = TranslateOperation()


def translate_pass(
    name: str = "translate",
    ascii_output: bool = False,
    paragraph_tolerance: ParagraphTolerance = DEFAULT_PARAGRAPH_TOLERANCE,
    retranslate_untranslated: bool = False,
    target_language: str = "English",
) -> PassDefinition:
    return PassDefinition(
        name=name,
        instruction="T.",
        operation=TranslateOperation(),
        parameters={},
        model="model-x",
        ascii=ascii_output,
        target=parse_target_language(target_language),
        paragraph_tolerance=paragraph_tolerance,
        retranslate_untranslated=retranslate_untranslated,
    )


def single_paragraph_pass(
    name: str = "translate",
    retranslate_untranslated: bool = False,
    operation: PassOperation = DEFAULT_PASS_OPERATION,
    target_language: str = "English",
) -> PassDefinition:
    return PassDefinition(
        name=name,
        instruction="T.",
        operation=operation,
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language(target_language),
        paragraph_tolerance=ParagraphToleranceWithin(0),
        retranslate_untranslated=retranslate_untranslated,
        paragraph_grouping=ParagraphsPerCall(1),
    )


def update_pass(
    name: str = "glossary",
    target_language: str = "English",
    output_path: str = "glossary.json",
) -> PassDefinition:
    return PassDefinition(
        name=name,
        instruction="Extract.",
        operation=UpdateGlossaryOperation(output_path),
        parameters={},
        model="model-x",
        ascii=False,
        target=parse_target_language(target_language),
    )


def no_sleep(seconds: float) -> IO[None]:
    return IO(lambda: None)


# a disabled run log is inert, so one shared instance is safe for every fake
# context that does not exercise logging
DISABLED_RUN_LOG: Final = disabled_run_log(time.time)


def make_sleep_recorder() -> tuple[Sleep, Callable[[], tuple[float, ...]]]:
    recorded: list[float] = []

    def sleep(seconds: float) -> IO[None]:
        recorded.append(seconds)
        return IO(lambda: None)

    def sleeps() -> tuple[float, ...]:
        return tuple(recorded)

    return sleep, sleeps


DONE_LINES: Final[tuple[bytes, ...]] = (b"data: [DONE]\n", b"\n")


@final
class FakeStreamResponse:
    def __init__(self, chunks: list[JsonObject], terminated: bool = True) -> None:
        # fixture tables such as USAGE are MappingProxyType values, which the
        # JSON encoder does not serialize natively
        frames = [
            line
            for chunk in chunks
            for line in (
                b"data: " + json.dumps(chunk, default=dict).encode("utf-8") + b"\n",
                b"\n",
            )
        ]
        self._lines = frames + (list(DONE_LINES) if terminated else [])

    def body(self) -> IO[Result[bytes, TranslationError]]:
        return io_result(fail_http("protocol", "streaming response has no body"))

    def consume[S](
        self,
        step: Callable[[S, bytes], IO[Result[S, TranslationError]]],
        initial: Result[S, TranslationError],
    ) -> IO[Result[S, TranslationError]]:
        return fold_io(self._lines, step, initial)


@final
class FakePlainResponse:
    def __init__(self, body: JsonObject) -> None:
        self._body = body

    def body(self) -> IO[Result[bytes, TranslationError]]:
        return io_result(Ok(json.dumps(self._body, default=dict).encode("utf-8")))

    def consume[S](
        self,
        step: Callable[[S, bytes], IO[Result[S, TranslationError]]],
        initial: Result[S, TranslationError],
    ) -> IO[Result[S, TranslationError]]:
        return io_result(initial)


def discard_bytes(data: bytes) -> None:
    return None


@runtime_checkable
class ByteSink(Protocol):
    def __call__(self, data: bytes) -> None: ...


def byte_sink(value: object) -> Callable[[bytes], None]:
    return value if isinstance(value, ByteSink) else discard_bytes


@final
class FakeCurl:
    def __init__(
        self,
        status: int = 200,
        headers: tuple[bytes, ...] = (),
        chunks: tuple[bytes, ...] = (),
        errors: tuple[Exception, ...] = (),
        stages: tuple[tuple[int, tuple[bytes, ...], tuple[bytes, ...]], ...] = (),
    ) -> None:
        self.status = status
        self.headers = headers
        self.chunks = chunks
        self.errors = errors
        self.stages = stages
        self.options: dict[int, object] = {}
        self.on_header: Callable[[bytes], None] = discard_bytes
        self.on_chunk: Callable[[bytes], None] = discard_bytes
        self.performed = 0
        self.closed = False

    def setopt(self, option: int, value: object) -> None:
        self.options[option] = value
        if option == pycurl.HEADERFUNCTION:
            self.on_header = byte_sink(value)

        if option == pycurl.WRITEFUNCTION:
            self.on_chunk = byte_sink(value)

    def perform(self) -> None:
        self.performed += 1
        responses = self.stages or ((self.status, self.headers, self.chunks),)
        for stage_status, stage_headers, stage_chunks in responses:
            for line in stage_headers:
                self.on_header(line)

            for chunk in stage_chunks:
                self.on_chunk(chunk)

            self.status = stage_status

        if self.errors:
            raise self.errors[0]

    def getinfo(self, info: int) -> int:
        return self.status

    def close(self) -> None:
        self.closed = True


@final
class FakeCurlHttp:
    def __init__(self, responses: list[FakeCurl]) -> None:
        self.responses = responses
        self.requests: list[HttpRequest] = []

    def open(
        self, request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.responses) - 1)
        curl = self.responses[index]
        return Ok(CurlResponse(request, timeout, {}, lambda: curl))


def sse_bytes(chunks: list[JsonObject]) -> tuple[bytes, ...]:
    return (
        tuple(
            line
            for chunk in chunks
            for line in (
                b"data: " + json.dumps(chunk, default=dict).encode("utf-8") + b"\n",
                b"\n",
            )
        )
        + DONE_LINES
    )


@final
class FakeHttp:
    def __init__(self, responses: Sequence[HttpResponse]) -> None:
        self.responses = responses
        self.requests: list[HttpRequest] = []
        self.lock = threading.Lock()

    def open(
        self, request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        # Chunk calls run concurrently, so registration and index selection
        # must be one atomic step to hand each response to exactly one call.
        with self.lock:
            self.requests.append(request)
            index = min(len(self.requests) - 1, len(self.responses) - 1)
        return Ok(self.responses[index])


def default_terminal_size() -> tuple[int, int]:
    return 80, 24


def make_console(
    live: bool = False,
    term_size: Callable[[], tuple[int, int]] = default_terminal_size,
) -> tuple[Console, io.StringIO]:
    stream = io.StringIO()
    console = Console(
        stream,
        StatusLine(stream, live=live),
        term_size=lambda: IO(term_size),
    )
    return console, stream


def make_context(
    console: Console,
    open_http: OpenHTTP,
    cache_directory: str = "",
    maximum_tokens: int = 100000,
    log: RunLog = DISABLED_RUN_LOG,
    verbose: bool = False,
    clock: Callable[[], float] = time.time,
    sleep: Sleep = no_sleep,
    best_effort: bool = False,
    glossary_entries: tuple[GlossaryEntry, ...] = (),
    target_language: str = "English",
    source_language: str = "auto",
) -> Context:
    config = Config(
        base_url="http://endpoint.test/v1",
        api_key="key",
        model="model-x",
        timeout=10.0,
        maximum_tokens=maximum_tokens,
        parameters={},
    )
    write_reference(console.verbose, verbose).run()
    return Context(
        config=config,
        settings=build_settings(),
        cache=(DirectoryCache(cache_directory) if cache_directory else CacheDisabled()),
        console=console,
        open_http=open_http,
        log=log,
        clock=clock,
        sleep=sleep,
        best_effort=best_effort,
        glossary_entries=glossary_entries,
        target=parse_target_language(target_language),
        source=parse_source_language(source_language),
        provider_blocklist=new_reference(frozenset[str]()).run(),
    )


def stream_chunks(*texts: str) -> list[JsonObject]:
    return [{"choices": [{"delta": {"content": text}}]} for text in texts]


def with_usage(chunks: list[JsonObject], usage: JsonObject) -> list[JsonObject]:
    return [*chunks, {"choices": [{"delta": {}}], "usage": usage}]
