# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, final

from l2l.errors import TranslationError
from l2l.monads import IO, Reference, Result
lazy from l2l.console import Console
lazy from l2l.glossary import GlossaryEntry
lazy from l2l.languages import SourceLanguage, TargetLanguageVerdict

if TYPE_CHECKING:
    from l2l.effects import Clock, RunLog, Sleep
    from l2l.settings import Config, Settings


class HttpStreamResponse(Protocol):
    def consume[S](
        self,
        step: Callable[[S, bytes], IO[Result[S, TranslationError]]],
        initial: Result[S, TranslationError],
    ) -> IO[Result[S, TranslationError]]: ...


class HttpResponse(HttpStreamResponse, Protocol):
    def body(self) -> IO[Result[bytes, TranslationError]]: ...


@final
@dataclass(frozen=True, slots=True)
class HttpRequest:
    url: str
    body: bytes
    headers: Mapping[str, str]


OpenHTTP = Callable[[HttpRequest, float], Result[HttpResponse, TranslationError]]


@final
@dataclass(frozen=True, slots=True)
class CacheDisabled:
    pass


@final
@dataclass(frozen=True, slots=True)
class DirectoryCache:
    directory: str


type Cache = CacheDisabled | DirectoryCache


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class Context:
    config: Config
    settings: Settings
    cache: Cache
    console: Console
    open_http: OpenHTTP
    log: RunLog
    clock: Clock
    sleep: Sleep
    target: TargetLanguageVerdict
    source: SourceLanguage
    best_effort: bool = False
    glossary_entries: tuple[GlossaryEntry, ...] = ()
    no_structured_output: bool = False
    provider_blocklist: Reference[frozenset[str]]
