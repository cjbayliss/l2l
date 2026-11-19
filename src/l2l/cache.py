# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from functools import partial
lazy from collections.abc import Callable

from l2l.effects import CacheMiss, cache_read, cache_write
from l2l.monads import (
    IO,
    Err,
    Ok,
    Result,
    io_and_then,
    io_bind,
    io_map,
    io_pure,
    io_result,
    result_bind,
    result_map,
)
from l2l.text import (
    Translated,
    UnvalidatedOutput,
    Usage,
    ValidatedOutput,
)
lazy from l2l.context import CacheDisabled, Context, DirectoryCache
lazy from l2l.errors import TranslationError


def parse_non_empty_text(text: str) -> Result[str, CacheMiss]:
    return Ok(text) if text.strip() else Err(CacheMiss())


def parse_raw_text(text: str) -> Result[str, CacheMiss]:
    return Ok(text)


def cache_lookup[T](
    run_context: Context,
    key: str,
    parse: Callable[[str], Result[T, CacheMiss]],
) -> IO[Result[T, CacheMiss]]:
    match run_context.cache:
        case CacheDisabled():
            return io_result(Err(CacheMiss()))

        case DirectoryCache(directory):

            def parsed(cached: Result[str, CacheMiss]) -> Result[T, CacheMiss]:
                return result_bind(cached, parse)

            return io_map(cache_read(directory, key), parsed)


def cache_store(run_context: Context, key: str, value: str) -> IO[None]:
    match run_context.cache:
        case CacheDisabled():
            return io_pure(None)

        case DirectoryCache(directory):
            # The cache is disposable: a failed write must not fail the run,
            # the next lookup simply recomputes.
            return io_and_then(cache_write(directory, key, value), io_pure(None))


def store_result[T](
    run_context: Context,
    key: str,
    result: Result[T, TranslationError],
    storable_text: Callable[[T], Result[str, CacheMiss]],
) -> IO[Result[T, TranslationError]]:
    def stored(text: str) -> IO[Result[T, TranslationError]]:
        return io_and_then(cache_store(run_context, key, text), io_pure(result))

    match result:
        case Ok(value):
            match storable_text(value):
                case Ok(text):
                    return stored(text)

                case _:
                    return io_result(result)

        case _:
            return io_result(result)


def cached_result[T](
    run_context: Context,
    key: str,
    compute: Callable[[], IO[Result[T, TranslationError]]],
    hit_log: IO[None],
    parse_cached: Callable[[str], Result[T, CacheMiss]],
    storable_text: Callable[[T], Result[str, CacheMiss]],
) -> IO[Result[T, TranslationError]]:
    def compute_and_store() -> IO[Result[T, TranslationError]]:
        return io_bind(
            compute(),
            partial(store_result, run_context, key, storable_text=storable_text),
        )

    def use_cached(cached: Result[T, CacheMiss]) -> IO[Result[T, TranslationError]]:
        match cached:
            case Ok(value):
                return io_and_then(hit_log, io_pure(Ok(value)))

            case _:
                return compute_and_store()

    return io_bind(cache_lookup(run_context, key, parse_cached), use_cached)


def parse_validated_translation(
    usage: Usage,
) -> Callable[[str], Result[Translated, CacheMiss]]:
    def parse(text: str) -> Result[Translated, CacheMiss]:
        return result_map(
            parse_non_empty_text(text), lambda parsed: Translated(parsed, usage)
        )

    return parse


def storable_translated_text(
    parse: Callable[[str], Result[Translated, CacheMiss]],
) -> Callable[[Translated], Result[str, CacheMiss]]:
    def storable_text(translated: Translated) -> Result[str, CacheMiss]:
        match translated.verdict:
            case ValidatedOutput():
                return result_map(parse(translated.text), lambda parsed: parsed.text)

            case UnvalidatedOutput():
                return Err(CacheMiss())

    return storable_text


def cached_translation(
    run_context: Context,
    key: str,
    usage: Usage,
    compute: Callable[[], IO[Result[Translated, TranslationError]]],
    hit_log: IO[None],
    parse: Callable[[str], Result[Translated, CacheMiss]],
) -> IO[Result[Translated, TranslationError]]:
    return cached_result(
        run_context,
        key,
        compute=compute,
        hit_log=hit_log,
        parse_cached=parse,
        storable_text=storable_translated_text(parse),
    )
