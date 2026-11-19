# SPDX-License-Identifier: CC0-1.0

from dataclasses import replace
from typing import TYPE_CHECKING
lazy import io
lazy from collections.abc import Callable
lazy from pathlib import Path

import pytest
from fakes import make_console, make_context

from l2l.cache import (
    cache_lookup,
    cache_store,
    cached_translation,
    parse_non_empty_text,
    parse_raw_text,
    parse_validated_translation,
)
from l2l.context import DirectoryCache
from l2l.effects import CacheMiss
from l2l.errors import TranslationError, fail_http
from l2l.monads import IO, Err, Ok, Result, io_pure
from l2l.text import Translated, UnvalidatedOutput, Usage, cache_key

if TYPE_CHECKING:
    from l2l.context import Context, HttpRequest, HttpResponse


def make_cached_context(
    tmp_path: Path, cache_enabled: bool = True, verbose: bool = True
) -> tuple[Context, io.StringIO]:
    console, stream = make_console()

    def never_open(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        raise AssertionError("endpoint must not be contacted")

    run_context = make_context(
        console,
        never_open,
        cache_directory=str(tmp_path) if cache_enabled else "",
        verbose=verbose,
    )
    return run_context, stream


def counting_compute(
    results: list[Translated],
) -> tuple[Callable[[], IO[Result[Translated, TranslationError]]], list[int]]:
    calls: list[int] = []

    def compute() -> IO[Result[Translated, TranslationError]]:
        def thunk() -> Result[Translated, TranslationError]:
            calls.append(len(calls))
            return Ok(results[min(len(calls), len(results)) - 1])

        return IO(thunk)

    return compute, calls


def test_cached_translation_computes_and_stores(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    compute, calls = counting_compute([Translated("output", Usage(3, 4, 0.5))])
    key = cache_key("source", "model-x")

    result = cached_translation(
        run_context,
        key,
        Usage(),
        compute,
        io_pure(None),
        parse_validated_translation(Usage()),
    ).run()

    assert result == Ok(Translated("output", Usage(3, 4, 0.5)))
    assert calls == [0]
    assert cache_lookup(run_context, key, parse_raw_text).run() == Ok("output")


@pytest.mark.parametrize(
    ("verbose", "expected_log"), [(True, "cache hit\n"), (False, "")]
)
def test_cached_translation_hit_skips_compute_and_logs_when_verbose(
    tmp_path: Path, verbose: bool, expected_log: str
) -> None:
    run_context, stream = make_cached_context(tmp_path, verbose=verbose)
    compute, calls = counting_compute([Translated("fresh", Usage())])
    key = cache_key("source", "model-x")
    cache_store(run_context, key, "cached text").run()

    result = cached_translation(
        run_context,
        key,
        Usage(9, 9, 9.0),
        compute,
        run_context.console.log_verbose("cache hit"),
        parse=parse_validated_translation(Usage(9, 9, 9.0)),
    ).run()

    assert result == Ok(Translated("cached text", Usage(9, 9, 9.0)))
    assert calls == []
    assert stream.getvalue() == expected_log


def parse_ascii_translated(text: str) -> Result[Translated, CacheMiss]:
    return Ok(Translated(text, Usage())) if text.isascii() else Err(CacheMiss())


def test_cached_translation_skips_invalid_cached_value(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    compute, calls = counting_compute([Translated("fresh ascii", Usage(1, 1, 0.0))])
    key = cache_key("source", "model-x")
    cache_store(run_context, key, "non-ascii 中").run()

    result = cached_translation(
        run_context, key, Usage(), compute, io_pure(None), parse=parse_ascii_translated
    ).run()

    assert result == Ok(Translated("fresh ascii", Usage(1, 1, 0.0)))
    assert calls == [0]
    assert cache_lookup(run_context, key, parse_raw_text).run() == Ok("fresh ascii")


def test_cached_translation_does_not_store_unacceptable_result(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    compute, calls = counting_compute([Translated("still 非 ascii", Usage(1, 1, 0.0))])
    key = cache_key("source", "model-x")

    result = cached_translation(
        run_context, key, Usage(), compute, io_pure(None), parse=parse_ascii_translated
    ).run()

    assert result == Ok(Translated("still 非 ascii", Usage(1, 1, 0.0)))
    assert calls == [0]
    assert cache_lookup(run_context, key, parse_raw_text).run() == Err(CacheMiss())


def test_cached_translation_does_not_store_unvalidated_result(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    compute, calls = counting_compute(
        [
            Translated(
                "unverified output",
                Usage(1, 1, 0.0),
                UnvalidatedOutput("script mismatch"),
            )
        ]
    )
    key = cache_key("source", "model-x")

    result = cached_translation(
        run_context,
        key,
        Usage(),
        compute,
        io_pure(None),
        parse_validated_translation(Usage()),
    ).run()

    assert result == Ok(
        Translated(
            "unverified output", Usage(1, 1, 0.0), UnvalidatedOutput("script mismatch")
        )
    )
    assert calls == [0]
    assert cache_lookup(run_context, key, parse_raw_text).run() == Err(CacheMiss())


def test_cached_translation_error_is_returned_and_not_stored(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    failure: Result[Translated, TranslationError] = fail_http("unreachable", "down")

    def compute() -> IO[Result[Translated, TranslationError]]:
        return IO(lambda: failure)

    key = cache_key("source", "model-x")
    result = cached_translation(
        run_context,
        key,
        Usage(),
        compute,
        io_pure(None),
        parse_validated_translation(Usage()),
    ).run()

    assert result == failure
    assert cache_lookup(run_context, key, parse_raw_text).run() == Err(CacheMiss())


def test_disabled_cache_misses_and_never_writes(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path, cache_enabled=False)
    key = cache_key("source", "model-x")

    assert cache_lookup(run_context, key, parse_raw_text).run() == Err(CacheMiss())
    cache_store(run_context, key, "value").run()
    assert cache_lookup(run_context, key, parse_raw_text).run() == Err(CacheMiss())
    assert not list(tmp_path.glob("*.txt"))

    storing_run_context, _ = make_cached_context(tmp_path)
    assert cache_lookup(storing_run_context, key, parse_raw_text).run() == Err(
        CacheMiss()
    )
    cache_store(storing_run_context, key, "value").run()
    assert cache_lookup(storing_run_context, key, parse_raw_text).run() == Ok("value")


def test_cache_store_write_failure_does_not_raise(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    absent_directory_context = replace(
        run_context, cache=DirectoryCache(str(tmp_path / "absent"))
    )
    key = cache_key("source", "model-x")

    assert cache_store(absent_directory_context, key, "value").run() is None
    assert cache_lookup(absent_directory_context, key, parse_raw_text).run() == Err(
        CacheMiss()
    )


def test_cache_lookup_rejects_text_failing_the_parser(tmp_path: Path) -> None:
    run_context, _ = make_cached_context(tmp_path)
    key = cache_key("source", "model-x")
    cache_store(run_context, key, "").run()

    assert cache_lookup(run_context, key, parse_non_empty_text).run() == Err(
        CacheMiss()
    )
    # An empty cached string is a real hit when the parser accepts it.
    assert cache_lookup(run_context, key, parse_raw_text).run() == Ok("")


def test_cached_translation_treats_unparseable_cache_file_as_a_miss(
    tmp_path: Path,
) -> None:
    run_context, _ = make_cached_context(tmp_path)
    compute, calls = counting_compute([Translated("fresh", Usage(2, 2, 0.0))])
    key = cache_key("source", "model-x")
    cache_store(run_context, key, "").run()

    def parse_non_empty(
        text: str,
    ) -> Result[Translated, CacheMiss]:
        if text.strip():
            return Ok(Translated(text, Usage(9, 9, 9.0)))

        return Err(CacheMiss())

    result = cached_translation(
        run_context,
        key,
        Usage(),
        compute,
        io_pure(None),
        parse=parse_non_empty,
    ).run()

    assert result == Ok(Translated("fresh", Usage(2, 2, 0.0)))
    assert calls == [0]
    assert cache_lookup(run_context, key, parse_raw_text).run() == Ok("fresh")


def test_parse_non_empty_text_rejects_blank_text() -> None:
    assert parse_non_empty_text("content") == Ok("content")
    assert parse_non_empty_text("   ") == Err(CacheMiss())
