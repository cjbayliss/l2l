# SPDX-License-Identifier: CC0-1.0

from l2l.errors import (
    BudgetError,
    ConfigError,
    HttpError,
    HttpStatusError,
    RetryAfter,
    RetryAfterNotReported,
    describe,
    fail_http_status,
)
from l2l.http import plan_backoff, retry_delay, transient


def test_transient_kinds() -> None:
    assert transient(HttpError("unreachable", "down"))
    assert transient(HttpStatusError("slow down", 429))
    assert transient(HttpStatusError("boom", 503))
    assert not transient(HttpStatusError("nope", 400))
    assert not transient(HttpError("protocol", "bad json"))
    assert not transient(HttpError("stream", "mid-stream"))
    assert not transient(HttpError("interrupted", "cut"))
    assert not transient(ConfigError("bad config"))
    assert not transient(BudgetError(10, 5))


def test_plan_backoff_exponential_and_capped() -> None:
    assert plan_backoff(1.0, 30.0, 2) == (1.0, 2.0)
    assert plan_backoff(1.0, 1.5, 5) == (1.0, 1.5, 1.5, 1.5, 1.5)
    assert plan_backoff(1.0, 30.0, 0) == ()
    assert plan_backoff(0.5, 30.0, 3) == (0.5, 1.0, 2.0)


def test_retry_delay_honours_retry_after() -> None:
    assert retry_delay(HttpStatusError("x", 429, RetryAfter(7.0)), 1.0) == 7.0
    assert retry_delay(HttpStatusError("x", 429, RetryAfter(0.5)), 1.0) == 1.0
    assert retry_delay(HttpStatusError("x", 429, RetryAfter(0.0)), 1.0) == 1.0
    unreported = HttpStatusError("x", 429, RetryAfterNotReported())
    assert retry_delay(unreported, 1.0) == 1.0
    assert retry_delay(HttpError("unreachable", "x"), 2.0) == 2.0


def test_describe_renders_retry_after_error() -> None:
    failure = fail_http_status("too many", 429, RetryAfter(3.0)).error
    assert isinstance(failure, HttpStatusError)
    assert describe(failure) == "HTTP 429 from endpoint: too many"
