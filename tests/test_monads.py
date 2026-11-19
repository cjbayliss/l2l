# SPDX-License-Identifier: CC0-1.0

import threading
from functools import reduce
from typing import final
lazy from types import TracebackType

from hypothesis import given
from hypothesis import strategies as st

from l2l.monads import (
    IO,
    Cons,
    ConsList,
    Err,
    IOResult,
    Ok,
    Reference,
    Result,
    cons,
    cons_all,
    cons_to_tuple,
    fold_io_push,
    io_and_then,
    io_atomic,
    io_bind,
    io_catch,
    io_catch_result,
    io_join,
    io_map,
    io_pair,
    io_pure,
    io_result,
    io_result_bind,
    io_result_map,
    io_traverse,
    io_when_unit,
    line_push,
    modify_reference,
    modify_reference_with,
    new_reference,
    read_reference,
    reference_gate,
    reference_write_when,
    repeat_until,
    result_bind,
    result_either,
    result_map,
    result_map_error,
    result_or_else,
    result_sequence,
    write_reference,
)


def test_result_map_transforms_ok_only() -> None:
    def increment(value: int) -> int:
        return value + 1

    assert result_map(Ok(2), increment) == Ok(3)
    assert result_map(Err("boom"), increment) == Err("boom")


def test_result_bind_short_circuits() -> None:
    def triple(value: int) -> Result[int, str]:
        return Ok(value * 3)

    assert result_bind(Ok(2), triple) == Ok(6)
    assert result_bind(Err("boom"), triple) == Err("boom")


def test_result_map_error_transforms_err_only() -> None:
    assert result_map_error(Ok(2), str.upper) == Ok(2)
    assert result_map_error(Err("boom"), str.upper) == Err("BOOM")


def test_result_either_folds_both_channels() -> None:
    assert result_either(Ok(2), str, len) == "2"
    assert result_either(Err("boom"), str, len) == 4


def test_result_or_else_unwraps_or_falls_back() -> None:
    assert result_or_else(Ok(2), lambda: 0) == 2
    assert result_or_else(Err("boom"), lambda: 0) == 0


def test_result_sequence_collects_values_and_reports_first_error() -> None:
    assert result_sequence((Ok(1), Ok(2), Ok(3))) == Ok((1, 2, 3))
    outcome = result_sequence((Ok(1), Err("boom"), Err("later")))
    assert outcome == Err("boom")


def test_io_pure_map_bind_compose() -> None:
    program = io_map(io_bind(io_pure(2), lambda value: io_pure(value * 3)), str)
    assert program.run() == "6"


def test_io_and_then_runs_in_order_and_keeps_second() -> None:
    log: list[str] = []

    def record(label: str, value: str) -> IO[str]:
        def thunk() -> str:
            log.append(label)
            return value

        return IO(thunk)

    program = io_and_then(
        record("first", "a"),
        io_map(record("second", "b"), str.upper),
    )
    assert program.run() == "B"
    assert log == ["first", "second"]


def test_io_when_unit_gates_execution() -> None:
    log: list[str] = []

    def action() -> IO[None]:
        def thunk() -> None:
            log.append("ran")

        return IO(thunk)

    assert io_when_unit(True, action()).run() is None
    assert log == ["ran"]
    assert io_when_unit(False, action()).run() is None
    assert log == ["ran"]


def test_io_atomic_holds_the_lock_around_the_action() -> None:
    events: list[str] = []

    @final
    class RecordingLock:
        def __enter__(self) -> None:
            events.append("acquire")

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            events.append("release")

    def action() -> IO[str]:
        def thunk() -> str:
            events.append("run")
            return "value"

        return IO(thunk)

    assert io_atomic(RecordingLock(), action()).run() == "value"
    assert events == ["acquire", "run", "release"]


def test_repeat_until_runs_until_event_set() -> None:
    until = threading.Event()
    log: list[str] = []

    def action() -> IO[None]:
        def thunk() -> None:
            log.append("tick")
            until.set()

        return IO(thunk)

    repeat_until(action(), until, 0.0)()
    assert log == ["tick"]


def test_io_join_flattens_nested_io() -> None:
    assert io_join(io_pure(io_pure(3))).run() == 3


def test_io_catch_converts_exceptions_to_result() -> None:
    def boom() -> str:
        raise ValueError("bad")

    def handler(error: Exception) -> Result[str, str]:
        return Err(str(error))

    assert io_catch(IO(boom), handler).run() == Err("bad")
    assert io_catch(io_pure("fine"), handler).run() == Ok("fine")


def test_io_traverse_collects_successes() -> None:
    def unit(number: int) -> IO[Result[tuple[int, str], str]]:
        return io_result(Ok((number, str(number))))

    program: IO[Result[tuple[tuple[int, str], ...], str]] = io_traverse((1, 2), unit)
    assert program.run() == Ok(((1, "1"), (2, "2")))


def test_io_traverse_short_circuits_on_error() -> None:
    def step(number: int) -> IO[Result[int, str]]:
        outcome: Result[int, str] = Err(f"bad {number}") if number == 2 else Ok(number)
        return io_result(outcome)

    program: IO[Result[tuple[int, ...], str]] = io_traverse((1, 2, 3), step)
    assert program.run() == Err("bad 2")


def test_io_pair_runs_both_and_pairs_results() -> None:
    log: list[str] = []

    def record(label: str, value: int) -> IO[int]:
        def thunk() -> int:
            log.append(label)
            return value

        return IO(thunk)

    program = io_pair(record("first", 1), record("second", 2))
    assert program.run() == (1, 2)
    assert log == ["first", "second"]


def test_io_result_map_lifts_over_io() -> None:
    first: IOResult[int, str] = io_result(Ok(2))
    second: IOResult[int, str] = io_result(Err("e"))
    assert io_result_map(first, lambda value: value + 1).run() == Ok(3)
    assert io_result_map(second, lambda value: value + 1).run() == Err("e")


def test_io_result_bind_chains_io_results() -> None:
    def step(value: int) -> IO[Result[int, str]]:
        return io_result(Ok(value + 1))

    err_result: IOResult[int, str] = io_result(Err("e"))
    assert io_result_bind(io_result(Ok(2)), step).run() == Ok(3)
    assert io_result_bind(err_result, step).run() == Err("e")


def test_fold_io_push_threads_state_and_stops_on_error() -> None:
    state: Reference[Result[int, str]] = Reference(Ok(0))

    def advance(total: int, number: int) -> IO[Result[int, str]]:
        if number == 0:
            return io_result(Err("stopped at 0"))

        return io_result(Ok(total + number))

    sink = fold_io_push(advance, state)
    sink(1)
    sink(2)
    assert read_reference(state).run() == Ok(3)
    sink(0)
    assert read_reference(state).run() == Err("stopped at 0")
    sink(5)
    assert read_reference(state).run() == Err("stopped at 0")


def test_line_push_splits_chunks_into_newline_terminated_lines() -> None:
    lines: list[bytes] = []
    remainder: Reference[bytes] = Reference(b"")
    feed = line_push(lines.append, remainder)

    feed(b"ab\nc")
    feed(b"d\n\ne")

    assert lines == [b"ab\n", b"cd\n", b"\n"]
    assert read_reference(remainder).run() == b"e"


def test_ref_write_when_sets_the_value_only_on_matching_events() -> None:
    def over_ten(item: int) -> bool:
        return item > 10

    flag: Reference[bool] = Reference(False)
    consume = reference_write_when(over_ten, flag, True)

    consume(5)
    assert read_reference(flag).run() is False
    consume(11)
    assert read_reference(flag).run() is True


def test_ref_gate_drops_items_once_the_flag_is_set() -> None:
    passed: list[int] = []
    flag: Reference[bool] = Reference(False)
    consume = reference_gate(flag, passed.append)

    consume(1)
    write_reference(flag, True).run()
    consume(2)

    assert passed == [1]


def test_cons_prepends_and_materialises_in_order() -> None:
    items: ConsList[int] = ()
    items = cons(1, items)
    items = cons(2, items)
    items = cons(3, items)
    assert cons_to_tuple(items) == (1, 2, 3)
    assert cons_to_tuple(()) == ()
    assert cons("x") == (Cons("x"),)


def test_cons_to_tuple_handles_deep_lists() -> None:
    assert cons_to_tuple(cons_all(range(2_000))) == tuple(range(2_000))


def test_cons_all_accumulates_head_items_before_the_tail() -> None:
    items = cons_all(("b", "c"), cons("a"))
    assert cons_to_tuple(items) == ("a", "b", "c")
    assert cons_all((), cons("a")) == cons("a")
    assert cons_all(()) == ()


@given(st.lists(st.integers()))
def test_cons_all_round_trips_through_cons_to_tuple(heads: list[int]) -> None:
    assert cons_to_tuple(cons_all(heads)) == tuple(heads)


@given(st.lists(st.integers()), st.lists(st.integers()))
def test_cons_all_appends_heads_after_the_tail(
    heads: list[int], tail_heads: list[int]
) -> None:
    tail = cons_all(tail_heads)
    assert cons_to_tuple(cons_all(heads, tail)) == tuple(tail_heads) + tuple(heads)


@given(st.lists(st.integers()))
def test_repeated_cons_appends_each_head_in_order(heads: list[int]) -> None:
    empty: ConsList[int] = ()

    def append(items: ConsList[int], head: int) -> ConsList[int]:
        return cons(head, items)

    assert cons_to_tuple(reduce(append, heads, empty)) == tuple(heads)


def test_io_catch_result_catches_exceptions_in_result_channel() -> None:
    def boom() -> Result[int, str]:
        raise RuntimeError("disaster")

    def handler(error: Exception) -> Result[int, str]:
        return Err(f"caught: {error}")

    assert io_catch_result(IO(boom), handler).run() == Err("caught: disaster")
    assert io_catch_result(io_result(Ok(1)), handler).run() == Ok(1)


def test_reference_reads_writes_and_modifies() -> None:
    reference = new_reference(7).run()
    assert read_reference(reference).run() == 7
    assert write_reference(reference, 9).run() == 9
    assert modify_reference(reference, lambda value: value + 1).run() == 10

    def double_and_label(value: int) -> tuple[int, str]:
        return value * 2, f"was {value}"

    assert modify_reference_with(reference, double_and_label).run() == "was 10"
    assert read_reference(reference).run() == 20


def test_reference_survives_concurrent_modifications() -> None:
    reference = new_reference(0).run()

    def bump() -> None:
        for _ in range(100):
            modify_reference(reference, lambda value: value + 1).run()

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert read_reference(reference).run() == 400
