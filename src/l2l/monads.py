# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Protocol, final
lazy from types import TracebackType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class Exclusive[T_co](Protocol):
    def __enter__(self) -> T_co: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...


@final
@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T


@final
@dataclass(frozen=True, slots=True)
class Err[E]:
    error: E


type Result[T, E] = Ok[T] | Err[E]


def result_map[T, E, R](
    result: Result[T, E], transform: Callable[[T], R]
) -> Result[R, E]:
    return Ok(transform(result.value)) if isinstance(result, Ok) else result


def result_bind[T, E, R](
    result: Result[T, E], transform: Callable[[T], Result[R, E]]
) -> Result[R, E]:
    return transform(result.value) if isinstance(result, Ok) else result


def result_bind_io[T, E, R](
    result: Result[T, E], transform: Callable[[T], IO[Result[R, E]]]
) -> IO[Result[R, E]]:
    if isinstance(result, Err):
        return io_result(result)

    return transform(result.value)


def result_map_error[T, E, R](
    result: Result[T, E], transform: Callable[[E], R]
) -> Result[T, R]:
    return result if isinstance(result, Ok) else Err(transform(result.error))


def result_either[T, E, R](
    result: Result[T, E], on_ok: Callable[[T], R], on_error: Callable[[E], R]
) -> R:
    return on_ok(result.value) if isinstance(result, Ok) else on_error(result.error)


def result_or_else[T, E](result: Result[T, E], fallback: Callable[[], T]) -> T:
    return result.value if isinstance(result, Ok) else fallback()


def result_sequence[T, E](results: Iterable[Result[T, E]]) -> Result[tuple[T, ...], E]:
    def collect_value(
        collected: Result[tuple[T, ...], E], result: Result[T, E]
    ) -> Result[tuple[T, ...], E]:
        def append_value(values: tuple[T, ...]) -> Result[tuple[T, ...], E]:
            def extend(value: T) -> tuple[T, ...]:
                return (*values, value)

            return result_map(result, extend)

        return result_bind(collected, append_value)

    collected: Result[tuple[T, ...], E] = Ok(())
    return reduce(collect_value, results, collected)


@final
@dataclass(frozen=True, slots=True)
class Cons[T]:
    head: T
    tail: ConsList[T] = ()


type ConsList[T] = tuple[Cons[T], ...]


def cons[T](head: T, tail: ConsList[T] = ()) -> ConsList[T]:
    return (Cons(head, tail),)


def cons_onto[T](accumulated: ConsList[T], head: T) -> ConsList[T]:
    return (Cons(head, accumulated),)


def cons_all[T](heads: Iterable[T], tail: ConsList[T] = ()) -> ConsList[T]:
    return reduce(cons_onto, heads, tail)


def cons_cells[T](items: ConsList[T]) -> Iterable[T]:
    pending = list(reversed(items))
    while pending:
        cell = pending.pop()
        yield cell.head
        pending.extend(reversed(cell.tail))


def cons_to_tuple[T](items: ConsList[T]) -> tuple[T, ...]:
    return tuple(reversed(tuple(cons_cells(items))))


@final
@dataclass(frozen=True, slots=True)
class IO[T]:
    run: Callable[[], T]


type IOResult[T, E] = IO[Result[T, E]]


def io_pure[T](value: T) -> IO[T]:
    return IO(lambda: value)


def io_result[T, E](value: Result[T, E]) -> IO[Result[T, E]]:
    return IO(lambda: value)


def io_map[T, R](io_value: IO[T], transform: Callable[[T], R]) -> IO[R]:
    return IO(lambda: transform(io_value.run()))


def io_bind[T, R](io_value: IO[T], transform: Callable[[T], IO[R]]) -> IO[R]:
    return IO(lambda: transform(io_value.run()).run())


def io_join[T](io_value: IO[IO[T]]) -> IO[T]:
    def identity(inner: IO[T]) -> IO[T]:
        return inner

    return io_bind(io_value, identity)


def io_and_then[T, R](io_value: IO[T], next_value: IO[R]) -> IO[R]:
    def thunk() -> R:
        io_value.run()
        return next_value.run()

    return IO(thunk)


def io_when_unit(condition: bool, action: IO[None]) -> IO[None]:
    def thunk() -> None:
        if condition:
            action.run()

    return IO(thunk)


def io_atomic[T](lock: Exclusive[object], action: IO[T]) -> IO[T]:
    def thunk() -> T:
        with lock:
            return action.run()

    return IO(thunk)


def repeat_until(
    action: IO[None], until: threading.Event, interval: float
) -> Callable[[], None]:
    def loop() -> None:
        while not until.wait(interval):
            action.run()

    return loop


def io_catch[T, E](
    io_value: IO[T], handler: Callable[[Exception], Result[T, E]]
) -> IO[Result[T, E]]:
    def thunk() -> Result[T, E]:
        try:
            return Ok(io_value.run())
        except Exception as error:  # noqa: BLE001 - the boundary must catch every effect failure
            return handler(error)

    return IO(thunk)


def io_catch_result[T, E](
    io_value: IO[Result[T, E]], handler: Callable[[Exception], Result[T, E]]
) -> IO[Result[T, E]]:
    def thunk() -> Result[T, E]:
        try:
            return io_value.run()
        except Exception as error:  # noqa: BLE001 - the boundary must catch every effect failure
            return handler(error)

    return IO(thunk)


def io_pair[T, R](first: IO[T], second: IO[R]) -> IO[tuple[T, R]]:
    def thunk() -> tuple[T, R]:
        return (first.run(), second.run())

    return IO(thunk)


def fold_io[S, A, E](
    items: Iterable[S],
    step: Callable[[A, S], IO[Result[A, E]]],
    initial: Result[A, E],
) -> IO[Result[A, E]]:
    def thunk() -> Result[A, E]:
        state: Reference[Result[A, E]] = Reference(initial)
        advance = fold_io_push(step, state)
        for item in tuple(items):
            advance(item)

        return read_reference(state).run()

    return IO(thunk)


def fold_io_push[A, B, E](
    advance: Callable[[A, B], IO[Result[A, E]]],
    state: Reference[Result[A, E]],
) -> Callable[[B], None]:
    def sink(item: B) -> None:
        outcome = read_reference(state).run()
        if isinstance(outcome, Ok):
            write_reference(state, advance(outcome.value, item).run()).run()

    return sink


def reference_collector[A, B](
    append: Callable[[A, B], A],
    target: Reference[A],
) -> Callable[[B], None]:
    def sink(item: B) -> None:
        write_reference(target, append(read_reference(target).run(), item)).run()

    return sink


def reference_write_when[E, B](
    predicate: Callable[[E], bool], target: Reference[B], value: B
) -> Callable[[E], None]:
    def consume(item: E) -> None:
        if predicate(item):
            write_reference(target, value).run()

    return consume


def reference_gate[B](
    flag: Reference[bool], sink: Callable[[B], None]
) -> Callable[[B], None]:
    def consume(item: B) -> None:
        if not read_reference(flag).run():
            sink(item)

    return consume


def line_push(
    sink: Callable[[bytes], None], remainder: Reference[bytes]
) -> Callable[[bytes], None]:
    def callback(chunk: bytes) -> None:
        buffer = read_reference(remainder).run() + chunk
        *lines, rest = buffer.split(b"\n")
        write_reference(remainder, rest).run()
        for line in lines:
            sink(line + b"\n")

    return callback


def io_traverse[S, T, E](
    items: Iterable[S], transform: Callable[[S], IO[Result[T, E]]]
) -> IO[Result[tuple[T, ...], E]]:
    def step(collected: tuple[T, ...], item: S) -> IO[Result[tuple[T, ...], E]]:
        def extend(value: T) -> tuple[T, ...]:
            return (*collected, value)

        return io_result_map(transform(item), extend)

    return fold_io(items, step, Ok(()))


def io_result_map[T, E, R](
    io_value: IOResult[T, E], transform: Callable[[T], R]
) -> IOResult[R, E]:
    def mapped(outcome: Result[T, E]) -> Result[R, E]:
        return result_map(outcome, transform)

    return io_map(io_value, mapped)


def io_result_bind[T, E, R](
    io_value: IOResult[T, E], transform: Callable[[T], IOResult[R, E]]
) -> IOResult[R, E]:
    def bound(outcome: Result[T, E]) -> IO[Result[R, E]]:
        return result_bind_io(outcome, transform)

    return io_bind(io_value, bound)


@final
class Reference[T]:
    # the one sanctioned mutable cell: all runtime mutation is routed through
    # Reference inside explicit IO effects, so every other value can stay
    # immutable; a plain class (not a dataclass) keeps cell identity distinct
    # from structural equality
    __slots__ = ("lock", "value")

    def __init__(self, value: T) -> None:
        self.value = value
        self.lock = threading.Lock()


def new_reference[T](value: T) -> IO[Reference[T]]:
    return IO(lambda: Reference(value))


def read_reference[T](reference: Reference[T]) -> IO[T]:
    return IO(lambda: reference.value)


def write_reference[T](reference: Reference[T], value: T) -> IO[T]:
    def thunk() -> T:
        with reference.lock:
            reference.value = value
            return value

    return IO(thunk)


def modify_reference[T](reference: Reference[T], transform: Callable[[T], T]) -> IO[T]:
    def thunk() -> T:
        with reference.lock:
            updated = transform(reference.value)
            reference.value = updated
            return updated

    return IO(thunk)


def modify_reference_with[T, R](
    reference: Reference[T], transform: Callable[[T], tuple[T, R]]
) -> IO[R]:
    def thunk() -> R:
        with reference.lock:
            updated, result = transform(reference.value)
            reference.value = updated
            return result

    return IO(thunk)
