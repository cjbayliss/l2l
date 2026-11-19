# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Final, TextIO, final
lazy from collections.abc import Callable

from l2l.monads import (
    IO,
    Cons,
    ConsList,
    Reference,
    cons_to_tuple,
    io_and_then,
    io_atomic,
    io_bind,
    io_join,
    io_map,
    io_pair,
    io_pure,
    io_when_unit,
    modify_reference,
    modify_reference_with,
    read_reference,
    repeat_until,
    write_reference,
)


@final
@dataclass(frozen=True, slots=True)
class StatusView:
    label: str = "Working"
    started: float = 0.0
    tokens: int = 0
    paragraphs_done: int = 0
    paragraphs_total: int = 0
    prefix: str = ""
    drawn: str = ""
    raw: bool = False
    raw_open: bool = False


def status_line_text(view: StatusView, now_value: float) -> str:
    paragraphs = (
        f", paragraphs: [{view.paragraphs_done}/{view.paragraphs_total}]"
        if view.paragraphs_total > 0
        else ""
    )
    line = (
        f"{view.label}: time elapsed: {now_value - view.started:.2f}s, "
        f"tokens received: {view.tokens}{paragraphs}"
    )
    return view.prefix + line if view.prefix else line


def status_erase_text(view: StatusView) -> str:
    return "\r" + " " * len(view.drawn) + "\r" if view.drawn else ""


def draw_render(view: StatusView, now_value: float) -> tuple[StatusView, str]:
    full = status_line_text(view, now_value)
    text = "\r" + full + " " * max(len(view.drawn) - len(full), 0)
    return replace(view, drawn=full), text


def start_render(
    view: StatusView, label: str, now_value: float
) -> tuple[StatusView, str]:
    return draw_render(
        replace(
            view,
            label=label,
            started=now_value,
            tokens=0,
            raw=False,
            raw_open=False,
        ),
        now_value,
    )


def progress_render(view: StatusView, label: str, count: int) -> StatusView:
    return replace(view, label=label, tokens=view.tokens + count)


def paragraph_progress_render(view: StatusView, done: int, total: int) -> StatusView:
    return replace(view, paragraphs_done=done, paragraphs_total=total)


def raw_begin_render(view: StatusView) -> tuple[StatusView, str]:
    if view.raw:
        return view, ""

    return (
        replace(view, raw=True, drawn="", prefix="", raw_open=False),
        status_erase_text(view),
    )


def raw_write_render(view: StatusView, text: str) -> StatusView:
    if not text:
        return view

    return replace(view, raw=True, raw_open=not text.endswith("\n"))


def raw_end_render(view: StatusView) -> tuple[StatusView, str]:
    if not view.raw:
        return view, ""

    terminated = "\n" if view.raw_open else ""
    return replace(view, raw=False, drawn="", raw_open=False), terminated


def stop_render(view: StatusView) -> tuple[StatusView, str]:
    if view.raw:
        return raw_end_render(view)

    erased = status_erase_text(view)
    if not erased:
        return view, ""

    if view.prefix:
        return replace(view, drawn=view.prefix), erased + view.prefix

    return replace(view, drawn=""), erased


def interrupt_render(view: StatusView, live: bool) -> tuple[StatusView, str]:
    if view.raw:
        return raw_end_render(view)

    erased = status_erase_text(view)
    had_drawn = bool(view.drawn)
    view = replace(view, drawn="")
    if not view.prefix:
        return view, erased

    if live and had_drawn:
        return replace(view, prefix=""), erased

    return replace(view, prefix=""), erased + "\n"


def finish_render(view: StatusView, text: str) -> tuple[StatusView, str]:
    separator = "\n" if view.raw and view.raw_open else ""
    erased = status_erase_text(view)
    prefix = view.prefix if erased else ""
    return (
        replace(view, raw=False, raw_open=False, prefix="", drawn=""),
        separator + erased + prefix + text + "\n",
    )


def stream_write(stream: TextIO, text: str) -> IO[None]:
    def thunk() -> None:
        stream.write(text)
        stream.flush()

    return IO(thunk)


TICK_SECONDS: Final = 0.1


@final
@dataclass(frozen=True, eq=False, slots=True)
class StatusLine:
    stream: TextIO
    live: bool
    monotonic: Callable[[], float] = time.monotonic
    view: Reference[StatusView] = field(
        default_factory=partial(Reference[StatusView], StatusView())
    )
    lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    halt: threading.Event = field(
        default_factory=threading.Event, repr=False, compare=False
    )
    worker: Reference[tuple[threading.Thread, ...]] = field(
        default_factory=partial(Reference[tuple[threading.Thread, ...]], ()),
        repr=False,
        compare=False,
    )

    def write(self, text: str) -> IO[None]:
        return stream_write(self.stream, text)

    def write_rendered(self, text: str) -> IO[None]:
        return io_when_unit(bool(text), self.write(text))

    def write_partial(self, text: str) -> IO[None]:
        def updated(view: StatusView) -> StatusView:
            return replace(view, prefix=view.prefix + text)

        return io_atomic(
            self.lock,
            io_and_then(modify_reference(self.view, updated), self.write(text)),
        )

    def begin_raw_action(self) -> IO[None]:
        return io_bind(
            modify_reference_with(self.view, raw_begin_render),
            self.write_rendered,
        )

    def begin_raw(self) -> IO[None]:
        return io_atomic(self.lock, self.begin_raw_action())

    def write_raw_action(self, text: str) -> IO[None]:
        def written(view: StatusView) -> StatusView:
            return raw_write_render(view, text)

        return io_and_then(modify_reference(self.view, written), self.write(text))

    def write_raw(self, text: str) -> IO[None]:
        return io_atomic(self.lock, self.write_raw_action(text))

    def end_raw_action(self) -> IO[None]:
        return io_bind(
            modify_reference_with(self.view, raw_end_render),
            self.write_rendered,
        )

    def end_raw(self) -> IO[None]:
        return io_atomic(self.lock, self.end_raw_action())

    def start(self, label: str) -> IO[None]:
        def render(view: StatusView) -> tuple[StatusView, str]:
            return start_render(view, label, self.monotonic())

        def spawn_ticker_thread(_: None) -> IO[None]:
            thread = threading.Thread(
                target=repeat_until(self.tick_action(), self.halt, TICK_SECONDS),
                daemon=True,
            )

            def boot(_: tuple[threading.Thread, ...]) -> IO[None]:
                def thunk() -> None:
                    self.halt.clear()
                    thread.start()

                return IO(thunk)

            return io_bind(write_reference(self.worker, (thread,)), boot)

        drawn = io_atomic(
            self.lock,
            io_bind(modify_reference_with(self.view, render), self.write_rendered),
        )
        return io_when_unit(self.live, io_and_then(drawn, spawn_ticker_thread(None)))

    def progress(self, label: str, count: int = 1) -> IO[None]:
        return self.update_view(partial(progress_render, label=label, count=count))

    def paragraph_progress(self, done: int, total: int) -> IO[None]:
        return self.update_view(
            partial(paragraph_progress_render, done=done, total=total)
        )

    def update_view(self, render_view: Callable[[StatusView], StatusView]) -> IO[None]:
        return io_when_unit(
            self.live,
            io_atomic(
                self.lock,
                io_and_then(modify_reference(self.view, render_view), io_pure(None)),
            ),
        )

    def stop_worker(self) -> IO[None]:
        def join_if_running(threads: tuple[threading.Thread, ...]) -> IO[None]:
            def thunk() -> None:
                match threads:
                    case (worker,):
                        self.halt.set()
                        if worker.is_alive():
                            worker.join(timeout=1.0)

                    case _:
                        return

            return IO(thunk)

        return io_bind(read_reference(self.worker), join_if_running)

    def stop_action(self) -> IO[None]:
        return io_bind(
            modify_reference_with(self.view, stop_render),
            self.write_rendered,
        )

    def stop(self) -> IO[None]:
        return io_and_then(
            self.stop_worker(),
            io_atomic(self.lock, self.stop_action()),
        )

    def interrupt_action(self) -> IO[None]:
        def interrupted(view: StatusView) -> tuple[StatusView, str]:
            return interrupt_render(view, self.live)

        return io_bind(
            modify_reference_with(self.view, interrupted),
            self.write_rendered,
        )

    def interrupt(self) -> IO[None]:
        return io_and_then(
            self.stop_worker(),
            io_atomic(self.lock, self.interrupt_action()),
        )

    def finish_action(self, text: str) -> IO[None]:
        def finished(view: StatusView) -> tuple[StatusView, str]:
            return finish_render(view, text)

        return io_bind(
            modify_reference_with(self.view, finished),
            self.write_rendered,
        )

    def finish(self, text: str) -> IO[None]:
        return io_and_then(
            self.stop_worker(),
            io_atomic(self.lock, self.finish_action(text)),
        )

    def tick_action(self) -> IO[None]:
        def redraw(view: StatusView) -> tuple[StatusView, IO[None]]:
            if view.raw:
                return view, io_pure(None)

            updated, text = draw_render(view, self.monotonic())
            return updated, self.write(text)

        return io_atomic(self.lock, io_join(modify_reference_with(self.view, redraw)))


@final
@dataclass(frozen=True, slots=True)
class LogEvent:
    text: str
    verbose_only: bool
    raw: bool
    rows: int


def terminal_size() -> IO[tuple[int, int]]:
    def probe() -> tuple[int, int]:
        try:
            size = os.get_terminal_size(sys.stderr.fileno())
        except OSError, ValueError, AttributeError:
            size = shutil.get_terminal_size()

        # probing can report zero rows or columns for closed or redirected
        # descriptors, but rendering requires a positive size
        columns = size.columns if size.columns > 0 else 80
        lines = size.lines if size.lines > 0 else 24
        return columns, lines

    return IO(probe)


def terminal_columns(size: tuple[int, int]) -> int:
    return size[0]


def display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        for char in text
        if not unicodedata.combining(char)
    )


def row_count(text: str, width: int) -> int:
    columns = max(width, 1)
    segments = text.split("\n")
    wrapped = sum(
        max(1, -(-display_width(segment) // columns)) for segment in segments[:-1]
    )
    tail = segments[-1]
    return wrapped + (-(-display_width(tail) // columns) if tail else 0)


def event_visible(event: LogEvent, verbose: bool) -> bool:
    return verbose if event.verbose_only else True


def event_line(event: LogEvent) -> str:
    if event.raw:
        return event.text if event.text.endswith("\n") else event.text + "\n"

    return event.text + "\n"


def replay_text(events: tuple[LogEvent, ...], pending: str, verbose: bool) -> str:
    return "".join(
        (
            *(event_line(event) for event in events if event_visible(event, verbose)),
            pending if verbose and pending else "",
        )
    )


def replay_rows(
    events: tuple[LogEvent, ...], pending: str, verbose: bool, width: int
) -> int:
    return sum(
        (
            sum(event.rows for event in events if event_visible(event, verbose)),
            row_count(pending, width) if verbose and pending else 0,
        )
    )


def erase_rows_render(rows: int, height: int) -> str:
    if rows < 0:
        return ""

    count = min(rows, max(height - 1, 0))
    up = f"\x1b[{count}A" if count > 0 else ""
    return up + "\x1b[J"


def toggle_verbose(console: Console) -> IO[bool]:
    def flipped(verbose: bool) -> bool:
        return not verbose

    def replayed(flipped_value: bool) -> IO[bool]:
        def constant(_: None) -> bool:
            return flipped_value

        return io_map(console.replay(), constant)

    return io_bind(modify_reference(console.verbose, flipped), replayed)


@final
@dataclass(frozen=True, slots=True)
class Console:
    stream: TextIO
    status: StatusLine
    verbose: Reference[bool] = field(default_factory=partial(Reference[bool], False))
    events: Reference[ConsList[LogEvent]] = field(
        default_factory=partial(Reference[ConsList[LogEvent]], ())
    )
    pending_raw: Reference[str] = field(default_factory=partial(Reference[str], ""))
    displayed_rows: Reference[int] = field(default_factory=partial(Reference[int], 0))
    term_size: Callable[[], IO[tuple[int, int]]] = terminal_size

    def record(self, text: str, verbose_only: bool, raw: bool) -> IO[None]:
        def tracked(
            width: int,
        ) -> Callable[[ConsList[LogEvent]], tuple[ConsList[LogEvent], IO[None]]]:
            def step(
                events: ConsList[LogEvent],
            ) -> tuple[ConsList[LogEvent], IO[None]]:
                event = LogEvent(
                    text=text,
                    verbose_only=verbose_only,
                    raw=raw,
                    rows=row_count(text, width),
                )

                def counted(verbose: bool) -> IO[None]:
                    if raw or (verbose_only and not verbose):
                        return io_pure(None)

                    def increased(rows: int) -> int:
                        return rows + event.rows

                    return io_and_then(
                        modify_reference(self.displayed_rows, increased),
                        io_pure(None),
                    )

                return (Cons(event, events),), io_bind(
                    read_reference(self.verbose), counted
                )

            return step

        def recorded(width: int) -> IO[None]:
            return io_join(modify_reference_with(self.events, tracked(width)))

        return io_bind(io_map(self.term_size(), terminal_columns), recorded)

    def commit_pending_raw(self) -> IO[None]:
        def sealed(pending: str) -> IO[None]:
            if not pending:
                return io_pure(None)

            return io_and_then(
                write_reference(self.pending_raw, ""),
                self.record(pending, verbose_only=True, raw=True),
            )

        return io_bind(read_reference(self.pending_raw), sealed)

    def log(self, message: str) -> IO[None]:
        return self._log_line(message, verbose_only=False)

    def log_verbose(self, message: str) -> IO[None]:
        return self._log_line(message, verbose_only=True)

    def _log_line(self, message: str, verbose_only: bool) -> IO[None]:
        def act(verbose: bool) -> IO[None]:
            shown = not verbose_only or verbose

            def erase(view: StatusView) -> tuple[StatusView, str]:
                return interrupt_render(view, self.status.live)

            def logged(erase_text: str) -> IO[None]:
                return io_and_then(
                    io_when_unit(
                        shown and bool(erase_text), self.status.write(erase_text)
                    ),
                    io_and_then(
                        self.commit_pending_raw(),
                        io_and_then(
                            io_when_unit(shown, self.status.write(message + "\n")),
                            self.record(message, verbose_only, raw=False),
                        ),
                    ),
                )

            return io_and_then(
                io_when_unit(shown, self.status.stop_worker()),
                io_atomic(
                    self.status.lock,
                    io_bind(modify_reference_with(self.status.view, erase), logged),
                ),
            )

        return io_bind(read_reference(self.verbose), act)

    def stream_reasoning(self, text: str) -> IO[None]:
        def act(verbose: bool) -> IO[None]:
            def extended(previous: str) -> IO[None]:
                pending = previous + text

                def displayed(_: None) -> IO[None]:
                    if not verbose:
                        return io_pure(None)

                    def counted(width: int) -> IO[None]:
                        def grown(rows: int) -> int:
                            return (
                                rows
                                + row_count(pending, width)
                                - row_count(previous, width)
                            )

                        return io_and_then(
                            modify_reference(self.displayed_rows, grown),
                            io_pure(None),
                        )

                    def rendered(width: int) -> IO[None]:
                        return io_and_then(
                            io_and_then(
                                self.status.begin_raw_action(),
                                self.status.write_raw_action(text),
                            ),
                            counted(width),
                        )

                    return io_bind(io_map(self.term_size(), terminal_columns), rendered)

                return io_and_then(
                    write_reference(self.pending_raw, pending),
                    displayed(None),
                )

            return io_bind(read_reference(self.pending_raw), extended)

        return io_atomic(self.status.lock, io_bind(read_reference(self.verbose), act))

    def end_raw(self) -> IO[None]:
        return io_atomic(
            self.status.lock,
            io_and_then(self.status.end_raw_action(), self.commit_pending_raw()),
        )

    def replay(self) -> IO[None]:
        def snapshot() -> IO[
            tuple[
                tuple[bool, tuple[tuple[LogEvent, ...], str]],
                tuple[int, StatusView],
            ]
        ]:
            def ordered(events: ConsList[LogEvent]) -> tuple[LogEvent, ...]:
                return cons_to_tuple(events)

            return io_pair(
                io_pair(
                    read_reference(self.verbose),
                    io_pair(
                        io_map(read_reference(self.events), ordered),
                        read_reference(self.pending_raw),
                    ),
                ),
                io_pair(
                    read_reference(self.displayed_rows),
                    read_reference(self.status.view),
                ),
            )

        def render(
            inputs: tuple[
                tuple[bool, tuple[tuple[LogEvent, ...], str]],
                tuple[int, StatusView],
            ],
            size: tuple[int, int],
        ) -> IO[None]:
            (verbose, (events, pending)), (shown_rows, view) = inputs
            width, height = size
            inside = view.raw and view.raw_open
            erase = status_erase_text(view) + (
                "\r" + erase_rows_render(shown_rows - 1, height)
                if inside
                else erase_rows_render(shown_rows, height)
                if shown_rows > 0
                else ""
            )
            text = replay_text(events, pending, verbose)

            def written(_: None) -> IO[None]:
                shown_pending = verbose and bool(pending)

                def reset(current: StatusView) -> StatusView:
                    return replace(
                        current,
                        drawn="",
                        raw=shown_pending,
                        raw_open=shown_pending and not pending.endswith("\n"),
                        prefix="" if shown_pending else current.prefix,
                    )

                rows = replay_rows(events, pending, verbose, width)
                return io_and_then(
                    write_reference(self.displayed_rows, rows),
                    io_and_then(
                        modify_reference(self.status.view, reset), io_pure(None)
                    ),
                )

            return io_and_then(
                io_when_unit(bool(erase or text), self.status.write(erase + text)),
                written(None),
            )

        def act() -> IO[None]:
            def sized(
                inputs: tuple[
                    tuple[bool, tuple[tuple[LogEvent, ...], str]],
                    tuple[int, StatusView],
                ],
            ) -> IO[None]:
                def rendered(size: tuple[int, int]) -> IO[None]:
                    return render(inputs, size)

                return io_bind(self.term_size(), rendered)

            return io_atomic(self.status.lock, io_bind(snapshot(), sized))

        return io_when_unit(self.status.live, act())

    def write_partial(self, text: str) -> IO[None]:
        return self.status.write_partial(text)

    def start(self, label: str) -> IO[None]:
        return self.status.start(label)

    def progress(self, label: str, count: int = 1) -> IO[None]:
        return self.status.progress(label, count)

    def paragraph_progress(self, done: int, total: int) -> IO[None]:
        return self.status.paragraph_progress(done, total)

    def stop(self) -> IO[None]:
        return self.status.stop()

    def interrupt(self) -> IO[None]:
        return self.status.interrupt()

    def finish(self, text: str) -> IO[None]:
        def render(view: StatusView) -> tuple[StatusView, IO[None]]:
            prefix = view.prefix
            updated, line = finish_render(view, text)
            return updated, io_and_then(
                self.status.write(line),
                self.record(prefix + text, verbose_only=False, raw=False),
            )

        return io_and_then(
            self.status.stop_worker(),
            io_atomic(
                self.status.lock,
                io_join(modify_reference_with(self.status.view, render)),
            ),
        )
