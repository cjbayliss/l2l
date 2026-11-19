# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import contextlib
import os
import select
import sys
import termios
import threading
import tty
from dataclasses import dataclass, field
from typing import Final, final
lazy from collections.abc import Callable

from l2l.monads import (
    IO,
    Err,
    Ok,
    Reference,
    Result,
    io_and_then,
    io_bind,
    io_map,
    io_pure,
    modify_reference_with,
    new_reference,
    read_reference,
    repeat_until,
    write_reference,
)
lazy from l2l.console import Console

POLL_SECONDS: Final = 0.1


type TermiosAttr = int | list[int | bytes]
type TermiosState = tuple[TermiosAttr, ...]


@final
@dataclass(frozen=True, slots=True)
class TtyUnavailable:
    # No usable TTY (no /dev/tty, stdin not a terminal, termios failure) — the
    # listener is skipped entirely instead of guessing at a descriptor.
    pass


def new_listener_thread_reference() -> IO[Reference[tuple[threading.Thread, ...]]]:
    return new_reference(())


def is_toggle_key(data: bytes) -> bool:
    return data == b"\t"


def open_tty() -> IO[Result[int, TtyUnavailable]]:
    def from_tty_device() -> Result[int, TtyUnavailable]:
        try:
            return Ok(os.open("/dev/tty", os.O_RDONLY))
        except OSError:
            return Err(TtyUnavailable())

    def from_stdin() -> Result[int, TtyUnavailable]:
        try:
            file_descriptor = sys.stdin.fileno()
        except AttributeError, OSError, ValueError:
            return Err(TtyUnavailable())

        return (
            Ok(file_descriptor) if os.isatty(file_descriptor) else Err(TtyUnavailable())
        )

    def thunk() -> Result[int, TtyUnavailable]:
        match from_tty_device():
            case Ok(file_descriptor):
                return Ok(file_descriptor)

            case _:
                return from_stdin()

    return IO(thunk)


def tty_attributes(file_descriptor: int) -> IO[Result[TermiosState, TtyUnavailable]]:
    def thunk() -> Result[TermiosState, TtyUnavailable]:
        try:
            return Ok(tuple(termios.tcgetattr(file_descriptor)))
        except OSError, termios.error:
            return Err(TtyUnavailable())

    return IO(thunk)


@final
@dataclass(frozen=True, slots=True)
class CbreakEntered:
    pass


@final
@dataclass(frozen=True, slots=True)
class CbreakNotEntered:
    pass


type CbreakOutcome = CbreakEntered | CbreakNotEntered


def enter_cbreak(file_descriptor: int) -> IO[CbreakOutcome]:
    def thunk() -> CbreakOutcome:
        try:
            tty.setcbreak(file_descriptor)
        except OSError, termios.error:
            # Not entering cbreak mode only disables the live tab listener; the
            # run itself (often piped or on a plain terminal) must carry on, so
            # the failure is an explicit outcome rather than an error.
            return CbreakNotEntered()

        return CbreakEntered()

    return IO(thunk)


def no_op() -> None:
    return None


@final
@dataclass(frozen=True, slots=True)
class TabListener:
    file_descriptor: int
    saved: TermiosState
    toggle: Callable[[], None]
    thread: Reference[tuple[threading.Thread, ...]] = field(
        repr=False,
        compare=False,
    )
    restored: Reference[bool] = field(
        repr=False,
        compare=False,
    )
    halt: threading.Event = field(
        default_factory=threading.Event, repr=False, compare=False
    )

    def listen_action(self) -> IO[None]:
        def thunk() -> None:
            try:
                ready, _, _ = select.select(
                    [self.file_descriptor], [], [], POLL_SECONDS
                )
                if ready and is_toggle_key(os.read(self.file_descriptor, 1)):
                    self.toggle()
            except OSError, termios.error:
                # A dead input stream ends the listener thread instead of
                # crashing it; the toggle state stays as it was.
                self.halt.set()

        return IO(thunk)

    def start(self) -> IO[None]:
        thread = threading.Thread(
            target=repeat_until(self.listen_action(), self.halt, POLL_SECONDS),
            daemon=True,
        )

        def boot(_: tuple[threading.Thread, ...]) -> IO[None]:
            def thunk() -> None:
                self.halt.clear()
                thread.start()

            return IO(thunk)

        return io_bind(write_reference(self.thread, (thread,)), boot)

    def restore(self) -> IO[None]:
        def claim(restored: bool) -> tuple[bool, bool]:
            return True, not restored

        def apply(should_restore: bool) -> IO[None]:
            def thunk() -> None:
                if should_restore:
                    # Restore is teardown: a failing terminal reset must not
                    # crash the caller after the run already finished.
                    with contextlib.suppress(OSError, termios.error):
                        termios.tcsetattr(
                            self.file_descriptor, termios.TCSADRAIN, list(self.saved)
                        )

            return IO(thunk)

        return io_bind(modify_reference_with(self.restored, claim), apply)

    def stop(self) -> IO[None]:
        def halt_worker(threads: tuple[threading.Thread, ...]) -> IO[None]:
            def thunk() -> None:
                self.halt.set()
                match threads:
                    case (worker,):
                        if worker.is_alive():
                            worker.join(timeout=1.0)

                    case _:
                        return

            return IO(thunk)

        return io_and_then(
            io_bind(read_reference(self.thread), halt_worker), self.restore()
        )


def start_tab_listener(console: Console, toggle: Callable[[], None]) -> IO[IO[None]]:
    if not console.status.live:
        return io_pure(IO(no_op))

    def attach(
        file_descriptor: int,
        thread: Reference[tuple[threading.Thread, ...]],
    ) -> IO[IO[None]]:
        def with_attributes(
            attributes: Result[TermiosState, TtyUnavailable],
        ) -> IO[IO[None]]:
            match attributes:
                case Err(_):
                    return io_pure(IO(no_op))

                case Ok(saved):
                    return with_cbreak(file_descriptor, saved, thread)

        return io_bind(tty_attributes(file_descriptor), with_attributes)

    def with_cbreak(
        file_descriptor: int,
        saved: TermiosState,
        thread: Reference[tuple[threading.Thread, ...]],
    ) -> IO[IO[None]]:
        def with_entered(entered: CbreakOutcome) -> IO[IO[None]]:
            match entered:
                case CbreakNotEntered():
                    return io_pure(IO(no_op))

                case CbreakEntered():
                    return with_restored_reference(file_descriptor, saved, thread)

        return io_bind(enter_cbreak(file_descriptor), with_entered)

    def with_restored_reference(
        file_descriptor: int,
        saved: TermiosState,
        thread: Reference[tuple[threading.Thread, ...]],
    ) -> IO[IO[None]]:
        def with_restored(restored: Reference[bool]) -> IO[IO[None]]:
            listener = TabListener(
                file_descriptor=file_descriptor,
                saved=saved,
                toggle=toggle,
                thread=thread,
                restored=restored,
            )

            def stop_after_start(_: None) -> IO[None]:
                return listener.stop()

            return io_map(listener.start(), stop_after_start)

        return io_bind(new_reference(False), with_restored)

    def with_tty(opened: Result[int, TtyUnavailable]) -> IO[IO[None]]:
        match opened:
            case Err(_):
                return io_pure(IO(no_op))

            case Ok(file_descriptor):

                def with_thread(
                    thread: Reference[tuple[threading.Thread, ...]],
                ) -> IO[IO[None]]:
                    return attach(file_descriptor, thread)

                return io_bind(new_listener_thread_reference(), with_thread)

    return io_bind(open_tty(), with_tty)
