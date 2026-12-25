# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Final, Protocol, TextIO, final

from l2l.errors import (
    FileError,
    TranslationError,
    fail_config,
    fail_file_error,
    fail_filter,
)
from l2l.json_values import (
    JsonObject,
    JsonValue,
    is_json_object,
    is_json_value,
)
from l2l.monads import (
    IO,
    Err,
    Ok,
    Result,
    io_and_then,
    io_bind,
    io_result,
)
from l2l.text import cache_path

Clock = Callable[[], float]
Sleep = Callable[[float], IO[None]]


def now(clock: Clock) -> IO[float]:
    return IO(clock)


def time_sleep(seconds: float) -> IO[None]:
    return IO(lambda: time.sleep(seconds))


def read_stdin(stream: TextIO) -> IO[str]:
    return IO(stream.read)


def write_stdout(stream: TextIO, content: str) -> IO[None]:
    def thunk() -> None:
        stream.write(content)
        if not content.endswith("\n"):
            stream.write("\n")

    return IO(thunk)


def path_exists(path: str) -> IO[bool]:
    return IO(partial(os.path.exists, path))


def path_is_directory(path: str) -> IO[bool]:
    return IO(partial(os.path.isdir, path))


def current_working_directory() -> IO[str]:
    return IO(os.getcwd)


class TtyStream(Protocol):
    def isatty(self) -> bool: ...


def stream_isatty(stream: TtyStream) -> IO[bool]:
    def thunk() -> bool:
        try:
            return bool(stream.isatty())
        except AttributeError, OSError, ValueError:
            # streams that cannot report TTY status (closed or wrapped) are
            # treated as non-interactive
            return False

    return IO(thunk)


def user_config_path(environment: Mapping[str, str]) -> IO[str]:
    def thunk() -> str:
        return os.path.join(
            environment.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
            "l2l",
            "config.toml",
        )

    return IO(thunk)


def user_state_glossary_path(environment: Mapping[str, str]) -> IO[str]:
    def thunk() -> str:
        return os.path.join(
            environment.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
            "l2l",
            "glossary.json",
        )

    return IO(thunk)


def ensure_parent_directory(path: str) -> IO[Result[None, TranslationError]]:
    def thunk() -> Result[None, TranslationError]:
        parent = os.path.dirname(path)
        if not parent:
            return Ok(None)

        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as error:
            return fail_file_error(parent, "create parent directory of", str(error))

        return Ok(None)

    return IO(thunk)


def resolve_cache_directory(environment: Mapping[str, str]) -> IO[str]:
    def thunk() -> str:
        directory = os.path.join(
            environment.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
            "l2l",
        )
        os.makedirs(directory, exist_ok=True)
        return directory

    return IO(thunk)


def load_toml(path: str, description: str) -> IO[Result[JsonObject, TranslationError]]:
    def thunk() -> Result[JsonObject, TranslationError]:
        try:
            with open(path, "rb") as handle:
                loaded = tomllib.load(handle)
        except OSError as error:
            return fail_file_error(path, "read " + description, str(error))
        except tomllib.TOMLDecodeError as error:
            return fail_config(f"cannot parse {description} {path}: {error}")

        if not is_json_object(loaded):
            return fail_config(f"{description} {path} must contain only JSON values")

        return Ok(loaded)

    return IO(thunk)


def load_glossary_json(path: str) -> IO[Result[JsonValue, TranslationError]]:
    def thunk() -> Result[JsonValue, TranslationError]:
        try:
            with open(path, encoding="utf-8") as handle:
                content = handle.read()
        except FileNotFoundError:
            # Glossary files are written by l2l itself, so a file that is
            # missing or blank is a glossary that has not been written yet.
            return Ok([])
        except OSError as error:
            return fail_file_error(path, "read glossary file", str(error))

        if not content.strip():
            return Ok([])

        try:
            loaded = json.loads(content)
        except json.JSONDecodeError as error:
            return fail_config(f"cannot parse glossary file {path}: {error}")

        if not is_json_value(loaded):
            return fail_config(f"glossary file {path} must contain only JSON values")

        return Ok(loaded)

    return IO(thunk)


def read_text_file(path: str, description: str) -> IO[Result[str, TranslationError]]:
    def thunk() -> Result[str, TranslationError]:
        try:
            with open(path, encoding="utf-8") as handle:
                return Ok(handle.read())
        except OSError as error:
            return fail_file_error(path, "read " + description, str(error))

    return IO(thunk)


FILTER_SCRIPT_TIMEOUT_SECONDS: Final = 120.0


def run_filter_script(
    command: tuple[str, ...], text: str
) -> IO[Result[str, TranslationError]]:
    def thunk() -> Result[str, TranslationError]:
        rendered_command = shlex.join(command)
        try:
            # The [filter] setting explicitly authorizes this command execution.
            completed = subprocess.run(  # noqa: S603
                command,
                input=text,
                capture_output=True,
                encoding="utf-8",
                timeout=FILTER_SCRIPT_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return fail_filter(
                f"script {rendered_command!r} timed out after "
                f"{FILTER_SCRIPT_TIMEOUT_SECONDS:g} seconds"
            )
        except FileNotFoundError:
            return fail_filter(f"script command not found: {command[0]!r}")
        except UnicodeError as error:
            return fail_filter(
                f"script {rendered_command!r} did not produce valid UTF-8: {error}"
            )
        except OSError as error:
            return fail_filter(f"could not run script {rendered_command!r}: {error}")

        if completed.returncode != 0:
            stderr = completed.stderr.strip() or "no stderr output"
            return fail_filter(
                f"script {rendered_command!r} exited with status "
                f"{completed.returncode}; stderr: {stderr}"
            )

        return Ok(completed.stdout)

    return IO(thunk)


@final
@dataclass(frozen=True, slots=True)
class CacheMiss:
    # An ordinary, expected miss is a normal outcome, not a failure and not a
    # fabricated hit; the caller decides to recompute.
    pass


def cache_read(cache_directory: str, key: str) -> IO[Result[str, CacheMiss]]:
    def thunk() -> Result[str, CacheMiss]:
        try:
            with open(cache_path(cache_directory, key), encoding="utf-8") as handle:
                return Ok(handle.read())
        except OSError:
            # An unreadable entry is treated as a miss: the cache is
            # disposable and translation recomputes either way.
            return Err(CacheMiss())

    return IO(thunk)


CACHE_TEMPORARY_SUFFIX: Final = ".txt.tmp"


def write_file_atomically(
    final_path: str, content: str, temporary_suffix: str
) -> IO[bool]:
    def thunk() -> bool:
        directory = os.path.dirname(final_path) or "."
        temporary_prefix = os.path.basename(final_path) + "."
        try:
            descriptor, temporary_path = tempfile.mkstemp(
                dir=directory, prefix=temporary_prefix, suffix=temporary_suffix
            )
        except OSError:
            return False

        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)

            os.replace(temporary_path, final_path)
        except OSError:
            with contextlib.suppress(OSError):
                os.remove(temporary_path)

            return False

        return True

    return IO(thunk)


def cache_write(cache_directory: str, key: str, value: str) -> IO[bool]:
    return write_file_atomically(
        cache_path(cache_directory, key), value, CACHE_TEMPORARY_SUFFIX
    )


def log_stamp(now_value: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_value))


def _no_append(_content: str) -> None:
    return None


def _no_close() -> None:
    return None


@final
@dataclass(frozen=True, slots=True)
class RunLog:
    path: str
    clock: Clock
    append: Callable[[str], None] = _no_append
    close: Callable[[], None] = _no_close


def run_log_path(cache_directory: str, now_value: float, process_id_value: int) -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now_value))
    return os.path.join(
        cache_directory,
        "logs",
        f"{timestamp}-{process_id_value}.log",
    )


def open_run_log(cache_directory: str, clock: Clock) -> IO[RunLog]:
    def thunk() -> RunLog:
        path = run_log_path(cache_directory, clock(), os.getpid())
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # The handle deliberately outlives this function: append writes into it
        # until close_run_log closes it, so a with-statement cannot express the
        # lifetime.
        handle = open(path, "a", encoding="utf-8")  # noqa: SIM115

        # The run log is best-effort diagnostics: a failed write must never
        # abort the translation it only observes.
        def append(content: str) -> None:
            with contextlib.suppress(OSError, ValueError):
                handle.write(content)

        def close() -> None:
            with contextlib.suppress(OSError):
                handle.close()

        return RunLog(path=path, clock=clock, append=append, close=close)

    return IO(thunk)


def disabled_run_log(clock: Clock) -> RunLog:
    return RunLog("", clock)


def close_run_log(log: RunLog) -> IO[None]:
    def thunk() -> None:
        log.close()

    return IO(thunk)


def run_log_write(log: RunLog, content: str) -> IO[None]:
    def thunk() -> None:
        log.append(content)

    return IO(thunk)


def log_entry(log: RunLog, label: str, body: str) -> IO[None]:
    def stamped(now_value: float) -> IO[None]:
        return run_log_write(log, f"== {log_stamp(now_value)} {label}\n{body}\n\n")

    return io_bind(now(log.clock), stamped)


def log_request(
    log: RunLog, payload: Mapping[str, JsonValue], label: str = "REQUEST"
) -> IO[None]:
    return log_entry(log, label, json.dumps(payload, indent=2, ensure_ascii=False))


def log_error(log: RunLog, detail: str) -> IO[None]:
    return log_entry(log, "ERROR", detail)


def cache_entry_paths(
    cache_directory: str,
) -> IO[Result[tuple[str, ...], TranslationError]]:
    def thunk() -> Result[tuple[str, ...], TranslationError]:
        try:
            entries = tuple(os.scandir(cache_directory))
        except FileNotFoundError:
            return Ok(())
        except OSError as error:
            return fail_file_error(cache_directory, "list entries in", str(error))

        return Ok(
            tuple(
                entry.path
                for entry in entries
                if entry.is_file()
                and (entry.name.endswith(".txt") or entry.name.endswith(".txt.tmp"))
            )
        )

    return IO(thunk)


def run_log_paths(
    cache_directory: str,
) -> IO[Result[tuple[str, ...], TranslationError]]:
    logs_directory = os.path.join(cache_directory, "logs")

    def thunk() -> Result[tuple[str, ...], TranslationError]:
        try:
            entries = tuple(os.scandir(logs_directory))
        except FileNotFoundError:
            return Ok(())
        except OSError as error:
            return fail_file_error(logs_directory, "list entries in", str(error))

        return Ok(
            tuple(
                entry.path
                for entry in entries
                if entry.is_file() and entry.name.endswith(".log")
            )
        )

    return IO(thunk)


SECONDS_PER_DAY: Final = 86400.0


@final
@dataclass(frozen=True, slots=True)
class FileDisappeared:
    # A vanished file is not an error — there is nothing left to remove.
    pass


@final
@dataclass(frozen=True, slots=True)
class FileAgeProblem:
    # A real age-reading error must surface instead of masquerading as a
    # disappeared file.
    error: TranslationError


type FileAgeFailure = FileDisappeared | FileAgeProblem


def count_removed_file(
    count: int, removal: Result[bool, TranslationError]
) -> Result[int, TranslationError]:
    match removal:
        case Err(error):
            return Err(error)

        case Ok(was_removed):
            return Ok(count + (1 if was_removed else 0))


def remove_file_if_older(
    path: str, now_value: float, horizon: float
) -> IO[Result[bool, TranslationError]]:
    def decide(
        aged: Result[float, FileAgeFailure],
    ) -> IO[Result[bool, TranslationError]]:
        match aged:
            case Ok(age):
                return io_result(Ok(False)) if age <= horizon else remove_file(path)

            case Err(failure):
                match failure:
                    case FileDisappeared():
                        return io_result(Ok(False))

                    case FileAgeProblem(error):
                        return io_result(Err(error))

    return io_bind(file_age(path, now_value), decide)


def file_age(path: str, now_value: float) -> IO[Result[float, FileAgeFailure]]:
    def thunk() -> Result[float, FileAgeFailure]:
        try:
            return Ok(max(now_value - os.path.getmtime(path), 0.0))
        except FileNotFoundError:
            return Err(FileDisappeared())
        except OSError as error:
            return Err(FileAgeProblem(FileError(path, "read the age of", str(error))))

    return IO(thunk)


def remove_file(path: str) -> IO[Result[bool, TranslationError]]:
    def thunk() -> Result[bool, TranslationError]:
        try:
            os.remove(path)
            return Ok(True)
        except FileNotFoundError:
            return Ok(False)
        except OSError as error:
            return fail_file_error(path, "remove", str(error))

    return IO(thunk)


def ensure_directory(path: str) -> IO[None]:
    def thunk() -> None:
        os.makedirs(path, exist_ok=True)

    return IO(thunk)


def write_text_file(
    path: str, content: str, description: str
) -> IO[Result[None, TranslationError]]:
    def thunk() -> Result[None, TranslationError]:
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(content)
        except OSError as error:
            return fail_file_error(path, "write " + description, str(error))

        return Ok(None)

    return IO(thunk)


def write_glossary_file(path: str, content: str) -> IO[Result[None, TranslationError]]:
    return io_and_then(
        ensure_parent_directory(path),
        write_text_file(path, content, "glossary file"),
    )


def append_text_file(
    path: str, content: str, description: str
) -> IO[Result[None, TranslationError]]:
    def thunk() -> Result[None, TranslationError]:
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(content)
        except OSError as error:
            return fail_file_error(path, "append to " + description, str(error))

        return Ok(None)

    return IO(thunk)


def replace_file(source: str, target: str) -> IO[bool]:
    def thunk() -> bool:
        try:
            os.replace(source, target)
        except OSError:
            return False
        else:
            return True

    return IO(thunk)


def copy_file(source: str, target: str) -> IO[bool]:
    def thunk() -> bool:
        try:
            shutil.copyfile(source, target)
        except OSError:
            return False
        else:
            return True

    return IO(thunk)


def entry_paths(directory: str) -> IO[tuple[str, ...]]:
    def thunk() -> tuple[str, ...]:
        try:
            entries = tuple(os.scandir(directory))
        except FileNotFoundError:
            return ()

        return tuple(entry.path for entry in entries if entry.is_file())

    return IO(thunk)


@final
@dataclass(frozen=True, slots=True)
class ProcessResult:
    returncode: int
    stdout: str
    stderr: str


def run_process(
    command: tuple[str, ...], stdin_text: str, working_directory: str
) -> IO[ProcessResult]:
    def thunk() -> ProcessResult:
        # subprocess requires a concrete directory; an empty working
        # directory selects the current one inside the adapter only
        # The command comes from the project's own pass configuration, never
        # from untrusted input, and shell=False is the injection-safe form.
        completed = subprocess.run(  # noqa: S603
            command,
            input=stdin_text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            cwd=working_directory or os.getcwd(),
            check=False,
        )
        return ProcessResult(completed.returncode, completed.stdout, completed.stderr)

    return IO(thunk)
