# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, replace
from functools import partial, reduce
from types import MappingProxyType
from typing import TYPE_CHECKING, TextIO, final, override

from l2l import __version__
from l2l.config import load_setup
from l2l.console import Console, StatusLine, toggle_verbose
from l2l.context import Context, HttpRequest, HttpResponse, OpenHTTP
from l2l.effects import (
    SECONDS_PER_DAY,
    RunLog,
    Sleep,
    cache_entry_paths,
    close_run_log,
    count_removed_file,
    now,
    open_run_log,
    read_stdin,
    remove_file,
    remove_file_if_older,
    resolve_cache_directory,
    run_filter_script,
    run_log_paths,
    stream_isatty,
    time_sleep,
    user_state_glossary_path,
    write_glossary_file,
    write_stdout,
)
from l2l.errors import TranslationError, describe, fail_config, fail_filter
from l2l.filtering import (
    FilterOutcome,
    filter_paragraphs,
    normalized_paragraph,
    removal_counts,
)
from l2l.glossary import (
    entries_to_json_text,
    extraction_user_message,
    glossary_response_format,
    integrate_glossary_reply,
    parse_model_glossary_reply,
)
from l2l.http import chat, curl_open
from l2l.keys import start_tab_listener
from l2l.monads import (
    IO,
    NOTHING,
    Err,
    Ok,
    Reference,
    Result,
    fold_io,
    io_and_then,
    io_bind,
    io_map,
    io_pure,
    io_result,
    io_when_unit,
    maybe_either,
)
from l2l.pipeline import run_pipeline
from l2l.report import plan_report, setup_report, setup_warnings
from l2l.settings import UNSET, Arguments, Setup, Unset, build_settings, value_if_set
from l2l.text import Translated, Usage
lazy from l2l.exit_state import ExitKind, ExitState, exit_code

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


@final
@dataclass(frozen=True, slots=True)
class EarlyExitText(BaseException):
    text: str


@final
class HelpExitAction(argparse.Action):
    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        raise EarlyExitText(parser.format_help())


@final
class VersionExitAction(argparse.Action):
    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        raise EarlyExitText("l2l " + __version__)


def add_arguments(parser: argparse.ArgumentParser, default_glossary: str) -> None:
    parser.add_argument(
        "-c",
        "--config",
        metavar="FILE",
        help="TOML config file defining (default: $XDG_CONFIG_HOME/l2l/config.toml)",
    )
    parser.add_argument(
        "-g",
        "--glossary",
        action="append",
        nargs="?",
        metavar="FILE",
        const=default_glossary,
        default=[],
        help="JSON glossary file with mandatory renderings; repeatable; "
        "later files override earlier entries; generated and updated "
        "entries are written to the first file (default FILE: "
        "$XDG_STATE_HOME/l2l/glossary.json)",
    )
    parser.add_argument(
        "-E",
        "--extract-glossary",
        nargs="?",
        metavar="FILE",
        dest="extract_glossary",
        const=default_glossary,
        help="extract a starting glossary from the stdin text with one "
        "model call, write it to FILE, and exit (default FILE: "
        "$XDG_STATE_HOME/l2l/glossary.json)",
    )
    parser.add_argument(
        "-b",
        "--best-effort",
        action="store_true",
        help="keep the last reply and continue when a unit still fails "
        "validation after all repair attempts (default: fail the run "
        "with exit code 1)",
    )
    parser.add_argument(
        "--no-structured-output",
        action="store_true",
        dest="no_structured_output",
        help="request glossary extraction without the JSON-schema response "
        "format, for endpoints that do not support structured output",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="bypass the translation cache"
    )
    parser.add_argument(
        "--prune-cache",
        metavar="DAYS",
        type=int,
        dest="prune_cache",
        help="delete cache entries older than DAYS days and exit; 0 deletes "
        "every entry",
    )
    parser.add_argument(
        "--prune-logs",
        metavar="DAYS",
        type=int,
        dest="prune_logs",
        help="delete run logs older than DAYS days and exit; 0 deletes every log",
    )
    parser.add_argument(
        "-p",
        "--print-log-path",
        action="store_true",
        dest="print_log_path",
        help="print the run log's path to stderr at startup",
    )
    parser.add_argument(
        "-C",
        "--check-config",
        action="store_true",
        help="print the resolved configuration and exit without translating",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="print the per-pass call plan and exit without calling the endpoint",
    )
    parser.add_argument(
        "-h",
        "--help",
        action=HelpExitAction,
        nargs=0,
        help="show this help message and exit",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="diagnostics (chunks, cache hits, timings) and LLM reasoning "
        "traces to stderr; press Tab while running to toggle them "
        "interactively",
    )
    parser.add_argument(
        "-V",
        "--version",
        action=VersionExitAction,
        nargs=0,
        help="show the version and exit",
    )


def build_parser(default_glossary: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="l2l",
        description="Translate text between any pair of languages on "
        "stdin/stdout using any OpenAI-compatible chat completions endpoint.",
        add_help=False,
        allow_abbrev=False,
    )
    add_arguments(parser, default_glossary)
    return parser


def default_glossary_file(environment: Mapping[str, str]) -> str:
    return user_state_glossary_path(environment).run()


def parse_args(
    arguments: Sequence[str], environment: Mapping[str, str] | None = None
) -> Arguments:
    resolved_environment: Mapping[str, str] = (
        MappingProxyType({}) if environment is None else environment
    )
    parsed = arguments_from_namespace(
        build_parser(default_glossary_file(resolved_environment)).parse_args(arguments)
    )
    return replace(parsed, default_glossary=default_glossary_file(resolved_environment))


def arguments_from_namespace(parsed: argparse.Namespace) -> Arguments:
    def provided[T](value: T | None) -> T | Unset:
        return UNSET if value is None else value

    return Arguments(
        config=provided(parsed.config),
        no_cache=parsed.no_cache,
        verbose=parsed.verbose,
        print_log_path=parsed.print_log_path,
        check_config=parsed.check_config,
        dry_run=parsed.dry_run,
        prune_cache=provided(parsed.prune_cache),
        prune_logs=provided(parsed.prune_logs),
        best_effort=parsed.best_effort,
        glossary=tuple(parsed.glossary),
        extract_glossary=provided(parsed.extract_glossary),
        no_structured_output=parsed.no_structured_output,
    )


type ParsedArguments = Result[Arguments | EarlyExitText, TranslationError]


def exit_successfully_after_writing(_: None) -> ExitState:
    return ExitState(ExitKind.SUCCESS)


def announce_nothing() -> IO[None]:
    return io_pure(None)


def active_mode_flags(parsed: Arguments) -> tuple[str, ...]:
    return tuple(
        flag_name
        for flag_name, is_active in (
            ("--check-config", parsed.check_config),
            ("--prune-cache", not isinstance(parsed.prune_cache, Unset)),
            ("--prune-logs", not isinstance(parsed.prune_logs, Unset)),
            ("--extract-glossary", not isinstance(parsed.extract_glossary, Unset)),
            ("--dry-run", parsed.dry_run),
        )
        if is_active
    )


def reject_exclusive_modes(parsed: Arguments) -> ParsedArguments:
    active = active_mode_flags(parsed)
    if len(active) > 1:
        return fail_config(
            "{} cannot be combined with {}".format(" ".join(active[:-1]), active[-1])
        )
    return Ok(parsed)


def parse_arguments(
    arguments: Sequence[str], environment: Mapping[str, str]
) -> IO[ParsedArguments]:
    def thunk() -> ParsedArguments:
        try:
            return reject_exclusive_modes(parse_args(arguments, environment))
        except EarlyExitText as early_exit:
            return Ok(early_exit)
        except SystemExit:
            return fail_config("invalid arguments; run l2l --help")

    return IO(thunk)


def curl_open_http(environment: Mapping[str, str]) -> OpenHTTP:
    def open_with_environment(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        return curl_open(request, timeout, environment)

    return open_with_environment


def with_loaded_setup(
    parsed: Arguments,
    environment: Mapping[str, str],
    console: Console,
    program: Callable[[Setup], IO[ExitState]],
    resolve_pipeline_passes: bool = True,
) -> IO[ExitState]:
    def use_setup(setup_result: Result[Setup, TranslationError]) -> IO[ExitState]:
        match setup_result:
            case Err(error):
                return io_pure(ExitState(ExitKind.USAGE_ERROR, describe(error)))

            case Ok(setup):
                return program(setup)

    return io_bind(load_setup(parsed, environment, resolve_pipeline_passes), use_setup)


def with_cache_directory(
    environment: Mapping[str, str],
    program: Callable[[str], IO[ExitState]],
) -> IO[ExitState]:
    return io_bind(resolve_cache_directory(environment), program)


def with_tab_listener[T](
    console: Console, action: IO[T], finalize: IO[None] | None = None
) -> IO[T]:
    def execute() -> T:
        def toggle() -> None:
            toggle_verbose(console).run()

        stop_listener = start_tab_listener(console, toggle).run()
        try:
            return action.run()
        finally:
            stop_listener.run()
            if finalize is not None:
                finalize.run()

    return IO(execute)


def announce_run_log(parsed: Arguments, console: Console, log: RunLog) -> IO[None]:
    def announce_log_path(path: str) -> IO[None]:
        return io_when_unit(
            parsed.print_log_path,
            console.log(f"l2l: log: {path}"),
        )

    return maybe_either(log.path, announce_log_path, announce_nothing)


def main(
    arguments: Sequence[str],
    environment: Mapping[str, str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP | None = None,
    sleep: Sleep = time_sleep,
) -> IO[ExitState]:
    opener = open_http if open_http is not None else curl_open_http(environment)

    def after_parse(
        parsed_result: ParsedArguments,
    ) -> IO[ExitState]:
        if isinstance(parsed_result, Err):
            return io_pure(
                ExitState(ExitKind.USAGE_ERROR, describe(parsed_result.error))
            )

        parsed = parsed_result.value

        if isinstance(parsed, EarlyExitText):
            return io_map(
                write_stdout(stdout, parsed.text),
                exit_successfully_after_writing,
            )

        def translate_input(text: str) -> IO[ExitState]:
            return run_main_program(
                parsed, environment, text, stdout, stderr, clock, opener, sleep
            )

        if parsed.check_config:
            return check_config_program(parsed, environment, stdout, stderr, clock)

        if not isinstance(parsed.prune_cache, Unset):
            return prune_cache_program(parsed, environment, stderr, clock)

        if not isinstance(parsed.prune_logs, Unset):
            return prune_logs_program(parsed, environment, stderr, clock)

        if not isinstance(parsed.extract_glossary, Unset):
            glossary_output_path = parsed.extract_glossary

            def extract_glossary_from_input(text: str) -> IO[ExitState]:
                return extract_glossary_program(
                    parsed,
                    glossary_output_path,
                    environment,
                    text,
                    stderr,
                    clock,
                    opener,
                    sleep,
                )

            return io_bind(read_stdin(stdin), extract_glossary_from_input)

        return io_bind(read_stdin(stdin), translate_input)

    return io_bind(parse_arguments(arguments, environment), after_parse)


def with_console_io(
    stderr: TextIO,
    bound: Callable[[Console], IO[ExitState]],
    verbose: bool = False,
) -> IO[ExitState]:
    def with_live(live: bool) -> IO[ExitState]:
        return bound(
            Console(stderr, StatusLine(stderr, live), verbose=Reference(verbose))
        )

    return io_bind(stream_isatty(stderr), with_live)


def build_context(
    parsed: Arguments,
    setup: Setup,
    console: Console,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
    cache_directory: str = "",
    use_cache: bool = False,
    log: RunLog | None = None,
) -> Context:
    return Context(
        config=setup.config,
        settings=build_settings(),
        use_cache=use_cache,
        cache_directory=cache_directory,
        console=console,
        open_http=open_http,
        log=log if log is not None else RunLog(NOTHING, clock),
        clock=clock,
        sleep=sleep,
        best_effort=parsed.best_effort,
        glossary_entries=setup.glossary_entries,
        glossary_update_path=parsed.glossary[0] if parsed.glossary else None,
        target_language=setup.target_language,
        source_language=setup.source_language,
        no_structured_output=parsed.no_structured_output,
    )


def report_filter_outcome(console: Console, outcome: FilterOutcome) -> IO[None]:
    summaries = (
        console.log(
            f"filter {kind!r}: removed {count} of "
            f"{outcome.paragraph_count} paragraph(s)"
        )
        for kind, count in removal_counts(outcome.removals)
    )
    details = (
        console.log_verbose(
            f"filter {removal.kind!r}: removed paragraph {removal.index + 1}: "
            f"{normalized_paragraph(removal.text)!r}"
        )
        for removal in outcome.removals
    )
    return reduce(io_and_then, (*summaries, *details), io_pure(None))


def filter_source_text(
    setup: Setup, console: Console, text: str
) -> IO[Result[str, TranslationError]]:
    settings = setup.filter
    if settings is None:
        return io_result(Ok(text))

    scripted: IO[Result[str, TranslationError]] = (
        run_filter_script(settings.script, text)
        if settings.script is not None
        else io_result(Ok(text))
    )

    def after_script(
        script_result: Result[str, TranslationError],
    ) -> IO[Result[str, TranslationError]]:
        match script_result:
            case Err(error):
                return io_result(Err(error))
            case Ok(script_text):
                outcome = filter_paragraphs(script_text, settings.filters)
                filtered = (
                    Ok(outcome.text)
                    if outcome.text.strip()
                    else fail_filter(
                        "filtering removed all text; refusing to translate an "
                        "empty document"
                    )
                )
                script_report = (
                    console.log(
                        f"filter script: {len(text)} -> {len(script_text)} character(s)"
                    )
                    if settings.script is not None
                    else io_pure(None)
                )
                reports = io_and_then(
                    script_report, report_filter_outcome(console, outcome)
                )
                return io_and_then(reports, io_pure(filtered))

    return io_bind(scripted, after_script)


def dry_run_program(
    parsed: Arguments,
    setup: Setup,
    console: Console,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
    text: str,
    stdout: TextIO,
) -> IO[ExitState]:
    planning_run_context = build_context(
        parsed, setup, console, clock, open_http, sleep
    )
    return io_map(
        write_stdout(
            stdout, plan_report(planning_run_context, setup.passes, text) + "\n"
        ),
        exit_successfully_after_writing,
    )


def log_setup_warnings(console: Console, setup: Setup) -> IO[None]:
    return reduce(
        io_and_then,
        (console.log(f"warning: {warning}") for warning in setup_warnings(setup)),
        io_pure(None),
    )


def check_config_program(
    parsed: Arguments,
    environment: Mapping[str, str],
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
) -> IO[ExitState]:
    def print_setup(setup: Setup) -> IO[ExitState]:
        report = setup_report(setup, setup.ensure_paragraphs)
        warnings = "".join(f"\nwarning: {warning}" for warning in setup_warnings(setup))
        return io_map(
            write_stdout(stdout, report + warnings + "\n"),
            exit_successfully_after_writing,
        )

    def with_console(console: Console) -> IO[ExitState]:
        return with_loaded_setup(parsed, environment, console, print_setup)

    return with_console_io(stderr, with_console)


def prune_entry(
    clock: Callable[[], float],
    days: int,
    count: int,
    path: str,
) -> IO[Result[int, TranslationError]]:
    if days <= 0:
        return io_map(remove_file(path), partial(count_removed_file, count))

    def remove_entry_older_than_retention(
        now_value: float,
    ) -> IO[Result[int, TranslationError]]:
        return io_map(
            remove_file_if_older(path, now_value, days * SECONDS_PER_DAY),
            partial(count_removed_file, count),
        )

    return io_bind(now(clock), remove_entry_older_than_retention)


def report_cache_prune(pruned: Result[int, TranslationError]) -> IO[ExitState]:
    match pruned:
        case Err(error):
            return io_pure(ExitState(ExitKind.USAGE_ERROR, describe(error)))

        case Ok(count):
            noun = "entry" if count == 1 else "entries"
            return io_pure(
                ExitState(ExitKind.SUCCESS, f"l2l: pruned {count} cache {noun}")
            )


def prune_cache_program(
    parsed: Arguments,
    environment: Mapping[str, str],
    stderr: TextIO,
    clock: Callable[[], float],
) -> IO[ExitState]:
    days = value_if_set(parsed.prune_cache)

    def with_console(console: Console) -> IO[ExitState]:
        if days is None or days < 0:
            return io_pure(
                ExitState(
                    ExitKind.USAGE_ERROR,
                    "l2l: --prune-cache requires a non-negative number of days",
                )
            )

        retention_days = days

        def prune(directory: str) -> IO[ExitState]:
            def with_entry_paths(
                scanned: Result[tuple[str, ...], TranslationError],
            ) -> IO[Result[int, TranslationError]]:
                match scanned:
                    case Err(error):
                        return io_result(Err(error))

                    case Ok(paths):
                        return fold_io(
                            paths,
                            partial(prune_entry, clock, retention_days),
                            Ok(0),
                        )

            return io_bind(
                io_bind(cache_entry_paths(directory), with_entry_paths),
                report_cache_prune,
            )

        return with_cache_directory(environment, prune)

    return with_console_io(stderr, with_console)


def report_log_prune(pruned: Result[int, TranslationError]) -> IO[ExitState]:
    match pruned:
        case Err(error):
            return io_pure(ExitState(ExitKind.USAGE_ERROR, describe(error)))

        case Ok(count):
            noun = "log" if count == 1 else "logs"
            return io_pure(
                ExitState(ExitKind.SUCCESS, f"l2l: pruned {count} run {noun}")
            )


def prune_logs_program(
    parsed: Arguments,
    environment: Mapping[str, str],
    stderr: TextIO,
    clock: Callable[[], float],
) -> IO[ExitState]:
    days = value_if_set(parsed.prune_logs)

    def with_console(console: Console) -> IO[ExitState]:
        if days is None or days < 0:
            return io_pure(
                ExitState(
                    ExitKind.USAGE_ERROR,
                    "l2l: --prune-logs requires a non-negative number of days",
                )
            )

        retention_days = days

        def prune(cache_directory: str) -> IO[ExitState]:
            def with_log_paths(
                scanned: Result[tuple[str, ...], TranslationError],
            ) -> IO[Result[int, TranslationError]]:
                match scanned:
                    case Err(error):
                        return io_result(Err(error))

                    case Ok(paths):
                        return fold_io(
                            paths,
                            partial(prune_entry, clock, retention_days),
                            Ok(0),
                        )

            return io_bind(
                io_bind(run_log_paths(cache_directory), with_log_paths),
                report_log_prune,
            )

        return with_cache_directory(environment, prune)

    return with_console_io(stderr, with_console)


def run_main_program(
    parsed: Arguments,
    environment: Mapping[str, str],
    text: str,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    if not text.strip():
        return io_pure(ExitState(ExitKind.SUCCESS))

    def run_with_setup(console: Console, setup: Setup) -> IO[ExitState]:
        def run_with_source(source_text: str) -> IO[ExitState]:
            warnings = log_setup_warnings(console, setup)
            if parsed.dry_run:
                return io_and_then(
                    warnings,
                    dry_run_program(
                        parsed,
                        setup,
                        console,
                        clock,
                        open_http,
                        sleep,
                        source_text,
                        stdout,
                    ),
                )

            def with_started(started: float) -> IO[ExitState]:
                def run_in_cache_directory(cache_directory: str) -> IO[ExitState]:
                    def run_logged_pipeline(log: RunLog) -> IO[ExitState]:
                        return io_and_then(
                            announce_run_log(parsed, console, log),
                            with_tab_listener(
                                console,
                                run_pipeline(
                                    build_context(
                                        parsed,
                                        setup,
                                        console,
                                        clock,
                                        open_http,
                                        sleep,
                                        cache_directory=cache_directory,
                                        use_cache=not parsed.no_cache,
                                        log=log,
                                    ),
                                    setup.passes,
                                    source_text,
                                    started,
                                    stdout,
                                ),
                                close_run_log(log),
                            ),
                        )

                    return io_bind(
                        open_run_log(cache_directory, clock), run_logged_pipeline
                    )

                return with_cache_directory(environment, run_in_cache_directory)

            return io_and_then(warnings, io_bind(now(clock), with_started))

        def with_filtered_text(
            filtered: Result[str, TranslationError],
        ) -> IO[ExitState]:
            match filtered:
                case Err(error):
                    return io_pure(ExitState(ExitKind.RUNTIME_ERROR, describe(error)))
                case Ok(filtered_text):
                    return run_with_source(filtered_text)

        return io_bind(filter_source_text(setup, console, text), with_filtered_text)

    def with_console(console: Console) -> IO[ExitState]:
        return with_loaded_setup(
            parsed, environment, console, partial(run_with_setup, console)
        )

    return with_console_io(stderr, with_console, verbose=parsed.verbose)


def write_extracted_glossary(
    output_path: str,
    setup: Setup,
    reply_result: Result[Translated, TranslationError],
) -> IO[ExitState]:
    match reply_result:
        case Err(error):
            return io_pure(ExitState(ExitKind.RUNTIME_ERROR, describe(error)))

        case Ok(reply):
            reply_entries = parse_model_glossary_reply(reply.text, output_path)
            match reply_entries:
                case Err(error):
                    return io_pure(ExitState(ExitKind.RUNTIME_ERROR, describe(error)))

                case Ok(entries):
                    merged = integrate_glossary_reply(setup.glossary_entries, entries)

                    def report(
                        written: Result[None, TranslationError],
                    ) -> IO[ExitState]:
                        match written:
                            case Err(error):
                                return io_pure(
                                    ExitState(ExitKind.RUNTIME_ERROR, describe(error))
                                )

                            case Ok(_):
                                return io_pure(
                                    ExitState(
                                        ExitKind.SUCCESS,
                                        f"l2l: wrote {len(merged)} glossary entries "
                                        f"to {output_path}",
                                    )
                                )

                    return io_bind(
                        write_glossary_file(output_path, entries_to_json_text(merged)),
                        report,
                    )


def extract_glossary_program(
    parsed: Arguments,
    output_path: str,
    environment: Mapping[str, str],
    text: str,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    def extract_reply(
        run_context: Context, setup: Setup
    ) -> IO[Result[Translated, TranslationError]]:
        return with_tab_listener(
            run_context.console,
            chat(
                run_context,
                run_context.settings.glossary_extraction_instruction,
                extraction_user_message(
                    setup.target_language,
                    text,
                ),
                run_context.config.model,
                {},
                Usage(),
                response_format=glossary_response_format(
                    run_context.no_structured_output
                ),
            ),
        )

    def run_with_setup(console: Console, setup: Setup) -> IO[ExitState]:
        if not text.strip():
            return io_pure(
                ExitState(
                    ExitKind.USAGE_ERROR,
                    "l2l: --extract-glossary requires text on stdin",
                )
            )

        run_context = build_context(parsed, setup, console, clock, open_http, sleep)
        return io_and_then(
            log_setup_warnings(console, setup),
            io_bind(
                extract_reply(run_context, setup),
                partial(write_extracted_glossary, output_path, setup),
            ),
        )

    def with_console(console: Console) -> IO[ExitState]:
        return with_loaded_setup(
            parsed,
            environment,
            console,
            partial(run_with_setup, console),
            resolve_pipeline_passes=False,
        )

    return with_console_io(stderr, with_console)


def cli() -> None:
    state: ExitState
    try:
        state = main(
            sys.argv[1:],
            dict(os.environ),
            sys.stdin,
            sys.stdout,
            sys.stderr,
            time.time,
        ).run()
    except KeyboardInterrupt:
        state = ExitState(ExitKind.INTERRUPTED, "l2l: interrupted")
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        state = ExitState(ExitKind.BROKEN_PIPE)

    if state.message is not None:
        print(state.message, file=sys.stderr)
    sys.exit(exit_code(state.kind))


if __name__ == "__main__":
    cli()
