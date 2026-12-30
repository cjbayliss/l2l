# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import partial, reduce
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TextIO, final, override

from l2l import __version__
from l2l.config import load_setup
from l2l.config.documents import (
    ConfigPath,
    DefaultConfigPath,
    ExplicitConfigPath,
)
from l2l.console import Console, StatusLine, toggle_verbose
from l2l.context import (
    Cache,
    CacheDisabled,
    Context,
    DirectoryCache,
    HttpRequest,
    HttpResponse,
    OpenHTTP,
)
from l2l.effects import (
    SECONDS_PER_DAY,
    RunLog,
    Sleep,
    cache_entry_paths,
    close_run_log,
    count_removed_file,
    disabled_run_log,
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
    EmptiedFilterOutcome,
    FilterKind,
    FilterOutcome,
    FilterRemoval,
    FilterScript,
    FilterScriptNotRun,
    FilterScriptOutcome,
    FilterScriptRan,
    FilterVerdict,
    KeptFilterOutcome,
    NoFilterScript,
    filter_paragraphs,
    normalized_paragraph,
    removal_counts,
)
from l2l.glossary import (
    entries_to_json_text,
    extraction_user_message,
    glossary_extraction_parameters,
    glossary_response_format,
    integrate_glossary_reply,
    parse_model_glossary_reply,
)
from l2l.http import chat, curl_open
from l2l.keys import start_tab_listener
from l2l.monads import (
    IO,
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
    new_reference,
    result_map,
)
from l2l.pipeline import run_pipeline
from l2l.prompts import glossary_extraction_instruction_with
from l2l.report import plan_report, setup_report, setup_warnings
from l2l.settings import Setup, build_settings
from l2l.text import Translated, Usage
lazy from l2l.exit_state import (
    ExitKind,
    ExitMessage,
    ExitState,
    SilentExit,
    exit_code,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


DEFAULT_CONFIG_PATH: Final[ConfigPath] = DefaultConfigPath()
DISABLED_CACHE: Final[Cache] = CacheDisabled()


@final
@dataclass(frozen=True, slots=True)
class EarlyExitText(BaseException):
    text: str


# argparse.Action is the framework's mandated extension point, and the
# built-in --help/--version actions escape through SystemExit; raising
# EarlyExitText instead lets parse_args turn --help and --version into
# ordinary parsed results with the project's own exit-state handling.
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


def non_negative_days(text: str) -> int:
    try:
        days = int(text)
    except ValueError:
        message = "must be a whole number of days"
        raise argparse.ArgumentTypeError(message) from None

    if days < 0:
        message = "must be a non-negative number of days"
        raise argparse.ArgumentTypeError(message)

    return days


def add_arguments(parser: argparse.ArgumentParser, default_glossary: str) -> None:
    parser.add_argument(
        "-c",
        "--config",
        metavar="FILE",
        type=ExplicitConfigPath,
        default=DEFAULT_CONFIG_PATH,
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
        type=non_negative_days,
        dest="prune_cache",
        help="delete cache entries older than DAYS days and exit; 0 deletes "
        "every entry",
    )
    parser.add_argument(
        "--prune-logs",
        metavar="DAYS",
        type=non_negative_days,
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


@final
@dataclass(frozen=True, slots=True)
class TranslateCommand:
    dry_run: bool


@final
@dataclass(frozen=True, slots=True)
class CheckConfigCommand:
    pass


@final
@dataclass(frozen=True, slots=True)
class PruneCacheCommand:
    days: int


@final
@dataclass(frozen=True, slots=True)
class PruneLogsCommand:
    days: int


@final
@dataclass(frozen=True, slots=True)
class ExtractGlossaryCommand:
    path: str


type CliCommand = (
    TranslateCommand
    | CheckConfigCommand
    | PruneCacheCommand
    | PruneLogsCommand
    | ExtractGlossaryCommand
)


@final
@dataclass(frozen=True, slots=True)
class Arguments:
    command: CliCommand
    default_glossary: str
    config: ConfigPath = DEFAULT_CONFIG_PATH
    no_cache: bool = False
    verbose: bool = False
    print_log_path: bool = False
    best_effort: bool = False
    glossary: tuple[str, ...] = ()
    no_structured_output: bool = False


EMPTY_ENVIRONMENT: Final[Mapping[str, str]] = MappingProxyType({})


def arguments_from_namespace(
    parsed: argparse.Namespace, default_glossary: str
) -> Result[Arguments, TranslationError]:
    def with_command(command: CliCommand) -> Arguments:
        return Arguments(
            command=command,
            default_glossary=default_glossary,
            config=parsed.config,
            no_cache=parsed.no_cache,
            verbose=parsed.verbose,
            print_log_path=parsed.print_log_path,
            best_effort=parsed.best_effort,
            glossary=tuple(parsed.glossary),
            no_structured_output=parsed.no_structured_output,
        )

    return result_map(command_from_namespace(parsed), with_command)


def parse_args(
    arguments: Sequence[str],
    environment: Mapping[str, str] = EMPTY_ENVIRONMENT,
) -> IO[Result[Arguments, TranslationError]]:
    def parsed_with(default_glossary: str) -> Result[Arguments, TranslationError]:
        parsed = build_parser(default_glossary).parse_args(arguments)
        return arguments_from_namespace(parsed, default_glossary)

    return io_map(user_state_glossary_path(environment), parsed_with)


type ParsedArguments = Result[Arguments | EarlyExitText, TranslationError]


@final
@dataclass(frozen=True, slots=True)
class EmptySource:
    pass


@final
@dataclass(frozen=True, slots=True)
class NonEmptySource:
    text: str


type SourceFromStdin = EmptySource | NonEmptySource


def source_from_stdin(text: str) -> SourceFromStdin:
    return NonEmptySource(text) if text.strip() else EmptySource()


def exit_successfully_after_writing(_: None) -> ExitState:
    return ExitState(ExitKind.SUCCESS)


def active_mode_flags(parsed: argparse.Namespace) -> tuple[str, ...]:
    # mode flags whose absence cannot be expressed by a default value
    # without colliding with an explicit user choice
    return tuple(
        flag_name
        for flag_name, is_active in (
            ("--check-config", parsed.check_config),
            ("--prune-cache", parsed.prune_cache is not None),
            ("--prune-logs", parsed.prune_logs is not None),
            ("--extract-glossary", parsed.extract_glossary is not None),
            ("--dry-run", parsed.dry_run),
        )
        if is_active
    )


def command_from_namespace(
    parsed: argparse.Namespace,
) -> Result[CliCommand, TranslationError]:
    active = active_mode_flags(parsed)
    if len(active) > 1:
        return fail_config(
            "{} cannot be combined with {}".format(" ".join(active[:-1]), active[-1])
        )

    match active:
        case ("--check-config",):
            return Ok(CheckConfigCommand())

        case ("--prune-cache",):
            return Ok(PruneCacheCommand(parsed.prune_cache))

        case ("--prune-logs",):
            return Ok(PruneLogsCommand(parsed.prune_logs))

        case ("--extract-glossary",):
            return Ok(ExtractGlossaryCommand(parsed.extract_glossary))

        case ("--dry-run",):
            return Ok(TranslateCommand(True))

        case _:
            return Ok(TranslateCommand(False))


def parse_arguments(
    arguments: Sequence[str], environment: Mapping[str, str]
) -> IO[ParsedArguments]:
    def thunk() -> ParsedArguments:
        try:
            parsed = parse_args(arguments, environment).run()
        except EarlyExitText as early_exit:
            return Ok(early_exit)
        except SystemExit:
            return fail_config("invalid arguments; run l2l --help")

        match parsed:
            case Ok(value):
                return Ok(value)

            case Err(error):
                return Err(error)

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
                return io_pure(
                    ExitState(ExitKind.USAGE_ERROR, ExitMessage(describe(error)))
                )

            case Ok(setup):
                return program(setup)

    return io_bind(load_setup(parsed, environment, resolve_pipeline_passes), use_setup)


def with_cache_directory(
    environment: Mapping[str, str],
    program: Callable[[str], IO[ExitState]],
) -> IO[ExitState]:
    return io_bind(resolve_cache_directory(environment), program)


NO_OP_FINALIZE: Final[IO[None]] = io_pure(None)


def with_tab_listener[T](
    console: Console, action: IO[T], finalize: IO[None] = NO_OP_FINALIZE
) -> IO[T]:
    def execute() -> T:
        def toggle() -> None:
            toggle_verbose(console).run()

        stop_listener = start_tab_listener(console, toggle).run()
        try:
            return action.run()
        finally:
            stop_listener.run()
            finalize.run()

    return IO(execute)


def announce_run_log(parsed: Arguments, console: Console, path: str) -> IO[None]:
    return io_when_unit(
        parsed.print_log_path,
        console.log(f"l2l: log: {path}"),
    )


def main(
    arguments: Sequence[str],
    environment: Mapping[str, str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep = time_sleep,
) -> IO[ExitState]:
    def after_parse(parsed_result: ParsedArguments) -> IO[ExitState]:
        match parsed_result:
            case Err(error):
                return io_pure(
                    ExitState(ExitKind.USAGE_ERROR, ExitMessage(describe(error)))
                )

            case Ok(value):
                return with_parsed_value(value)

    def with_parsed_value(parsed: Arguments | EarlyExitText) -> IO[ExitState]:
        if isinstance(parsed, EarlyExitText):
            return io_map(
                write_stdout(stdout, parsed.text),
                exit_successfully_after_writing,
            )

        return run_command(
            parsed,
            environment,
            stdin,
            stdout,
            stderr,
            clock,
            open_http,
            sleep,
        )

    return io_bind(parse_arguments(arguments, environment), after_parse)


def run_command(
    parsed: Arguments,
    environment: Mapping[str, str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    def translate_input(source: SourceFromStdin) -> IO[ExitState]:
        return run_main_program(
            parsed, environment, source, stdout, stderr, clock, open_http, sleep
        )

    match parsed.command:
        case CheckConfigCommand():
            return check_config_program(parsed, environment, stdout, stderr, clock)

        case PruneCacheCommand(days):
            return prune_cache_program(days, parsed, environment, stderr, clock)

        case PruneLogsCommand(days):
            return prune_logs_program(days, parsed, environment, stderr, clock)

        case ExtractGlossaryCommand(path):
            return io_bind(
                io_map(read_stdin(stdin), source_from_stdin),
                lambda source: extract_glossary_program(
                    parsed,
                    path,
                    environment,
                    source,
                    stderr,
                    clock,
                    open_http,
                    sleep,
                ),
            )

        case TranslateCommand():
            return io_bind(
                io_map(read_stdin(stdin), source_from_stdin),
                translate_input,
            )


def with_console_io(
    stderr: TextIO,
    bound: Callable[[Console], IO[ExitState]],
    verbose: bool = False,
) -> IO[ExitState]:
    def with_live(live: bool) -> IO[ExitState]:
        def with_verbose_reference(
            verbose_reference: Reference[bool],
        ) -> IO[ExitState]:
            return bound(
                Console(stderr, StatusLine(stderr, live), verbose=verbose_reference)
            )

        return io_bind(new_reference(verbose), with_verbose_reference)

    return io_bind(stream_isatty(stderr), with_live)


def build_context(
    parsed: Arguments,
    setup: Setup,
    console: Console,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
    log: RunLog,
    cache: Cache = DISABLED_CACHE,
) -> IO[Context]:
    return io_map(
        new_reference(frozenset[str]()),
        lambda provider_blocklist: Context(
            config=setup.config,
            settings=build_settings(),
            cache=cache,
            console=console,
            open_http=open_http,
            log=log,
            clock=clock,
            sleep=sleep,
            best_effort=parsed.best_effort,
            glossary_entries=setup.glossary_entries,
            target=setup.target,
            source=setup.source,
            no_structured_output=parsed.no_structured_output,
            provider_blocklist=provider_blocklist,
        ),
    )


def filter_report_verb(kind: FilterKind) -> str:
    match kind:
        case "rejoin_paragraphs":
            return "merged"

        case _:
            return "removed"


def filter_removal_description(removal: FilterRemoval) -> str:
    verb = filter_report_verb(removal.kind)
    detail = " into the previous" if removal.kind == "rejoin_paragraphs" else ""
    return (
        f"filter {removal.kind!r}: {verb} paragraph {removal.index + 1}{detail}: "
        f"{normalized_paragraph(removal.text)!r}"
    )


def report_filter_outcome(console: Console, outcome: FilterOutcome) -> IO[None]:
    summaries = (
        console.log(
            f"filter {kind!r}: {filter_report_verb(kind)} {count} of "
            f"{outcome.paragraph_count} paragraph(s)"
        )
        for kind, count in removal_counts(outcome.removals)
    )
    details = (
        console.log_verbose(filter_removal_description(removal))
        for removal in outcome.removals
    )
    return reduce(io_and_then, (*summaries, *details), io_pure(None))


def source_from_verdict(verdict: FilterVerdict) -> Result[str, TranslationError]:
    match verdict:
        case KeptFilterOutcome(outcome):
            return Ok(outcome.text)

        case EmptiedFilterOutcome():
            return fail_filter(
                "filtering removed all text; refusing to translate an empty document"
            )


def filter_source_text(
    setup: Setup, console: Console, text: str
) -> IO[Result[str, TranslationError]]:
    settings = setup.filter

    def complete_filtering(
        script_text: str, script_report: IO[None]
    ) -> IO[Result[str, TranslationError]]:
        verdict = (
            filter_paragraphs(script_text, settings.filters)
            if settings.filters
            else KeptFilterOutcome(FilterOutcome(script_text, 0, ()))
        )
        reports = io_and_then(
            script_report,
            report_filter_outcome(console, verdict.outcome),
        )
        return io_and_then(reports, io_pure(source_from_verdict(verdict)))

    def configured_script_output() -> IO[Result[FilterScriptOutcome, TranslationError]]:
        match settings.script:
            case FilterScript(command):
                return io_map(
                    run_filter_script(command, text),
                    lambda outcome: result_map(
                        outcome,
                        lambda output_text: FilterScriptRan(text, output_text),
                    ),
                )

            case NoFilterScript():
                return io_result(Ok(FilterScriptNotRun(text)))

    def with_verdict(
        scripted_result: Result[FilterScriptOutcome, TranslationError],
    ) -> IO[Result[str, TranslationError]]:
        match scripted_result:
            case Err(error):
                return io_result(Err(error))

            case Ok(script_outcome):
                match script_outcome:
                    case FilterScriptNotRun(script_text):
                        return complete_filtering(script_text, io_pure(None))

                    case FilterScriptRan(input_text, output_text):
                        return complete_filtering(
                            output_text,
                            console.log(
                                f"filter script: {len(input_text)} -> "
                                f"{len(output_text)} character(s)"
                            ),
                        )

    return io_bind(configured_script_output(), with_verdict)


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
    def with_run_context(run_context: Context) -> IO[ExitState]:
        return io_map(
            write_stdout(stdout, plan_report(run_context, setup.passes, text) + "\n"),
            exit_successfully_after_writing,
        )

    return io_bind(
        build_context(
            parsed,
            setup,
            console,
            clock,
            open_http,
            sleep,
            disabled_run_log(clock),
        ),
        with_run_context,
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
            return io_pure(
                ExitState(ExitKind.USAGE_ERROR, ExitMessage(describe(error)))
            )

        case Ok(count):
            noun = "entry" if count == 1 else "entries"
            return io_pure(
                ExitState(
                    ExitKind.SUCCESS,
                    ExitMessage(f"l2l: pruned {count} cache {noun}"),
                )
            )


def prune_cache_program(
    retention_days: int,
    parsed: Arguments,
    environment: Mapping[str, str],
    stderr: TextIO,
    clock: Callable[[], float],
) -> IO[ExitState]:
    def with_console(console: Console) -> IO[ExitState]:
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
            return io_pure(
                ExitState(ExitKind.USAGE_ERROR, ExitMessage(describe(error)))
            )

        case Ok(count):
            noun = "log" if count == 1 else "logs"
            return io_pure(
                ExitState(
                    ExitKind.SUCCESS,
                    ExitMessage(f"l2l: pruned {count} run {noun}"),
                )
            )


def prune_logs_program(
    retention_days: int,
    parsed: Arguments,
    environment: Mapping[str, str],
    stderr: TextIO,
    clock: Callable[[], float],
) -> IO[ExitState]:
    def with_console(console: Console) -> IO[ExitState]:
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
    source: SourceFromStdin,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    match source:
        case EmptySource():
            return io_pure(ExitState(ExitKind.SUCCESS))

        case NonEmptySource(text):
            return run_translation_program(
                parsed, environment, text, stdout, stderr, clock, open_http, sleep
            )


def run_translation_program(
    parsed: Arguments,
    environment: Mapping[str, str],
    text: str,
    stdout: TextIO,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    def run_with_setup(console: Console, setup: Setup) -> IO[ExitState]:
        def run_with_source(source_text: str) -> IO[ExitState]:
            warnings = log_setup_warnings(console, setup)

            def with_started(started: float) -> IO[ExitState]:
                def run_in_cache_directory(cache_directory: str) -> IO[ExitState]:
                    def run_logged_pipeline(log: RunLog) -> IO[ExitState]:
                        def with_run_context(run_context: Context) -> IO[ExitState]:
                            return io_and_then(
                                announce_run_log(parsed, console, log.path),
                                with_tab_listener(
                                    console,
                                    run_pipeline(
                                        run_context,
                                        setup.passes,
                                        source_text,
                                        started,
                                        stdout,
                                    ),
                                    close_run_log(log),
                                ),
                            )

                        return io_bind(
                            build_context(
                                parsed,
                                setup,
                                console,
                                clock,
                                open_http,
                                sleep,
                                log,
                                cache=(
                                    CacheDisabled()
                                    if parsed.no_cache
                                    else DirectoryCache(cache_directory)
                                ),
                            ),
                            with_run_context,
                        )

                    return io_bind(
                        open_run_log(cache_directory, clock), run_logged_pipeline
                    )

                return with_cache_directory(environment, run_in_cache_directory)

            match parsed.command:
                case TranslateCommand(dry_run=True):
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

                case _:
                    return io_and_then(warnings, io_bind(now(clock), with_started))

        def with_filtered_text(
            filtered: Result[str, TranslationError],
        ) -> IO[ExitState]:
            match filtered:
                case Err(error):
                    return io_pure(
                        ExitState(ExitKind.RUNTIME_ERROR, ExitMessage(describe(error)))
                    )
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
            return io_pure(
                ExitState(ExitKind.RUNTIME_ERROR, ExitMessage(describe(error)))
            )

        case Ok(reply):
            reply_entries = parse_model_glossary_reply(reply.text, output_path)
            match reply_entries:
                case Err(error):
                    return io_pure(
                        ExitState(ExitKind.RUNTIME_ERROR, ExitMessage(describe(error)))
                    )

                case Ok(entries):
                    merged = integrate_glossary_reply(setup.glossary_entries, entries)

                    def report(
                        written: Result[None, TranslationError],
                    ) -> IO[ExitState]:
                        match written:
                            case Err(error):
                                return io_pure(
                                    ExitState(
                                        ExitKind.RUNTIME_ERROR,
                                        ExitMessage(describe(error)),
                                    )
                                )

                            case Ok(_):
                                return io_pure(
                                    ExitState(
                                        ExitKind.SUCCESS,
                                        ExitMessage(
                                            f"l2l: wrote {len(merged)} "
                                            f"glossary entries to {output_path}"
                                        ),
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
    source: SourceFromStdin,
    stderr: TextIO,
    clock: Callable[[], float],
    open_http: OpenHTTP,
    sleep: Sleep,
) -> IO[ExitState]:
    def extract_reply(
        text: str, run_context: Context, setup: Setup
    ) -> IO[Result[Translated, TranslationError]]:
        return with_tab_listener(
            run_context.console,
            chat(
                run_context,
                glossary_extraction_instruction_with(
                    run_context.settings.glossary_extraction_instruction,
                    text,
                    setup.target,
                ),
                extraction_user_message(
                    setup.target.text,
                    text,
                ),
                run_context.config.model,
                glossary_extraction_parameters(run_context.config.parameters),
                Usage(),
                response_format=glossary_response_format(
                    run_context.no_structured_output
                ),
            ),
        )

    def run_with_setup(console: Console, setup: Setup) -> IO[ExitState]:
        match source:
            case EmptySource():
                return io_pure(
                    ExitState(
                        ExitKind.USAGE_ERROR,
                        ExitMessage("l2l: --extract-glossary requires text on stdin"),
                    )
                )

            case NonEmptySource(text):
                return io_bind(
                    build_context(
                        parsed,
                        setup,
                        console,
                        clock,
                        open_http,
                        sleep,
                        disabled_run_log(clock),
                    ),
                    lambda run_context: io_and_then(
                        log_setup_warnings(console, setup),
                        io_bind(
                            extract_reply(text, run_context, setup),
                            partial(write_extracted_glossary, output_path, setup),
                        ),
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
    environment = dict(os.environ)
    state: ExitState
    try:
        state = main(
            sys.argv[1:],
            environment,
            sys.stdin,
            sys.stdout,
            sys.stderr,
            time.time,
            curl_open_http(environment),
        ).run()
    except KeyboardInterrupt:
        state = ExitState(ExitKind.INTERRUPTED, ExitMessage("l2l: interrupted"))
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        state = ExitState(ExitKind.BROKEN_PIPE)

    match state.message:
        case SilentExit():
            pass

        case ExitMessage(text):
            print(text, file=sys.stderr)
    sys.exit(exit_code(state.kind))


if __name__ == "__main__":
    cli()
