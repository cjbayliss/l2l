# SPDX-License-Identifier: CC0-1.0

import io
import json
import os
import sys
import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NoReturn
lazy from collections.abc import Mapping
lazy from pathlib import Path

import pytest
from fakes import (
    FakeHttp,
    FakePlainResponse,
    FakeStreamResponse,
    stream_chunks,
    with_usage,
)

from l2l import __version__, cli, effects, pipeline
from l2l.cli import (
    Arguments,
    ExtractGlossaryCommand,
    PruneLogsCommand,
    TranslateCommand,
)
from l2l.config import setup as config_setup
from l2l.config.documents import ConfigPath, DefaultConfigPath, ExplicitConfigPath
from l2l.effects import FileAgeFailure, FileAgeProblem, FileDisappeared
from l2l.errors import FileError, TranslationError, describe, fail_http
from l2l.exit_state import ExitKind, ExitState, exit_message_text
from l2l.monads import IO, Err, Ok, Result, io_pure, io_result
from l2l.settings import build_settings
lazy from l2l.json_values import JsonObject

if TYPE_CHECKING:
    from l2l.context import HttpRequest, HttpResponse


def final_message(state: ExitState) -> str:
    return exit_message_text(state.message)


CONFIG_TEXT: Final = (
    'target_language = "English"\n'
    "\n[api]\n"
    'base_url = "http://endpoint.test/v1"\n'
    'api_key = "secret-key"\n'
    'model = "m"\n'
    "max_tokens = 1000\n"
    "\n[pass.translate]\n"
    'mode = "translate"\n'
    'instruction = "Translate to {target_language}."'
)

USAGE: Final = MappingProxyType(
    {"prompt_tokens": 5, "completion_tokens": 6, "cost": 0.2}
)


@pytest.fixture(autouse=True)
def isolate_user_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def absent_config_path(
        selection: ConfigPath, _environment: Mapping[str, str]
    ) -> IO[str]:
        match selection:
            case ExplicitConfigPath(path):
                return io_pure(path)

            case DefaultConfigPath():
                return io_pure(str(tmp_path / "absent-config.toml"))

    monkeypatch.setattr(config_setup, "resolve_config_path", absent_config_path)


def cache_environment(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CACHE_HOME": str(tmp_path / "xdg-cache")}


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(CONFIG_TEXT)
    return config_path


def run_l2l(
    tmp_path: Path,
    arguments: list[str],
    stdin: str = "你好。",
) -> tuple[ExitState, str, str]:
    def open_http(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        raise AssertionError("endpoint must not be contacted")

    stdout, stderr = io.StringIO(), io.StringIO()
    environment = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
    }
    state = cli.main(
        arguments,
        environment,
        io.StringIO(stdin),
        stdout,
        stderr,
        time.time,
        open_http,
    ).run()
    return state, stdout.getvalue(), stderr.getvalue()


def test_empty_stdin_exits_zero_without_config(tmp_path: Path) -> None:
    state, stdout, stderr = run_l2l(tmp_path, [], "")
    assert state.kind is ExitKind.SUCCESS
    assert stdout == ""
    assert stderr == ""


def test_invalid_arguments_exit_two(tmp_path: Path) -> None:
    state, stdout, _stderr = run_l2l(tmp_path, ["--no-such-flag"])
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert "invalid arguments" in final_message(state)


def test_missing_config_fails_with_error(tmp_path: Path) -> None:
    state, stdout, _stderr = run_l2l(tmp_path, ["-c", str(tmp_path / "absent.toml")])
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert "could not read" in final_message(state)


def test_blank_config_file_name_fails_instead_of_using_defaults(
    tmp_path: Path,
) -> None:
    state, stdout, _stderr = run_l2l(tmp_path, ["-c", "   "])
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert "could not read" in final_message(state)


def test_missing_target_language_exits_two(tmp_path: Path) -> None:
    config_path = tmp_path / "no-language.toml"
    config_path.write_text(CONFIG_TEXT.replace('target_language = "English"\n', ""))
    state, stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--check-config"]
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert (
        "target language is required; set target_language in a config file"
        in final_message(state)
    )


def test_check_config_prints_source_language(tmp_path: Path) -> None:
    state, stdout, _ = run_l2l(
        tmp_path, ["-c", str(write_config(tmp_path)), "--check-config"]
    )
    assert state.kind is ExitKind.SUCCESS
    assert "source_language: auto" in stdout


def test_config_source_language_normalizes_aliases(tmp_path: Path) -> None:
    config_path = tmp_path / "with-source.toml"
    config_path.write_text(
        CONFIG_TEXT.replace(
            'target_language = "English"\n',
            'target_language = "English"\nsource_language = " MUL "\n',
        )
    )
    state, stdout, _ = run_l2l(
        tmp_path,
        ["-c", str(config_path), "--check-config"],
    )
    assert state.kind is ExitKind.SUCCESS
    assert "source_language: mixed" in stdout


def test_check_config_prints_report_and_exits(tmp_path: Path) -> None:
    state, stdout, stderr = run_l2l(
        tmp_path, ["-c", str(write_config(tmp_path)), "--check-config"]
    )
    assert state.kind is ExitKind.SUCCESS
    assert stderr == ""
    assert "api.base_url: http://endpoint.test/v1" in stdout
    assert "api.model: m" in stdout
    assert "api.api_key: secr...ey" in stdout
    assert "target_language: English (scripts: Latin)" in stdout
    assert "pass 1/1 [translate]: mode=translate" in stdout
    assert "target_language=English scripts=Latin" in stdout
    assert "uses_target_language_placeholder=True" in stdout


def test_check_config_reports_setup_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.toml"
    broken.write_text('target_language = "English"\n\n[api]\nunknown_key = 1\n')
    state, stdout, _stderr = run_l2l(tmp_path, ["-c", str(broken), "--check-config"])
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert "[api]: unknown key(s): unknown_key" in final_message(state)


def test_dry_run_prints_plan_without_calling_endpoint(tmp_path: Path) -> None:
    state, stdout, stderr = run_l2l(
        tmp_path, ["-c", str(write_config(tmp_path)), "--dry-run"]
    )
    assert state.kind is ExitKind.SUCCESS
    assert stderr == ""
    assert "source: 3 character(s), 1 paragraph(s)" in stdout
    assert (
        "pass 1/1 [translate]: target language English (scripts: Latin), "
        "mode=translate, 1 unit(s)" in stdout
    )
    assert "unit 1/1" in stdout
    assert "cache key" in stdout


@pytest.mark.parametrize(
    ("days", "pruned_count", "fresh_kept"),
    [(7, 1, True), (0, 2, False)],
)
def test_prune_cache_removes_entries(
    tmp_path: Path, days: int, pruned_count: int, fresh_kept: bool
) -> None:
    cache_directory = tmp_path / "xdg-cache" / "l2l"
    cache_directory.mkdir(parents=True)
    stale = cache_directory / "stale.txt"
    stale.write_text("old")
    month_ago = time.time() - 30 * 86400
    os.utime(stale, (month_ago, month_ago))
    fresh = cache_directory / "fresh.txt"
    fresh.write_text("new")

    state, _, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            str(days),
        ],
    )
    assert state.kind is ExitKind.SUCCESS
    # "entr" matches both the singular and plural forms of the message.
    assert f"pruned {pruned_count} cache entr" in final_message(state)
    assert not stale.exists()
    assert fresh.exists() is fresh_kept


def test_prune_cache_rejects_negative_days(tmp_path: Path) -> None:
    state, _, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            "-1",
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "invalid arguments" in final_message(state)


def test_prune_cache_reports_scan_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_directory = tmp_path / "xdg-cache" / "l2l"
    cache_directory.mkdir(parents=True)

    def refusing_cache_entry_paths(
        directory: str,
    ) -> IO[Result[tuple[str, ...], TranslationError]]:
        return io_result(
            Err(FileError(directory, "list entries in", "[Errno 13] Permission denied"))
        )

    monkeypatch.setattr(cli, "cache_entry_paths", refusing_cache_entry_paths)

    state, _, stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            "7",
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "could not list entries in" in final_message(state)
    assert "pruned" not in stderr


def test_prune_cache_reports_age_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_directory = tmp_path / "xdg-cache" / "l2l"
    cache_directory.mkdir(parents=True)
    (cache_directory / "stale.txt").write_text("old", encoding="utf-8")

    def failing_file_age(
        path: str, now_value: float
    ) -> IO[Result[float, FileAgeFailure]]:
        return io_result(
            Err(
                FileAgeProblem(
                    FileError(path, "read the age of", "[Errno 13] Permission denied")
                )
            )
        )

    monkeypatch.setattr(effects, "file_age", failing_file_age)

    state, _, stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            "7",
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "could not read the age of" in final_message(state)
    assert "pruned" not in stderr


def test_prune_cache_treats_file_disappearance_as_no_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_directory = tmp_path / "xdg-cache" / "l2l"
    cache_directory.mkdir(parents=True)
    (cache_directory / "vanished.txt").write_text("old", encoding="utf-8")

    def disappearing_file_age(
        path: str, now_value: float
    ) -> IO[Result[float, FileAgeFailure]]:
        return io_result(Err(FileDisappeared()))

    monkeypatch.setattr(effects, "file_age", disappearing_file_age)

    state, _, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            "7",
        ],
    )
    assert state.kind is ExitKind.SUCCESS
    assert "pruned 0 cache entr" in final_message(state)


def test_prune_cache_reports_removal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_directory = tmp_path / "xdg-cache" / "l2l"
    cache_directory.mkdir(parents=True)
    stale = cache_directory / "stale.txt"
    stale.write_text("old", encoding="utf-8")
    stale_time = time.time() - 30 * 86400
    os.utime(stale, (stale_time, stale_time))

    def failing_remove(path: str) -> IO[Result[bool, TranslationError]]:
        return io_result(Err(FileError(path, "remove", "[Errno 13] Permission denied")))

    monkeypatch.setattr(effects, "remove_file", failing_remove)

    state, _, stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-cache",
            "7",
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "could not remove" in final_message(state)
    assert "pruned" not in stderr


def test_end_to_end_translation_writes_stdout(tmp_path: Path) -> None:
    body: JsonObject = {
        "choices": [{"message": {"content": "Hello."}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "cost": 0.01},
    }
    chunks: list[JsonObject] = [
        *stream_chunks("Hello."),
        {"choices": [{"delta": {}}], "usage": body["usage"]},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_config(tmp_path)),
            "--no-cache",
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello.\n"
    assert len(http.requests) == 1
    assert "Starting pass 1/1 [translate]..." in stderr.getvalue()
    assert "Done: " in stderr.getvalue()
    assert "TOTAL" in final_message(state)


def test_built_in_filters_remove_paragraphs_before_translation(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)
    config_path.write_text(
        config_path.read_text()
        + '\n[filter]\nfilters = ["duplicate_paragraphs", '
        + '{ kind = "pattern", pattern = "^Drop" }, '
        + '{ kind = "short_paragraphs", minimum_characters = 2 }]\n'
    )
    chunks: list[JsonObject] = [
        *stream_chunks("Hello one.\n\nHello two."),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(config_path),
            "--no-cache",
            "--verbose",
        ],
        cache_environment(tmp_path),
        io.StringIO("Keep one\n\nKeep one\n\nDrop 12\n\nx\n\nKeep two"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Hello one.\n\nHello two.\n"
    assert len(http.requests) == 1
    request_text = http.requests[0].body.decode("utf-8")
    assert "Keep one" in request_text
    assert "Keep two" in request_text
    assert "Drop 12" not in request_text
    log = stderr.getvalue()
    assert "filter 'duplicate_paragraphs': removed 1 of 5 paragraph(s)" in log
    assert "filter 'pattern': removed 1 of 5 paragraph(s)" in log
    assert "filter 'short_paragraphs': removed 1 of 5 paragraph(s)" in log
    assert "removed paragraph 2: 'Keep one'" in log


def test_rejoin_filter_merges_split_paragraphs_before_translation(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)
    config_path.write_text(
        config_path.read_text()
        + '\n[filter]\nfilters = [{ kind = "rejoin_paragraphs" }]\n'
    )
    chunks: list[JsonObject] = [
        *stream_chunks('He said: "Hello."\n\nGoodbye.'),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(config_path),
            "--no-cache",
            "--verbose",
        ],
        cache_environment(tmp_path),
        io.StringIO("他说道：\n“你好。”\n再见。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == 'He said: "Hello."\n\nGoodbye.\n'
    assert len(http.requests) == 1
    request_body = json.loads(http.requests[0].body.decode("utf-8"))
    request_text = json.dumps(request_body, ensure_ascii=False)
    assert "他说道：“你好。”" in request_text
    assert "再见。" in request_text
    log = stderr.getvalue()
    assert "filter 'rejoin_paragraphs': merged 1 of 3 paragraph(s)" in log
    assert (
        "filter 'rejoin_paragraphs': merged paragraph 2 into the previous: "
        "'“你好。”'" in log
    )


def test_filter_script_runs_before_dry_run_planning(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    script = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write(sys.stdin.read().replace('noise', ''))",
    ]
    config_path.write_text(
        config_path.read_text() + "\n[filter]\nscript = " + json.dumps(script) + "\n"
    )
    state, stdout, stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--dry-run"], "keep noise"
    )
    assert state.kind is ExitKind.SUCCESS
    assert "filter script: 10 -> 5 character(s)" in stderr
    assert "source: 5 character(s), 1 paragraph(s)" in stdout
    assert "noise" not in stdout


def test_filter_errors_are_fatal(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    script = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('broken filter'); sys.exit(7)",
    ]
    config_path.write_text(
        config_path.read_text() + "\n[filter]\nscript = " + json.dumps(script) + "\n"
    )
    state, stdout, _stderr = run_l2l(tmp_path, ["-c", str(config_path)])
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout == ""
    assert "exited with status 7" in final_message(state)
    assert "stderr: broken filter" in final_message(state)

    config_path.write_text(
        CONFIG_TEXT + '\n[filter]\nfilters = [{ kind = "pattern", pattern = ".*" }]\n'
    )
    state, stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--dry-run"], "Everything must go"
    )
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert stdout == ""
    assert "filtering removed all text" in final_message(state)
    assert "refusing to translate an empty document" in final_message(state)


def test_validation_mode_controls_the_cli_outcome(tmp_path: Path) -> None:
    bad = "One.\n\nTwo."
    chunks: list[JsonObject] = [
        *stream_chunks(bad),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    config_path = tmp_path / "ensure.toml"
    config_path.write_text(CONFIG_TEXT + "\n[options]\nensure_paragraphs = true\n")
    for best_effort, expected_kind, expected_output, expected_log in (
        (
            False,
            ExitKind.RUNTIME_ERROR,
            "",
            "still failed validation after 2 repair attempt(s)",
        ),
        (True, ExitKind.SUCCESS, bad + "\n", "Keeping the last reply, uncached"),
    ):
        http = FakeHttp([FakeStreamResponse(chunks)])
        stdout, stderr = io.StringIO(), io.StringIO()
        arguments = [
            "-c",
            str(config_path),
            "--no-cache",
        ] + (["--best-effort"] if best_effort else [])
        state = cli.main(
            arguments,
            {},
            io.StringIO("你好。"),
            stdout,
            stderr,
            time.time,
            http.open,
        ).run()
        assert state.kind is expected_kind
        assert stdout.getvalue() == expected_output
        logged = stderr.getvalue()
        assert "failed validation 2 time(s)" in logged
        terminal_log = (
            logged if state.kind is ExitKind.SUCCESS else final_message(state)
        )
        assert expected_log in terminal_log
        assert len(http.requests) == 6


def test_plain_call_end_to_end(tmp_path: Path) -> None:
    body: JsonObject = {
        "choices": [{"message": {"content": "Plain."}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
    }
    http = FakeHttp([FakePlainResponse(body)])
    stdout, stderr = io.StringIO(), io.StringIO()
    plain_config = write_config(tmp_path)
    plain_config.write_text(
        CONFIG_TEXT.replace(
            'model = "m"\n', 'model = "m"\nparams = { stream = false }\n'
        )
    )
    state = cli.main(
        [
            "-c",
            str(plain_config),
            "--no-cache",
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue() == "Plain.\n"
    assert json.loads(http.requests[0].body)["stream"] is False


def test_cache_roundtrip_across_runs(tmp_path: Path) -> None:
    body: JsonObject = {
        "choices": [{"message": {"content": "Hello."}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
    }
    http = FakeHttp(
        [
            FakeStreamResponse(
                [
                    *stream_chunks("Hello."),
                    {"choices": [{"delta": {}}], "usage": body["usage"]},
                ]
            )
        ]
    )
    flags = [
        "-c",
        str(write_config(tmp_path)),
    ]

    first_stdout, first_stderr = io.StringIO(), io.StringIO()
    first = cli.main(
        flags,
        {},
        io.StringIO("你好。"),
        first_stdout,
        first_stderr,
        time.time,
        http.open,
    ).run()
    assert first.kind is ExitKind.SUCCESS
    assert first_stdout.getvalue().strip() == "Hello."

    def refusing_open(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        raise AssertionError("cache should have served the second run")

    second_stdout, second_stderr = io.StringIO(), io.StringIO()
    second = cli.main(
        flags,
        {},
        io.StringIO("你好。"),
        second_stdout,
        second_stderr,
        time.time,
        refusing_open,
    ).run()
    assert second.kind is ExitKind.SUCCESS
    assert second_stdout.getvalue().strip() == "Hello."
    assert "prompt=0, completion=0" in second_stderr.getvalue()


def test_translation_request_carries_glossary_block(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text(
        '[{"original": "南京", "translated": "Nanjing"}]', encoding="utf-8"
    )
    chunks: list[JsonObject] = [
        *stream_chunks("Hello."),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_config(tmp_path)),
            "--no-cache",
            "--glossary",
            str(glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好南京。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    system = payload["messages"][0]["content"]
    assert "Glossary (mandatory)" in system
    assert '- 南京 = "Nanjing"' in system


def glossary_substitution_config(
    options_setting: str = "", pass_setting: str = ""
) -> str:
    config = CONFIG_TEXT
    if options_setting:
        config += "\n[options]\n" + f"substitute_glossary_terms = {options_setting}\n"
    if pass_setting:
        config = config.replace(
            'instruction = "Translate to {target_language}."',
            'instruction = "Translate to {target_language}."\n'
            + f"substitute_glossary_terms = {pass_setting}",
        )
    return config


def run_glossary_substitution_request(
    tmp_path: Path, config_text: str
) -> tuple[FakeHttp, ExitState, str]:
    glossary = tmp_path / "glossary.json"
    glossary.write_text(
        '[{"original": "南京", "translated": "Nanjing"}, {"original": "拳法"}]',
        encoding="utf-8",
    )
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(config_text)
    chunks: list[JsonObject] = [
        *stream_chunks("Hello."),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(config_path),
            "--no-cache",
            "--glossary",
            str(glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好南京。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    return http, state, stdout.getvalue()


def test_translation_request_substitutes_glossary_terms(tmp_path: Path) -> None:
    http, _state, _stdout = run_glossary_substitution_request(
        tmp_path, glossary_substitution_config("true")
    )
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    system = payload["messages"][0]["content"]
    user = payload["messages"][1]["content"]
    assert "Glossary (mandatory)" in system
    assert '- 南京 = "Nanjing"' in system
    assert "Nanjing" in user
    assert "南京" not in user


def test_translation_request_without_substitution_keeps_source(tmp_path: Path) -> None:
    http, _state, _stdout = run_glossary_substitution_request(
        tmp_path, glossary_substitution_config()
    )
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    user = payload["messages"][1]["content"]
    assert "南京" in user
    assert "Nanjing" not in user


def test_pass_substitute_glossary_terms_overrides_options(tmp_path: Path) -> None:
    http, _state, _stdout = run_glossary_substitution_request(
        tmp_path, glossary_substitution_config("true", "false")
    )
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    user = payload["messages"][1]["content"]
    assert "南京" in user
    assert "Nanjing" not in user


@pytest.mark.parametrize(
    ("pass_table", "problem"),
    [
        ('mode = "analysis"\nsubstitute_glossary_terms = true', "applies only"),
        ('substitute_glossary_terms = "yes"', "must be true or false"),
    ],
)
def test_substitute_glossary_terms_config_errors(
    tmp_path: Path, pass_table: str, problem: str
) -> None:
    config_path = tmp_path / "broken.toml"
    config_path.write_text(CONFIG_TEXT + "\n[pass.prep]\n" + pass_table + "\n")
    state, _stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--check-config"]
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert f"substitute_glossary_terms {problem}" in final_message(state)


def run_extract_glossary(
    tmp_path: Path,
    arguments: list[str],
    http: FakeHttp,
    stdin: str = "book text",
) -> tuple[ExitState, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_config(tmp_path)),
            *arguments,
        ],
        cache_environment(tmp_path),
        io.StringIO(stdin),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    return state, stdout.getvalue(), stderr.getvalue()


def run_extract_glossary_with_config(
    tmp_path: Path,
    config_path: Path,
    arguments: list[str],
    http: FakeHttp,
    stdin: str = "book text",
) -> tuple[ExitState, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(config_path),
            *arguments,
        ],
        cache_environment(tmp_path),
        io.StringIO(stdin),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    return state, stdout.getvalue(), stderr.getvalue()


def glossary_reply(entries: list[JsonObject]) -> FakeStreamResponse:
    chunks: list[JsonObject] = [
        *stream_chunks("```json\n" + json.dumps(entries, ensure_ascii=False) + "\n```"),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    return FakeStreamResponse(chunks)


def test_extract_glossary_happy_path(tmp_path: Path) -> None:
    carried = tmp_path / "generic.json"
    carried.write_text(
        '[{"original": "南京", "translated": "Nanjing"}]', encoding="utf-8"
    )
    output = tmp_path / "book-glossary.json"
    http = FakeHttp(
        [
            glossary_reply(
                [
                    {
                        "original": "林黛玉",
                        "translated": "Lin Daiyu",
                        "pronouns": "she/her",
                    }
                ]
            )
        ]
    )
    state, _, _stderr = run_extract_glossary(
        tmp_path,
        ["--extract-glossary", str(output), "--glossary", str(carried)],
        http,
    )
    assert state.kind is ExitKind.SUCCESS
    document = json.loads(output.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["南京", "林黛玉"]
    assert document[1]["pronouns"] == "she/her"
    assert f"wrote 2 glossary entries to {output}" in final_message(state)
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    user_message = payload["messages"][1]["content"]
    assert payload["model"] == "m"
    assert "Target language: English" in user_message
    assert "南京" not in user_message
    assert "book text" in user_message


def test_extract_glossary_target_language_reaches_the_payload(tmp_path: Path) -> None:
    output = tmp_path / "book-glossary.json"
    http = FakeHttp([glossary_reply([{"original": "南京", "translated": "Nanjing"}])])
    french_config = write_config(tmp_path)
    french_config.write_text(
        CONFIG_TEXT.replace('target_language = "English"', 'target_language = "French"')
    )
    state, _, _ = run_extract_glossary_with_config(
        tmp_path, french_config, ["--extract-glossary", str(output)], http
    )
    assert state.kind is ExitKind.SUCCESS
    payload = json.loads(http.requests[0].body.decode("utf-8"))
    assert "Target language: French" in payload["messages"][1]["content"]


def test_extract_glossary_invalid_reply_exits_one(tmp_path: Path) -> None:
    output = tmp_path / "book-glossary.json"
    chunks: list[JsonObject] = [
        *stream_chunks("not json"),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    state, _, _stderr = run_extract_glossary(
        tmp_path, ["--extract-glossary", str(output)], http
    )
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert "not valid JSON" in final_message(state)
    assert not output.exists()


def test_extract_glossary_empty_stdin_exits_two(tmp_path: Path) -> None:
    output = tmp_path / "book-glossary.json"
    state, _, _stderr = run_l2l(
        tmp_path,
        ["-c", str(write_config(tmp_path)), "--extract-glossary", str(output)],
        "",
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "requires text on stdin" in final_message(state)
    assert not output.exists()


def test_extract_glossary_ignores_pipeline_passes(tmp_path: Path) -> None:
    output = tmp_path / "book-glossary.json"
    http = FakeHttp([glossary_reply([{"original": "南京", "translated": "Nanjing"}])])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--extract-glossary",
            str(output),
        ],
        cache_environment(tmp_path),
        io.StringIO("book text"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert json.loads(output.read_text(encoding="utf-8")) == [
        {
            "original": "南京",
            "translated": "Nanjing",
            "pronouns": None,
            "notes": None,
            "type": "other",
        }
    ]


UPDATE_GLOSSARY_CONFIG_TEXT: Final = CONFIG_TEXT.replace(
    '\n[pass.translate]\nmode = "translate"\n'
    'instruction = "Translate to {target_language}."',
    "\n[pass.glossary]\n"
    'mode = "update_glossary"\n'
    "\n[pass.translate]\n"
    'mode = "translate"\n'
    'instruction = "Translate to {target_language}."',
)


def french_update_glossary_config(tmp_path: Path) -> Path:
    config_path = write_update_glossary_config(tmp_path)
    config_path.write_text(
        UPDATE_GLOSSARY_CONFIG_TEXT.replace(
            'target_language = "English"', 'target_language = "French"'
        )
    )
    return config_path


def write_update_glossary_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(UPDATE_GLOSSARY_CONFIG_TEXT)
    return config_path


def run_update_glossary_pass(
    tmp_path: Path,
    config_path: Path,
    glossary: Path,
    http: FakeHttp,
    *extra_arguments: str,
    use_cache: bool = False,
    stdin: str = "你好。",
) -> tuple[ExitState, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(config_path),
            *(() if use_cache else ("--no-cache",)),
            "--glossary",
            str(glossary),
            *extra_arguments,
        ],
        cache_environment(tmp_path),
        io.StringIO(stdin),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    return state, stdout.getvalue(), stderr.getvalue()


def translation_response(text: str) -> FakeStreamResponse:
    return FakeStreamResponse(with_usage(stream_chunks(text), USAGE))


def test_update_glossary_pass_updates_file_and_flows_into_later_passes(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text(
        '[{"original": "南京", "translated": "Nanjing"}]', encoding="utf-8"
    )
    http = FakeHttp(
        [
            glossary_reply(
                [
                    {"original": "南京", "translated": "Nanking"},
                    {"original": "大观园", "translated": "Grand View Garden"},
                ]
            ),
            translation_response("Hello."),
        ]
    )
    state, stdout, stderr = run_update_glossary_pass(
        tmp_path,
        french_update_glossary_config(tmp_path),
        glossary,
        http,
        stdin="你好南京大观园。",
    )
    assert state.kind is ExitKind.SUCCESS
    assert stdout.strip() == "Hello."

    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["南京", "大观园"]
    assert document[0]["translated"] == "Nanjing"
    assert document[1]["translated"] == "Grand View Garden"

    extraction_payload = json.loads(http.requests[0].body)
    extraction_system = extraction_payload["messages"][0]["content"]
    extraction_instruction = build_settings().glossary_extraction_instruction
    assert extraction_system.startswith(extraction_instruction)
    assert extraction_system != extraction_instruction
    extraction_user = extraction_payload["messages"][1]["content"]
    assert "Target language: French" in extraction_user
    assert "Already known names" not in extraction_user

    translation_payload = json.loads(http.requests[1].body)
    translation_system = translation_payload["messages"][0]["content"]
    assert '- 南京 = "Nanjing"' in translation_system
    assert '- 大观园 = "Grand View Garden"' in translation_system

    assert "Starting pass 1/2 [glossary]..." in stderr
    assert "Starting pass 2/2 [translate]..." in stderr
    assert "TOTAL" in final_message(state)


def test_update_glossary_pass_writes_only_the_first_glossary_file(
    tmp_path: Path,
) -> None:
    first_glossary = tmp_path / "first.json"
    first_glossary.write_text(
        '[{"original": "南京", "translated": "Nanjing"}]', encoding="utf-8"
    )
    second_glossary = tmp_path / "second.json"
    second_glossary.write_text(
        '[{"original": "长城", "translated": "Great Wall"}]', encoding="utf-8"
    )
    extraction = glossary_reply(
        [{"original": "大观园", "translated": "Grand View Garden"}]
    )
    translation_chunks: list[JsonObject] = [
        *stream_chunks("Hello."),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([extraction, FakeStreamResponse(translation_chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--no-cache",
            "--glossary",
            str(first_glossary),
            "--glossary",
            str(second_glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue().strip() == "Hello."

    first_document = json.loads(first_glossary.read_text(encoding="utf-8"))
    assert [item["original"] for item in first_document] == [
        "南京",
        "长城",
        "大观园",
    ]
    assert first_document[0]["translated"] == "Nanjing"
    assert first_document[2]["translated"] == "Grand View Garden"
    assert json.loads(second_glossary.read_text(encoding="utf-8")) == [
        {"original": "长城", "translated": "Great Wall"}
    ]


def test_update_glossary_pass_applies_the_include_types_filter(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(
        UPDATE_GLOSSARY_CONFIG_TEXT.replace(
            'target_language = "English"',
            'target_language = "French"',
        ).replace(
            'mode = "update_glossary"',
            'mode = "update_glossary"\ninclude_types = ["character"]',
        )
    )
    http = FakeHttp(
        [
            glossary_reply(
                [
                    {
                        "original": "林黛玉",
                        "translated": "Lin Daiyu",
                        "type": "character",
                    },
                    {
                        "original": "大观园",
                        "translated": "Grand View Garden",
                        "type": "place",
                    },
                ]
            ),
            translation_response("Hello."),
        ]
    )
    state, stdout, _ = run_update_glossary_pass(
        tmp_path,
        config_path,
        glossary,
        http,
        stdin="你好林黛玉。",
    )
    assert state.kind is ExitKind.SUCCESS
    assert stdout.strip() == "Hello."

    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["林黛玉"]

    translation_system = json.loads(http.requests[1].body)["messages"][0]["content"]
    assert '- 林黛玉 = "Lin Daiyu"' in translation_system
    assert "大观园" not in translation_system


@pytest.mark.parametrize(
    ("extra_arguments", "requests_structured_output"),
    [((), True), (("--no-structured-output",), False)],
)
def test_update_glossary_pass_response_format_follows_the_flag(
    tmp_path: Path,
    extra_arguments: tuple[str, ...],
    requests_structured_output: bool,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    http = FakeHttp(
        [
            glossary_reply([{"original": "大观园", "translated": "G"}]),
            translation_response("Hello."),
        ]
    )
    state, _stdout, _stderr = run_update_glossary_pass(
        tmp_path,
        write_update_glossary_config(tmp_path),
        glossary,
        http,
        *extra_arguments,
    )
    assert state.kind is ExitKind.SUCCESS
    payload = json.loads(http.requests[0].body)
    assert ("response_format" in payload) is requests_structured_output


def test_update_glossary_pass_target_language_overrides_the_global_language(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(
        UPDATE_GLOSSARY_CONFIG_TEXT.replace(
            'target_language = "English"',
            'target_language = "French"',
        ).replace(
            'mode = "update_glossary"',
            'mode = "update_glossary"\ntarget_language = "Chinese"',
        )
    )
    http = FakeHttp(
        [
            glossary_reply([{"original": "大观园", "translated": "G"}]),
            translation_response("Hello."),
        ]
    )
    state, _stdout, _stderr = run_update_glossary_pass(
        tmp_path, config_path, glossary, http
    )
    assert state.kind is ExitKind.SUCCESS
    payload = json.loads(http.requests[0].body)
    assert "Target language: Chinese" in payload["messages"][1]["content"]


def test_update_glossary_pass_without_glossary_flag_exits_two(
    tmp_path: Path,
) -> None:
    state, stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(write_update_glossary_config(tmp_path)), "--dry-run"]
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert (
        "an update_glossary pass requires at least one --glossary file on the "
        "command line" in final_message(state)
    )


def test_dry_run_shows_update_glossary_pass(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    state, stdout, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--dry-run",
            "--glossary",
            str(glossary),
        ],
    )
    assert state.kind is ExitKind.SUCCESS
    assert (
        "pass 1/2 [glossary]: target language English (scripts: Latin), "
        "mode=update_glossary, 1 call with the whole document" in stdout
    )
    assert (
        "pass 2/2 [translate]: target language English (scripts: Latin), "
        "mode=translate, 1 unit(s)" in stdout
    )


def test_update_glossary_extraction_reply_is_cached_across_runs(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")

    def run() -> tuple[ExitState, str, int]:
        http = FakeHttp(
            [
                glossary_reply([{"original": "大观园", "translated": "G"}]),
                translation_response("Hello."),
            ]
        )
        state, stdout, _stderr = run_update_glossary_pass(
            tmp_path,
            write_update_glossary_config(tmp_path),
            glossary,
            http,
            use_cache=True,
        )
        return state, stdout, len(http.requests)

    first_state, first_output, first_calls = run()
    second_state, second_output, second_calls = run()
    assert (first_state.kind, second_state.kind) == (ExitKind.SUCCESS, ExitKind.SUCCESS)
    assert first_output == second_output == "Hello.\n"
    assert (first_calls, second_calls) == (2, 0)
    document = json.loads(glossary.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["大观园"]


def test_parse_arguments_rejects_invalid_or_conflicting_modes() -> None:
    invalid_argument_groups = (
        (["--nope"], "invalid arguments"),
        (["-c", "cfg.toml", "--max"], "invalid arguments"),
        (
            ["-c", "cfg.toml", "--dry-run", "--extract-glossary", "glossary.json"],
            "--extract-glossary cannot be combined with --dry-run",
        ),
        (
            ["-c", "cfg.toml", "--check-config", "--prune-cache", "7"],
            "cannot be combined with",
        ),
        (
            ["-c", "cfg.toml", "--check-config", "--extract-glossary", "g.json"],
            "cannot be combined with",
        ),
        (["-c", "cfg.toml", "--check-config", "--dry-run"], "cannot be combined with"),
        (
            ["-c", "cfg.toml", "--prune-cache", "7", "--extract-glossary", "g.json"],
            "cannot be combined with",
        ),
        (["-c", "cfg.toml", "--prune-cache", "7", "--dry-run"], "cannot be combined"),
        (
            ["-c", "cfg.toml", "--prune-logs", "7", "--dry-run"],
            "cannot be combined",
        ),
    )
    for arguments, fragment in invalid_argument_groups:
        result = cli.parse_arguments(arguments, {}).run()
        assert isinstance(result, Err)
        assert fragment in describe(result.error)


def test_parse_arguments_accepts_single_modes() -> None:
    for arguments in (
        ["-c", "cfg.toml", "--check-config"],
        ["-c", "cfg.toml", "--prune-cache", "7"],
        ["-c", "cfg.toml", "--prune-logs", "7"],
        ["-c", "cfg.toml", "--extract-glossary", "glossary.json"],
        ["-c", "cfg.toml", "--dry-run"],
    ):
        result = cli.parse_arguments(arguments, {}).run()
        assert isinstance(result, Ok)
        assert isinstance(result.value, Arguments)


def test_main_prints_version_and_help_without_http(tmp_path: Path) -> None:
    for arguments, expected in (
        (["--version"], "l2l " + __version__ + "\n"),
        (["--help"], "usage:"),
    ):
        state, stdout, stderr = run_l2l(tmp_path, arguments, "")
        assert state.kind is ExitKind.SUCCESS
        assert expected in stdout
        assert stderr == ""


def test_main_rejects_dry_run_with_extract_glossary_without_http(
    tmp_path: Path,
) -> None:
    state, stdout, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path / "l2l.toml"),
            "--dry-run",
            "--extract-glossary",
            str(tmp_path / "glossary.json"),
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert stdout == ""
    assert "l2l: --extract-glossary cannot be combined with --dry-run" in final_message(
        state
    )


@pytest.mark.parametrize(
    ("days", "pruned_count", "fresh_kept"),
    [(7, 1, True), (0, 2, False)],
)
def test_prune_logs_removes_old_logs(
    tmp_path: Path, days: int, pruned_count: int, fresh_kept: bool
) -> None:
    logs = tmp_path / "xdg-cache" / "l2l" / "logs"
    logs.mkdir(parents=True)
    stale = logs / "stale.log"
    stale.write_text("old", encoding="utf-8")
    month_ago = time.time() - 30 * 86400
    os.utime(stale, (month_ago, month_ago))
    fresh = logs / "fresh.log"
    fresh.write_text("new", encoding="utf-8")

    state, _, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-logs",
            str(days),
        ],
    )
    assert state.kind is ExitKind.SUCCESS
    # "run log" matches both the singular and plural forms of the message.
    assert f"pruned {pruned_count} run log" in final_message(state)
    assert not stale.exists()
    assert fresh.exists() is fresh_kept


def test_prune_logs_rejects_negative_days(tmp_path: Path) -> None:
    state, _, _stderr = run_l2l(
        tmp_path,
        [
            "-c",
            str(tmp_path),
            "--prune-logs",
            "-1",
        ],
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "invalid arguments" in final_message(state)


def test_cli_exits_with_program_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_main(*arguments: object) -> IO[ExitState]:
        return io_pure(ExitState(ExitKind.RUNTIME_ERROR))

    exits: list[int] = []
    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "exit", exits.append)
    cli.cli()
    assert exits == [1]


def test_cli_handles_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*arguments: object) -> NoReturn:
        raise KeyboardInterrupt

    exits: list[int] = []
    monkeypatch.setattr(cli, "main", interrupted)
    monkeypatch.setattr(sys, "exit", exits.append)
    cli.cli()
    assert exits == [130]


def test_cli_handles_broken_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*arguments: object) -> NoReturn:
        raise BrokenPipeError

    def refusing_open(path: object, flags: int) -> int:
        return -1

    def detached_dup2(file_descriptor: int, target: int) -> None:
        return None

    exits: list[int] = []
    monkeypatch.setattr(cli, "main", broken)
    monkeypatch.setattr(os, "open", refusing_open)
    monkeypatch.setattr(os, "dup2", detached_dup2)
    monkeypatch.setattr(sys, "exit", exits.append)
    cli.cli()
    assert exits == [141]


def test_parse_args_without_config_selects_the_default_explicitly() -> None:
    parsed = cli.parse_args([]).run()
    assert isinstance(parsed, Ok)
    assert parsed.value.config == DefaultConfigPath()


def test_parse_args_defaults_and_short_flags() -> None:
    defaults = cli.parse_args(["-c", "cfg.toml", "--no-cache", "-v"]).run()
    assert isinstance(defaults, Ok)
    assert defaults.value.command == TranslateCommand(dry_run=False)
    assert defaults.value.config == ExplicitConfigPath("cfg.toml")
    assert defaults.value.no_cache
    assert defaults.value.verbose
    pruned = cli.parse_args(["-c", "cfg.toml", "--prune-logs", "0"]).run()
    assert isinstance(pruned, Ok)
    assert pruned.value.command == PruneLogsCommand(0)

    arguments = cli.parse_args(
        [
            "-c",
            "cfg.toml",
            "-g",
            "first.json",
            "-g",
            "second.json",
            "-b",
            "-p",
            "-n",
            "-v",
        ]
    ).run()
    assert isinstance(arguments, Ok)
    parsed = arguments.value
    assert parsed.command == TranslateCommand(dry_run=True)
    assert parsed.config == ExplicitConfigPath("cfg.toml")
    assert parsed.glossary == ("first.json", "second.json")
    assert parsed.best_effort
    assert parsed.print_log_path
    assert parsed.verbose


def test_parse_args_glossary_and_extract_default_to_state_home() -> None:
    environment = {"XDG_STATE_HOME": "/xdg-state"}
    glossary_only = cli.parse_args(["-c", "cfg.toml", "-g"], environment).run()
    assert isinstance(glossary_only, Ok)
    assert glossary_only.value.glossary == ("/xdg-state/l2l/glossary.json",)
    assert glossary_only.value.default_glossary == "/xdg-state/l2l/glossary.json"

    extract_only = cli.parse_args(["-c", "cfg.toml", "-E"], environment).run()
    assert isinstance(extract_only, Ok)
    assert extract_only.value.command == ExtractGlossaryCommand(
        "/xdg-state/l2l/glossary.json"
    )

    without_flags = cli.parse_args(["-c", "cfg.toml"], environment).run()
    assert isinstance(without_flags, Ok)
    assert without_flags.value.glossary == ()
    assert without_flags.value.command == TranslateCommand(dry_run=False)


def test_extract_glossary_defaults_to_state_home(tmp_path: Path) -> None:
    state_home = tmp_path / "xdg-state"
    http = FakeHttp([glossary_reply([{"original": "大观园", "translated": "G"}])])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        ["-c", str(write_config(tmp_path)), "-E"],
        {**cache_environment(tmp_path), "XDG_STATE_HOME": str(state_home)},
        io.StringIO("book text"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    output = state_home / "l2l" / "glossary.json"
    assert state.kind is ExitKind.SUCCESS
    document = json.loads(output.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["大观园"]
    assert f"wrote 1 glossary entries to {output}" in final_message(state)


def test_update_glossary_pass_defaults_to_state_home(tmp_path: Path) -> None:
    state_home = tmp_path / "xdg-state"
    http = FakeHttp(
        [
            glossary_reply([{"original": "大观园", "translated": "Grand View Garden"}]),
            translation_response("Hello."),
        ]
    )
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--no-cache",
            "-g",
        ],
        {**cache_environment(tmp_path), "XDG_STATE_HOME": str(state_home)},
        io.StringIO("你好大观园。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    output = state_home / "l2l" / "glossary.json"
    assert state.kind is ExitKind.SUCCESS
    assert stdout.getvalue().strip() == "Hello."
    document = json.loads(output.read_text(encoding="utf-8"))
    assert [item["original"] for item in document] == ["大观园"]


def test_update_glossary_pass_with_malformed_reply_exits_one(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    chunks: list[JsonObject] = [
        *stream_chunks("not json at all"),
        {"choices": [{"delta": {}}], "usage": USAGE},
    ]
    http = FakeHttp([FakeStreamResponse(chunks)])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--no-cache",
            "--glossary",
            str(glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert "not valid JSON" in final_message(state)
    assert json.loads(glossary.read_text(encoding="utf-8")) == []
    assert len(http.requests) == 1


def test_update_glossary_pass_reports_a_failed_extraction_call(
    tmp_path: Path,
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")
    requests: list[HttpRequest] = []

    def unreachable_open(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        requests.append(request)
        return fail_http("unreachable", "down")

    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--no-cache",
            "--glossary",
            str(glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        unreachable_open,
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert "could not reach endpoint: down" in final_message(state)
    assert json.loads(glossary.read_text(encoding="utf-8")) == []
    assert len(requests) == 3


def test_update_glossary_pass_reports_a_glossary_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    glossary = tmp_path / "glossary.json"
    glossary.write_text("[]", encoding="utf-8")

    def failing_write(path: str, content: str) -> IO[Result[None, TranslationError]]:
        return io_result(
            Err(
                FileError(
                    path,
                    "write glossary file",
                    "[Errno 13] Permission denied",
                )
            )
        )

    monkeypatch.setattr(pipeline, "write_glossary_file", failing_write)
    http = FakeHttp([glossary_reply([{"original": "大观园", "translated": "G"}])])
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "-c",
            str(write_update_glossary_config(tmp_path)),
            "--no-cache",
            "--glossary",
            str(glossary),
        ],
        cache_environment(tmp_path),
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        http.open,
    ).run()
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert "could not write glossary file" in final_message(state)
    assert json.loads(glossary.read_text(encoding="utf-8")) == []
    assert len(http.requests) == 1


def test_unknown_target_language_warns_on_stderr(tmp_path: Path) -> None:
    zorblaxian_config = write_config(tmp_path)
    zorblaxian_config.write_text(
        CONFIG_TEXT.replace(
            'target_language = "English"', 'target_language = "Zorblaxian"'
        )
    )
    state, stdout, stderr = run_l2l(
        tmp_path,
        ["-c", str(zorblaxian_config), "--dry-run"],
    )
    assert state.kind is ExitKind.SUCCESS
    assert "target language Zorblaxian (scripts: unknown)" in stdout
    assert "warning: target language Zorblaxian is not recognized" in stderr


def test_target_language_separates_the_cache_and_fills_the_prompt(
    tmp_path: Path,
) -> None:
    http = FakeHttp(
        [
            FakeStreamResponse(
                [
                    *stream_chunks("Hello."),
                    {
                        "choices": [{"delta": {}}],
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "cost": 0.0,
                        },
                    },
                ]
            )
        ]
    )

    def run(language: str) -> ExitState:
        language_config = tmp_path / f"{language}.toml"
        language_config.write_text(
            CONFIG_TEXT.replace(
                'target_language = "English"', f'target_language = "{language}"'
            )
        )
        return cli.main(
            ["-c", str(language_config)],
            cache_environment(tmp_path),
            io.StringIO("你好。"),
            io.StringIO(),
            io.StringIO(),
            time.time,
            http.open,
        ).run()

    assert run("English").kind is ExitKind.SUCCESS
    assert run("French").kind is ExitKind.SUCCESS
    assert len(http.requests) == 2
    systems = [
        json.loads(request.body)["messages"][0]["content"] for request in http.requests
    ]
    assert systems == ["Translate to English.", "Translate to French."]


def test_check_config_shows_built_in_prompt_metadata(tmp_path: Path) -> None:
    config_path = tmp_path / "builtin.toml"
    config_path.write_text(
        CONFIG_TEXT.replace(
            'instruction = "Translate to {target_language}."', ""
        ).rstrip()
        + "\n",
    )
    config_path.write_text(
        config_path.read_text().replace(
            'target_language = "English"', 'target_language = "French"'
        )
    )
    state, stdout, _ = run_l2l(tmp_path, ["-c", str(config_path), "--check-config"])
    assert state.kind is ExitKind.SUCCESS
    assert "prompt=built-in role=translator" in stdout
    assert "prompt sections: role=built-in, task=built-in" in stdout
    assert "prompt omitted sections: source_guidance" in stdout
    assert (
        "Translate from the source language (identify it from the text) "
        "into French." in stdout
    )


def test_check_config_labels_custom_instructions_and_warns_on_unused_prompts(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "global-override.toml"
    config_path.write_text(CONFIG_TEXT + "\n[prompts]\n" + 'accuracy = "Replaced."\n')
    state, stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--check-config"]
    )
    assert state.kind is ExitKind.SUCCESS
    assert "prompt=custom instruction" in stdout
    assert "instruction text:" not in stdout
    assert "do not apply to the pass [translate]" in stdout


def test_check_config_shows_prompt_override_origins_and_warnings(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "overrides.toml"
    config_path.write_text(
        CONFIG_TEXT.replace('instruction = "Translate to {target_language}."', "")
        + "\n[prompts]\n"
        'style = ""\n'
        "\n[pass.review]\n"
        'mode = "review"\n'
        "\n[pass.review.prompts]\n"
        'accuracy = { file = "accuracy.txt" }\n',
    )
    (tmp_path / "accuracy.txt").write_text("Only keep the meaning exact.\n")
    config_path.write_text(
        config_path.read_text().replace(
            'target_language = "English"', 'target_language = "French"'
        )
    )
    state, stdout, _ = run_l2l(tmp_path, ["-c", str(config_path), "--check-config"])
    assert state.kind is ExitKind.SUCCESS
    assert "Only keep the meaning exact." in stdout
    assert "accuracy=pass-file" in stdout
    assert "prompt=built-in role=reviewer" in stdout
    assert "the empty prompt override for section style removes nothing" in stdout


def test_per_pass_prompts_on_custom_instruction_fail_config(tmp_path: Path) -> None:
    config_path = tmp_path / "per-pass-prompts.toml"
    config_path.write_text(
        CONFIG_TEXT + "\n[pass.translate.prompts]\n" + 'style = "Short sentences."\n'
    )
    state, _stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--check-config"]
    )
    assert state.kind is ExitKind.USAGE_ERROR
    assert "per-pass prompt overrides apply only to" in final_message(state)


def test_global_prompts_warn_on_custom_instruction_passes(tmp_path: Path) -> None:
    config_path = tmp_path / "global-override.toml"
    config_path.write_text(CONFIG_TEXT + "\n[prompts]\n" + 'accuracy = "Replaced."\n')
    state, stdout, _stderr = run_l2l(
        tmp_path, ["-c", str(config_path), "--check-config"]
    )
    assert state.kind is ExitKind.SUCCESS
    assert "do not apply to the pass [translate]" in stdout


def test_check_config_shows_resolved_style_and_guidance(tmp_path: Path) -> None:
    config_path = tmp_path / "styled.toml"
    config_path.write_text(
        'target_language = "en-AU"\n'
        'source_language = "Japanese"\n'
        "\n[api]\n"
        'base_url = "http://endpoint.test/v1"\n'
        'api_key = "secret-key"\n'
        'model = "m"\n'
        "max_tokens = 1000\n"
        "\n[style]\n"
        'formality = "informal"\n'
        'honorifics = "titles"\n'
        "\n[pass.translate]\n"
        'mode = "translate"\n'
        "\n[output]\n"
        'paragraphs = "approximate"\n'
        "maximum_characters = 300\n"
    )
    state, stdout, _ = run_l2l(tmp_path, ["-c", str(config_path), "--check-config"])
    assert state.kind is ExitKind.SUCCESS
    assert "style=formality:informal honorifics:titles register_fidelity:preserve" in (
        stdout
    )
    assert "Use Australian English spelling and conventions." in stdout
    assert "Render honorifics as natural titles" in stdout
    assert "Render onomatopoeia" in stdout
    assert "Write the translation in an informal register." in stdout
    assert (
        "output: paragraphs=approximate maximum_characters=300 "
        "paragraph_tolerance=1" in stdout
    )
    assert "Keep each output paragraph to at most 300 characters." in stdout
