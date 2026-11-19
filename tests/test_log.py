# SPDX-License-Identifier: CC0-1.0

import io
import re
import time
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from fakes import (
    FakeHttp,
    FakePlainResponse,
    FakeStreamResponse,
    make_console,
    make_context,
    no_sleep,
    stream_chunks,
    with_usage,
)

from l2l import cli
from l2l.effects import (
    RunLog,
    Sleep,
    close_run_log,
    log_error,
    open_run_log,
    run_log_write,
)
from l2l.errors import TranslationError, fail_http
from l2l.exit_state import ExitKind, ExitState
from l2l.http import chat
from l2l.monads import IO, Ok, Result
from l2l.text import Usage
lazy from l2l.json_values import JsonObject

if TYPE_CHECKING:
    from l2l.context import HttpRequest, HttpResponse, OpenHTTP

USAGE: Final = MappingProxyType(
    {"prompt_tokens": 5, "completion_tokens": 6, "cost": 0.2}
)

CONFIG_TEXT: Final = (
    'target_language = "English"\n'
    "\n[api]\n"
    'base_url = "http://endpoint.test/v1"\n'
    'api_key = "secret-key"\n'
    'model = "m"\n'
    "max_tokens = 1000\n"
    "\n[pass.translate]\n"
    'mode = "translate"\n'
    'instruction = "Translate."'
)


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "l2l.toml"
    config_path.write_text(CONFIG_TEXT)
    return config_path


def run_l2l(
    config_path: Path,
    tmp_path: Path,
    open_http: OpenHTTP,
    flags: list[str],
    sleep: Sleep = no_sleep,
) -> tuple[ExitState, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    state = cli.main(
        [
            "--config",
            str(config_path),
            *flags,
        ],
        {"XDG_CACHE_HOME": str(tmp_path / "cache-home")},
        io.StringIO("你好。"),
        stdout,
        stderr,
        time.time,
        open_http,
        sleep,
    ).run()
    return state, stdout.getvalue(), stderr.getvalue()


def test_run_log_captures_stream_request_and_response(tmp_path: Path) -> None:
    chunks = with_usage(stream_chunks("Hello."), USAGE)
    http = FakeHttp([FakeStreamResponse(chunks)])
    state, _, _ = run_l2l(write_config(tmp_path), tmp_path, http.open, ["--no-cache"])
    assert state.kind is ExitKind.SUCCESS

    logs = list((tmp_path / "cache-home" / "l2l" / "logs").glob("*.log"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    assert "REQUEST (stream)" in content
    assert '"model": "m"' in content
    assert '"stream": true' in content
    assert "secret-key" not in content
    assert 'data: {"choices": [{"delta": {"content": "Hello."}}]}' in content


def test_run_log_captures_plain_request_and_response(tmp_path: Path) -> None:
    console, _ = make_console()
    body: JsonObject = {
        "choices": [{"message": {"content": "Plain"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
    }
    http = FakeHttp([FakePlainResponse(body)])
    log = open_run_log(str(tmp_path), time.time).run()
    run_context = make_context(console, http.open, log=log)
    result = chat(run_context, "sys", "user", "m", {"stream": False}, Usage()).run()
    assert isinstance(result, Ok)
    close_run_log(log).run()
    content = Path(log.path).read_text(encoding="utf-8")
    assert "REQUEST" in content
    assert '"stream": false' in content
    assert "RESPONSE" in content
    assert '"Plain"' in content


def test_run_log_captures_http_error(tmp_path: Path) -> None:
    def open_fail(
        request: HttpRequest, timeout: float
    ) -> Result[HttpResponse, TranslationError]:
        return fail_http("unreachable", "down")

    slept: list[float] = []

    def record_sleep(seconds: float) -> IO[None]:
        slept.append(seconds)
        return IO(lambda: None)

    state, _, _ = run_l2l(
        write_config(tmp_path), tmp_path, open_fail, ["--no-cache"], record_sleep
    )
    assert state.kind is ExitKind.RUNTIME_ERROR
    assert len(slept) == 2

    logs = list((tmp_path / "cache-home" / "l2l" / "logs").glob("*.log"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    assert "REQUEST (stream)" in content
    assert "ERROR" in content
    assert "could not reach endpoint: down" in content


def test_log_path_printing_flags(tmp_path: Path) -> None:
    for arguments, expected in (
        (["--no-cache", "-p"], True),
        (["-p"], True),
        (["--no-cache", "-V"], False),
        (["--no-cache"], False),
    ):
        http = FakeHttp(
            [FakeStreamResponse(with_usage(stream_chunks("Hello."), USAGE))]
        )
        state, _, stderr = run_l2l(
            write_config(tmp_path), tmp_path, http.open, arguments
        )
        assert state.kind is ExitKind.SUCCESS
        assert ("l2l: log:" in stderr) is expected
        if expected:
            match = re.search(r"l2l: log: (\S+)", stderr)
            assert match is not None
            assert Path(match.group(1)).exists()


def test_run_log_write_ignores_absent_path() -> None:
    run_log_write(RunLog("", time.time), "x").run()
    log_error(RunLog("", time.time), "boom").run()


def parsed_print_log_path(arguments: list[str]) -> bool:
    parsed = cli.parse_args(arguments).run()
    assert isinstance(parsed, Ok)
    return parsed.value.print_log_path


def test_parse_args_print_log_path() -> None:
    assert parsed_print_log_path(["-c", "cfg.toml", "-p"])
    assert parsed_print_log_path(["-c", "cfg.toml", "--print-log-path"])
    assert not parsed_print_log_path(["-c", "cfg.toml"])
