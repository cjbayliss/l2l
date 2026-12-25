# SPDX-License-Identifier: CC0-1.0

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Final, NoReturn, final
lazy from pathlib import Path

lazy import pytest

from l2l import effects
from l2l.effects import (
    CacheMiss,
    FileAgeProblem,
    FileDisappeared,
    append_text_file,
    cache_entry_paths,
    cache_read,
    cache_write,
    copy_file,
    ensure_directory,
    entry_paths,
    file_age,
    load_glossary_json,
    load_toml,
    path_is_directory,
    read_text_file,
    remove_file,
    remove_file_if_older,
    replace_file,
    resolve_cache_directory,
    run_filter_script,
    run_log_paths,
    run_process,
    stream_isatty,
    user_config_path,
    write_text_file,
)
from l2l.errors import FileError, FilterError, describe
from l2l.monads import Err, Ok
from l2l.text import cache_path

WRITER_COUNT_FOR_RACE_TEST: Final = 16


def test_stream_isatty_handles_errors() -> None:
    @final
    class Raising:
        def isatty(self) -> bool:
            raise OSError("closed")

    assert stream_isatty(Raising()).run() is False


def test_file_readers_report_directory_failures(tmp_path: Path) -> None:
    outcomes = (
        load_toml(str(tmp_path), "config file").run(),
        read_text_file(str(tmp_path), "instruction file").run(),
    )
    messages = ("could not read config file", "could not read instruction file")
    for outcome, message in zip(outcomes, messages, strict=True):
        assert isinstance(outcome, Err)
        assert isinstance(outcome.error, FileError)
        assert message in describe(outcome.error)


def test_load_toml_rejects_non_json_values(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("created = 2024-01-01T00:00:00Z\n", encoding="utf-8")
    outcome = load_toml(str(path), "config file").run()
    assert isinstance(outcome, Err)
    assert "must contain only JSON values" in describe(outcome.error)


def test_load_glossary_json_parses_and_tolerates_unwritten_files(
    tmp_path: Path,
) -> None:
    path = tmp_path / "glossary.json"
    path.write_text('[{"original": "x", "translated": "y"}]', encoding="utf-8")
    assert load_glossary_json(str(path)).run() == Ok(
        [{"original": "x", "translated": "y"}]
    )

    assert load_glossary_json(str(tmp_path / "absent.json")).run() == Ok([])

    blank = tmp_path / "blank.json"
    blank.write_text("\n", encoding="utf-8")
    assert load_glossary_json(str(blank)).run() == Ok([])

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    malformed = load_glossary_json(str(broken)).run()
    assert isinstance(malformed, Err)
    assert "cannot parse glossary file" in describe(malformed.error)


def test_resolve_cache_directory_and_user_config_path(tmp_path: Path) -> None:
    resolved = resolve_cache_directory({"XDG_CACHE_HOME": str(tmp_path)}).run()
    assert resolved == str(tmp_path / "l2l")
    assert resolved.startswith(str(tmp_path))
    assert (tmp_path / "l2l").exists()
    assert user_config_path({"XDG_CONFIG_HOME": "/cfg"}).run() == "/cfg/l2l/config.toml"


def test_cache_write_and_read_roundtrip(tmp_path: Path) -> None:
    assert cache_write(str(tmp_path), "key1", "value").run() is True
    assert cache_read(str(tmp_path), "key1").run() == Ok("value")
    assert cache_read(str(tmp_path), "nope").run() == Err(CacheMiss())


def test_concurrent_cache_writes_to_the_same_key_all_succeed(tmp_path: Path) -> None:
    cache_directory = str(tmp_path)
    written_values = frozenset(
        f"value-{index}" for index in range(WRITER_COUNT_FOR_RACE_TEST)
    )

    def write(value: str) -> bool:
        return cache_write(cache_directory, "shared-key", value).run()

    with ThreadPoolExecutor(max_workers=WRITER_COUNT_FOR_RACE_TEST) as executor:
        outcomes = tuple(executor.map(write, sorted(written_values)))

    assert outcomes == (True,) * WRITER_COUNT_FOR_RACE_TEST
    stored = cache_read(cache_directory, "shared-key").run()
    assert isinstance(stored, Ok)
    assert stored.value in written_values
    assert cache_entry_paths(cache_directory).run() == Ok(
        (cache_path(cache_directory, "shared-key"),)
    )


def test_cache_write_failures_leave_no_entries(tmp_path: Path) -> None:
    assert cache_write(str(tmp_path / "absent"), "key1", "value").run() is False
    (tmp_path / "key1.txt").mkdir()
    assert cache_write(str(tmp_path), "key1", "value").run() is False
    assert cache_entry_paths(str(tmp_path)).run() == Ok(())


def test_cache_entry_paths_includes_tmp_orphans(tmp_path: Path) -> None:
    (tmp_path / "key.txt").write_text("value", encoding="utf-8")
    (tmp_path / "key.txt.tmp").write_text("partial", encoding="utf-8")
    (tmp_path / "note.log").write_text("log", encoding="utf-8")
    paths = cache_entry_paths(str(tmp_path)).run()
    assert isinstance(paths, Ok)
    assert frozenset(paths.value) == frozenset(
        {str(tmp_path / "key.txt"), str(tmp_path / "key.txt.tmp")}
    )
    assert cache_entry_paths(str(tmp_path / "absent")).run() == Ok(())


def test_cache_entry_paths_reports_scan_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(directory: str) -> NoReturn:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "scandir", refuse)
    outcome = cache_entry_paths(str(tmp_path)).run()
    assert isinstance(outcome, Err)
    assert isinstance(outcome.error, FileError)
    assert "could not list entries in" in describe(outcome.error)


def test_run_log_paths_tolerates_missing_directories_and_lists_logs(
    tmp_path: Path,
) -> None:
    assert run_log_paths(str(tmp_path / "absent")).run() == Ok(())
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run.log").write_text("log", encoding="utf-8")
    (logs / "run.log.tmp").write_text("partial", encoding="utf-8")
    paths = run_log_paths(str(tmp_path)).run()
    assert isinstance(paths, Ok)
    assert [path.endswith("run.log") for path in paths.value] == [True]


def test_file_age_and_removal_report_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert file_age("absent/path", 100.0).run() == Err(FileDisappeared())
    assert remove_file("absent/path").run() == Ok(False)

    entry = tmp_path / "key.txt"
    entry.write_text("value", encoding="utf-8")

    def refuse_age(path: str) -> float:
        raise PermissionError(13, "Permission denied")

    def refuse_remove(path: str) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os.path, "getmtime", refuse_age)
    monkeypatch.setattr(os, "remove", refuse_remove)
    age = file_age("some/path", 100.0).run()
    removed = remove_file(str(entry)).run()
    assert isinstance(age, Err)
    assert isinstance(age.error, FileAgeProblem)
    assert "could not read the age of" in describe(age.error.error)
    assert isinstance(removed, Err)
    assert "could not remove" in describe(removed.error)


def test_remove_file_if_older_treats_disappearance_as_no_removal(
    tmp_path: Path,
) -> None:
    entry = tmp_path / "stale.txt"
    entry.write_text("old", encoding="utf-8")
    stale_time = time.time() - 30 * 86400
    os.utime(entry, (stale_time, stale_time))

    assert remove_file_if_older(str(entry), time.time(), 7 * 86400).run() == Ok(True)
    assert not entry.exists()

    fresh = tmp_path / "fresh.txt"
    fresh.write_text("new", encoding="utf-8")
    assert remove_file_if_older(str(fresh), time.time(), 7 * 86400).run() == Ok(False)
    assert fresh.exists()

    assert remove_file_if_older(
        str(tmp_path / "vanished.txt"), time.time(), 7 * 86400
    ).run() == Ok(False)


def test_ensure_directory_creates_nested_directories(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    ensure_directory(str(target)).run()
    assert target.is_dir()
    ensure_directory(str(target)).run()


def test_write_and_append_text_files(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    outcome = write_text_file(str(target), "content", "output file").run()
    assert isinstance(outcome, Ok)
    assert target.read_text(encoding="utf-8") == "content"

    ledger = tmp_path / "ledger.jsonl"
    assert isinstance(append_text_file(str(ledger), "one\n", "ledger").run(), Ok)
    assert isinstance(append_text_file(str(ledger), "two\n", "ledger").run(), Ok)
    assert ledger.read_text(encoding="utf-8") == "one\ntwo\n"


def test_text_file_writes_report_failures(tmp_path: Path) -> None:
    write_outcome = write_text_file(str(tmp_path), "content", "output file").run()
    append_outcome = append_text_file(str(tmp_path), "line\n", "ledger").run()
    assert isinstance(write_outcome, Err)
    assert "could not write output file" in describe(write_outcome.error)
    assert isinstance(append_outcome, Err)
    assert "could not append to ledger" in describe(append_outcome.error)


def test_replace_and_copy_files(tmp_path: Path) -> None:
    source = tmp_path / "partial"
    target = tmp_path / "final"
    source.write_text("body", encoding="utf-8")
    assert replace_file(str(source), str(target)).run() is True
    assert not source.exists()
    assert target.read_text(encoding="utf-8") == "body"

    copied = tmp_path / "copied"
    assert copy_file(str(target), str(copied)).run() is True
    assert copied.read_text(encoding="utf-8") == "body"
    assert replace_file(str(tmp_path / "absent"), str(target)).run() is False
    assert copy_file(str(tmp_path / "absent"), str(copied)).run() is False


def test_entry_paths_lists_files_only(tmp_path: Path) -> None:
    (tmp_path / "one.txt").write_text("1", encoding="utf-8")
    (tmp_path / "two.txt").write_text("2", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    paths = entry_paths(str(tmp_path)).run()
    assert sorted(path.endswith(("one.txt", "two.txt")) for path in paths) == [
        True,
        True,
    ]
    assert entry_paths(str(tmp_path / "absent")).run() == ()


def test_run_process_captures_streams(tmp_path: Path) -> None:
    result = run_process(("sed", "s/a/b/"), "banana", str(tmp_path)).run()
    assert result.returncode == 0
    assert result.stdout == "bbnana"
    assert result.stderr == ""


def test_path_is_directory_distinguishes_files(tmp_path: Path) -> None:
    target = tmp_path / "thing"
    target.write_text("x", encoding="utf-8")
    assert path_is_directory(str(target)).run() is False
    assert path_is_directory(str(tmp_path)).run() is True
    assert path_is_directory(str(tmp_path / "absent")).run() is False


def test_run_filter_script_pipes_utf8_text_through_command() -> None:
    command = (
        sys.executable,
        "-c",
        "import sys; sys.stdout.write(sys.stdin.read().replace('noise', ''))",
    )
    result = run_filter_script(command, "keep noise 世界").run()
    assert result == Ok("keep  世界")


def test_run_filter_script_reports_failures(tmp_path: Path) -> None:
    command = (
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('bad chapter'); sys.exit(7)",
    )
    result = run_filter_script(command, "text").run()
    assert isinstance(result, Err)
    assert isinstance(result.error, FilterError)
    assert "status 7" in describe(result.error)
    assert "bad chapter" in describe(result.error)

    silent = run_filter_script(
        (sys.executable, "-c", "import sys; sys.exit(3)"), "text"
    ).run()
    assert isinstance(silent, Err)
    assert "no stderr output" in describe(silent.error)

    missing = run_filter_script((str(tmp_path / "missing-command"),), "text").run()
    assert isinstance(missing, Err)
    assert "command not found" in describe(missing.error)

    denied = run_filter_script((str(tmp_path),), "text").run()
    assert isinstance(denied, Err)
    assert "could not run script" in describe(denied.error)


def test_run_filter_script_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(effects, "FILTER_SCRIPT_TIMEOUT_SECONDS", 0.01)
    command = (sys.executable, "-c", "import time; time.sleep(1)")
    result = run_filter_script(command, "text").run()
    assert isinstance(result, Err)
    assert "timed out after 0.01 seconds" in describe(result.error)


def test_run_filter_script_rejects_invalid_utf8_output() -> None:
    command = (sys.executable, "-c", "import os; os.write(1, b'\\xff')")
    result = run_filter_script(command, "text").run()
    assert isinstance(result, Err)
    assert "did not produce valid UTF-8" in describe(result.error)
