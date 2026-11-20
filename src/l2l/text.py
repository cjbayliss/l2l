# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from functools import reduce
from itertools import accumulate, chain, islice
from types import MappingProxyType
from typing import Final, final
lazy from collections.abc import Callable, Mapping

from unicodedataplus import script_extensions as unicode_script_extensions

from l2l.json_values import JsonObject, JsonValue, is_json_object
from l2l.monads import Err, Ok, Result, result_bind, result_map_error
lazy from l2l.settings import ParagraphGrouping, ParagraphsPerCall, TokenBudgetGrouping


@final
@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0


@final
@dataclass(frozen=True, slots=True)
class ReportedUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0


@final
@dataclass(frozen=True, slots=True)
class UsageNotReported:
    pass


@final
@dataclass(frozen=True, slots=True)
class ValidatedOutput:
    pass


@final
@dataclass(frozen=True, slots=True)
class UnvalidatedOutput:
    problem: str


type OutputVerdict = ValidatedOutput | UnvalidatedOutput


VALIDATED_OUTPUT: Final = ValidatedOutput()


@final
@dataclass(frozen=True, slots=True)
class Translated:
    text: str
    usage: Usage
    verdict: OutputVerdict = VALIDATED_OUTPUT


CJK_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x3000, 0x303F),
    (0x3040, 0x30FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),
    (0x20000, 0x2FA1F),
)

HANGUL_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x1100, 0x11FF),
    (0xAC00, 0xD7AF),
)

THAI_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x0E00, 0x0E7F),
    (0x0E80, 0x0EFF),
)

ONE_CHAR_PER_TOKEN_RANGES: Final = CJK_RANGES + HANGUL_RANGES
TWO_CHARS_PER_TOKEN_RANGES: Final = THAI_RANGES


def in_ranges(char: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in ranges)


def is_cjk_char(char: str) -> bool:
    return in_ranges(char, CJK_RANGES)


def chars_per_token(char: str) -> int:
    if in_ranges(char, ONE_CHAR_PER_TOKEN_RANGES):
        return 1

    return 2 if in_ranges(char, TWO_CHARS_PER_TOKEN_RANGES) else 4


def estimate_tokens(text: str) -> int:
    return (sum(4 // chars_per_token(character) for character in text) + 3) // 4


def paragraph_separator_pattern(text: str) -> str:
    blank_lines = re.findall(r"\n\s*\n", text)
    non_blank_newlines = text.count("\n") - sum(
        blank.count("\n") for blank in blank_lines
    )
    return r"(\n+)" if non_blank_newlines >= 3 * len(blank_lines) else r"(\n\s*\n)"


def split_paragraphs(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    pattern = re.compile(paragraph_separator_pattern(text))
    parts = pattern.split(text)
    return (
        tuple(part for part in parts if part and not pattern.fullmatch(part)),
        tuple(part for part in parts if part and pattern.fullmatch(part)),
    )


def ensure_blank_line_separators(text: str) -> str:
    return "\n\n".join(split_paragraphs(text)[0])


def count_paragraphs(text: str) -> int:
    return len(split_paragraphs(text)[0])


NON_PROSE_PARAGRAPH_PATTERN: Final = re.compile(r"^(?:\s|</?[A-Za-z][^<>]*>|\.)+$")


def paragraph_is_translatable(text: str) -> bool:
    remainder = NON_PROSE_PARAGRAPH_PATTERN.sub("", text).strip()
    return bool(remainder) and any(char.isalnum() for char in remainder)


def group_units_to_budget(
    units: tuple[str, ...], budget: int
) -> tuple[tuple[str, ...], ...]:
    def fold(
        accumulator: tuple[tuple[tuple[str, ...], ...], tuple[str, ...], int],
        unit: str,
    ) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], int]:
        groups, current, size = accumulator
        unit_size = estimate_tokens(unit)
        if current and size + unit_size > budget:
            return (*groups, current), (unit,), unit_size

        return groups, (*current, unit), size + unit_size

    initial: tuple[tuple[tuple[str, ...], ...], tuple[str, ...], int] = ((), (), 0)
    groups, current, _ = reduce(fold, units, initial)
    return (*groups, current) if current else groups


def make_chunks(
    paragraphs: tuple[str, ...], budget: int
) -> tuple[tuple[str, ...], ...]:
    return group_units_to_budget(paragraphs, budget)


def paragraph_groups(
    paragraphs: tuple[str, ...], paragraph_grouping: ParagraphGrouping, budget: int
) -> tuple[tuple[str, ...], ...]:
    match paragraph_grouping:
        case TokenBudgetGrouping():
            return make_chunks(paragraphs, budget)

        case ParagraphsPerCall(count):

            def batch(start: int) -> tuple[tuple[str, ...], ...]:
                batch_paragraphs = paragraphs[start : start + count]
                return group_units_to_budget(batch_paragraphs, budget)

            return tuple(
                chain.from_iterable(
                    batch(start) for start in range(0, len(paragraphs), count)
                )
            )


def split_sentences(text: str, boundary_characters: str) -> tuple[str, ...]:
    pieces = re.split(f"(?<=[{re.escape(boundary_characters)}])", text)
    trimmed = pieces[:-1] if pieces and pieces[-1] == "" else pieces
    return tuple(trimmed)


def split_to_budget(
    text: str, budget: int, boundary_characters: str
) -> tuple[str, ...]:
    sentences = split_sentences(text, boundary_characters)
    return tuple("".join(group) for group in group_units_to_budget(sentences, budget))


def split_units_to_budget(
    paragraphs: tuple[str, ...], budget: int, boundary_characters: str
) -> tuple[str, ...]:
    return tuple(
        chain.from_iterable(
            (
                (paragraph,)
                if estimate_tokens(paragraph) <= budget
                else split_to_budget(paragraph, budget, boundary_characters)
            )
            for paragraph in paragraphs
        )
    )


def separator_at(separators: tuple[str, ...], index: int) -> str:
    return separators[index] if index < len(separators) else ""


def unit_separators(
    plan: tuple[tuple[str, ...], ...], separators: tuple[str, ...]
) -> tuple[str, ...]:
    def separator_after_unit(index: int, end: int) -> str:
        if index >= len(plan) - 1:
            return ""

        return separator_at(separators, end - 1)

    return tuple(
        separator_after_unit(index, end)
        for index, end in enumerate(accumulate(map(len, plan)))
    )


@final
@dataclass(frozen=True, slots=True)
class RegroupingProblem:
    paragraph_count: int
    planned_count: int


def regroup_by_plan(
    paragraphs: tuple[str, ...], plan: tuple[tuple[str, ...], ...]
) -> Result[tuple[tuple[str, ...], ...], RegroupingProblem]:
    planned_count = sum(map(len, plan))
    if len(paragraphs) != planned_count:
        return Err(
            RegroupingProblem(
                paragraph_count=len(paragraphs), planned_count=planned_count
            )
        )

    return Ok(
        tuple(
            tuple(paragraphs[start : start + len(chunk)])
            for start, chunk in zip(
                islice(accumulate(map(len, plan), initial=0), len(plan)),
                plan,
                strict=True,
            )
        )
    )


FLOAT_PATTERN: Final = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


@final
@dataclass(frozen=True, slots=True)
class NumberProblem:
    value: object


def parse_float(value: object) -> Result[float, NumberProblem]:
    if isinstance(value, bool):
        return Err(NumberProblem(value))

    if isinstance(value, (int, float)):
        return Ok(float(value))

    if isinstance(value, str) and FLOAT_PATTERN.fullmatch(value.strip()):
        return Ok(float(value))

    return Err(NumberProblem(value))


def parse_token_count(value: object) -> Result[int, NumberProblem]:
    return result_bind(parse_float(value), require_integral)


def require_integral(value: float) -> Result[int, NumberProblem]:
    if value.is_integer():
        return Ok(int(value))

    return Err(NumberProblem(value))


USAGE_KEYS: Final = ("prompt_tokens", "completion_tokens", "cost")


def reported_usage_field[T](
    raw: JsonObject,
    key: str,
    parse: Callable[[object], Result[T, NumberProblem]],
    absent: T,
) -> Result[T, UsageNotReported]:
    if key not in raw:
        return Ok(absent)

    return result_map_error(parse(raw[key]), lambda _problem: UsageNotReported())


def parse_reported_usage(raw: object) -> Result[ReportedUsage, UsageNotReported]:
    # A usage object without any value carries no information; reporting it
    # as present would suppress the token estimate downstream. A field that is
    # present but unparseable likewise leaves nothing usable to report, so the
    # whole report is refused instead of silently becoming zero.
    if not is_json_object(raw):
        return Err(UsageNotReported())

    fields = (
        reported_usage_field(raw, "prompt_tokens", parse_token_count, 0),
        reported_usage_field(raw, "completion_tokens", parse_token_count, 0),
        reported_usage_field(raw, "cost", parse_float, 0.0),
    )
    match fields:
        case (Ok(prompt_tokens), Ok(completion_tokens), Ok(cost)):
            if not any(key in raw for key in USAGE_KEYS):
                return Err(UsageNotReported())

            return Ok(ReportedUsage(prompt_tokens, completion_tokens, cost))

        case _:
            return Err(UsageNotReported())


def add_usage(usage: Usage, reported: ReportedUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.prompt_tokens + reported.prompt_tokens,
        completion_tokens=usage.completion_tokens + reported.completion_tokens,
        cost=usage.cost + reported.cost,
    )


def usage_delta(start_usage: Usage, end_usage: Usage) -> tuple[int, int, float]:
    return (
        end_usage.prompt_tokens - start_usage.prompt_tokens,
        end_usage.completion_tokens - start_usage.completion_tokens,
        end_usage.cost - start_usage.cost,
    )


def usage_add(first: Usage, second: Usage) -> Usage:
    return Usage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        cost=first.cost + second.cost,
    )


def non_ascii_sample(text: str, limit: int = 12) -> str:
    return "".join(
        tuple(dict.fromkeys(char for char in text if not char.isascii()))[:limit]
    )


def has_letters(text: str) -> bool:
    return any(char.isalpha() for char in text)


def has_alphanumeric_characters(text: str) -> bool:
    return any(char.isalnum() for char in text)


@final
@dataclass(frozen=True, slots=True)
class KnownScript:
    code: str


@final
@dataclass(frozen=True, slots=True)
class UnknownScript:
    pass


type Script = KnownScript | UnknownScript


def character_scripts(character: str) -> tuple[str, ...]:
    if not character.isalpha():
        return ()

    return tuple(str(script) for script in unicode_script_extensions(character))


def letter_script(character: str) -> Script:
    scripts = character_scripts(character)
    return KnownScript(scripts[0]) if scripts else UnknownScript()


def dominant_script(text: str) -> Script:
    scripts = tuple(
        script.code
        for script in map(letter_script, text)
        if isinstance(script, KnownScript)
    )
    tallies = Counter(scripts)
    if not tallies:
        return UnknownScript()

    code = max((count, script) for script, count in tallies.items())[1]
    return KnownScript(code)


def source_script(paragraphs: tuple[str, ...]) -> Script:
    return dominant_script("".join(paragraphs))


def echoes_source(source: str, output: str, character_map: Mapping[str, str]) -> bool:
    return (
        to_ascii_mechanical(source, character_map).split()
        == to_ascii_mechanical(output, character_map).split()
    )


def has_ascii_letter(text: str) -> bool:
    return any(character.isascii() and character.isalpha() for character in text)


def contains_target_script(text: str, target_scripts: tuple[str, ...]) -> bool:
    return any(
        script in target_scripts
        for character in text
        for script in character_scripts(character)
    )


def untranslated_paragraph(
    source: str,
    output: str,
    target_scripts: tuple[str, ...],
    character_map: Mapping[str, str],
) -> bool:
    if not has_letters(source):
        return False

    if echoes_source(source, output, character_map):
        return True

    if not has_letters(output):
        return not has_alphanumeric_characters(output)

    if not target_scripts:
        return not has_ascii_letter(output)

    return not contains_target_script(output, target_scripts)


def paragraph_is_in_target_script(output: str, target_scripts: tuple[str, ...]) -> bool:
    if not has_letters(output):
        return False

    if not target_scripts:
        return all(char.isascii() for char in output if char.isalpha())

    match dominant_script(output):
        case KnownScript(code=code):
            return code in target_scripts

        case UnknownScript():
            return False


def excerpt(text: str, limit: int = 60) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[:limit] + "..."


def replace_character_pair(text: str, pair: tuple[str, str]) -> str:
    source, target = pair
    return text.replace(source, target)


def to_ascii_mechanical(text: str, character_map: Mapping[str, str]) -> str:
    return "".join(
        character
        for character in unicodedata.normalize(
            "NFKD",
            reduce(
                replace_character_pair,
                character_map.items(),
                text,
            ),
        )
        if not unicodedata.combining(character)
    )


@final
@dataclass(frozen=True, slots=True)
class AsciiDrop:
    index: int
    sample: str
    attempts: int


def drop_non_ascii(
    text: str, character_map: Mapping[str, str], attempts: int, index: int
) -> tuple[str, tuple[AsciiDrop, ...]]:
    if text.isascii():
        return text, ()

    fallback = to_ascii_mechanical(text, character_map)
    if fallback.isascii():
        return fallback, ()

    return (
        re.sub(
            r"  +", " ", "".join(character for character in text if character.isascii())
        ),
        (AsciiDrop(index, non_ascii_sample(text), attempts),),
    )


THINK_OPEN: Final = "<think>"
THINK_CLOSE: Final = "</think>"


def split_think_close(text: str) -> tuple[str, str, str]:
    return text.partition(THINK_CLOSE)


def strip_think_tag(content: str) -> tuple[str, str]:
    stripped = content.lstrip()
    if not stripped.startswith(THINK_OPEN):
        return content, ""

    captured, close_tag, visible = split_think_close(stripped[len(THINK_OPEN) :])
    if close_tag:
        return visible, captured.strip()

    return "", captured.strip()


@final
@dataclass(frozen=True, slots=True)
class SseState:
    pending_data: tuple[str, ...] = ()


@final
@dataclass(frozen=True, slots=True)
class SseDone:
    pass


@final
@dataclass(frozen=True, slots=True)
class SseEvent:
    payload: JsonObject


@final
@dataclass(frozen=True, slots=True)
class SseMalformed:
    data: str


type SseFrame = SseDone | SseEvent | SseMalformed


def decode_sse_data(data: str) -> tuple[SseFrame, ...]:
    if not data:
        return ()

    if data == "[DONE]":
        return (SseDone(),)

    try:
        loaded = json.loads(data)
    except json.JSONDecodeError:
        return (SseMalformed(data),)

    if is_json_object(loaded):
        return (SseEvent(loaded),)

    return (SseMalformed(data),)


def sse_step(state: SseState, raw_line: bytes) -> tuple[SseState, tuple[SseFrame, ...]]:
    try:
        line = raw_line.decode("utf-8").strip("\r\n")
    except UnicodeDecodeError:
        # The undecodable line is surfaced as a malformed frame; the lossy
        # decoding here is only for the diagnostic message, never parsed on.
        return state, (SseMalformed(raw_line.decode("utf-8", "replace")),)

    match line:
        case "" if not state.pending_data:
            return state, ()

        case "":
            return SseState(), decode_sse_data("\n".join(state.pending_data))

        case comment_line if comment_line.startswith(":"):
            return state, ()

        case data_line if data_line.startswith("data:"):
            payload = data_line[len("data:") :].removeprefix(" ")

            return replace(state, pending_data=(*state.pending_data, payload)), ()

        case _:
            return state, ()


@final
@dataclass(frozen=True, slots=True)
class SeekingOpeningTag:
    buffered_text: str = ""


@final
@dataclass(frozen=True, slots=True)
class InsideReasoning:
    buffered_text: str = ""


@final
@dataclass(frozen=True, slots=True)
class OutsideThinking:
    pass


type ThinkingState = SeekingOpeningTag | InsideReasoning | OutsideThinking


def buffered_close_length() -> int:
    return len(THINK_CLOSE) - 1


def think_step(state: ThinkingState, text: str) -> tuple[ThinkingState, bool, str]:
    match state:
        case OutsideThinking():
            return OutsideThinking(), False, text

        case InsideReasoning(buffered_text):
            searched = buffered_text + text
            _captured, close_tag, visible = split_think_close(searched)
            if close_tag:
                return OutsideThinking(), True, visible

            return InsideReasoning(searched[-buffered_close_length() :]), True, ""

        case SeekingOpeningTag(buffered_text):
            searched = buffered_text + text
            stripped = searched.lstrip()
            if stripped.startswith(THINK_OPEN):
                rest = stripped[len(THINK_OPEN) :]
                _captured, close_tag, visible = split_think_close(rest)
                if close_tag:
                    return OutsideThinking(), True, visible

                return InsideReasoning(rest[-buffered_close_length() :]), True, ""

            if THINK_OPEN.startswith(stripped):
                return SeekingOpeningTag(searched[-len(THINK_CLOSE) :]), False, ""

            return OutsideThinking(), False, searched


def cache_path(cache_directory: str, key: str) -> str:
    return os.path.join(cache_directory, key + ".txt")


CACHE_SALT_VERSION: Final = "7"


EMPTY_CACHE_OVERRIDES: Final[Mapping[str, JsonValue]] = MappingProxyType({})


def cache_key(
    chunk_text: str,
    model: str,
    pass_salt: str = "",
    work_text: str = "",
    overrides: Mapping[str, JsonValue] = EMPTY_CACHE_OVERRIDES,
    context: str = "",
    translated_context: str = "",
    analysis: str = "",
) -> str:
    salt_bytes = pass_salt.encode("utf-8") + b"\x00" if pass_salt else b""
    work_bytes = b"\x00work\x00" + work_text.encode("utf-8") if work_text else b""
    context_bytes = b"\x00context\x00" + context.encode("utf-8") if context else b""
    translated_context_bytes = (
        b"\x00translated_context\x00" + translated_context.encode("utf-8")
        if translated_context
        else b""
    )
    analysis_bytes = b"\x00analysis\x00" + analysis.encode("utf-8") if analysis else b""
    override_bytes = (
        b"\x00"
        + json.dumps(
            dict(overrides), sort_keys=True, ensure_ascii=False, default=str
        ).encode("utf-8")
        if overrides
        else b""
    )
    parts = (
        salt_bytes,
        chunk_text.encode("utf-8"),
        work_bytes,
        context_bytes,
        translated_context_bytes,
        analysis_bytes,
        b"\x00" + model.encode("utf-8"),
        override_bytes,
    )
    return hashlib.sha256(b"".join(parts)).hexdigest()
