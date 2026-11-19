# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import ClassVar, Final, Literal, final

from l2l.monads import Err, Ok, Result
from l2l.text import split_paragraphs

type FilterKind = Literal["duplicate_paragraphs", "pattern", "short_paragraphs"]

FILTER_KINDS: Final[tuple[FilterKind, ...]] = (
    "duplicate_paragraphs",
    "pattern",
    "short_paragraphs",
)


@final
@dataclass(frozen=True, slots=True)
class UnrecognizedFilterKind:
    value: object


type FilterKindProblem = UnrecognizedFilterKind


def parse_filter_kind(value: object) -> Result[FilterKind, FilterKindProblem]:
    if isinstance(value, str) and value in FILTER_KINDS:
        return Ok(value)

    return Err(UnrecognizedFilterKind(value))


@final
@dataclass(frozen=True, slots=True)
class DuplicateParagraphsFilter:
    kind: ClassVar[FilterKind] = "duplicate_paragraphs"


@final
@dataclass(frozen=True, slots=True)
class PatternFilter:
    pattern: re.Pattern[str]
    kind: ClassVar[FilterKind] = "pattern"


@final
@dataclass(frozen=True, slots=True)
class ShortParagraphsFilter:
    minimum_characters: int
    kind: ClassVar[FilterKind] = "short_paragraphs"


type FilterSpec = DuplicateParagraphsFilter | PatternFilter | ShortParagraphsFilter


@final
@dataclass(frozen=True, slots=True)
class NoFilterScript:
    pass


@final
@dataclass(frozen=True, slots=True)
class FilterScript:
    command: tuple[str, ...]


type FilterScriptSetting = NoFilterScript | FilterScript


@final
@dataclass(frozen=True, slots=True)
class FilterSettings:
    script: FilterScriptSetting = NoFilterScript()
    filters: tuple[FilterSpec, ...] = ()


@final
@dataclass(frozen=True, slots=True)
class FilterScriptNotRun:
    text: str


@final
@dataclass(frozen=True, slots=True)
class FilterScriptRan:
    input_text: str
    output_text: str


type FilterScriptOutcome = FilterScriptNotRun | FilterScriptRan


@final
@dataclass(frozen=True, slots=True)
class FilterRemoval:
    index: int
    kind: FilterKind
    text: str


@final
@dataclass(frozen=True, slots=True)
class FilterOutcome:
    text: str
    paragraph_count: int
    removals: tuple[FilterRemoval, ...]


@final
@dataclass(frozen=True, slots=True)
class KeptFilterOutcome:
    outcome: FilterOutcome


@final
@dataclass(frozen=True, slots=True)
class EmptiedFilterOutcome:
    outcome: FilterOutcome


type FilterVerdict = KeptFilterOutcome | EmptiedFilterOutcome


WHITESPACE_PATTERN: Final = re.compile(r"\s+")


def normalized_paragraph(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def duplicate_paragraph_removals(paragraphs: tuple[str, ...]) -> tuple[int, ...]:
    normalized = tuple(normalized_paragraph(paragraph) for paragraph in paragraphs)
    return tuple(
        index
        for index in range(1, len(normalized))
        if normalized[index] == normalized[index - 1]
    )


def pattern_paragraph_removals(
    paragraphs: tuple[str, ...], pattern: re.Pattern[str]
) -> tuple[int, ...]:
    return tuple(
        index for index, paragraph in enumerate(paragraphs) if pattern.search(paragraph)
    )


def short_paragraph_removals(
    paragraphs: tuple[str, ...], minimum_characters: int
) -> tuple[int, ...]:
    return tuple(
        index
        for index, paragraph in enumerate(paragraphs)
        if len(normalized_paragraph(paragraph)) < minimum_characters
    )


def spec_removals(spec: FilterSpec, paragraphs: tuple[str, ...]) -> tuple[int, ...]:
    match spec:
        case DuplicateParagraphsFilter():
            return duplicate_paragraph_removals(paragraphs)

        case PatternFilter(pattern):
            return pattern_paragraph_removals(paragraphs, pattern)

        case ShortParagraphsFilter(minimum_characters):
            return short_paragraph_removals(paragraphs, minimum_characters)


def filter_paragraphs(text: str, specs: tuple[FilterSpec, ...]) -> FilterVerdict:
    paragraphs, _separators = split_paragraphs(text)
    found: dict[int, FilterRemoval] = {}
    for spec in specs:
        for index in spec_removals(spec, paragraphs):
            if index not in found:
                found[index] = FilterRemoval(index, spec.kind, paragraphs[index])

    kept = tuple(
        paragraph for index, paragraph in enumerate(paragraphs) if index not in found
    )
    outcome = FilterOutcome("\n\n".join(kept), len(paragraphs), tuple(found.values()))
    # Whitespace-only kept paragraphs still strip to empty, so the verdict is
    # decided on the joined text rather than on `kept` alone.
    return (
        KeptFilterOutcome(outcome)
        if outcome.text.strip()
        else EmptiedFilterOutcome(outcome)
    )


def removal_counts(
    removals: tuple[FilterRemoval, ...],
) -> tuple[tuple[FilterKind, int], ...]:
    counts: Counter[FilterKind] = Counter(removal.kind for removal in removals)
    return tuple(counts.items())
