# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial, reduce
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, final, get_args

from l2l.errors import (
    ConfigError,
    GlossaryReplyError,
    TranslationError,
    fail_config,
)
from l2l.json_values import (
    JsonArray,
    JsonValue,
    is_json_array,
    is_json_object,
    is_non_empty_string,
)
from l2l.monads import (
    Err,
    Ok,
    Result,
    result_bind,
    result_map,
    result_map_error,
    result_sequence,
)
from l2l.text import strip_think_tag

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

GlossaryEntryType = Literal["character", "place", "other"]

GLOSSARY_ENTRY_TYPES: Final[tuple[GlossaryEntryType, ...]] = get_args(GlossaryEntryType)

MAXIMUM_GLOSSARY_ENTRIES: Final = 128
GLOSSARY_EXTRACTION_MAXIMUM_OUTPUT_TOKENS: Final = 16384
GLOSSARY_EXTRACTION_CALL_DEFAULTS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"max_tokens": GLOSSARY_EXTRACTION_MAXIMUM_OUTPUT_TOKENS}
)


@final
@dataclass(frozen=True, slots=True)
class AllGlossaryTypes:
    pass


@final
@dataclass(frozen=True, slots=True)
class SelectedGlossaryTypes:
    types: tuple[GlossaryEntryType, ...]


type GlossaryTypeSelection = AllGlossaryTypes | SelectedGlossaryTypes

ALL_GLOSSARY_TYPES: Final[AllGlossaryTypes] = AllGlossaryTypes()


@final
@dataclass(frozen=True, slots=True)
class SuppliedGlossaryText:
    text: str


@final
@dataclass(frozen=True, slots=True)
class MissingGlossaryText:
    pass


type GlossaryText = SuppliedGlossaryText | MissingGlossaryText


@final
@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    original: str
    translated: GlossaryText = MissingGlossaryText()
    pronouns: GlossaryText = MissingGlossaryText()
    type: GlossaryEntryType = "other"
    notes: GlossaryText = MissingGlossaryText()


@final
@dataclass(frozen=True, slots=True)
class SubstitutableGlossaryEntry:
    original: str
    translated: str


def original_length(entry: MatchableEntry) -> int:
    return len(entry.original)


GLOSSARY_BLOCK_HEADER: Final = (
    "Glossary (mandatory): use the exact renderings and attributes below on "
    "every occurrence; never vary a rendering, never assign pronouns to "
    "entries that carry none, and keep each character's pronouns consistent "
    "even where the source omits subjects:"
)


def glossary_text_fragment(text: GlossaryText, template: str) -> str:
    match text:
        case SuppliedGlossaryText(text=value):
            return template.format(value)

        case MissingGlossaryText():
            return ""


def render_glossary_entry_line(entry: GlossaryEntry) -> str:
    return "- {}{}{}{}{}".format(
        entry.original,
        glossary_text_fragment(entry.translated, ' = "{}"'),
        glossary_text_fragment(entry.pronouns, " (pronouns: {})"),
        (f" (type: {entry.type})") if entry.type != "other" else "",
        glossary_text_fragment(entry.notes, " (notes: {})"),
    )


def render_glossary_block(entries: tuple[GlossaryEntry, ...]) -> str:
    return "\n".join(
        (
            GLOSSARY_BLOCK_HEADER,
            *tuple(render_glossary_entry_line(entry) for entry in entries),
        )
    )


def instruction_with_glossary(
    instruction: str, entries: tuple[GlossaryEntry, ...]
) -> str:
    if not entries:
        return instruction

    return instruction + "\n\n" + render_glossary_block(entries)


class MatchableEntry(Protocol):
    @property
    def original(self) -> str: ...


def longest_glossary_match_at[T: MatchableEntry](
    ordered_entries: tuple[T, ...], text: str, position: int
) -> tuple[T, ...]:
    return tuple(
        entry for entry in ordered_entries if text.startswith(entry.original, position)
    )[:1]


def longest_match_glossary_entries(
    entries: tuple[GlossaryEntry, ...], text: str
) -> frozenset[GlossaryEntry]:
    ordered_entries = tuple(
        sorted(
            (entry for entry in entries if entry.original),
            key=original_length,
            reverse=True,
        )
    )

    def advance(
        state: tuple[int, frozenset[GlossaryEntry]], _: int
    ) -> tuple[int, frozenset[GlossaryEntry]]:
        position, matched = state
        if position >= len(text):
            return state

        match longest_glossary_match_at(ordered_entries, text, position):
            case (entry,):
                return (position + len(entry.original), matched | {entry})

            case _:
                return (position + 1, matched)

    _, matched = reduce(advance, range(len(text)), (0, frozenset[GlossaryEntry]()))
    return matched


def select_glossary_entries_for_texts(
    entries: tuple[GlossaryEntry, ...], texts: tuple[str, ...]
) -> tuple[GlossaryEntry, ...]:
    matched = frozenset(
        entry
        for text in texts
        for entry in longest_match_glossary_entries(entries, text)
    )
    return tuple(entry for entry in entries if entry in matched)


def substitutable_glossary_entry(
    entry: GlossaryEntry,
) -> tuple[SubstitutableGlossaryEntry, ...]:
    match entry.translated:
        case SuppliedGlossaryText(text=translated) if translated != entry.original:
            return (SubstitutableGlossaryEntry(entry.original, translated),)

        case _:
            return ()


def substitutable_glossary_entries(
    entries: tuple[GlossaryEntry, ...],
) -> tuple[SubstitutableGlossaryEntry, ...]:
    return tuple(
        substitutable
        for entry in entries
        for substitutable in substitutable_glossary_entry(entry)
    )


def substitute_glossary_terms(entries: tuple[GlossaryEntry, ...], text: str) -> str:
    ordered_entries = tuple(
        sorted(
            (
                entry
                for entry in substitutable_glossary_entries(entries)
                if entry.original
            ),
            key=original_length,
            reverse=True,
        )
    )
    if not ordered_entries:
        return text

    def advance(
        state: tuple[int, tuple[str, ...]], _: int
    ) -> tuple[int, tuple[str, ...]]:
        position, segments = state
        if position >= len(text):
            return state

        match longest_glossary_match_at(ordered_entries, text, position):
            case (entry,):
                return (
                    position + len(entry.original),
                    (*segments, entry.translated),
                )

            case _:
                return (position + 1, (*segments, text[position]))

    start: tuple[int, tuple[str, ...]] = (0, ())
    _, segments = reduce(advance, range(len(text)), start)
    return "".join(segments)


def original_remains_untranslated(entry: GlossaryEntry, output: str) -> bool:
    match entry.translated:
        case SuppliedGlossaryText(text=translated):
            return translated != entry.original and entry.original in output

        case MissingGlossaryText():
            return False


def untranslated_glossary_entries(
    entries: tuple[GlossaryEntry, ...], output: str
) -> tuple[GlossaryEntry, ...]:
    return tuple(
        entry for entry in entries if original_remains_untranslated(entry, output)
    )


def parse_glossary_entry_type(
    value: object,
) -> Result[GlossaryEntryType, TranslationError]:
    match value:
        case "character":
            return Ok("character")

        case "place":
            return Ok("place")

        case "other":
            return Ok("other")

        case _:
            return fail_config(
                "{!r} must be chosen from: {}".format(
                    value, ", ".join(GLOSSARY_ENTRY_TYPES)
                )
            )


def non_blank_text_field(key: str, value: object) -> Result[GlossaryText, str]:
    match value:
        case None:
            return Ok(MissingGlossaryText())

        case str() as text if text.strip():
            return Ok(SuppliedGlossaryText(text))

        case _:
            return Err(key)


def glossary_entry_from_json(index: int, item: JsonValue) -> Result[GlossaryEntry, str]:
    if not is_json_object(item):
        return Err(f"glossary entry {index} must be an object")

    original_value = item.get("original")
    if not is_non_empty_string(original_value):
        return Err(f'glossary entry {index} needs a non-empty "original" string')

    original = original_value

    text_fields = (
        non_blank_text_field("translated", item.get("translated")),
        non_blank_text_field("pronouns", item.get("pronouns")),
        non_blank_text_field("notes", item.get("notes")),
    )
    match text_fields:
        case (Ok(translated), Ok(pronouns), Ok(notes)):
            type_value = item.get("type", "other")
            match parse_glossary_entry_type(type_value):
                case Ok(entry_type):
                    return Ok(
                        GlossaryEntry(
                            original=original,
                            translated=translated,
                            pronouns=pronouns,
                            type=entry_type,
                            notes=notes,
                        )
                    )

                case Err(_):
                    return Err(
                        f'glossary entry {index} ("{original}") has invalid type '
                        f"{type_value!r}; allowed types are "
                        f"{', '.join(GLOSSARY_ENTRY_TYPES)}"
                    )

        case _:
            invalid_keys = tuple(
                field.error for field in text_fields if isinstance(field, Err)
            )
            return Err(
                f'glossary entry {index} ("{original}") has invalid value(s) for: '
                f"{', '.join(invalid_keys)}; translated, pronouns, and notes must "
                "be null or a non-blank string"
            )


def drop_later_duplicate_entries(
    entries: tuple[GlossaryEntry, ...],
) -> tuple[GlossaryEntry, ...]:
    return tuple(
        entry
        for index, entry in enumerate(entries)
        if entry.original not in {earlier.original for earlier in entries[:index]}
    )


def entries_from_array(
    entries: JsonArray,
    parse_entry: Callable[[int, JsonValue], Result[GlossaryEntry, str]],
) -> Result[tuple[GlossaryEntry, ...], str]:
    return result_map(
        result_sequence(
            parse_entry(index, item) for index, item in enumerate(entries, 1)
        ),
        drop_later_duplicate_entries,
    )


def parse_entries_document(
    document: JsonValue,
    parse_entry: Callable[[int, JsonValue], Result[GlossaryEntry, str]],
) -> Result[tuple[GlossaryEntry, ...], str]:
    if not is_json_array(document):
        return Err("glossary must be a JSON array of entries")

    return entries_from_array(document, parse_entry)


def parse_glossary_document(
    path: str, document: JsonValue
) -> Result[tuple[GlossaryEntry, ...], TranslationError]:
    def config_error(problem: str) -> ConfigError:
        return ConfigError(f"{path}: {problem}")

    return result_map_error(
        parse_entries_document(document, glossary_entry_from_json),
        config_error,
    )


REPLY_SHAPE_ERROR: Final = 'model reply must be {"entries": [...]} or a bare JSON array'


def reply_entries_document(document: JsonValue) -> Result[JsonArray, str]:
    if is_json_array(document):
        return Ok(document)

    if not is_json_object(document):
        return Err(REPLY_SHAPE_ERROR)

    entries_value = document.get("entries")
    if not is_json_array(entries_value):
        return Err(REPLY_SHAPE_ERROR)

    return Ok(entries_value)


def parse_model_glossary_reply(
    text: str, path: str
) -> Result[tuple[GlossaryEntry, ...], TranslationError]:
    without_think, _reasoning = strip_think_tag(text)
    content = strip_markdown_fence(without_think)
    decoded = decode_json_document(content)
    if isinstance(decoded, Err):
        return Err(
            GlossaryReplyError(
                pass_name=path,
                problem=f"model reply is not valid JSON: {decoded.error}",
            )
        )

    def reply_error(problem: str) -> GlossaryReplyError:
        return GlossaryReplyError(pass_name=path, problem=problem)

    return result_map_error(
        result_bind(
            reply_entries_document(decoded.value),
            partial(entries_from_array, parse_entry=glossary_entry_from_json),
        ),
        reply_error,
    )


def includes_glossary_entry_type(
    entry_type: GlossaryEntryType,
    include_types: GlossaryTypeSelection,
) -> bool:
    match include_types:
        case AllGlossaryTypes():
            return True

        case SelectedGlossaryTypes(types):
            return entry_type in types


def integrate_glossary_reply(
    existing: tuple[GlossaryEntry, ...],
    reply_entries: tuple[GlossaryEntry, ...],
    include_types: GlossaryTypeSelection = ALL_GLOSSARY_TYPES,
) -> tuple[GlossaryEntry, ...]:
    known_originals = {entry.original for entry in existing}
    return existing + tuple(
        entry
        for entry in reply_entries
        if entry.original not in known_originals
        and includes_glossary_entry_type(entry.type, include_types)
    )


def merge_glossary_entries(
    groups: tuple[tuple[GlossaryEntry, ...], ...],
) -> tuple[GlossaryEntry, ...]:
    by_original = {entry.original: entry for group in groups for entry in group}
    return tuple(by_original.values())


def strip_markdown_fence(content: str) -> str:
    stripped = content.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()[1:]
    body = lines[:-1] if lines and lines[-1].strip().startswith("```") else lines
    return "\n".join(body).strip()


def decode_json_document(content: str) -> Result[JsonValue, json.JSONDecodeError]:
    try:
        decoded: JsonValue = json.loads(content)
        return Ok(decoded)
    except json.JSONDecodeError as strict_error:
        array_start_index = content.find("[")
        if array_start_index < 0:
            return Err(strict_error)
        try:
            document, _end_index = json.JSONDecoder().raw_decode(
                content, array_start_index
            )
            return Ok(document)
        except json.JSONDecodeError:
            return Err(strict_error)


def glossary_extraction_parameters(
    configured: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    return MappingProxyType({**GLOSSARY_EXTRACTION_CALL_DEFAULTS, **configured})


def glossary_response_format(
    no_structured_output: bool = False,
) -> dict[str, JsonValue]:
    if no_structured_output:
        return {}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "glossary_entries",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "entries": {
                        "type": "array",
                        "maxItems": MAXIMUM_GLOSSARY_ENTRIES,
                        "items": {
                            "type": "object",
                            "properties": {
                                "original": {"type": "string"},
                                "translated": {"type": ["string", "null"]},
                                "pronouns": {"type": ["string", "null"]},
                                "notes": {"type": ["string", "null"]},
                                "type": {
                                    "type": "string",
                                    "enum": list(GLOSSARY_ENTRY_TYPES),
                                },
                            },
                            "required": [
                                "original",
                                "translated",
                                "pronouns",
                                "notes",
                                "type",
                            ],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["entries"],
                "additionalProperties": False,
            },
        },
    }


def json_value_for_glossary_text(text: GlossaryText) -> JsonValue:
    match text:
        case SuppliedGlossaryText(text=value):
            return value

        case MissingGlossaryText():
            return None


def entries_to_json_text(entries: tuple[GlossaryEntry, ...]) -> str:
    return (
        json.dumps(
            [
                {
                    "original": entry.original,
                    "translated": json_value_for_glossary_text(entry.translated),
                    "pronouns": json_value_for_glossary_text(entry.pronouns),
                    "notes": json_value_for_glossary_text(entry.notes),
                    "type": entry.type,
                }
                for entry in entries
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


def extraction_user_message(target_language: str, text: str) -> str:
    return f"Target language: {target_language}\n\nSource text:\n{text}"
