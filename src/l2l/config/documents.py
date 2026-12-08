# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final, final
lazy from collections.abc import Mapping

from l2l.effects import (
    load_toml,
    path_exists,
    user_config_path,
)
from l2l.errors import TranslationError, fail_config
from l2l.filtering import (
    FILTER_KINDS,
    DuplicateParagraphsFilter,
    FilterKind,
    FilterScript,
    FilterSettings,
    FilterSpec,
    NoFilterScript,
    PatternFilter,
    RejoinParagraphsFilter,
    ShortParagraphsFilter,
    parse_filter_kind,
)
from l2l.json_values import (
    JsonObject,
    is_json_array,
    is_non_empty_string,
    is_non_empty_string_array,
    is_string_keyed_table,
)
from l2l.languages import (
    AUTO_SOURCE,
    SourceLanguage,
    TargetLanguageVerdict,
    parse_source_language,
    parse_target_language,
)
from l2l.monads import (
    IO,
    Err,
    Ok,
    Result,
    io_bind,
    io_pure,
    io_result,
    io_result_bind,
    result_bind,
    result_map,
    result_sequence,
)
lazy from l2l.config.models import ConfigDocument, DocumentResult

KNOWN_DOCUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "api",
        "options",
        "pass",
        "glossary",
        "filter",
        "target_language",
        "source_language",
        "prompts",
        "style",
        "output",
    }
)

EMPTY_FILTER_SETTINGS: Final[FilterSettings] = FilterSettings()


@final
@dataclass(frozen=True, slots=True)
class DefaultConfigPath:
    pass


@final
@dataclass(frozen=True, slots=True)
class ExplicitConfigPath:
    path: str


type ConfigPath = DefaultConfigPath | ExplicitConfigPath


def parse_filter_script(
    path: str, value: object
) -> Result[FilterScript, TranslationError]:
    if is_non_empty_string_array(value) and value:
        return Ok(FilterScript(tuple(value)))

    if is_non_empty_string(value):
        try:
            command = tuple(shlex.split(value))
        except ValueError as error:
            return fail_config(f"{path}: [filter] script is not valid syntax: {error}")

        if command:
            return Ok(FilterScript(command))

    return fail_config(
        f"{path}: [filter] script must be a non-empty command string or "
        "a non-empty array of non-empty strings"
    )


def parse_pattern_filter(
    path: str, table: Mapping[str, object]
) -> Result[FilterSpec, TranslationError]:
    if "pattern" not in table:
        return fail_config(f"{path}: [filter] pattern filter requires pattern")

    pattern_value = table["pattern"]
    if not is_non_empty_string(pattern_value):
        return fail_config(f"{path}: [filter] pattern must be a non-empty string")

    try:
        pattern = re.compile(pattern_value)
    except re.error as error:
        return fail_config(f"{path}: [filter] pattern is invalid: {error}")

    return Ok(PatternFilter(pattern))


def parse_short_paragraphs_filter(
    path: str, table: Mapping[str, object]
) -> Result[FilterSpec, TranslationError]:
    if "minimum_characters" not in table:
        return fail_config(
            f"{path}: [filter] short_paragraphs filter requires minimum_characters"
        )

    minimum = table["minimum_characters"]
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
        return fail_config(
            f"{path}: [filter] minimum_characters must be a positive integer"
        )

    return Ok(ShortParagraphsFilter(minimum))


def parse_filter_table_spec(
    path: str, table: Mapping[str, object]
) -> Result[FilterSpec, TranslationError]:
    match parse_filter_kind(table.get("kind")):
        case Err(_):
            return fail_config(
                "{}: [filter] filter kind must be one of: {}".format(
                    path, ", ".join(FILTER_KINDS)
                )
            )

        case Ok(kind):
            return filter_spec_from_kind(path, table, kind)


def filter_spec_from_kind(
    path: str, table: Mapping[str, object], kind: FilterKind
) -> Result[FilterSpec, TranslationError]:
    allowed = {
        "duplicate_paragraphs": {"kind"},
        "pattern": {"kind", "pattern"},
        "short_paragraphs": {"kind", "minimum_characters"},
        "rejoin_paragraphs": {"kind"},
    }[kind]
    unknown = sorted(set(table) - allowed)
    if unknown:
        return fail_config(
            "{}: [filter] {}: unknown or inapplicable key(s): {}".format(
                path, kind, ", ".join(unknown)
            )
        )

    match kind:
        case "duplicate_paragraphs":
            return Ok(DuplicateParagraphsFilter())
        case "pattern":
            return parse_pattern_filter(path, table)
        case "rejoin_paragraphs":
            return Ok(RejoinParagraphsFilter())
        case "short_paragraphs":
            return parse_short_paragraphs_filter(path, table)


def parse_filter_spec(
    path: str, value: object, index: int
) -> Result[FilterSpec, TranslationError]:
    if is_string_keyed_table(value):
        return parse_filter_table_spec(path, value)

    match parse_filter_kind(value):
        case Ok("duplicate_paragraphs"):
            return Ok(DuplicateParagraphsFilter())

        case Ok("rejoin_paragraphs"):
            return Ok(RejoinParagraphsFilter())

        case _:
            return fail_config(
                f"{path}: [filter] filters entry {index + 1} must be "
                '"duplicate_paragraphs", "rejoin_paragraphs" or a table with '
                "a valid kind and its options"
            )


def parse_filter_table(
    path: str, table: object
) -> Result[FilterSettings, TranslationError]:
    if not is_string_keyed_table(table):
        return fail_config(f"{path}: [filter] must be a table")

    unknown = sorted(set(table) - {"script", "filters"})
    if unknown:
        return fail_config(
            "{}: [filter]: unknown key(s): {} (expected: script, filters)".format(
                path, ", ".join(unknown)
            )
        )

    filters_value: object = table.get("filters", [])
    if not is_json_array(filters_value):
        return fail_config(f"{path}: [filter] filters must be an array")

    filters = list(filters_value)
    if "filters" in table and not filters:
        return fail_config(f"{path}: [filter] filters must not be empty")

    if "script" not in table and not filters:
        return fail_config(
            f"{path}: [filter] requires at least one of script or filters"
        )

    specs = result_sequence(
        parse_filter_spec(path, value, index) for index, value in enumerate(filters)
    )

    def build(
        script: FilterScript,
    ) -> Result[FilterSettings, TranslationError]:
        return result_map(specs, partial(FilterSettings, script))

    if "script" not in table:
        return result_map(specs, partial(FilterSettings, NoFilterScript()))

    return result_bind(parse_filter_script(path, table["script"]), build)


def parse_glossary_paths(
    path: str, value: object
) -> Result[tuple[str, ...], TranslationError]:
    if not path:
        return fail_config(
            "glossary configured in a config document without a file path"
        )

    if not is_non_empty_string_array(value):
        return fail_config(f"{path}: glossary must be a list of file paths")

    base_directory = os.path.dirname(os.path.abspath(path))
    return Ok(tuple(os.path.join(base_directory, item) for item in value))


def parse_document_target_language(
    path: str, document: JsonObject
) -> Result[TargetLanguageVerdict, TranslationError]:
    if "target_language" not in document:
        return fail_config(
            "target language is required; set target_language in a config file"
        )

    language = document["target_language"]
    if not is_non_empty_string(language):
        return fail_config(
            "{}: target_language must be a non-empty string".format(path or "config")
        )

    return Ok(parse_target_language(language.strip()))


def parse_document_source_language(
    path: str, document: JsonObject
) -> Result[SourceLanguage, TranslationError]:
    if "source_language" not in document:
        return Ok(AUTO_SOURCE)

    language = document["source_language"]
    if not is_non_empty_string(language):
        return fail_config(
            "{}: source_language must be a non-empty string".format(path or "config")
        )

    return Ok(parse_source_language(language.strip()))


def parse_document_filter(
    path: str, document: JsonObject
) -> Result[FilterSettings, TranslationError]:
    if "filter" not in document:
        return Ok(EMPTY_FILTER_SETTINGS)

    return parse_filter_table(path, document["filter"])


def document_table(
    path: str, document: JsonObject, key: str, description: str
) -> Result[Mapping[str, object], TranslationError]:
    match document.get(key):
        case None:
            return Ok(MappingProxyType({}))

        case Mapping() as table if is_string_keyed_table(table):
            # copying first detaches the proxy from the mutable parsed
            # document, since a bare MappingProxyType is a live view
            return Ok(MappingProxyType(dict(table)))

        case _:
            return fail_config(f"{path}: {description}")


def parse_document(
    path: str, document: JsonObject
) -> Result[ConfigDocument, TranslationError]:
    if not document:
        return parse_empty_document(path)

    unknown = sorted(set(document) - KNOWN_DOCUMENT_KEYS)
    if unknown:
        return fail_config(
            "{}: unknown top-level key(s): {} (expected [api], [options], "
            "glossary, target_language, source_language, [filter], [prompts], "
            "[style], "
            "[output], "
            "[pass.<name>])".format(path, ", ".join(unknown))
        )

    glossary_paths = (
        parse_glossary_paths(path, document["glossary"])
        if "glossary" in document
        else Ok(())
    )
    if isinstance(glossary_paths, Err):
        return glossary_paths

    target_language = parse_document_target_language(path, document)
    if isinstance(target_language, Err):
        return target_language

    source_language = parse_document_source_language(path, document)
    if isinstance(source_language, Err):
        return source_language

    document_filter = parse_document_filter(path, document)
    if isinstance(document_filter, Err):
        return document_filter

    api_table = document_table(path, document, "api", "[api] must be a table")
    if isinstance(api_table, Err):
        return api_table

    options_table = document_table(
        path, document, "options", "[options] must be a table"
    )
    if isinstance(options_table, Err):
        return options_table

    prompts_table = document_table(
        path, document, "prompts", "[prompts] must be a table"
    )
    if isinstance(prompts_table, Err):
        return prompts_table

    style_table = document_table(path, document, "style", "[style] must be a table")
    if isinstance(style_table, Err):
        return style_table

    output_table = document_table(path, document, "output", "[output] must be a table")
    if isinstance(output_table, Err):
        return output_table

    pass_tables = document_table(
        path,
        document,
        "pass",
        "[pass] must be a table of one or more named pass tables ([pass.<name>])",
    )
    if isinstance(pass_tables, Err):
        return pass_tables

    return Ok(
        ConfigDocument(
            glossary_paths=glossary_paths.value,
            target_language=target_language.value,
            source_language=source_language.value,
            filter=document_filter.value,
            api_table=api_table.value,
            options_table=options_table.value,
            prompts_table=prompts_table.value,
            style_table=style_table.value,
            output_table=output_table.value,
            pass_tables=pass_tables.value,
        )
    )


def parse_empty_document(path: str) -> Result[ConfigDocument, TranslationError]:
    # an empty document has no target language, so it fails at the boundary
    # with the same error a configured document without one would produce
    missing_target = parse_document_target_language(path, {})
    if isinstance(missing_target, Err):
        return missing_target

    return Ok(
        ConfigDocument(
            target_language=missing_target.value,
            source_language=AUTO_SOURCE,
            filter=EMPTY_FILTER_SETTINGS,
        )
    )


def read_document(path: str, description: str, exists: bool) -> IO[DocumentResult]:
    if not exists:
        return io_result(parse_empty_document(path))

    def parse_loaded(document: JsonObject) -> IO[DocumentResult]:
        return io_result(parse_document(path, document))

    return io_result_bind(load_toml(path, description), parse_loaded)


def resolve_config_path(
    selection: ConfigPath,
    environment: Mapping[str, str],
) -> IO[str]:
    match selection:
        case ExplicitConfigPath(path):
            return io_pure(path)

        case DefaultConfigPath():
            return user_config_path(environment)


def read_setup_document(path: str, selection: ConfigPath) -> IO[DocumentResult]:
    # An absent default config fails at the boundary on the missing target
    # language; a file named with -c must be readable.
    def with_exists(exists: bool) -> IO[DocumentResult]:
        match selection:
            case DefaultConfigPath():
                return read_document(path, "config file", exists)

            case ExplicitConfigPath():
                return read_document(path, "config file", True)

    return io_bind(path_exists(path), with_exists)
