# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, final
lazy from collections.abc import Mapping

from langcodes import Language
from langcodes.tag_parser import LanguageTagError
from unicodedataplus import property_value_aliases as script_property_value_aliases

from l2l.monads import Err, Ok, Result

SCRIPT_VARIANT_COMPONENTS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "Hanb": ("Hani", "Bopo"),
        "Hrkt": ("Hira", "Kana"),
        "Jamo": ("Hang",),
        "Jpan": ("Hani", "Hira", "Kana"),
        "Kore": ("Hang", "Hani"),
        "Hans": ("Hani",),
        "Hant": ("Hani",),
    }
)

UNICODE_SCRIPT_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        str(aliases[0]): str(script_name).replace("_", " ")
        for script_name, aliases in script_property_value_aliases["script"].items()
        if aliases
    }
)


def normalized_language_name(language: str) -> str:
    return " ".join(
        "".join(
            character if character.isalnum() else " "
            for character in language.casefold()
        ).split()
    )


NON_LANGUAGE_CODES: Final = frozenset({"mul", "und", "zxx"})

SOURCE_LANGUAGE_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "auto": "auto",
        "guess": "auto",
        "detect": "auto",
        "und": "auto",
        "mixed": "mixed",
        "mul": "mixed",
    }
)


def normalized_source_language(value: str) -> str:
    stripped = value.strip()
    return SOURCE_LANGUAGE_ALIASES.get(stripped.casefold(), stripped)


@final
@dataclass(frozen=True, slots=True)
class TargetLanguage:
    # `base` is empty when the parsed language carries no language subtag
    # (e.g. `und`); that is a genuine fact about a recognized language, not
    # a marker for an unrecognized name, which is `UnknownTargetLanguage`.
    text: str
    base: str
    region: str
    scripts: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True)
class AutoSource:
    pass


@final
@dataclass(frozen=True, slots=True)
class MixedSource:
    pass


type SourceLanguage = AutoSource | MixedSource | TargetLanguageVerdict

AUTO_SOURCE: Final = AutoSource()
MIXED_SOURCE: Final = MixedSource()


@final
@dataclass(frozen=True, slots=True)
class UnrecognizedLanguage:
    text: str


def parsed_language(name_or_tag: str) -> Result[Language, UnrecognizedLanguage]:
    # `Language.get` rejects display names such as "English" with a tag
    # error, so a failed direct parse must still try the fuzzy `find` path.
    try:
        parsed = Language.get(name_or_tag)
    except LanguageTagError, LookupError:
        parsed = None

    if parsed is not None and parsed.is_valid():
        return Ok(parsed)

    try:
        return Ok(Language.find(name_or_tag))
    except LanguageTagError, LookupError, ValueError:
        return Err(UnrecognizedLanguage(name_or_tag))


def language_scripts(language: Language) -> tuple[str, ...]:
    if language.to_tag().split("-")[0] in NON_LANGUAGE_CODES:
        return ()

    script_code = language.maximize().script
    if not script_code or script_code == "Zzzz":
        return ()

    return SCRIPT_VARIANT_COMPONENTS.get(script_code, (script_code,))


@final
@dataclass(frozen=True, slots=True)
class UnknownTargetLanguage:
    text: str


type TargetLanguageVerdict = TargetLanguage | UnknownTargetLanguage


@final
@dataclass(frozen=True, slots=True)
class NoLanguage:
    pass


NO_LANGUAGE: Final = NoLanguage()


def parse_target_language(value: str) -> TargetLanguageVerdict:
    match parsed_language(value):
        case Ok(language):
            territory = language.territory
            return TargetLanguage(
                text=value,
                base="" if language.language is None else str(language.language),
                region=str(territory) if territory else "",
                scripts=language_scripts(language),
            )

        case Err(_):
            return UnknownTargetLanguage(text=value)


def parse_source_language(value: str) -> SourceLanguage:
    stripped = value.strip()
    match SOURCE_LANGUAGE_ALIASES.get(stripped.casefold()):
        case "auto":
            return AUTO_SOURCE

        case "mixed":
            return MIXED_SOURCE

        case _:
            return parse_target_language(stripped)


def source_language_text(source_language: SourceLanguage) -> str:
    match source_language:
        case AutoSource():
            return "auto"

        case MixedSource():
            return "mixed"

        case TargetLanguage(text=text) | UnknownTargetLanguage(text=text):
            return text


def source_language_description(source_language: SourceLanguage) -> str:
    match source_language:
        case AutoSource():
            return "the source language (identify it from the text)"

        case MixedSource():
            return "the source languages (identify the language of each passage)"

        case TargetLanguage(text=text) | UnknownTargetLanguage(text=text):
            return text


def script_description(script_code: str) -> str:
    return UNICODE_SCRIPT_NAMES.get(script_code, script_code)


def source_language_scripts(source_language: SourceLanguage) -> tuple[str, ...]:
    match source_language:
        case TargetLanguage(scripts=scripts):
            return scripts

        case _:
            return ()


def target_language_scripts(verdict: TargetLanguageVerdict) -> tuple[str, ...]:
    match verdict:
        case TargetLanguage(scripts=scripts):
            return scripts

        case UnknownTargetLanguage():
            return ()


def target_language_base_code(verdict: TargetLanguageVerdict) -> str:
    match verdict:
        case TargetLanguage(base=base):
            return base

        case UnknownTargetLanguage():
            return ""


def scripts_description(target_scripts: tuple[str, ...]) -> str:
    if not target_scripts:
        return "unknown"

    return ", ".join(map(script_description, target_scripts))


def instruction_uses_target_language(
    instruction: str, target_language: TargetLanguageVerdict
) -> bool:
    if "{target_language}" in instruction:
        return True

    normalized_instruction = normalized_language_name(instruction)
    words = frozenset(normalized_instruction.split())
    return any(
        word in words for word in normalized_language_name(target_language.text).split()
    )
