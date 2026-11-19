# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, final
lazy from collections.abc import Mapping

from l2l.errors import TranslationError
from l2l.glossary import GlossaryEntry
from l2l.monads import Result
from l2l.prompts import (
    OutputPolicy,
    PromptSectionName,
    PromptSectionOverride,
    StylePolicy,
)
from l2l.settings import OptionDefaults, PassDraft, Setup
lazy from l2l.filtering import FilterSettings
lazy from l2l.languages import SourceLanguage, TargetLanguageVerdict

type DocumentResult = Result[ConfigDocument, TranslationError]

EMPTY_TABLE: Final[Mapping[str, object]] = MappingProxyType({})


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class ConfigDocument:
    glossary_paths: tuple[str, ...] = ()
    target_language: TargetLanguageVerdict
    source_language: SourceLanguage
    filter: FilterSettings
    api_table: Mapping[str, object] = EMPTY_TABLE
    options_table: Mapping[str, object] = EMPTY_TABLE
    prompts_table: Mapping[str, object] = EMPTY_TABLE
    style_table: Mapping[str, object] = EMPTY_TABLE
    output_table: Mapping[str, object] = EMPTY_TABLE
    pass_tables: Mapping[str, object] = EMPTY_TABLE


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class ResolvedPasses:
    option_defaults: OptionDefaults
    global_prompts: Mapping[PromptSectionName, PromptSectionOverride]
    global_style: StylePolicy
    global_output: OutputPolicy
    pass_drafts: tuple[PassDraft, ...]

    @classmethod
    def empty(cls) -> ResolvedPasses:
        return cls(
            option_defaults=OptionDefaults(),
            global_prompts=MappingProxyType({}),
            global_style=StylePolicy(),
            global_output=OutputPolicy(),
            pass_drafts=(),
        )


type Glossaries = tuple[tuple[str, ...], tuple[GlossaryEntry, ...]]
type SetupResult = Result[Setup, TranslationError]
