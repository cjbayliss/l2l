# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, final, override
lazy from collections.abc import Mapping

from l2l.filtering import FilterSettings
from l2l.glossary import (
    ALL_GLOSSARY_TYPES,
    GlossaryEntry,
    GlossaryTypeSelection,
    entries_to_json_text,
)
from l2l.languages import (
    NO_LANGUAGE,
    NoLanguage,
    SourceLanguage,
    TargetLanguageVerdict,
    normalized_language_name,
    normalized_source_language,
    source_language_text,
)
from l2l.monads import Err, Ok, Result
from l2l.prompts import (
    ASCII_FIX_INSTRUCTION_TEXT,
    CUSTOM_PROMPT_SELECTION,
    GLOSSARY_EXTRACTION_INSTRUCTION_TEXT,
    CharacterLimit,
    OutputPolicy,
    ParagraphTolerance,
    ParagraphToleranceDisabled,
    ParagraphToleranceWithin,
    PromptSectionName,
    PromptSectionOrigin,
    PromptSectionOverride,
    PromptSelection,
    StylePolicy,
    UnlimitedCharacters,
)
from l2l.text import CACHE_SALT_VERSION
lazy from l2l.json_values import JsonValue


@final
@dataclass(frozen=True, slots=True)
class ExplicitParagraphCount:
    value: int

    # the setup report renders the count itself, not the wrapper
    @override
    def __str__(self) -> str:
        return str(self.value)


type ParagraphSetting = bool | ExplicitParagraphCount


@final
@dataclass(frozen=True, slots=True)
class ExplicitParagraphs:
    setting: ParagraphSetting


@final
@dataclass(frozen=True, slots=True)
class InheritedParagraphs:
    pass


# presence metadata for ensure_paragraphs while configuration layers are
# being resolved: an omitted option must stay distinguishable from an
# explicit `false` until the output policy is known
type ParagraphOption = ExplicitParagraphs | InheritedParagraphs


def effective_paragraphs(option: ParagraphOption) -> ParagraphSetting:
    match option:
        case ExplicitParagraphs(setting):
            return setting

        case InheritedParagraphs():
            return False


@final
@dataclass(frozen=True, slots=True)
class Config:
    base_url: str
    api_key: str
    model: str
    timeout: float
    maximum_tokens: int
    parameters: Mapping[str, JsonValue]


type PassMode = Literal["analysis", "translate", "review", "update_glossary"]


@final
@dataclass(frozen=True, slots=True)
class AnalysisOperation:
    pass


@final
@dataclass(frozen=True, slots=True)
class TranslateOperation:
    pass


@final
@dataclass(frozen=True, slots=True)
class ReviewOperation:
    pass


@final
@dataclass(frozen=True, slots=True)
class UpdateGlossaryOperation:
    output_path: str


type PassOperation = (
    AnalysisOperation | TranslateOperation | ReviewOperation | UpdateGlossaryOperation
)

PASS_MODES: Final[tuple[PassMode, ...]] = (
    "analysis",
    "translate",
    "review",
    "update_glossary",
)


@final
@dataclass(frozen=True, slots=True)
class UnrecognizedPassMode:
    value: object


type PassModeProblem = UnrecognizedPassMode


def parse_pass_mode(value: object) -> Result[PassMode, PassModeProblem]:
    if isinstance(value, str) and value in PASS_MODES:
        return Ok(value)

    return Err(UnrecognizedPassMode(value))


DEFAULT_CONCURRENT_CALLS: Final = 1
DEFAULT_PARAGRAPH_TOLERANCE: Final[ParagraphTolerance] = ParagraphToleranceDisabled()
APPROXIMATE_PARAGRAPH_TOLERANCE: Final = ParagraphToleranceWithin(1)


@final
@dataclass(frozen=True, slots=True)
class TokenBudgetGrouping:
    pass


@final
@dataclass(frozen=True, slots=True)
class ParagraphsPerCall:
    count: int


type ParagraphGrouping = TokenBudgetGrouping | ParagraphsPerCall


@final
@dataclass(frozen=True, slots=True)
class PassDefinition:
    name: str
    instruction: str
    operation: PassOperation
    parameters: Mapping[str, JsonValue]
    model: str
    ascii: bool
    target: TargetLanguageVerdict
    paragraph_tolerance: ParagraphTolerance = DEFAULT_PARAGRAPH_TOLERANCE
    retranslate_untranslated: bool = False
    substitute_glossary_terms: bool = False
    include_types: GlossaryTypeSelection = ALL_GLOSSARY_TYPES
    style: StylePolicy = field(default_factory=StylePolicy)
    output: OutputPolicy = field(default_factory=OutputPolicy)
    paragraph_grouping: ParagraphGrouping = TokenBudgetGrouping()
    concurrent_calls: int = DEFAULT_CONCURRENT_CALLS
    prompt_role: PromptSelection = CUSTOM_PROMPT_SELECTION
    prompt_sections: tuple[PromptSectionName, ...] = ()
    prompt_omitted_sections: tuple[PromptSectionName, ...] = ()
    prompt_section_origins: Mapping[PromptSectionName, PromptSectionOrigin] = (
        MappingProxyType({})
    )

    @property
    def mode(self) -> PassMode:
        match self.operation:
            case AnalysisOperation():
                return "analysis"

            case TranslateOperation():
                return "translate"

            case ReviewOperation():
                return "review"

            case UpdateGlossaryOperation():
                return "update_glossary"


@final
@dataclass(frozen=True, slots=True)
class CustomInstruction:
    text: str


@final
@dataclass(frozen=True, slots=True)
class BuiltInInstruction:
    pass


type PassInstruction = CustomInstruction | BuiltInInstruction


@final
@dataclass(frozen=True, slots=True)
class ExplicitModel:
    value: str


@final
@dataclass(frozen=True, slots=True)
class InheritedModel:
    pass


type PassModel = ExplicitModel | InheritedModel


@final
@dataclass(frozen=True, slots=True)
class PassDraft:
    name: str
    mode: PassMode
    instruction: PassInstruction
    parameters: Mapping[str, JsonValue]
    target: TargetLanguageVerdict
    model: PassModel = InheritedModel()
    ascii: bool = False
    ensure_paragraphs: ParagraphOption = InheritedParagraphs()
    retranslate_untranslated: bool = False
    substitute_glossary_terms: bool = False
    include_types: GlossaryTypeSelection = ALL_GLOSSARY_TYPES
    prompts: Mapping[PromptSectionName, PromptSectionOverride] = MappingProxyType({})
    style: StylePolicy = field(default_factory=StylePolicy)
    output: OutputPolicy = field(default_factory=OutputPolicy)
    paragraph_grouping: ParagraphGrouping = TokenBudgetGrouping()
    concurrent_calls: int = DEFAULT_CONCURRENT_CALLS


@final
@dataclass(frozen=True, slots=True)
class Settings:
    chunk_budget_tokens: int
    analysis_reserve_tokens: int
    ascii_fix_attempts: int
    ascii_collapse_floor: int
    sentence_boundary_characters: str
    ascii_fix_instruction: str
    ascii_character_map: Mapping[str, str]
    unit_fix_attempts: int
    unit_output_max_ratio: float
    retry_attempts: int
    retry_base_delay: float
    retry_cap: float
    provider_block_attempts: int
    glossary_extraction_instruction: str


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class OptionDefaults:
    ascii: bool = False
    ensure_paragraphs: ParagraphOption = InheritedParagraphs()
    retranslate_untranslated: bool = False
    substitute_glossary_terms: bool = False


@final
@dataclass(frozen=True, slots=True)
class Setup:
    config: Config
    passes: tuple[PassDefinition, ...]
    ensure_paragraphs: ParagraphSetting
    target: TargetLanguageVerdict
    source: SourceLanguage
    config_warnings: tuple[str, ...] = ()
    filter: FilterSettings = field(default_factory=FilterSettings)
    glossary_paths: tuple[str, ...] = ()
    glossary_entries: tuple[GlossaryEntry, ...] = ()


def build_settings() -> Settings:
    return Settings(
        chunk_budget_tokens=3500,
        analysis_reserve_tokens=128,
        ascii_fix_attempts=3,
        ascii_collapse_floor=4,
        unit_fix_attempts=2,
        unit_output_max_ratio=6.0,
        retry_attempts=2,
        retry_base_delay=1.0,
        retry_cap=30.0,
        provider_block_attempts=8,
        glossary_extraction_instruction=GLOSSARY_EXTRACTION_INSTRUCTION_TEXT,
        sentence_boundary_characters="。！？…⋯!?；;\n؟؛।॥։።",
        ascii_fix_instruction=ASCII_FIX_INSTRUCTION_TEXT,
        ascii_character_map=MappingProxyType(
            {
                "\u00a0": " ",
                "\u2007": " ",
                "\u2009": " ",
                "\u202f": " ",
                "\u2018": "'",
                "\u2019": "'",
                "\u201a": ",",
                "\u201b": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u201e": '"',
                "\u201f": '"',
                "\u2032": "'",
                "\u2033": '"',
                "\u2039": "'",
                "\u203a": "'",
                "\u00ab": '"',
                "\u00bb": '"',
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2014": "-",
                "\u2015": "-",
                "\u2212": "-",
                "\u2026": "...",
                "\u2025": "..",
                "\u2022": "*",
                "\u2023": "*",
                "\u2024": "*",
                "\u2219": "*",
                "\u00b7": " ",
                "\u2190": "<-",
                "\u2192": "->",
                "\u2194": "<->",
                "\u2264": "<=",
                "\u2265": ">=",
                "\u2260": "!=",
                "\u3002": ".",
                "\u3001": ",",
                "\u300c": '"',
                "\u300d": '"',
                "\u300e": '"',
                "\u300f": '"',
                "\u3008": "<",
                "\u3009": ">",
                "\u300a": '"',
                "\u300b": '"',
                "\u3010": "[",
                "\u3011": "]",
            }
        ),
    )


API_SETTING_KEYS: Final = (
    "base_url",
    "api_key",
    "model",
    "timeout",
    "max_tokens",
    "params",
)
PASS_KEYS: Final = (
    "instruction",
    "instruction_file",
    "mode",
    "ascii",
    "ensure_paragraphs",
    "retranslate_untranslated",
    "substitute_glossary_terms",
    "model",
    "params",
    "target_language",
    "include_types",
    "prompts",
    "style",
    "output",
    "paragraphs_per_call",
    "concurrent_calls",
)


DEFAULT_TIMEOUT: Final = 120.0
DEFAULT_MAXIMUM_TOKENS: Final = 100000


@final
@dataclass(frozen=True, slots=True)
class SuppliedApiSetting:
    value: str


@final
@dataclass(frozen=True, slots=True)
class MissingApiSetting:
    pass


type ApiSetting = SuppliedApiSetting | MissingApiSetting


@final
@dataclass(frozen=True, slots=True)
class ApiSettings:
    base_url: ApiSetting = MissingApiSetting()
    api_key: ApiSetting = MissingApiSetting()
    model: ApiSetting = MissingApiSetting()
    timeout: float = DEFAULT_TIMEOUT
    maximum_tokens: int = DEFAULT_MAXIMUM_TOKENS
    parameters: Mapping[str, JsonValue] = MappingProxyType({})


DEFAULT_API_SETTINGS: Final = ApiSettings()


def resolve_call_settings(
    config: Config, pass_definition: PassDefinition
) -> tuple[str, Mapping[str, JsonValue]]:
    return pass_definition.model, MappingProxyType(
        {**config.parameters, **pass_definition.parameters}
    )


def salt(*parts: str) -> str:
    return "\x00".join(parts)


def glossary_salt_component(
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...],
) -> str:
    match pass_definition.mode:
        case "update_glossary":
            return ""

        case _:
            return entries_to_json_text(glossary)


def substitution_salt_component(pass_definition: PassDefinition) -> str:
    return (
        "substitute_glossary_terms" if pass_definition.substitute_glossary_terms else ""
    )


def paragraph_tolerance_salt_text(tolerance: ParagraphTolerance) -> str:
    match tolerance:
        case ParagraphToleranceDisabled():
            return "none"

        case ParagraphToleranceWithin(count):
            return str(count)


def maximum_characters_salt_text(
    maximum_characters: UnlimitedCharacters | CharacterLimit,
) -> str:
    match maximum_characters:
        case UnlimitedCharacters():
            return "none"

        case CharacterLimit(count):
            return str(count)


def output_policy_salt_component(pass_definition: PassDefinition) -> str:
    if pass_definition.prompt_role == CUSTOM_PROMPT_SELECTION:
        return ""

    # the resolved tolerance has always carried the same value under both
    # labels; keeping them preserves existing cache keys
    tolerance_text = paragraph_tolerance_salt_text(pass_definition.paragraph_tolerance)
    maximum_characters_text = maximum_characters_salt_text(
        pass_definition.output.maximum_characters
    )
    return salt(
        f"unit_tolerance={tolerance_text}",
        f"pass_tolerance={tolerance_text}",
        f"maximum_characters={maximum_characters_text}",
    )


def target_language_salt_text(
    language: TargetLanguageVerdict | NoLanguage,
) -> str:
    match language:
        case NoLanguage():
            return ""

        case _:
            return normalized_language_name(language.text)


def source_language_salt_text(language: SourceLanguage | NoLanguage) -> str:
    match language:
        case NoLanguage():
            return ""

        case _:
            return normalized_source_language(source_language_text(language))


def pass_salt(
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...] = (),
    retry_attempt: int = 0,
    effective_language: TargetLanguageVerdict | NoLanguage = NO_LANGUAGE,
    source_language: SourceLanguage | NoLanguage = NO_LANGUAGE,
) -> str:
    base = salt(
        CACHE_SALT_VERSION,
        pass_definition.name,
        pass_definition.instruction,
        target_language_salt_text(effective_language),
        source_language_salt_text(source_language),
        glossary_salt_component(pass_definition, glossary),
        substitution_salt_component(pass_definition),
    )
    output_component = output_policy_salt_component(pass_definition)
    if output_component:
        base = salt(base, output_component)

    return salt(base, f"retry{retry_attempt}") if retry_attempt else base


def retranslation_salt(
    pass_definition: PassDefinition,
    glossary: tuple[GlossaryEntry, ...] = (),
    effective_language: TargetLanguageVerdict | NoLanguage = NO_LANGUAGE,
    source_language: SourceLanguage | NoLanguage = NO_LANGUAGE,
) -> str:
    return salt(
        pass_salt(
            pass_definition,
            glossary,
            effective_language=effective_language,
            source_language=source_language,
        ),
        "retranslate",
    )


def ascii_fix_salt(
    pass_definition: PassDefinition,
    instruction: str,
    target_language: TargetLanguageVerdict,
) -> str:
    return salt(
        CACHE_SALT_VERSION,
        "ascii-fix",
        pass_definition.name,
        normalized_language_name(target_language.text),
        instruction,
    )
