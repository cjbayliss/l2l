# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Final, final
lazy from collections.abc import Mapping

from l2l.config.values import parse_paragraph_setting
from l2l.effects import read_text_file
from l2l.errors import ConfigError, TranslationError, fail_config
from l2l.glossary import (
    AllGlossaryTypes,
    GlossaryEntryType,
    GlossaryTypeSelection,
    SelectedGlossaryTypes,
    parse_glossary_entry_type,
)
from l2l.json_values import (
    is_json_object,
    is_non_empty_string,
    is_string_array,
    is_string_keyed_table,
)
from l2l.languages import TargetLanguageVerdict, parse_target_language
from l2l.monads import (
    IO,
    Err,
    Ok,
    Result,
    io_bind,
    io_map,
    io_pair,
    io_result,
    io_traverse,
    result_bind,
    result_map,
    result_map_error,
    result_sequence,
)
from l2l.prompts import (
    PROMPT_SECTION_NAMES,
    CharacterLimit,
    OutputPolicy,
    PromptSectionName,
    PromptSectionOrigin,
    PromptSectionOverride,
    StylePolicy,
)
from l2l.settings import (
    DEFAULT_CONCURRENT_CALLS,
    PASS_KEYS,
    BuiltInInstruction,
    CustomInstruction,
    ExplicitModel,
    ExplicitParagraphs,
    InheritedModel,
    InheritedParagraphs,
    OptionDefaults,
    ParagraphGrouping,
    ParagraphOption,
    ParagraphsPerCall,
    PassDraft,
    PassInstruction,
    PassMode,
    PassModel,
    TokenBudgetGrouping,
    parse_pass_mode,
)

EMPTY_PROMPT_SECTION_OVERRIDES: Final[
    Mapping[PromptSectionName, PromptSectionOverride]
] = MappingProxyType({})

DEFAULT_DOCUMENT_TARGET: Final = parse_target_language("English")

DEFAULT_PASS_OPTIONS: Final = OptionDefaults()

DEFAULT_PASS_STYLE: Final = StylePolicy()

DEFAULT_PASS_OUTPUT: Final = OutputPolicy()


def parse_options_table(
    path: str, table: Mapping[str, object]
) -> Result[OptionDefaults, TranslationError]:
    unknown = sorted(
        set(table)
        - {
            "ascii",
            "ensure_paragraphs",
            "retranslate_untranslated",
            "substitute_glossary_terms",
        }
    )
    if unknown:
        return fail_config(
            "{}: [options]: unknown key(s): {}".format(path, ", ".join(unknown))
        )

    ascii_value = table.get("ascii", False)
    if not isinstance(ascii_value, bool):
        return fail_config(f"{path}: [options] ascii must be true or false")

    ensure_paragraphs: ParagraphOption
    if "ensure_paragraphs" not in table:
        ensure_paragraphs = InheritedParagraphs()
    else:
        match parse_paragraph_setting(table["ensure_paragraphs"]):
            case Ok(setting):
                ensure_paragraphs = ExplicitParagraphs(setting)

            case Err(_):
                return fail_config(
                    f"{path}: [options] ensure_paragraphs must be true, false, "
                    "or a positive integer"
                )

    retranslate_untranslated = table.get("retranslate_untranslated", False)
    if not isinstance(retranslate_untranslated, bool):
        return fail_config(
            f"{path}: [options] retranslate_untranslated must be true or false"
        )

    substitute_glossary_terms = table.get("substitute_glossary_terms", False)
    if not isinstance(substitute_glossary_terms, bool):
        return fail_config(
            f"{path}: [options] substitute_glossary_terms must be true or false"
        )

    return Ok(
        OptionDefaults(
            ascii=ascii_value,
            ensure_paragraphs=ensure_paragraphs,
            retranslate_untranslated=retranslate_untranslated,
            substitute_glossary_terms=substitute_glossary_terms,
        )
    )


def pass_mode_error(path: str, name: str) -> Err[TranslationError]:
    return fail_config(
        f"{path}: [pass.{name}]: mode must be analysis, translate, review, "
        "or update_glossary"
    )


def renders_built_in_prompt(instruction: PassInstruction, mode: PassMode) -> bool:
    match instruction:
        case BuiltInInstruction():
            return mode != "update_glossary"

        case CustomInstruction():
            return False


def glossary_type_selection(
    types: tuple[GlossaryEntryType, ...],
) -> GlossaryTypeSelection:
    match types:
        case ():
            return AllGlossaryTypes()

        case _:
            return SelectedGlossaryTypes(types)


def pass_draft_from(
    path: str,
    name: str,
    table: Mapping[str, object],
    instruction: PassInstruction,
    mode: PassMode,
    options: OptionDefaults = DEFAULT_PASS_OPTIONS,
    global_target: TargetLanguageVerdict = DEFAULT_DOCUMENT_TARGET,
    style: StylePolicy = DEFAULT_PASS_STYLE,
    output: OutputPolicy = DEFAULT_PASS_OUTPUT,
    prompts: Mapping[PromptSectionName, PromptSectionOverride] = (
        EMPTY_PROMPT_SECTION_OVERRIDES
    ),
) -> Result[PassDraft, TranslationError]:
    if prompts and not renders_built_in_prompt(instruction, mode):
        return fail_config(
            f"{path}: [pass.{name}]: per-pass prompt overrides apply only to "
            "built-in rendered translate, review, or analysis passes"
        )

    paragraph_grouping: ParagraphGrouping = TokenBudgetGrouping()
    if "paragraphs_per_call" in table:
        paragraphs_per_call_value = table["paragraphs_per_call"]
        if (
            not isinstance(paragraphs_per_call_value, bool)
            and isinstance(paragraphs_per_call_value, int)
            and paragraphs_per_call_value >= 0
        ):
            paragraph_grouping = (
                TokenBudgetGrouping()
                if paragraphs_per_call_value == 0
                else ParagraphsPerCall(paragraphs_per_call_value)
            )
        else:
            return fail_config(
                f"{path}: [pass.{name}]: paragraphs_per_call must be a non-negative "
                "integer (0 groups by token budget)"
            )

        if mode not in ("translate", "review"):
            return fail_config(
                f"{path}: [pass.{name}]: paragraphs_per_call applies only "
                "to translate and review passes"
            )

    concurrent_calls = DEFAULT_CONCURRENT_CALLS
    if "concurrent_calls" in table:
        concurrent_calls_value = table["concurrent_calls"]
        if (
            not isinstance(concurrent_calls_value, bool)
            and isinstance(concurrent_calls_value, int)
            and concurrent_calls_value >= 1
        ):
            concurrent_calls = concurrent_calls_value
        else:
            return fail_config(
                f"{path}: [pass.{name}]: concurrent_calls must be a positive integer"
            )

        if mode not in ("translate", "review"):
            return fail_config(
                f"{path}: [pass.{name}]: concurrent_calls applies only "
                "to translate and review passes"
            )

    ascii_setting = options.ascii
    if "ascii" in table:
        ascii_value = table["ascii"]
        if not isinstance(ascii_value, bool):
            return fail_config(f"{path}: [pass.{name}]: ascii must be true or false")

        ascii_setting = ascii_value

    ensure_paragraphs: ParagraphOption
    if "ensure_paragraphs" not in table:
        ensure_paragraphs = InheritedParagraphs()
    else:
        match parse_paragraph_setting(table["ensure_paragraphs"]):
            case Ok(setting):
                ensure_paragraphs = ExplicitParagraphs(setting)

            case Err(_):
                return fail_config(
                    f"{path}: [pass.{name}]: ensure_paragraphs must be true, false, "
                    "or a positive integer"
                )

    retranslate_setting = options.retranslate_untranslated
    if "retranslate_untranslated" in table:
        retranslate_value = table["retranslate_untranslated"]
        if not isinstance(retranslate_value, bool):
            return fail_config(
                f"{path}: [pass.{name}]: retranslate_untranslated must be true or false"
            )

        retranslate_setting = retranslate_value

    substitute_setting = options.substitute_glossary_terms
    if "substitute_glossary_terms" in table:
        substitute_value = table["substitute_glossary_terms"]
        if not isinstance(substitute_value, bool):
            return fail_config(
                f"{path}: [pass.{name}]: substitute_glossary_terms "
                "must be true or false"
            )

        substitute_setting = substitute_value

    if "substitute_glossary_terms" in table and mode not in ("translate", "review"):
        return fail_config(
            f"{path}: [pass.{name}]: substitute_glossary_terms applies only "
            "to translate and review passes"
        )

    model: PassModel = InheritedModel()
    if "model" in table:
        model_value = table["model"]
        if not is_non_empty_string(model_value):
            return fail_config(
                f"{path}: [pass.{name}]: model must be a non-empty string"
            )

        model = ExplicitModel(model_value.strip())

    target_language = global_target
    if "target_language" in table:
        target_language_value = table["target_language"]
        if not is_non_empty_string(target_language_value):
            return fail_config(
                f"{path}: [pass.{name}]: target_language must be a non-empty string"
            )

        target_language = parse_target_language(target_language_value.strip())

    if "include_types" in table and mode != "update_glossary":
        return fail_config(
            f"{path}: [pass.{name}]: include_types applies only "
            "to update_glossary passes"
        )

    include_types_value = table.get("include_types", [])
    if not is_string_array(include_types_value):
        return fail_config(
            f"{path}: [pass.{name}]: include_types must be a list of strings"
        )

    parsed_types: Result[GlossaryTypeSelection, TranslationError] = result_map(
        result_sequence(
            parse_glossary_entry_type(value) for value in include_types_value
        ),
        glossary_type_selection,
    )

    parameters_value = table.get("params", {})
    if not is_json_object(parameters_value):
        return fail_config(
            f"{path}: [pass.{name}]: params must be a table"
            if not is_string_keyed_table(parameters_value)
            else f"{path}: [pass.{name}]: params must contain only JSON values"
        )

    def draft_with(
        include_types: GlossaryTypeSelection,
    ) -> Result[PassDraft, TranslationError]:
        return Ok(
            PassDraft(
                name=name,
                mode=mode,
                instruction=instruction,
                parameters=MappingProxyType(dict(parameters_value)),
                target=target_language,
                model=model,
                ascii=ascii_setting,
                ensure_paragraphs=ensure_paragraphs,
                retranslate_untranslated=retranslate_setting,
                substitute_glossary_terms=substitute_setting,
                include_types=include_types,
                prompts=prompts,
                style=style,
                output=output,
                paragraph_grouping=paragraph_grouping,
                concurrent_calls=concurrent_calls,
            )
        )

    def named_error(error: TranslationError) -> TranslationError:
        match error:
            case ConfigError(message):
                return ConfigError(
                    f"{path}: [pass.{name}]: include_types entry {message}"
                )

            case _:
                return error

    return result_bind(result_map_error(parsed_types, named_error), draft_with)


def load_instruction_text(
    path: str, name: str, table: Mapping[str, object], base_directory: str
) -> IO[Result[PassInstruction, TranslationError]]:
    has_inline = "instruction" in table
    has_file = "instruction_file" in table
    if not has_inline and not has_file:
        return io_result(Ok(BuiltInInstruction()))

    if has_file == has_inline:
        return io_result(
            fail_config(
                f"{path}: [pass.{name}]: exactly one of instruction_file "
                "or instruction is required"
            )
        )

    if has_inline:
        instruction_value = table["instruction"]
        if not is_non_empty_string(instruction_value):
            return io_result(
                fail_config(f"{path}: [pass.{name}]: instruction is empty")
            )

        return io_result(Ok(CustomInstruction(instruction_value.strip())))

    instruction_file_value = table["instruction_file"]
    if not is_non_empty_string(instruction_file_value):
        return io_result(
            fail_config(f"{path}: [pass.{name}]: instruction_file must be a path")
        )

    description = f"{path}: [pass.{name}]: instruction file"
    file_path = os.path.join(base_directory, instruction_file_value)

    def checked(
        text_result: Result[str, TranslationError],
    ) -> Result[PassInstruction, TranslationError]:
        def check(text: str) -> Result[PassInstruction, TranslationError]:
            stripped = text.strip()
            if stripped:
                return Ok(CustomInstruction(stripped))

            return fail_config(f"{path}: [pass.{name}]: instruction file is empty")

        return result_bind(text_result, check)

    return io_map(read_text_file(file_path, description), checked)


@final
@dataclass(frozen=True, slots=True)
class InlinePromptOverride:
    text: str


@final
@dataclass(frozen=True, slots=True)
class FilePromptOverride:
    file_path: str


type ParsedPromptOverride = InlinePromptOverride | FilePromptOverride


def parse_prompt_section_value(
    path: str,
    description: str,
    section: str,
    value: object,
) -> Result[ParsedPromptOverride, TranslationError]:
    match value:
        case str() as text:
            if not text.strip():
                if text == "":
                    return Ok(InlinePromptOverride(""))

                return fail_config(
                    f'{path}: {description} {section} must be empty ("") to remove '
                    "a section, or contain non-whitespace text"
                )

            return Ok(InlinePromptOverride(text.strip()))

        case _:
            if not is_json_object(value):
                return fail_config(
                    f"{path}: {description} {section} must be inline text or "
                    "a table with a single file key"
                )

            if set(value) != {"file"}:
                return fail_config(
                    f"{path}: {description} {section} must be a table "
                    "with exactly one key, file"
                )

            file_value = value["file"]
            if not is_non_empty_string(file_value):
                return fail_config(
                    f"{path}: {description} {section}: file must be "
                    "a non-empty path string"
                )

            return Ok(FilePromptOverride(file_value))


def sorted_prompt_section_names(
    table: Mapping[str, object],
) -> tuple[PromptSectionName, ...]:
    return tuple(
        section_name
        for section_name in sorted(PROMPT_SECTION_NAMES)
        if section_name in table
    )


def parse_prompt_overrides(
    path: str,
    table: object,
    base_directory: str,
    description: str,
    inline_origin: PromptSectionOrigin,
    file_origin: PromptSectionOrigin,
) -> IO[Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]]:
    if not is_string_keyed_table(table):
        return io_result(fail_config(f"{path}: {description} must be a table"))

    return prompt_overrides_from_table(
        path, table, base_directory, description, inline_origin, file_origin
    )


def prompt_overrides_from_table(
    path: str,
    table: Mapping[str, object],
    base_directory: str,
    description: str,
    inline_origin: PromptSectionOrigin,
    file_origin: PromptSectionOrigin,
) -> IO[Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]]:
    unknown = sorted(set(table) - set(PROMPT_SECTION_NAMES))
    if unknown:
        return io_result(
            fail_config(
                "{}: {}: unknown prompt section(s): {} (expected: {})".format(
                    path,
                    description,
                    ", ".join(unknown),
                    ", ".join(PROMPT_SECTION_NAMES),
                )
            )
        )

    def parse_section(
        section: str,
    ) -> IO[Result[PromptSectionOverride, TranslationError]]:
        parsed = parse_prompt_section_value(path, description, section, table[section])

        match parsed:
            case Err():
                return io_result(parsed)

            case Ok():
                match parsed.value:
                    case InlinePromptOverride(text):
                        return io_result(Ok(PromptSectionOverride(text, inline_origin)))

                    case FilePromptOverride(file_path):
                        prompt_file_path = os.path.join(base_directory, file_path)
                        file_description = f"{description} {section}: prompt file"

                        def checked(
                            text_result: Result[str, TranslationError],
                        ) -> Result[PromptSectionOverride, TranslationError]:
                            def section_override_from_text(
                                text: str,
                            ) -> Result[PromptSectionOverride, TranslationError]:
                                stripped_text = text.strip()
                                return (
                                    Ok(
                                        PromptSectionOverride(
                                            stripped_text, file_origin
                                        )
                                    )
                                    if stripped_text
                                    else fail_config(
                                        f"{path}: {description} {section}: "
                                        "prompt file is empty"
                                    )
                                )

                            return result_bind(text_result, section_override_from_text)

                        return io_map(
                            read_text_file(prompt_file_path, file_description),
                            checked,
                        )

    def build(
        parsed: tuple[PromptSectionOverride, ...],
    ) -> Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]:
        overrides = dict(zip(sorted_prompt_section_names(table), parsed, strict=True))
        return Ok(MappingProxyType(overrides))

    def combine(
        parsed_result: Result[tuple[PromptSectionOverride, ...], TranslationError],
    ) -> Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]:
        return result_bind(parsed_result, build)

    return io_map(
        io_traverse(sorted(table), parse_section),
        combine,
    )


STYLE_KEYS: Final = ("formality", "honorifics", "register_fidelity")

STYLE_VALUES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "formality": ("preserve", "formal", "informal"),
        "honorifics": ("keep", "drop", "titles"),
        "register_fidelity": ("preserve", "soften"),
    }
)


def parse_style_table(
    path: str,
    table: object,
    description: str,
    base: StylePolicy,
) -> Result[StylePolicy, TranslationError]:
    if not is_string_keyed_table(table):
        return fail_config(f"{path}: {description} must be a table")

    return style_policy_from_table(path, table, description, base)


def style_policy_from_table(
    path: str,
    table: Mapping[str, object],
    description: str,
    base: StylePolicy,
) -> Result[StylePolicy, TranslationError]:
    unknown = sorted(set(table) - set(STYLE_KEYS))
    if unknown:
        return fail_config(
            "{}: {}: unknown style key(s): {} (expected: {})".format(
                path, description, ", ".join(unknown), ", ".join(STYLE_KEYS)
            )
        )

    policy = base
    if "formality" in table:
        match table["formality"]:
            case "preserve" | "formal" | "informal" as formality:
                policy = replace(policy, formality=formality)

            case _:
                return fail_config(
                    "{}: {} formality must be one of: {}".format(
                        path, description, ", ".join(STYLE_VALUES["formality"])
                    )
                )

    if "honorifics" in table:
        match table["honorifics"]:
            case "keep" | "drop" | "titles" as honorifics:
                policy = replace(policy, honorifics=honorifics)

            case _:
                return fail_config(
                    "{}: {} honorifics must be one of: {}".format(
                        path, description, ", ".join(STYLE_VALUES["honorifics"])
                    )
                )

    if "register_fidelity" in table:
        match table["register_fidelity"]:
            case "preserve" | "soften" as register_fidelity:
                policy = replace(policy, register_fidelity=register_fidelity)

            case _:
                return fail_config(
                    "{}: {} register_fidelity must be one of: {}".format(
                        path,
                        description,
                        ", ".join(STYLE_VALUES["register_fidelity"]),
                    )
                )

    return Ok(policy)


def document_style_policy(
    path: str, table: Mapping[str, object]
) -> Result[StylePolicy, TranslationError]:
    return style_policy_from_table(path, table, "[style]", StylePolicy())


def pass_style_patch(
    path: str,
    name: str,
    table: Mapping[str, object],
    instruction: PassInstruction,
    mode: PassMode,
    global_style: StylePolicy,
) -> Result[StylePolicy, TranslationError]:
    if "style" not in table:
        return (
            Ok(global_style)
            if renders_built_in_prompt(instruction, mode)
            else Ok(StylePolicy())
        )

    if not renders_built_in_prompt(instruction, mode) or mode not in (
        "translate",
        "review",
    ):
        return fail_config(
            f"{path}: [pass.{name}]: per-pass style applies only to built-in "
            "rendered translate and review passes"
        )

    return parse_style_table(
        path,
        table["style"],
        f"[pass.{name}]: [pass.style]",
        global_style,
    )


OUTPUT_KEYS: Final = ("paragraphs", "maximum_characters")


def parse_output_table(
    path: str,
    table: object,
    description: str,
    base: OutputPolicy,
) -> Result[OutputPolicy, TranslationError]:
    if not is_string_keyed_table(table):
        return fail_config(f"{path}: {description} must be a table")

    return output_policy_from_table(path, table, description, base)


def output_policy_from_table(
    path: str,
    table: Mapping[str, object],
    description: str,
    base: OutputPolicy,
) -> Result[OutputPolicy, TranslationError]:
    unknown = sorted(set(table) - set(OUTPUT_KEYS))
    if unknown:
        return fail_config(
            "{}: {}: unknown output key(s): {} (expected: {})".format(
                path, description, ", ".join(unknown), ", ".join(OUTPUT_KEYS)
            )
        )

    policy = base
    paragraphs_value = table.get("paragraphs")
    if "paragraphs" in table:
        match paragraphs_value:
            case "exact" | "approximate" as paragraphs:
                policy = replace(policy, paragraphs=paragraphs)

            case _:
                return fail_config(
                    f"{path}: {description}: paragraphs must be "
                    '"exact" or "approximate"'
                )

    maximum_characters_value = table.get("maximum_characters")
    if "maximum_characters" in table:
        if (
            not isinstance(maximum_characters_value, bool)
            and isinstance(maximum_characters_value, int)
            and maximum_characters_value > 0
        ):
            policy = replace(
                policy,
                maximum_characters=CharacterLimit(maximum_characters_value),
            )
        else:
            return fail_config(
                f"{path}: {description} maximum_characters must be a positive integer"
            )

    return Ok(policy)


def document_output_policy(
    path: str, table: Mapping[str, object]
) -> Result[OutputPolicy, TranslationError]:
    return output_policy_from_table(path, table, "[output]", OutputPolicy())


def pass_output_patch(
    path: str,
    name: str,
    table: Mapping[str, object],
    instruction: PassInstruction,
    mode: PassMode,
    global_output: OutputPolicy,
) -> Result[OutputPolicy, TranslationError]:
    if "output" not in table:
        return (
            Ok(global_output)
            if renders_built_in_prompt(instruction, mode)
            else Ok(OutputPolicy())
        )

    if not renders_built_in_prompt(instruction, mode) or mode not in (
        "translate",
        "review",
    ):
        return fail_config(
            f"{path}: [pass.{name}]: per-pass output applies only to built-in "
            "rendered translate and review passes"
        )

    return parse_output_table(
        path,
        table["output"],
        f"[pass.{name}]: [pass.output]",
        global_output,
    )


def document_prompt_overrides(
    path: str, table: Mapping[str, object]
) -> IO[Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]]:
    base_directory = os.path.dirname(os.path.abspath(path))
    return prompt_overrides_from_table(
        path,
        table,
        base_directory,
        "[prompts]",
        "global-inline",
        "global-file",
    )


def pass_prompt_overrides(
    path: str, name: str, table: Mapping[str, object], base_directory: str
) -> IO[Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError]]:
    if "prompts" not in table:
        return io_result(Ok(MappingProxyType({})))

    return parse_prompt_overrides(
        path,
        table["prompts"],
        base_directory,
        f"[pass.{name}]: [pass.prompts]",
        "pass-inline",
        "pass-file",
    )


def parse_pass_table(
    path: str,
    name: str,
    table: object,
    base_directory: str,
    options: OptionDefaults,
    global_target: TargetLanguageVerdict,
    global_style: StylePolicy,
    global_output: OutputPolicy,
) -> IO[Result[PassDraft, TranslationError]]:
    if not is_string_keyed_table(table):
        return io_result(fail_config(f"{path}: [pass.{name}] must be a table"))

    unknown = sorted(set(table) - set(PASS_KEYS))
    if unknown:
        return io_result(
            fail_config(
                "{}: [pass.{}]: unknown key(s): {}".format(
                    path, name, ", ".join(unknown)
                )
            )
        )

    parsed_mode = parse_pass_mode(table.get("mode", "translate"))
    if isinstance(parsed_mode, Err):
        return io_result(pass_mode_error(path, name))

    mode = parsed_mode.value

    def assemble_draft(
        instruction: PassInstruction,
        prompts: Mapping[PromptSectionName, PromptSectionOverride],
    ) -> Result[PassDraft, TranslationError]:
        return result_bind(
            pass_style_patch(path, name, table, instruction, mode, global_style),
            partial(finish_draft, instruction, prompts),
        )

    def finish_draft(
        instruction: PassInstruction,
        prompts: Mapping[PromptSectionName, PromptSectionOverride],
        style: StylePolicy,
    ) -> Result[PassDraft, TranslationError]:
        def with_output(output: OutputPolicy) -> Result[PassDraft, TranslationError]:
            return pass_draft_from(
                path,
                name,
                table,
                instruction,
                mode,
                options,
                global_target,
                style,
                output,
                prompts,
            )

        return result_bind(
            pass_output_patch(path, name, table, instruction, mode, global_output),
            with_output,
        )

    def combine_loaded(
        results: tuple[
            Result[PassInstruction, TranslationError],
            Result[Mapping[PromptSectionName, PromptSectionOverride], TranslationError],
        ],
    ) -> IO[Result[PassDraft, TranslationError]]:
        instruction_result, prompts_result = results

        def with_instruction(
            instruction: PassInstruction,
        ) -> Result[PassDraft, TranslationError]:
            return result_bind(prompts_result, partial(assemble_draft, instruction))

        return io_result(result_bind(instruction_result, with_instruction))

    return io_bind(
        io_pair(
            load_instruction_text(path, name, table, base_directory),
            pass_prompt_overrides(path, name, table, base_directory),
        ),
        combine_loaded,
    )


def document_passes(
    path: str,
    pass_tables: Mapping[str, object],
    options: OptionDefaults,
    global_target: TargetLanguageVerdict,
    global_style: StylePolicy,
    global_output: OutputPolicy,
) -> IO[Result[tuple[PassDraft, ...], TranslationError]]:
    if not pass_tables:
        return io_result(
            fail_config(
                f"no [pass.<name>] tables found; define at least one pass in {path}"
            )
        )

    def draft(
        name_table: tuple[object, object],
    ) -> IO[Result[PassDraft, TranslationError]]:
        name_value, table = name_table
        if not is_non_empty_string(name_value):
            return io_result(
                fail_config(f"{path}: [pass]: pass names must be non-empty strings")
            )

        return parse_pass_table(
            path,
            name_value,
            table,
            os.path.dirname(os.path.abspath(path)),
            options,
            global_target,
            global_style,
            global_output,
        )

    return io_traverse(pass_tables.items(), draft)
